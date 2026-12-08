# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Grouped GEMM (MoE) operations with multi-backend fallback.

All backends are AITER implementations — no torch fallbacks.

Supports multiple quantization modes for grouped matrix multiplication
used in Mixture-of-Experts architectures.

Backends:
    - **Triton GMM**: ``gmm`` / ``ptgmm`` / ``nptgmm`` (BF16/FP16 only)
    - **Triton MOE GEMM**: ``moe_gemm_a8w8``, ``moe_gemm_a8w8_blockscale``
    - **Sonic grouped GEMM**: blockwise FP8 with in-kernel 1×128 / 128×128 scales
    - **Sequential AITER GEMM**: per-token and MXFP8 grouped execution
    - **CKTile DeepGEMM**: ``deepgemm`` (BF16/FP16/FP8 grouped flat MM)

Quantization modes:
    - ``none``       — BF16 GMM/ptgmm via AITER Triton
    - ``delayed``    — per-tensor FP8 MOE GEMM via AITER Triton
    - ``dynamic``    — per-tensor FP8 MOE GEMM via AITER Triton
    - ``per_token``  — per-token FP8 via sequential AITER GEMM
    - ``blockwise`` / ``blockwise2d`` — official Qwen/DeepSeek fine-grained
      FP8: 128×128 weight tiles + dynamic 1×128 activations. Sonic grouped
      GEMM applies the same recipe on forward, dgrad, and wgrad; AITER's
      ``moe_gemm_a8w8_blockscale`` serves builds without Sonic.
    - ``mxfp8``      — MXFP8 via sequential AITER GEMM
"""

import logging
import os
import weakref

import torch
import triton
import triton.language as tl

from atomrl.lumen.ops.dispatch import Backend, try_backends

logger = logging.getLogger(__name__)


def _default_fp8_dtype() -> torch.dtype:
    from atomrl.lumen.quantize.config import _get_float8_e4m3

    return _get_float8_e4m3()


def _build_routing_data_from_group_sizes(group_sizes, total_tokens):
    """Build aiter RoutingData from Lumen's simple group_sizes tensor.

    Lumen's grouped GEMM API uses expert-sorted tokens with a per-expert
    count vector.  The aiter fused kernels need a full RoutingData with
    block-to-expert mapping.  This function bridges the two.
    """
    import triton
    from aiter.ops.triton.moe.moe_routing.routing import (
        RoutingData,
        compute_expt_data_torch,
    )

    n_expts_tot = group_sizes.shape[0]
    tokens_per_expert = max(1, total_tokens // n_expts_tot)
    block_m = max(16, min(triton.next_power_of_2(tokens_per_expert), 128))
    expt_data = compute_expt_data_torch(group_sizes, n_expts_tot, total_tokens, block_m)
    # gate_scal is unused for expert-sorted tokens (n_expts_act=1, no scatter)
    return RoutingData(
        block_m=block_m,
        gate_scal=None,
        expt_hist=group_sizes,
        n_expts_tot=n_expts_tot,
        n_expts_act=1,
        expt_data=expt_data,
    )


# id(nn.Parameter) -> (weakref to it, version, fp8_dtype, block_size, shape, w_fp8, w_scales)
# The weakref is what makes the id trustworthy: a new Parameter that gets a dead one's id
# has a different (or dead) referent, so it can never be served the dead one's FP8 copy.
_weight_fp8_cache = {}


def _quant_blockwise_2d(w, fp8_dtype, block_size=128):
    """Quantize a 3D weight tensor [E, K, N] with 2D block scales.

    Uses a batched GPU kernel and caches the result until the BF16 master
    tensor's ``_version`` changes (optimizer in-place updates). An entry is
    valid only for the very Parameter object it was built from (weak reference),
    and is dropped when that Parameter is freed, so a recycled ``id`` or
    ``data_ptr`` cannot return a dead Parameter's FP8 weights.

    Only ``nn.Parameter`` storage is cached. FSDP2 all-gather views are
    ephemeral tensors whose ``data_ptr`` is recycled; caching those leaks
    GPU memory and can serve stale scales.
    """
    from atomrl.lumen.ops.quantize.ops import quant_fp8_blockwise_weight_3d

    if not isinstance(w, torch.nn.Parameter):
        return quant_fp8_blockwise_weight_3d(w, fp8_dtype, block_size)

    cache_key = id(w)
    version = int(w._version)
    shape = tuple(w.shape)
    cached = _weight_fp8_cache.get(cache_key)
    if (
        cached is not None
        and cached[0]() is w
        and cached[1] == version
        and cached[2] == fp8_dtype
        and cached[3] == block_size
        and cached[4] == shape
    ):
        return cached[5], cached[6]

    w_fp8, w_scales = quant_fp8_blockwise_weight_3d(w, fp8_dtype, block_size)

    def _drop(ref, key=cache_key):
        entry = _weight_fp8_cache.get(key)
        if entry is not None and entry[0] is ref:
            del _weight_fp8_cache[key]

    _weight_fp8_cache[cache_key] = (
        weakref.ref(w, _drop),
        version,
        fp8_dtype,
        block_size,
        shape,
        w_fp8,
        w_scales,
    )
    return w_fp8, w_scales


# ---------------------------------------------------------------------------
# Lazy imports
# ---------------------------------------------------------------------------


def _gmm_module():
    try:
        from aiter.ops.triton.gemm.grouped import gmm as module
    except ImportError:
        # AITER builds before the gemm/ package split.
        from aiter.ops.triton import gmm as module
    return module


def _get_gmm():
    return _gmm_module().gmm


def _get_ptgmm():
    return _gmm_module().ptgmm


def _get_nptgmm():
    return _gmm_module().nptgmm


def _get_deepgemm():
    from aiter.ops.deepgemm import deepgemm

    return deepgemm


def _get_moe_gemm_a8w8():
    from aiter.ops.triton.moe.moe_op_gemm_a8w8 import moe_gemm_a8w8

    return moe_gemm_a8w8


def _get_moe_gemm_a8w8_blockscale():
    from aiter.ops.triton.moe.moe_op_gemm_a8w8_blockscale import (
        moe_gemm_a8w8_blockscale,
    )

    return moe_gemm_a8w8_blockscale


# ---------------------------------------------------------------------------
# BF16 Grouped GEMM (no quantization) — all via AITER
# ---------------------------------------------------------------------------


def _gmm_triton(lhs, rhs, group_sizes, bias=None):
    """BF16 grouped GEMM via AITER Triton gmm."""
    fn = _get_gmm()
    return fn(lhs, rhs, group_sizes, bias=bias)


def grouped_gemm(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    group_sizes: torch.Tensor,
    scaling_type: str = "none",
    x_scale: torch.Tensor | None = None,
    w_scale: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    block_size: int = 128,
    fp8_dtype: torch.dtype | None = None,
    output_features: int | None = None,
) -> torch.Tensor:
    """Grouped GEMM dispatch with multi-backend fallback (all AITER).

    For BF16 (scaling_type="none"):
        out[g] = lhs[group_start:group_end] @ rhs[g].T + bias[g]

    For ``blockwise`` / ``blockwise2d``:
        Quantizes ``lhs`` as 1×128 and ``rhs`` as 128×128, then runs Sonic
        grouped GEMM. Sonic weights are ``[E, K, N]`` (``Y = X @ W``).

    Args:
        lhs: Activation tensor ``[total_tokens, K]``.
        rhs: Weight tensor ``[num_experts, N, K]`` (or ``[num_experts, K, N]``
             depending on backend).
        group_sizes: Expert token counts ``[num_experts]``.
        scaling_type: Quantization mode.
        x_scale: Activation scale(s).
        w_scale: Weight scale(s).
        bias: Per-expert bias ``[num_experts, N]`` or ``None``.
        block_size: Block size for blockwise mode.
        fp8_dtype: Target FP8 dtype.
        output_features: Original unpadded output width for pre-quantized MXFP8
            weights. Required when their stored row count includes padding.

    Returns:
        Output tensor ``[total_tokens, N]``.
    """
    if fp8_dtype is None:
        fp8_dtype = _default_fp8_dtype()
    if scaling_type == "none":
        backends = [(Backend.TRITON, lambda: _gmm_triton(lhs, rhs, group_sizes, bias))]
        return try_backends(backends, op_name="grouped_gemm_bf16")

    if scaling_type in ("delayed", "dynamic"):

        def _moe_a8w8():
            from atomrl.lumen.ops.quantize.linear import quantize_input

            fn = _get_moe_gemm_a8w8()
            x_data, x_static_scale = lhs, x_scale
            w_data, w_expt_scale = rhs, w_scale
            if lhs.dtype not in (torch.float8_e4m3fn, torch.float8_e4m3fnuz):
                x_desc = quantize_input(lhs, "dynamic", fp8_dtype)
                x_data, x_static_scale = x_desc.data, x_desc.scale
            if rhs.dtype not in (torch.float8_e4m3fn, torch.float8_e4m3fnuz):
                descriptors = [
                    quantize_input(weight.T.contiguous(), "dynamic", fp8_dtype)
                    for weight in rhs
                ]
                w_data = torch.stack([descriptor.data.T for descriptor in descriptors])
                w_expt_scale = torch.stack(
                    [descriptor.scale.reshape(()) for descriptor in descriptors]
                )

            routing_data = _build_routing_data_from_group_sizes(
                group_sizes, int(group_sizes.sum().item())
            )
            static_weight_scale = None
            expert_weight_scale = None
            if w_expt_scale is not None:
                if w_expt_scale.numel() == 1:
                    static_weight_scale = w_expt_scale.reshape(1)
                elif w_expt_scale.numel() == len(group_sizes):
                    expert_weight_scale = w_expt_scale.reshape(-1).float()
                else:
                    raise ValueError(
                        "per-tensor grouped weight scales must contain one value "
                        f"per expert, got {tuple(w_expt_scale.shape)}"
                    )
            return fn(
                x_data,
                w_data,
                None,
                None,
                x_static_scale=x_static_scale,
                w_static_scale=static_weight_scale,
                bias=bias,
                routing_data=routing_data,
                out_dtype=torch.bfloat16,
                w_expt_scale=expert_weight_scale,
            )

        return _moe_a8w8()

    if scaling_type in ("blockwise", "blockwise2d"):
        backends = []

        def _sonic_blockscale():
            lhs_2d = lhs.reshape(-1, lhs.shape[-1]).contiguous()
            if lhs.dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz):
                if x_scale is None or w_scale is None:
                    raise ValueError(
                        "Pre-quantized FP8 inputs require explicit x_scale and w_scale"
                    )
                lhs_fp8, lhs_scales = lhs_2d, x_scale
                rhs_fp8, rhs_scales = rhs, w_scale
            else:
                from atomrl.lumen.ops.quantize.ops import quant_fp8_blockwise_impl

                lhs_fp8, lhs_scales = quant_fp8_blockwise_impl(
                    lhs_2d, fp8_dtype, axis=1, block_size=block_size
                )
                rhs_fp8, rhs_scales = _quant_blockwise_2d(rhs, fp8_dtype, block_size)

            from atomrl.lumen.ops.moe.sonic_aiter import (
                grouped_gemm as sonic_grouped_gemm,
            )

            return sonic_grouped_gemm(
                lhs_fp8,
                rhs_fp8,
                _cu_seqlens_from_group_sizes(group_sizes),
                A_scale=lhs_scales,
                B_scale=rhs_scales,
                block_size=block_size,
                out_dtype=torch.bfloat16,
            )

        if bias is None:
            backends.append((Backend.TRITON, _sonic_blockscale))

        def _moe_blockscale():
            total_tokens = int(group_sizes.sum().item())
            routing_data = _build_routing_data_from_group_sizes(
                group_sizes, total_tokens
            )

            if lhs.dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz):
                if x_scale is None or w_scale is None:
                    raise ValueError(
                        "Pre-quantized FP8 inputs require explicit x_scale and w_scale"
                    )
                lhs_fp8, lhs_scales = lhs, x_scale
                rhs_fp8, rhs_scales = rhs, w_scale
            else:
                from atomrl.lumen.ops.quantize.ops import quant_fp8_blockwise_impl

                lhs_2d = lhs.reshape(-1, lhs.shape[-1]).contiguous()
                lhs_fp8, lhs_scales = quant_fp8_blockwise_impl(
                    lhs_2d, fp8_dtype, axis=1, block_size=block_size
                )
                rhs_fp8, rhs_scales = _quant_blockwise_2d(rhs, fp8_dtype, block_size)

            fn = _get_moe_gemm_a8w8_blockscale()
            return fn(
                x=lhs_fp8,
                w=rhs_fp8,
                x_block_scales=lhs_scales,
                w_block_scales=rhs_scales,
                bias=bias,
                routing_data=routing_data,
                out_dtype=torch.bfloat16,
                per_row_x_scale=True,
            )

        backends.append((Backend.TRITON, _moe_blockscale))

        def _sequential_fallback():
            return _grouped_gemm_fp8_sequential(
                lhs,
                rhs,
                group_sizes,
                x_scale,
                w_scale,
                scaling_type,
                bias,
                block_size=block_size,
                fp8_dtype=fp8_dtype,
            )

        backends.append((Backend.TRITON, _sequential_fallback))
        return try_backends(backends, op_name="grouped_gemm_blockscale")

    if scaling_type == "per_token":
        return _grouped_gemm_fp8_sequential(
            lhs,
            rhs,
            group_sizes,
            x_scale,
            w_scale,
            scaling_type,
            bias,
            output_features=output_features,
        )

    if scaling_type == "mxfp8":
        return _grouped_gemm_fp8_sequential(
            lhs,
            rhs,
            group_sizes,
            x_scale,
            w_scale,
            scaling_type,
            bias,
            output_features=output_features,
        )

    raise ValueError(f"Unknown scaling_type={scaling_type!r}")


def _grouped_gemm_fp8_sequential(
    lhs,
    rhs,
    group_sizes,
    x_scale,
    w_scale,
    scaling_type,
    bias=None,
    block_size=128,
    fp8_dtype=None,
    output_features=None,
):
    """Sequential per-expert FP8 GEMM via AITER Triton GEMM backends."""
    if fp8_dtype is None:
        fp8_dtype = _default_fp8_dtype()
    from atomrl.lumen.ops.quantize.linear import dispatch_gemm, quantize_input

    outputs = []
    offset = 0
    total_tokens = int(group_sizes.sum().item())
    for g, size in enumerate(group_sizes):
        size = int(size)
        if size == 0:
            continue
        x_g = lhs[offset : offset + size]
        # Grouped AITER kernels consume [E, K, N], while dispatch_gemm follows
        # torch.nn.Linear and consumes each expert weight as [N, K].
        w_g = rhs[g].transpose(0, 1).contiguous()
        if x_scale is None or x_scale.ndim == 0 or x_scale.numel() == 1:
            xs = x_scale
        elif x_scale.shape[0] >= total_tokens:
            xs = x_scale[offset : offset + size]
        else:
            raise ValueError(
                "activation scale must be scalar or token-aligned: "
                f"got {tuple(x_scale.shape)} for {total_tokens} tokens"
            )

        if w_scale is None or w_scale.ndim == 0 or w_scale.numel() == 1:
            ws = w_scale
        elif w_scale.shape[0] == len(group_sizes):
            ws = w_scale[g]
        else:
            raise ValueError(
                "weight scale must be scalar or expert-aligned: "
                f"got {tuple(w_scale.shape)} for {len(group_sizes)} experts"
            )
        b_g = bias[g] if bias is not None else None

        if xs is None and scaling_type != "none":
            desc = quantize_input(x_g, scaling_type, fp8_dtype, block_size)
            x_g, xs = desc.data, desc.scale
        if ws is None and scaling_type != "none":
            desc = quantize_input(w_g, scaling_type, fp8_dtype, block_size)
            w_g, ws = desc.data, desc.scale

        out_g = dispatch_gemm(x_g, w_g, xs, ws, scaling_type, b_g)
        width = output_features if output_features is not None else rhs.shape[-1]
        outputs.append(out_g[:size, :width])
        offset += size
    if not outputs:
        N = (
            output_features
            if output_features is not None
            else rhs.shape[-1] if rhs.dim() == 3 else rhs.shape[1]
        )
        return torch.empty(0, N, device=lhs.device, dtype=torch.bfloat16)
    return torch.cat(outputs, dim=0)


# ---------------------------------------------------------------------------
# Grouped GEMM backward (wgrad) — all via AITER
# ---------------------------------------------------------------------------


def grouped_gemm_wgrad(
    grad_output: torch.Tensor,
    input_tensor: torch.Tensor,
    group_sizes: torch.Tensor,
    scaling_type: str = "none",
) -> torch.Tensor:
    """Grouped GEMM weight gradient: out[g] = grad[:, g_start:g_end].T @ input[g_start:g_end].

    For BF16 uses AITER's ptgmm (Persistent Transposed GMM).
    For FP8 modes uses sequential per-expert wgrad via AITER Triton GEMM.
    Blockwise FP8 wgrad in FP8 lives on ``grouped_quantized_linear`` /
    ``grouped_fp8_expert_mlp``.

    Args:
        grad_output: ``[total_tokens, N]``.
        input_tensor: ``[total_tokens, K]``.
        group_sizes: Expert token counts ``[num_experts]``.
        scaling_type: Quantization mode.

    Returns:
        Weight gradient ``[num_experts, N, K]``.
    """
    if scaling_type == "none":

        def _ptgmm():
            fn = _get_ptgmm()
            # Pass the .t() view (TRANS_LHS). Materializing (N, T) with
            # .contiguous() makes N == K ambiguous to AITER's layout check
            # (fails at T == N == K == 256); the view matched the reference up to T=131072 in a probe.
            return fn(grad_output.t(), input_tensor.contiguous(), group_sizes)

        backends = [(Backend.TRITON, _ptgmm)]
        return try_backends(backends, op_name="grouped_gemm_wgrad")

    # FP8 wgrad: sequential per-expert via AITER GEMM (in BF16 for numerical stability)
    from atomrl.lumen.ops.quantize.linear import dispatch_gemm

    num_experts = len(group_sizes)
    N = grad_output.shape[-1]
    K = input_tensor.shape[-1]
    wgrad = torch.zeros(
        num_experts, N, K, device=grad_output.device, dtype=torch.bfloat16
    )
    offset = 0
    for g, size in enumerate(group_sizes):
        size = int(size)
        if size == 0:
            continue
        g_bf16 = grad_output[offset : offset + size].to(torch.bfloat16)
        x_bf16 = input_tensor[offset : offset + size].to(torch.bfloat16)
        # wgrad[g] = g^T @ x  →  dispatch(g^T, x^T) since kernel does A @ W^T → (g^T) @ (x^T)^T = g^T @ x
        wgrad[g] = dispatch_gemm(
            g_bf16.t().contiguous(),
            x_bf16.t().contiguous(),
            None,
            None,
            "none",
        )
        offset += size
    return wgrad


_DUMMY_WGRAD = {}


def _expert_wgrad_accum_target(weight: torch.Tensor):
    """fp32 ``main_grad`` for the in-kernel expert wgrad accumulate.

    DDP adds a bf16 ``param.grad`` into this buffer after backward. The
    grouped kernel can do that add in its store when the buffer matches
    the weight. The parameter must already carry Megatron's
    ``grad_added_to_main_grad`` flag so the post-hook skips a second add.
    """
    if os.environ.get("LUMEN_EXPERT_WGRAD_ACCUM", "0") != "1":
        return None
    if not hasattr(weight, "grad_added_to_main_grad"):
        return None
    main = getattr(weight, "main_grad", None)
    if (
        main is None
        or main.dtype != torch.float32
        or tuple(main.shape) != tuple(weight.shape)
        or main.stride(-1) != 1
        or not main.is_cuda
    ):
        return None
    return main


def _dummy_expert_wgrad(weight: torch.Tensor) -> torch.Tensor:
    """Unwritten bf16 tensor so the DDP post-hook still sees a grad."""
    key = (weight.device.index, tuple(weight.shape), weight.dtype)
    buf = _DUMMY_WGRAD.get(key)
    if buf is None:
        # Zeros, not empty storage. The DDP hook skips this tensor when the
        # in-kernel accumulate already updated main_grad; a stale add of
        # uninitialized values would corrupt that buffer.
        buf = torch.zeros(weight.shape, dtype=weight.dtype, device=weight.device)
        _DUMMY_WGRAD[key] = buf
    return buf


def _cu_seqlens_from_group_sizes(group_sizes: torch.Tensor) -> torch.Tensor:
    counts = group_sizes.to(dtype=torch.int32)
    zeros = torch.zeros(1, dtype=torch.int32, device=counts.device)
    return torch.cat([zeros, torch.cumsum(counts, dim=0).to(torch.int32)])


def _sonic_grouped_linear_backward(
    grad_output,
    inp,
    weight,
    group_sizes,
    cu_seqlens=None,
    scaling_type="none",
    fp8_dtype=None,
    block_size=128,
    accumulate_into=None,
):
    """Dgrad/wgrad via SonicMoE grouped GEMM.

    ``blockwise`` / ``blockwise2d`` match the Qwen3-*-FP8 / DeepSeek recipe:
    dgrad is 1×128 activations against a transposed 128×128 weight;
    wgrad quantizes each expert's token segment independently (no scale
    crossover). Other scaling types stay BF16 grouped GEMM.
    """
    from atomrl.lumen.ops.moe.sonic_aiter import (
        grouped_gemm as sonic_grouped_gemm,
    )

    if cu_seqlens is None:
        cu_seqlens = _cu_seqlens_from_group_sizes(group_sizes)
    if scaling_type in ("blockwise", "blockwise2d"):
        if fp8_dtype is None:
            fp8_dtype = _default_fp8_dtype()
        from atomrl.lumen.ops.quantize.ops import (
            quant_fp8_blockwise_impl,
            quant_fp8_blockwise_segment_m_dual,
        )

        grad_row, grad_row_scale = quant_fp8_blockwise_impl(
            grad_output, fp8_dtype, axis=1, block_size=block_size
        )
        weight_fp8, weight_scale = _quant_blockwise_2d(weight, fp8_dtype, block_size)
        grad_input = sonic_grouped_gemm(
            grad_row,
            weight_fp8,
            cu_seqlens,
            B_is_transposed=True,
            A_scale=grad_row_scale,
            B_scale=weight_scale,
            block_size=block_size,
            out_dtype=torch.bfloat16,
        )

        inp_col, inp_col_scale, grad_col, grad_col_scale = (
            quant_fp8_blockwise_segment_m_dual(
                inp,
                grad_output,
                len(group_sizes),
                group_sizes,
                cu_seqlens,
                fp8_dtype,
                block_size,
            )
        )
        grad_weight = sonic_grouped_gemm(
            inp_col,
            grad_col,
            cu_seqlens,
            out=accumulate_into,
            A_is_transposed=True,
            A_scale=inp_col_scale,
            B_scale=grad_col_scale,
            block_size=block_size,
            out_dtype=torch.bfloat16,
            accumulate=accumulate_into is not None,
        )
        return grad_input, grad_weight

    grad_input = sonic_grouped_gemm(
        grad_output,
        weight,
        cu_seqlens,
        B_is_transposed=True,
    )
    grad_weight = sonic_grouped_gemm(
        inp,
        grad_output,
        cu_seqlens,
        A_is_transposed=True,
    )
    return grad_input, grad_weight


class _GroupedQuantizedLinear(torch.autograd.Function):
    """Pre-routed grouped GEMM with BF16 master weights and FP8 compute.

    Weight layout matches SonicMoE / AITER grouped GEMM: ``weight[e]`` is
    ``[K, N]`` and ``Y_e = X_e @ weight[e]``.

    ``blockwise`` / ``blockwise2d`` use FP8 grouped GEMM on forward, dgrad,
    and wgrad. Failures propagate; there is no BF16 backward fallback.
    """

    @staticmethod
    def forward(
        ctx,
        inp: torch.Tensor,
        weight: torch.Tensor,
        group_sizes: torch.Tensor,
        scaling_type: str,
        fp8_dtype: torch.dtype,
        block_size: int,
    ) -> torch.Tensor:
        group_sizes = group_sizes.to(device=inp.device, dtype=torch.int32)
        out = grouped_gemm(
            inp,
            weight,
            group_sizes,
            scaling_type=scaling_type,
            block_size=block_size,
            fp8_dtype=fp8_dtype,
        )
        ctx.save_for_backward(inp, weight, group_sizes)
        ctx.scaling_type = scaling_type
        ctx.fp8_dtype = fp8_dtype
        ctx.block_size = block_size
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        inp, weight, group_sizes = ctx.saved_tensors
        grad_output = grad_output.contiguous()
        inp = inp.contiguous()
        weight = weight.contiguous()
        grad_input, grad_weight = _sonic_grouped_linear_backward(
            grad_output,
            inp,
            weight,
            group_sizes,
            scaling_type=ctx.scaling_type,
            fp8_dtype=ctx.fp8_dtype,
            block_size=ctx.block_size,
        )
        return grad_input, grad_weight, None, None, None, None


def grouped_quantized_linear(
    inp: torch.Tensor,
    weight: torch.Tensor,
    group_sizes: torch.Tensor,
    *,
    scaling_type: str = "blockwise2d",
    fp8_dtype: torch.dtype | None = None,
    block_size: int = 128,
) -> torch.Tensor:
    """Autograd grouped Linear for expert-sorted tokens.

    Default ``blockwise2d`` is the official Qwen3 FP8 recipe on this GEMM:
    E4M3 128×128 weights, dynamic 1×128 activations, FP8 dgrad/wgrad.

    Args:
        inp: ``[total_tokens, K]``.
        weight: ``[num_experts, K, N]``.
        group_sizes: per-expert token counts ``[num_experts]``.
    """
    if fp8_dtype is None:
        fp8_dtype = _default_fp8_dtype()
    if inp.numel() == 0:
        return inp.new_empty(inp.shape[0], weight.shape[-1])
    return _GroupedQuantizedLinear.apply(
        inp,
        weight,
        group_sizes,
        scaling_type,
        fp8_dtype,
        block_size,
    )


@triton.jit
def _swiglu_interleaved_fwd_kernel(
    h_ptr,
    a_ptr,
    stride_h,
    stride_a,
    rows,
    I: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    """SwiGLU on per-column gate/up pairs. Loads each pair as one vector."""
    pid_m = tl.program_id(0)
    pid_i = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    m_mask = offs_m < rows
    i_mask = offs_i < I
    pair = pid_i * (2 * BLOCK_I) + tl.arange(0, 2 * BLOCK_I)
    packed = tl.load(
        h_ptr + offs_m[:, None].to(tl.int64) * stride_h + pair[None, :],
        mask=m_mask[:, None] & (pair[None, :] < 2 * I),
        other=0.0,
    )
    gate_bf, up_bf = tl.split(tl.reshape(packed, (BLOCK_M, BLOCK_I, 2)))
    gate = gate_bf.to(tl.float32)
    up = up_bf.to(tl.float32)
    out = gate * tl.sigmoid(gate) * up
    tl.store(
        a_ptr + offs_m[:, None].to(tl.int64) * stride_a + offs_i[None, :],
        out.to(a_ptr.dtype.element_ty),
        mask=m_mask[:, None] & i_mask[None, :],
    )


@triton.jit
def _swiglu_interleaved_bwd_kernel(
    h_ptr,
    da_ptr,
    dh_ptr,
    stride_h,
    stride_da,
    stride_dh,
    rows,
    I: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_i = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    m_mask = offs_m < rows
    i_mask = offs_i < I
    pair = pid_i * (2 * BLOCK_I) + tl.arange(0, 2 * BLOCK_I)
    pair_mask = pair[None, :] < 2 * I
    packed = tl.load(
        h_ptr + offs_m[:, None].to(tl.int64) * stride_h + pair[None, :],
        mask=m_mask[:, None] & pair_mask,
        other=0.0,
    )
    gate_bf, up_bf = tl.split(tl.reshape(packed, (BLOCK_M, BLOCK_I, 2)))
    gate = gate_bf.to(tl.float32)
    up = up_bf.to(tl.float32)
    da = tl.load(
        da_ptr + offs_m[:, None].to(tl.int64) * stride_da + offs_i[None, :],
        mask=m_mask[:, None] & i_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    sig = tl.sigmoid(gate)
    act = gate * sig
    d_up = da * act
    d_gate = da * up * sig * (1.0 + gate * (1.0 - sig))
    packed_d = tl.reshape(
        tl.join(d_gate.to(dh_ptr.dtype.element_ty), d_up.to(dh_ptr.dtype.element_ty)),
        (BLOCK_M, 2 * BLOCK_I),
    )
    tl.store(
        dh_ptr + offs_m[:, None].to(tl.int64) * stride_dh + pair[None, :],
        packed_d,
        mask=m_mask[:, None] & pair_mask,
    )


def _swiglu_interleaved_fwd(h: torch.Tensor, intermediate: int) -> torch.Tensor:
    """Faster interleaved SwiGLU. Same rounding as the generic GLU kernel."""
    h = h.contiguous()
    out = torch.empty(h.shape[0], intermediate, dtype=h.dtype, device=h.device)
    if h.shape[0] == 0:
        return out
    _swiglu_interleaved_fwd_kernel[
        (triton.cdiv(h.shape[0], 64), triton.cdiv(intermediate, 128))
    ](
        h,
        out,
        h.stride(0),
        out.stride(0),
        h.shape[0],
        I=intermediate,
        BLOCK_M=64,
        BLOCK_I=128,
        num_warps=2,
        num_stages=1,
    )
    return out


def _swiglu_interleaved_bwd(
    h: torch.Tensor, grad_act: torch.Tensor, intermediate: int
) -> torch.Tensor:
    h = h.contiguous()
    grad_act = grad_act.contiguous()
    grad_h = torch.empty_like(h)
    if h.shape[0] == 0:
        return grad_h
    _swiglu_interleaved_bwd_kernel[
        (triton.cdiv(h.shape[0], 64), triton.cdiv(intermediate, 128))
    ](
        h,
        grad_act,
        grad_h,
        h.stride(0),
        grad_act.stride(0),
        grad_h.stride(0),
        h.shape[0],
        I=intermediate,
        BLOCK_M=64,
        BLOCK_I=128,
        num_warps=2,
        num_stages=1,
    )
    return grad_h


class _GroupedFp8ExpertMlp(torch.autograd.Function):
    """SwiGLU expert MLP: FP8 grouped w1/w2 GEMMs and FP8 grouped backward."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        group_sizes: torch.Tensor,
        scaling_type: str,
        fp8_dtype: torch.dtype,
        block_size: int,
        concat_layout: bool,
    ):
        from atomrl.lumen.ops.moe.sonic_aiter import activation_fwd

        group_sizes = group_sizes.to(device=hidden.device, dtype=torch.int32)
        fc1 = grouped_gemm(
            hidden,
            w1,
            group_sizes,
            scaling_type=scaling_type,
            block_size=block_size,
            fp8_dtype=fp8_dtype,
        )
        intermediate = w1.shape[-1] // 2
        if concat_layout:
            hidden_act = activation_fwd(
                fc1, intermediate, "swiglu", concat_layout=concat_layout
            )
        else:
            hidden_act = _swiglu_interleaved_fwd(fc1, intermediate)
        output = grouped_gemm(
            hidden_act,
            w2,
            group_sizes,
            scaling_type=scaling_type,
            block_size=block_size,
            fp8_dtype=fp8_dtype,
        )
        ctx.save_for_backward(hidden, w1, w2, fc1, hidden_act, group_sizes)
        ctx.w1_ref = w1
        ctx.w2_ref = w2
        ctx.intermediate = intermediate
        ctx.scaling_type = scaling_type
        ctx.fp8_dtype = fp8_dtype
        ctx.block_size = block_size
        ctx.concat_layout = concat_layout
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        from atomrl.lumen.ops.moe.sonic_aiter import activation_bwd

        hidden, w1, w2, fc1, hidden_act, group_sizes = ctx.saved_tensors
        grad_output = grad_output.contiguous()
        hidden = hidden.contiguous()
        w1 = w1.contiguous()
        w2 = w2.contiguous()
        cu_seqlens = _cu_seqlens_from_group_sizes(group_sizes)
        w2_acc = _expert_wgrad_accum_target(ctx.w2_ref)
        grad_act, grad_w2 = _sonic_grouped_linear_backward(
            grad_output,
            hidden_act,
            w2,
            group_sizes,
            cu_seqlens=cu_seqlens,
            scaling_type=ctx.scaling_type,
            fp8_dtype=ctx.fp8_dtype,
            block_size=ctx.block_size,
            accumulate_into=w2_acc,
        )
        if w2_acc is not None:
            ctx.w2_ref.grad_added_to_main_grad = True
            grad_w2 = _dummy_expert_wgrad(ctx.w2_ref)
        if ctx.concat_layout:
            grad_fc1 = activation_bwd(
                fc1,
                grad_act,
                ctx.intermediate,
                "swiglu",
                concat_layout=ctx.concat_layout,
            )
        else:
            grad_fc1 = _swiglu_interleaved_bwd(fc1, grad_act, ctx.intermediate)
        w1_acc = _expert_wgrad_accum_target(ctx.w1_ref)
        grad_hidden, grad_w1 = _sonic_grouped_linear_backward(
            grad_fc1,
            hidden,
            w1,
            group_sizes,
            cu_seqlens=cu_seqlens,
            scaling_type=ctx.scaling_type,
            fp8_dtype=ctx.fp8_dtype,
            block_size=ctx.block_size,
            accumulate_into=w1_acc,
        )
        if w1_acc is not None:
            ctx.w1_ref.grad_added_to_main_grad = True
            grad_w1 = _dummy_expert_wgrad(ctx.w1_ref)
        return grad_hidden, grad_w1, grad_w2, None, None, None, None, None


def grouped_fp8_expert_mlp(
    hidden: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    group_sizes: torch.Tensor,
    *,
    scaling_type: str = "blockwise2d",
    fp8_dtype: torch.dtype | None = None,
    block_size: int = 128,
    concat_layout: bool = True,
) -> torch.Tensor:
    """Pre-routed SwiGLU expert MLP with official blockwise FP8.

    Forward: grouped FP8 GEMM on fused ``w1`` (gate+up) and ``w2``, with
    Sonic SwiGLU in between. Backward: FP8 dgrad/wgrad on both GEMMs
    (activation backward stays BF16). Master ``w1``/``w2`` remain BF16.

    ``concat_layout`` must match how ``w1`` interleaves its gate and up
    halves, exactly as for the BF16 SonicMoE entry points: ``True`` for
    ``[gate | up]`` (Megatron ``linear_fc1``), ``False`` for per-column
    ``gate, up`` pairs (the FSDP expert slice). A mismatch silently computes
    ``silu(up) * gate`` on shuffled columns instead of raising.
    """
    if fp8_dtype is None:
        fp8_dtype = _default_fp8_dtype()
    if hidden.numel() == 0:
        return hidden.new_empty(hidden.shape[0], w2.shape[-1])
    if w1.shape[-1] % 2 != 0:
        raise ValueError(f"SwiGLU w1 last dim must be even, got {tuple(w1.shape)}")
    return _GroupedFp8ExpertMlp.apply(
        hidden,
        w1,
        w2,
        group_sizes,
        scaling_type,
        fp8_dtype,
        block_size,
        concat_layout,
    )
