# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

import functools
import inspect
import logging

import aiter
import torch
import triton
import triton.language as tl
from aiter import (
    QuantType,
    layernorm2d_fwd,
    layernorm2d_fwd_with_add,
    rmsnorm2d_fwd,
    rmsnorm2d_fwd_with_add,
)
from aiter.dist.parallel_state import get_tensor_model_parallel_world_size
from aiter.jit.utils.build_targets import is_gfx1250_family
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.jit.utils.torch_guard import torch_compile_guard
from aiter.ops.fused_qk_rmsnorm_group_quant import (
    fused_qk_rmsnorm_group_quant,
    fused_qk_rmsnorm_per_token_quant,
)
from aiter.ops.gated_rmsnorm_fp8_group_quant import gated_rmsnorm_fp8_group_quant
from aiter.ops.triton.fused_add_rmsnorm_pad import fused_add_rmsnorm_pad
from aiter.ops.triton.quant.fused_mxfp8_quant import fused_dual_rmsnorm_mxfp8_quant
from aiter.ops.triton.utils.fast_launch import fast_launch
from torch import Tensor, nn
from torch.overrides import handle_torch_function, has_torch_function_unary

from atom.config import QuantizationConfig
from atom.model_ops.communication_op import (
    tensor_model_parallel_fused_allreduce_rmsnorm,
    tensor_model_parallel_fused_allreduce_rmsnorm_quant,
)
from atom.model_ops.utils import atom_parameter
from atom.quant_spec import LayerQuantConfig, should_skip_online_quant
from atom.utils import envs
from atom.utils.decorators import mark_trace

logger = logging.getLogger("atom")


def silu(input: Tensor, inplace: bool = False) -> Tensor:
    r"""Apply the Sigmoid Linear Unit (SiLU) function, element-wise.

    The SiLU function is also known as the swish function.

    .. math::
        \text{silu}(x) = x * \sigma(x), \text{where } \sigma(x) \text{ is the logistic sigmoid.}

    .. note::
        See `Gaussian Error Linear Units (GELUs) <https://arxiv.org/abs/1606.08415>`_
        where the SiLU (Sigmoid Linear Unit) was originally coined, and see
        `Sigmoid-Weighted Linear Units for Neural Network Function Approximation
        in Reinforcement Learning <https://arxiv.org/abs/1702.03118>`_ and `Swish:
        a Self-Gated Activation Function <https://arxiv.org/abs/1710.05941v1>`_
        where the SiLU was experimented with later.

    See :class:`~torch.nn.SiLU` for more details.
    """
    if has_torch_function_unary(input):
        return handle_torch_function(silu, (input,), input, inplace=inplace)
    if inplace:
        return torch._C._nn.silu_(input)
    return torch._C._nn.silu(input)


@torch_compile_guard()
def rmsnorm2d_fwd_(
    x: torch.Tensor, weight: torch.Tensor, eps: float, dim: int
) -> torch.Tensor:
    ori_shape = x.shape
    x = x.reshape(-1, dim)
    out = rmsnorm2d_fwd(
        x,
        weight,
        eps,
        use_model_sensitive_rmsnorm=int(envs.ATOM_USE_MODEL_SENSITIVE_RMSNORM),
    )
    return out.view(ori_shape)


@torch_compile_guard()
def rmsnorm2d_fwd_with_add_(
    x: torch.Tensor, weight: torch.Tensor, residual: torch.Tensor, eps: float, dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    ori_shape = x.shape
    x = x.reshape(-1, dim)
    out = torch.empty_like(x)
    residual_out = torch.empty_like(x)
    rmsnorm2d_fwd_with_add(
        out,
        x,
        residual,
        residual_out,
        weight,
        eps,
        use_model_sensitive_rmsnorm=int(envs.ATOM_USE_MODEL_SENSITIVE_RMSNORM),
    )
    return out.view(ori_shape), residual_out.view(ori_shape)


def fused_rmsnorm_pad_fake_tensors(
    x: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
    x_pad_to_multiple: int = 0,
) -> torch.Tensor:
    M, N = x.shape
    N_out = (N + x_pad_to_multiple - 1) // x_pad_to_multiple * x_pad_to_multiple
    out = torch.empty((M, N_out), dtype=x.dtype, device=x.device)
    return out


@torch_compile_guard(gen_fake=fused_rmsnorm_pad_fake_tensors)
def fused_rmsnorm_pad_(
    x: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
    x_pad_to_multiple: int = 0,
) -> torch.Tensor:
    return fused_add_rmsnorm_pad(x, weight, epsilon, None, x_pad_to_multiple)


def fused_add_rmsnorm_pad_fake_tensors(
    x: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
    res: torch.Tensor,
    x_pad_to_multiple: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    M, N = x.shape
    N_out = (N + x_pad_to_multiple - 1) // x_pad_to_multiple * x_pad_to_multiple
    out = torch.empty((M, N_out), dtype=x.dtype, device=x.device)
    res_out = torch.empty((M, N), dtype=res.dtype, device=res.device)
    return out, res_out


@torch_compile_guard(gen_fake=fused_add_rmsnorm_pad_fake_tensors)
def fused_add_rmsnorm_pad_(
    x: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
    res: torch.Tensor,
    x_pad_to_multiple: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    return fused_add_rmsnorm_pad(x, weight, epsilon, res, x_pad_to_multiple)


# ---------------------------------------------------------------------------
# Aiter dynamic RMSNorm + quant — single dispatch covering per_1x32 (MXFP4),
# per_1x128 (FP8 block), and per_Token (FP8). All three reach
# aiter.{rmsnorm_quant, add_rmsnorm_quant} (HIP) which both normalizes and
# emits a freshly-computed scale, so callers must have x_scale=None
# (static-scale FP8 stays on its own branch). Per-quant params (out_dtype,
# scale shape, group_size, shuffle_scale) are derived from quant_type_value
# inside the fake helper so torch.compile's schema infer sees a single,
# stable signature.
#
# `mutates_args=[]` keeps torch.compile from functionalizing the out-buffers
# — same pattern as the legacy mxfp4 fuse helper.
# ---------------------------------------------------------------------------

_QV_PER_1X32 = QuantType.per_1x32.value
_QV_PER_1X128 = QuantType.per_1x128.value
_QV_PER_TOKEN = QuantType.per_Token.value
_AITER_RMS_QUANT_TYPE_VALUES = frozenset({_QV_PER_1X32, _QV_PER_1X128, _QV_PER_TOKEN})
_FP8_VALUE_DTYPES = (torch.float8_e4m3fn, torch.float8_e4m3fnuz)


def _is_mxfp8(quant_type_value: int, value_dtype: torch.dtype | None) -> bool:
    """`per_1x32` carrying E4M3 values rather than packed E2M1.

    The quant type cannot answer this on its own: MXFP4 and MXFP8 share the
    group and the UE8M0 scale format and differ only in how wide a value is,
    so the value dtype is the one thing that separates them. DeepSeek-V4.1's
    `native_quant_config` is the caller that wants the FP8 width, and its GEMM
    (`native_quant_linear`) reads the scale row-major, unshuffled.
    """
    return quant_type_value == _QV_PER_1X32 and value_dtype in _FP8_VALUE_DTYPES


def _aiter_rms_quant_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    quant_type_value: int,
    transpose_scale: bool,
    res1: torch.Tensor | None = None,
    value_dtype: torch.dtype | None = None,
    e8m0_scale: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from aiter.utility.dtypes import fp8

    M, N = x.shape
    if _is_mxfp8(quant_type_value, value_dtype):
        # MXFP8: out=(M, N) E4M3; scale=(M, N/32) UE8M0, one byte per group and
        # row-major, which is the `(x, x_scale)` pair `native_quant_linear`
        # takes -- the same pair its own `quantize_fp8` would have produced, so
        # the linear skips quantizing and reads these directly.
        out = torch.empty((M, N), dtype=fp8, device=x.device)
        scale = torch.empty((M, N // 32), dtype=torch.float8_e8m0fnu, device=x.device)
    elif quant_type_value == _QV_PER_1X32:
        # MXFP4: out=(M, N/2) fp4x2; scale=(⌈M/256⌉*256, ⌈⌈N/32⌉/8⌉*8) UE8M0
        # bytes (kernel writes one uint8 per group; passing fp8_e8m0fnu
        # directly yields the matching byte layout — no fp32 view).
        out = torch.empty((M, N // 2), dtype=torch.float4_e2m1fn_x2, device=x.device)
        scale_m = ((M + 255) // 256) * 256
        scale_n = ((((N + 31) // 32) + 7) // 8) * 8
        scale = torch.empty(
            (scale_m, scale_n), dtype=torch.float8_e8m0fnu, device=x.device
        )
    elif quant_type_value == _QV_PER_1X128:
        # FP8 per-block: scale=(M, ⌈N/128⌉) fp32, or E8M0 when the consuming
        # linear's weight scales are (`e8m0_scale`). Preshuffle GEMM expects
        # column-major; allocate (num_groups, M) row-major then view as
        # (M, num_groups). The bytes match GemmaRMSNorm._forward_fused_fp8's,
        # whose scale has strides (1, M); the GEMM reads the data pointer.
        out = torch.empty((M, N), dtype=fp8, device=x.device)
        num_groups = N // 128
        scale_dtype = torch.float8_e8m0fnu if e8m0_scale else torch.float32
        if transpose_scale:
            scale = torch.empty(
                (num_groups, M), dtype=scale_dtype, device=x.device
            ).view(M, num_groups)
        else:
            scale = torch.empty((M, num_groups), dtype=scale_dtype, device=x.device)
    else:  # _QV_PER_TOKEN
        out = torch.empty((M, N), dtype=fp8, device=x.device)
        scale = torch.empty((M, 1), dtype=torch.float32, device=x.device)
    out_res1 = torch.empty_like(res1) if res1 is not None else None
    return (out, scale, out_res1)


@torch_compile_guard(gen_fake=_aiter_rms_quant_fake, mutates_args=[])
def _aiter_rms_quant(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    quant_type_value: int,
    transpose_scale: bool,
    res1: torch.Tensor | None = None,
    value_dtype: torch.dtype | None = None,
    e8m0_scale: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from aiter import add_rmsnorm_quant, rmsnorm_quant

    out, scale, out_res1 = _aiter_rms_quant_fake(
        x, weight, eps, quant_type_value, transpose_scale, res1, value_dtype, e8m0_scale
    )
    if _is_mxfp8(quant_type_value, value_dtype):
        # The FP8 width is carried by `out`'s dtype and the UE8M0 format by
        # `scale`'s -- the kernel reads both off the tensors it is handed, so
        # the only thing left to state is that the scale stays row-major.
        group_size, shuffle = 32, False
    elif quant_type_value == _QV_PER_1X32:
        group_size, shuffle = 32, True
    elif quant_type_value == _QV_PER_1X128:
        group_size, shuffle = 128, transpose_scale
    else:  # _QV_PER_TOKEN
        group_size, shuffle = 0, False
    if res1 is None:
        rmsnorm_quant(out, x, scale, weight, eps, group_size, shuffle)
    else:
        add_rmsnorm_quant(
            out, x, res1, out_res1, scale, weight, eps, group_size, shuffle
        )
    return out, scale, out_res1


class RMSNorm(nn.Module):
    def __init__(
        self,
        dim: int,
        eps: float = 1e-6,
        x_pad_to_multiple: int = 0,
        fused_allreduce: bool = False,
        fused_quant: bool = False,
        fused_quant_emit_bf16: bool = False,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = atom_parameter(torch.ones(dim))
        self.x_pad_to_multiple = x_pad_to_multiple
        self.fused_allreduce = fused_allreduce
        self.use_fused_quant = fused_quant
        # When the fused AllReduce+RMSNorm+quant path is active AND a downstream
        # consumer also needs the unquantized (bf16) normed activation (e.g. the
        # GLM-5.2 DSA indexer, whose wk/weights_proj GEMMs run in BF16), the
        # kernel additionally emits that bf16 mirror. forward() then returns
        # ((fp8, scale, bf16), residual) instead of ((fp8, scale), residual).
        self.fused_quant_emit_bf16 = fused_quant_emit_bf16
        self.tp_size = get_tensor_model_parallel_world_size()
        self.quant_config = quant_config
        self.prefix = prefix

        layer_quant_config = (
            LayerQuantConfig()
            if quant_config is None
            else quant_config.get_layer_quant_config(prefix)
        )
        quant_type = layer_quant_config.quant_type
        params_dtype = layer_quant_config.quant_dtype
        self.quant_type = quant_type
        self.params_dtype = params_dtype
        # transpose_scale (column-major scale) only applies to per_1x128 with
        # the preshuffle GEMM consumer; resolve the env once at init time so
        # forward sees a hot static bool instead of an env lookup per call.
        self._aiter_transpose_scale = (
            fused_quant
            and quant_type.value == _QV_PER_1X128
            and envs.ATOM_FP8_BLOCKSCALE_WEIGHT_PRESHUFFLE
        )
        # per_1x128 scale dtype, matching the consuming linear's weight scales.
        self._aiter_e8m0_scale = (
            quant_type.value == _QV_PER_1X128 and quant_config.blockscale_e8m0_scale
        )

    def process_weights_after_loading(self):
        """Post-load hook invoked by the model loader for every module.

        RMSNorm has no weights to re-quantize, but when online quantization is
        enabled the fused RMSNorm+quant activation scheme may need to follow the
        downstream weight's online-quant target -- delegated to
        ``online_quantize_activation``.
        """
        # Only the fused-quant path's output depends on `quant_type`; a plain
        # RMSNorm emits BF16 regardless, so nothing to realign.
        if self.use_fused_quant:
            self.online_quantize_activation()

    def checkpoint_sync_refusal(self) -> str | None:
        """`atom.rollout.checkpoint_sync`: the post-load hook realigns only the
        activation quant scheme, nothing a sync writes."""
        return None

    def online_quantize_activation(self):
        """Realign the fused RMSNorm activation quant scheme with online quant.

        The fused RMSNorm+quant path emits a quantized activation that a
        downstream Linear consumes directly without re-quantizing (e.g.
        DeepSeek-V4 ``q_norm`` -> ``attn.wq_b`` / ``indexer.wq_b``). The GEMM
        interprets that activation's dtype/scale layout according to the
        *weight*'s quant scheme. So when online quantization re-quantizes the
        consumer's weight to a new scheme (e.g. mxfp4 = per_1x32 + fp4x2), the
        activation emitted here MUST switch to the same scheme; otherwise the
        per_1x32 GEMM bit-reinterprets a per_1x128 fp8 activation via
        ``view(fp4x2)`` / ``view(e8m0)`` and produces garbage.

        Mirrors ``LinearBase.online_quantize_weight``'s quant-state update, but
        there is no weight to re-quantize here -- only the emitted activation
        ``quant_type`` / ``params_dtype`` (and the derived scale layout).
        """
        if self.quant_config is None or not self.quant_config.online_quant:
            return

        online_cfg = self.quant_config.get_layer_quant_config(
            self.prefix, use_online_quant=True
        )
        online_quant_type = online_cfg.quant_type
        # Skip if excluded (No) or already emitting the target scheme.
        if should_skip_online_quant(self.quant_type, self.params_dtype, online_cfg):
            return
        # The fused RMSNorm+quant HIP kernel only emits these activation schemes.
        assert online_quant_type.value in _AITER_RMS_QUANT_TYPE_VALUES, (
            f"Unsupported online activation quant for fused RMSNorm: "
            f"type={online_quant_type}, dtype={online_cfg.quant_dtype} "
            f"(layer={self.prefix})"
        )

        self.quant_type = online_quant_type
        self.params_dtype = online_cfg.quant_dtype
        self._aiter_transpose_scale = (
            self.quant_type.value == _QV_PER_1X128
            and envs.ATOM_FP8_BLOCKSCALE_WEIGHT_PRESHUFFLE
        )
        self._aiter_e8m0_scale = (
            self.quant_type.value == _QV_PER_1X128
            and self.quant_config.blockscale_e8m0_scale
        )
        # Surfaced by the loader's online-quant report alongside Linear layers.
        self._online_quant_info = {
            "layer": self.prefix,
            "quant_type": online_quant_type.name,
            "quant_dtype": str(online_cfg.quant_dtype),
            "kind": "rmsnorm_activation",
        }

    @mark_trace
    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
        x_scale: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self.x_pad_to_multiple > 0:
            assert (
                not self.fused_allreduce
            ), "fused_allreduce_rmsnorm is not supported with rms_norm padding!"
            if residual is None:
                x = fused_rmsnorm_pad_(x, self.weight, self.eps, self.x_pad_to_multiple)
                return x
            else:
                x, residual = fused_add_rmsnorm_pad_(
                    x, self.weight, self.eps, residual, self.x_pad_to_multiple
                )
                return x, residual
        if self.fused_allreduce and self.tp_size > 1:
            assert (
                residual is not None
            ), "fused_allreduce_rmsnorm requires residual input!"
            if self.use_fused_quant and self.quant_type.value in (
                _QV_PER_1X128,
                _QV_PER_TOKEN,
            ):
                # Combined AllReduce + RMSNorm + FP8 quant: the downstream GEMM
                # (e.g. fused_qkv_a_proj) consumes the (fp8, scale) output
                # directly, dropping a standalone per-token/per-group quant kernel
                # from the hot path. `_aiter_transpose_scale` (resolved at init)
                # selects the scale layout for that GEMM. The fused kernel does
                # not support non-contiguous input. The quant type goes by
                # name: the TBO routing compares it, and enum equality
                # graph-breaks Dynamo.
                quant_type = (
                    "per_group"
                    if self.quant_type.value == _QV_PER_1X128
                    else "per_token"
                )
                if self.fused_quant_emit_bf16:
                    # Also emit the pre-quant bf16 normed activation for a
                    # co-consumer that runs in BF16 (GLM-5.2 DSA indexer).
                    x, residual, x_scale, x_bf16 = (
                        tensor_model_parallel_fused_allreduce_rmsnorm_quant(
                            x.contiguous(),
                            residual,
                            self.weight,
                            self.eps,
                            quant_type=quant_type,
                            group_size=128,
                            transpose_scale=self._aiter_transpose_scale,
                            emit_bf16=True,
                        )
                    )
                    return (x, x_scale, x_bf16), residual
                x, residual, x_scale = (
                    tensor_model_parallel_fused_allreduce_rmsnorm_quant(
                        x.contiguous(),
                        residual,
                        self.weight,
                        self.eps,
                        quant_type=quant_type,
                        group_size=128,
                        transpose_scale=self._aiter_transpose_scale,
                    )
                )
                return (x, x_scale), residual
            # tensor_model_parallel_fused_allreduce_rmsnorm does not support non-contiguous input
            x, residual = tensor_model_parallel_fused_allreduce_rmsnorm(
                x.contiguous(),
                residual,
                self.weight,
                self.eps,
            )
            return x, residual
        else:
            if x_scale is not None and self.use_fused_quant:
                import aiter as rocm_aiter
                from aiter.ops.triton.fused_fp8_quant import (
                    fused_rms_fp8_per_tensor_static_quant,
                )

                rocm_aiter_fp8_dtype = rocm_aiter.dtypes.fp8

                # static FP8 quantization
                if residual is None:
                    x, _, _, _ = fused_rms_fp8_per_tensor_static_quant(
                        x,
                        self.weight,
                        self.eps,
                        x_scale,
                        None,
                        None,
                        self.eps,
                        dtype_quant=rocm_aiter_fp8_dtype,
                        res1=None,
                    )
                    return (x, x_scale)
                else:
                    x, _, _, residual = fused_rms_fp8_per_tensor_static_quant(
                        x,
                        self.weight,
                        self.eps,
                        x_scale,
                        None,
                        None,
                        self.eps,
                        dtype_quant=rocm_aiter_fp8_dtype,
                        res1=residual,
                    )
                    return (x, x_scale), residual
            elif (
                self.use_fused_quant
                and x_scale is None
                and self.quant_type.value in _AITER_RMS_QUANT_TYPE_VALUES
            ):
                # Dynamic-scale fused RMSNorm + quant via aiter HIP kernels.
                # Static FP8 (x_scale provided) stays on the branch above.
                #
                # The kernel takes a matrix; every other branch here folds the
                # leading dims away and gives them back, so a caller does not.
                lead = x.shape[:-1]
                batched = len(lead) > 1
                if batched and self._aiter_transpose_scale:
                    # A column-major scale is a `(groups, M)` buffer viewed as
                    # `(M, groups)`, so it is contiguous and the reshape below
                    # would succeed on it and hand back a mis-mapped scale
                    # rather than raise. Only `per_1x128` asks for one, and no
                    # batched caller does today -- this is what keeps the two
                    # from meeting silently.
                    raise ValueError(
                        "A column-major fused RMSNorm scale takes a 2-D input; "
                        f"got {tuple(x.shape)}"
                    )
                x, x_scale, residual_out = _aiter_rms_quant(
                    x.reshape(-1, self.dim) if batched else x,
                    self.weight,
                    self.eps,
                    self.quant_type.value,
                    self._aiter_transpose_scale,
                    (
                        residual.reshape(-1, self.dim)
                        if batched and residual is not None
                        else residual
                    ),
                    self.params_dtype,
                    self._aiter_e8m0_scale,
                )
                if batched:
                    x = x.view(*lead, -1)
                    x_scale = x_scale.view(*lead, -1)
                    if residual_out is not None:
                        residual_out = residual_out.view(*lead, -1)
                if residual is None:
                    return x, x_scale
                return (x, x_scale), residual_out
            else:
                if residual is None:
                    # return rmsnorm2d_fwd(x, self.weight, self.eps).view(ori_shape)
                    x = rmsnorm2d_fwd_(x, self.weight, self.eps, self.dim)
                    return x
                else:
                    # return self.add_rms_forward(x, residual)
                    x, residual = rmsnorm2d_fwd_with_add_(
                        x, self.weight, residual, self.eps, self.dim
                    )
                    return x, residual


class RMSNormGated(nn.Module):
    """RMS Normalization with optional gating.

    This is a native PyTorch implementation that supports:
    - Standard RMS normalization
    - Group RMS normalization
    - Optional gating with SiLU activation
    - Fused FP8 group quantization (when quant_config is provided)
    """

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-5,
        group_size: int | None = None,
        norm_before_gate: bool = False,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        quant_config=None,
    ):
        """Initialize RMSNormGated.

        Args:
            hidden_size: Size of the hidden dimension
            eps: Epsilon for numerical stability
            group_size: If not None, do GroupNorm with each group
                        having group_size elements.
                        group_size=None is equivalent to group_size=hidden_size
                        (i.e. there's only 1 group).
            norm_before_gate: If True and z is provided: out = norm(x) * silu(z)
                              If False and z is provided: out = norm(x * silu(z))
            dtype: Data type for parameters
            quant_config: Quantization config (enables FP8 fusion if configured)
        """
        super().__init__()
        self.eps = eps
        self.weight = atom_parameter(torch.empty(hidden_size))
        self.register_parameter("bias", None)
        self.group_size = group_size
        self.norm_before_gate = norm_before_gate
        # The gate activation, as a name, for callers that introspect the
        # module instead of the math. vLLM 0.31's Qwen GDN Triton warmup
        # (model_executor/warmup/qwen_triton_warmup.py) reads
        # `layer.norm.activation` to build its kernel config; 0.29 hard-coded
        # "silu" there instead, so ATOM's module never needed to say so and
        # 0.31 raised AttributeError during compile_or_warm_up_model, taking
        # down every TP rank of the Qwen3.5-397B cell.
        #
        # "silu" is a statement of fact about this class, not a value chosen to
        # silence the warmup: both forward paths apply silu to the gate
        # unconditionally (`out = norm(x) * silu(z)` when norm_before_gate,
        # else `norm(x * silu(z))`), and there is no setting that changes it.
        # It is also exactly what 0.29 assumed, so the warmup compiles the same
        # kernel config it did before.
        self.activation = "silu"
        self.reset_parameters()

        # Determine if we should use fused FP8 quantization
        self.use_fused_fp8_quant = False
        self.per_token_quant = False
        self.group_size_quant = 128  # Default quantization group size
        self.transpose_scale = False  # Whether to transpose scale output
        self.quant_config = quant_config

        if quant_config is not None:
            from aiter import QuantType

            quant_type = quant_config.quant_type

            # Use fused Triton kernel for per-token FP8 quantization on validated RDNA4
            if (
                quant_type == QuantType.per_Token
                and quant_config.quant_dtype == aiter.dtypes.fp8
                and _is_rdna4_fused_norm_arch()
            ):
                self.use_fused_fp8_quant = True
                self.per_token_quant = True
            # Use fused kernel for per-block quantization (per_1x128, per_1x32)
            elif quant_type in [QuantType.per_1x128, QuantType.per_1x32]:
                self.use_fused_fp8_quant = True
                # Extract group size from quant type
                if quant_type == QuantType.per_1x128:
                    self.group_size_quant = 128
                    # preshuffle GEMM expects column-major x_scale;
                    # non-preshuffle GEMM expects row-major x_scale
                    self.transpose_scale = envs.ATOM_FP8_BLOCKSCALE_WEIGHT_PRESHUFFLE
                elif quant_type == QuantType.per_1x32:
                    self.group_size_quant = 32
                    self.transpose_scale = False

                # Import kernel when needed

                self.gated_rmsnorm_fp8_group_quant = gated_rmsnorm_fp8_group_quant

        # Prime cached GPU arch probe outside forward() so the first
        # torch.compile trace never invokes get_gfx_runtime() inside Dynamo.
        _is_rdna4_fused_norm_arch()

    def reset_parameters(self):
        torch.nn.init.ones_(self.weight)

    def forward_native(
        self, x: torch.Tensor, z: torch.Tensor
    ) -> tuple[torch.Tensor, None]:
        """
        Native PyTorch implementation of RMS normalization with gating.

        Args:
            x: Input tensor [num_tokens, num_heads, head_dim]
            z: Gating tensor [num_tokens, num_heads, head_dim] (can be None)

        Returns:
            Tuple of (bf16_tensor, None)
            - bf16_tensor: BF16 output [num_tokens, num_heads*head_dim] (flattened)
            - None: No scale

        If z is not None:
            - norm_before_gate=True: out = norm(x) * silu(z)
            - norm_before_gate=False: out = norm(x * silu(z))
        """
        # Apply gating before normalization if needed
        if z is not None and not self.norm_before_gate:
            x = x * silu(z)

        # RMS Normalization
        if self.group_size is None:
            # Standard RMS norm across the last dimension
            variance = x.pow(2).mean(dim=-1, keepdim=True)
            x_normed = x * torch.rsqrt(variance + self.eps)
            out = x_normed * self.weight
        else:
            # Group RMS norm
            from einops import rearrange

            x_group = rearrange(x, "... (g d) -> ... g d", d=self.group_size)
            variance = x_group.pow(2).mean(dim=-1, keepdim=True)
            x_normed = x_group * torch.rsqrt(variance + self.eps)
            out = rearrange(x_normed, "... g d -> ... (g d)") * self.weight

        # Apply gating after normalization if needed
        if z is not None and self.norm_before_gate:
            out = out * silu(z)

        # Flatten to match fused kernel output: [num_tokens, num_heads, head_dim] -> [num_tokens, num_heads*head_dim]
        if len(out.shape) == 3:
            num_tokens = out.shape[0]
            out = out.reshape(num_tokens, -1)

        return (out, None)

    def forward_fused_fp8(
        self, x: torch.Tensor, z: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Fused FP8 group quantization implementation.

        Args:
            x: Input tensor [num_tokens, num_heads, head_dim]
            z: Gating tensor [num_tokens, num_heads, head_dim]

        Returns:
            Tuple of (fp8_tensor, scale_tensor)
            - fp8_tensor: FP8 quantized output [num_tokens, num_heads*head_dim]
            - scale_tensor: Per-group scales [num_tokens, num_heads*num_groups]
                           In column-major layout if transpose_scale=True

        Performs: out = quantize(rms_norm(x, weight, eps) * silu(z), group_size)
        """
        num_tokens, num_heads, head_dim = x.shape
        if self.per_token_quant:
            if (
                z is not None
                and x.is_cuda
                and z.is_cuda
                and z.shape == x.shape
                and self.group_size is None
                and self.norm_before_gate
                and self.weight.numel() == head_dim
                and (num_heads & (num_heads - 1)) == 0
                and (head_dim & (head_dim - 1)) == 0
                and num_heads * head_dim <= 8192
            ):
                return _triton_rmsnorm_gated_pt_fp8(x, z, self.weight, self.eps)
            return self.forward_native(x, z)
        # Check kernel constraints
        if (
            self.group_size is not None
            or not self.norm_before_gate
            or head_dim != self.group_size_quant
        ):
            # Grouped norm not supported by kernel, fallback
            return self.forward_native(x, z)

        out_fp8 = torch.empty(
            [num_tokens, num_heads * head_dim], dtype=aiter.dtypes.fp8, device=x.device
        )
        out_scales = torch.empty(
            [num_tokens, (num_heads * head_dim) // self.group_size_quant],
            dtype=torch.float,
            device=x.device,
        )
        self.gated_rmsnorm_fp8_group_quant(
            out_fp8,
            out_scales,
            x,
            z,
            self.weight,
            self.eps,
            self.group_size_quant,
            self.transpose_scale,
        )
        # Kernel already returns flattened outputs - no reshaping needed!
        # out_fp8: [num_tokens, num_heads*head_dim]
        # out_scales: [num_tokens, (num_heads*head_dim)//group_size]
        return (out_fp8, out_scales)

    @mark_trace
    def forward(
        self, x: torch.Tensor, z: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Forward pass with optional FP8 fusion.

        Args:
            x: Input tensor
            z: Gating tensor (required positional argument, can be None)

        Returns:
            Tuple of (output, scale)
            - FP8 case: (fp8_tensor, scale_tensor)
            - BF16 case: (bf16_tensor, None)
        """
        # Use fused FP8 kernel if enabled
        if self.use_fused_fp8_quant:
            return self.forward_fused_fp8(x, z)
        if (
            _is_rdna4_fused_norm_arch()
            and z is not None
            and x.is_cuda
            and z.is_cuda
            and x.dim() == 3
            and z.shape == x.shape
            and self.group_size is None
            and self.norm_before_gate
        ):
            _, num_heads, head_dim = x.shape
            if (
                self.weight.numel() == head_dim
                and (num_heads & (num_heads - 1)) == 0
                and (head_dim & (head_dim - 1)) == 0
                and num_heads * head_dim <= 8192
            ):
                return (_triton_rmsnorm_gated_bf16(x, z, self.weight, self.eps), None)

        return self.forward_native(x, z)


@functools.lru_cache(maxsize=1)
def fused_ar_gemma_per_group_supported() -> bool:
    """Whether aiter's fused AR + RMSNorm + per-group FP8 quant takes `gemma_norm`.

    Older aiter accepts `gemma_norm` on the public
    `tensor_model_parallel_fused_allreduce_rmsnorm_quant` but drops it on the
    per-group branch and returns a plain `x * w` norm with no error, so support
    is read off the group method that has to forward it.
    """
    from aiter.dist.parallel_state import GroupCoordinator

    method = GroupCoordinator.fused_allreduce_rmsnorm_quant_per_group
    return "gemma_norm" in inspect.signature(method).parameters


def fused_ar_gemma_per_token_supported() -> bool:
    """Whether aiter's fused AR + RMSNorm + per-token FP8 quant takes `gemma_norm`.

    Same failure this guards for per-group -- an aiter that drops the flag
    normalizes with `x * w` instead of Gemma's `x * (1 + w)` and says nothing --
    but read off the registered torch.library schema rather than a Python
    signature, because the per-token branch of
    `GroupCoordinator.fused_allreduce_rmsnorm_quant` dispatches to ops declared
    as `(*args, **kwargs)`.
    """
    import aiter.dist.parallel_state  # noqa: F401  (importing registers the ops)

    ops = getattr(torch.ops, "aiter", None)
    if ops is None:
        return False
    for name in (
        "fused_allreduce_rmsnorm_quant_",
        "fused_allreduce_rmsnorm_quant_emit_bf16_",
    ):
        op = getattr(ops, name, None)
        if op is None:
            return False
        schema = str(getattr(op, "_schemas", "")) or str(op.default._schema)
        if "gemma_norm" not in schema:
            return False
    return True


_GEMMA_RMSNORM_HIP_SUPPORTED: bool | None = None


def _gemma_rmsnorm_hip_supported() -> bool:
    """Whether aiter's HIP fused_qk_rmsnorm_group_quant supports the active GPU.

    That HIP kernel emits CDNA-only ``v_pk_mul_f32`` instructions, which fail
    hipcc JIT compilation on RDNA wave32 GPUs (``gfx11*`` / ``gfx120*``).
    Evaluated lazily on first call (primed in ``GemmaRMSNorm.__init__``) and
    cached in a plain module-level bool rather than ``functools.lru_cache``
    because TorchDynamo ignores ``lru_cache`` wrappers and would otherwise
    re-trace ``get_gfx_runtime()`` inside ``torch.compile`` frames.
    Defaults to ``False`` (safe Triton fallback, with a one-time warning) when
    the GPU arch cannot be determined, matching ``_runs_on_gfx950``.
    """
    global _GEMMA_RMSNORM_HIP_SUPPORTED, _IS_RDNA4_FUSED_NORM_ARCH
    if _GEMMA_RMSNORM_HIP_SUPPORTED is not None:
        return _GEMMA_RMSNORM_HIP_SUPPORTED
    try:
        from aiter.jit.utils.chip_info import get_gfx_runtime

        arch = get_gfx_runtime()
        if not isinstance(arch, str) or not arch:
            logger.warning(
                "GemmaRMSNorm: get_gfx_runtime() returned %r; falling back to "
                "Triton GemmaRMSNorm instead of aiter HIP "
                "fused_qk_rmsnorm_group_quant.",
                arch,
            )
            _GEMMA_RMSNORM_HIP_SUPPORTED = False
            _IS_RDNA4_FUSED_NORM_ARCH = False
        else:
            _GEMMA_RMSNORM_HIP_SUPPORTED = not arch.startswith(("gfx11", "gfx120"))
            _IS_RDNA4_FUSED_NORM_ARCH = arch in _RDNA4_FUSED_NORM_ARCHS
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "GemmaRMSNorm: get_gfx_runtime() failed (%s); falling back to "
            "Triton GemmaRMSNorm instead of aiter HIP "
            "fused_qk_rmsnorm_group_quant.",
            exc,
        )
        _GEMMA_RMSNORM_HIP_SUPPORTED = False
        _IS_RDNA4_FUSED_NORM_ARCH = False
    return _GEMMA_RMSNORM_HIP_SUPPORTED


# Measured on AMD Radeon AI PRO R9700 (gfx1201, wave32) across
# N in {256, 1024, 2048, 4096, 8192} x M in {1, 16, 128, 1024}:
# num_warps=8 (256 threads) beats num_warps=4 across prefill shapes
# (e.g. M=1024, N=4096: 23.04 us vs 29.34 us; N=1024: 26.07 us vs 38.62 us)
# while staying within <=0.7 us of optimal on decode shapes (M=1..128).
_GEMMA_RMSNORM_TRITON_NUM_WARPS: int = 8


@triton.jit
def _gemma_rmsnorm_triton_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    out_ptr,
    res_out_ptr,
    x_row_stride,
    res_row_stride,
    out_row_stride,
    res_out_row_stride,
    N,
    eps,
    HAS_RESIDUAL: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * x_row_stride + cols, mask=mask, other=0.0).to(tl.float32)
    if HAS_RESIDUAL:
        r = tl.load(res_ptr + row * res_row_stride + cols, mask=mask, other=0.0).to(
            tl.float32
        )
        x = x + r
        res_out = x.to(out_ptr.dtype.element_ty)
        tl.store(
            res_out_ptr + row * res_out_row_stride + cols,
            res_out,
            mask=mask,
        )
        # Match GemmaRMSNorm.forward_static: BF16 rounds (x + residual) to BF16
        # before FP32 variance/norm, whereas FP16 keeps the FP32 sum.
        if out_ptr.dtype.element_ty == tl.bfloat16:
            x = res_out.to(tl.float32)
    var = tl.sum(x * x, axis=0) / N
    rstd = tl.rsqrt(var + eps)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = x * rstd * (1.0 + w)
    tl.store(
        out_ptr + row * out_row_stride + cols,
        y.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def _triton_gemma_rmsnorm_fake(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    return torch.empty(x_2d.shape, dtype=x_2d.dtype, device=x_2d.device)


@torch_compile_guard(gen_fake=_triton_gemma_rmsnorm_fake)
def _triton_gemma_rmsnorm_nores(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    # Kernel assumes unit inner stride (stride(-1) == 1).
    x_2d = x_2d.contiguous()
    weight = weight.contiguous()
    M, N = x_2d.shape
    out = torch.empty_like(x_2d)
    if M == 0:
        return out
    BLOCK_N = triton.next_power_of_2(N)
    _gemma_rmsnorm_triton_kernel[(M,)](
        x_2d,
        x_2d,
        weight,
        out,
        out,
        x_2d.stride(0),
        x_2d.stride(0),
        out.stride(0),
        out.stride(0),
        N,
        eps,
        HAS_RESIDUAL=False,
        BLOCK_N=BLOCK_N,
        num_warps=_GEMMA_RMSNORM_TRITON_NUM_WARPS,
    )
    return out


def _triton_gemma_rmsnorm_res_fake(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    residual_2d: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty(x_2d.shape, dtype=x_2d.dtype, device=x_2d.device),
        torch.empty(x_2d.shape, dtype=x_2d.dtype, device=x_2d.device),
    )


@torch_compile_guard(gen_fake=_triton_gemma_rmsnorm_res_fake)
def _triton_gemma_rmsnorm_res(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    residual_2d: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Kernel assumes unit inner stride (stride(-1) == 1).
    x_2d = x_2d.contiguous()
    residual_2d = residual_2d.contiguous()
    weight = weight.contiguous()
    M, N = x_2d.shape
    out = torch.empty_like(x_2d)
    res_out = torch.empty_like(x_2d)
    if M == 0:
        return out, res_out
    BLOCK_N = triton.next_power_of_2(N)
    _gemma_rmsnorm_triton_kernel[(M,)](
        x_2d,
        residual_2d,
        weight,
        out,
        res_out,
        x_2d.stride(0),
        residual_2d.stride(0),
        out.stride(0),
        res_out.stride(0),
        N,
        eps,
        HAS_RESIDUAL=True,
        BLOCK_N=BLOCK_N,
        num_warps=_GEMMA_RMSNORM_TRITON_NUM_WARPS,
    )
    return out, res_out


# Validated RDNA4 architectures for fused per-token FP8 GemmaRMSNorm and
# zero-copy strided RMSNormGated Triton kernels. Explicit whitelist keeps CDNA,
# gfx1250, and unvalidated legacy RDNA (gfx11*) on existing upstream paths.
_RDNA4_FUSED_NORM_ARCHS = frozenset({"gfx1201"})
_IS_RDNA4_FUSED_NORM_ARCH: bool | None = None


def _is_rdna4_fused_norm_arch() -> bool:
    """Return True iff the live GPU is a validated RDNA4 arch (gfx1201)."""
    global _IS_RDNA4_FUSED_NORM_ARCH
    if _IS_RDNA4_FUSED_NORM_ARCH is None:
        if _GEMMA_RMSNORM_HIP_SUPPORTED is None:
            _gemma_rmsnorm_hip_supported()
        if _IS_RDNA4_FUSED_NORM_ARCH is None:
            import subprocess

            try:
                from aiter.jit.utils.chip_info import get_gfx_runtime

                _IS_RDNA4_FUSED_NORM_ARCH = get_gfx_runtime() in _RDNA4_FUSED_NORM_ARCHS
            except (ImportError, OSError, RuntimeError, subprocess.SubprocessError):
                _IS_RDNA4_FUSED_NORM_ARCH = False
    return _IS_RDNA4_FUSED_NORM_ARCH


# Measured on AMD Radeon AI PRO R9700 (gfx1201, wave32):
# - GemmaRMSNorm+PT-FP8 (M=16, N=4096): num_warps=4 gives 0B scratch and 1.58x
#   speedup over 2-kernel BF16 norm + hip per-token quant.
# - RMSNormGated (M=16, H=32, D=128): num_warps=4 gives 0B scratch and 2.55x
#   speedup over strided z.contiguous() + forward_native.
_GEMMA_RMSNORM_PT_FP8_NUM_WARPS: int = 4
_RMSNORM_GATED_TRITON_NUM_WARPS: int = 4
_FP8_DTYPE_MAX: float = float(torch.finfo(aiter.dtypes.fp8).max)
_FP8_DTYPE_MIN: float = -_FP8_DTYPE_MAX


@triton.jit
def _gemma_rmsnorm_pt_fp8_triton_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    out_fp8_ptr,
    out_scale_ptr,
    out_bf16_ptr,
    res_out_ptr,
    x_row_stride,
    res_row_stride,
    fp8_row_stride,
    bf16_row_stride,
    res_out_row_stride,
    N,
    eps,
    HAS_RESIDUAL: tl.constexpr,
    WRITE_BF16: tl.constexpr,
    BLOCK_N: tl.constexpr,
    FP8_MAX: tl.constexpr,
    FP8_MIN: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * x_row_stride + cols, mask=mask, other=0.0).to(tl.float32)
    if HAS_RESIDUAL:
        r = tl.load(res_ptr + row * res_row_stride + cols, mask=mask, other=0.0).to(
            tl.float32
        )
        x = x + r
        res_out = x.to(res_out_ptr.dtype.element_ty)
        tl.store(
            res_out_ptr + row * res_out_row_stride + cols,
            res_out,
            mask=mask,
        )
        if res_out_ptr.dtype.element_ty == tl.bfloat16:
            x = res_out.to(tl.float32)
    var = tl.sum(x * x, axis=0) / N
    rstd = tl.rsqrt(var + eps)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = x * rstd * (1.0 + w)
    if WRITE_BF16:
        tl.store(
            out_bf16_ptr + row * bf16_row_stride + cols,
            y.to(out_bf16_ptr.dtype.element_ty),
            mask=mask,
        )
    amax = tl.max(tl.abs(y), axis=0)
    scale = tl.maximum(amax, 1e-10) / FP8_MAX
    y_fp8 = tl.clamp(y / scale, FP8_MIN, FP8_MAX).to(out_fp8_ptr.dtype.element_ty)
    tl.store(out_fp8_ptr + row * fp8_row_stride + cols, y_fp8, mask=mask)
    tl.store(out_scale_ptr + row, scale)


def _triton_gemma_rmsnorm_pt_fp8_nores_fake(
    x_2d: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    M, N = x_2d.shape
    return (
        torch.empty((M, N), dtype=aiter.dtypes.fp8, device=x_2d.device),
        torch.empty((M, 1), dtype=torch.float32, device=x_2d.device),
    )


@torch_compile_guard(gen_fake=_triton_gemma_rmsnorm_pt_fp8_nores_fake)
def _triton_gemma_rmsnorm_pt_fp8_nores(
    x_2d: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    if weight.stride(-1) != 1:
        weight = weight.contiguous()
    M, N = x_2d.shape
    out_fp8 = torch.empty((M, N), dtype=aiter.dtypes.fp8, device=x_2d.device)
    out_scale = torch.empty((M, 1), dtype=torch.float32, device=x_2d.device)
    if M == 0:
        return out_fp8, out_scale
    _gemma_rmsnorm_pt_fp8_triton_kernel[(M,)](
        x_2d,
        x_2d,
        weight,
        out_fp8,
        out_scale,
        x_2d,
        x_2d,
        x_2d.stride(0),
        x_2d.stride(0),
        out_fp8.stride(0),
        x_2d.stride(0),
        x_2d.stride(0),
        N,
        eps,
        HAS_RESIDUAL=False,
        WRITE_BF16=False,
        BLOCK_N=max(16, triton.next_power_of_2(N)),
        FP8_MAX=_FP8_DTYPE_MAX,
        FP8_MIN=_FP8_DTYPE_MIN,
        num_warps=_GEMMA_RMSNORM_PT_FP8_NUM_WARPS,
    )
    return out_fp8, out_scale


def _triton_gemma_rmsnorm_pt_fp8_nores_bf16_fake(
    x_2d: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    M, N = x_2d.shape
    return (
        torch.empty((M, N), dtype=aiter.dtypes.fp8, device=x_2d.device),
        torch.empty((M, 1), dtype=torch.float32, device=x_2d.device),
        torch.empty((M, N), dtype=x_2d.dtype, device=x_2d.device),
    )


@torch_compile_guard(gen_fake=_triton_gemma_rmsnorm_pt_fp8_nores_bf16_fake)
def _triton_gemma_rmsnorm_pt_fp8_nores_bf16(
    x_2d: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    if weight.stride(-1) != 1:
        weight = weight.contiguous()
    M, N = x_2d.shape
    out_fp8 = torch.empty((M, N), dtype=aiter.dtypes.fp8, device=x_2d.device)
    out_scale = torch.empty((M, 1), dtype=torch.float32, device=x_2d.device)
    out_bf16 = torch.empty((M, N), dtype=x_2d.dtype, device=x_2d.device)
    if M == 0:
        return out_fp8, out_scale, out_bf16
    _gemma_rmsnorm_pt_fp8_triton_kernel[(M,)](
        x_2d,
        x_2d,
        weight,
        out_fp8,
        out_scale,
        out_bf16,
        x_2d,
        x_2d.stride(0),
        x_2d.stride(0),
        out_fp8.stride(0),
        out_bf16.stride(0),
        x_2d.stride(0),
        N,
        eps,
        HAS_RESIDUAL=False,
        WRITE_BF16=True,
        BLOCK_N=max(16, triton.next_power_of_2(N)),
        FP8_MAX=_FP8_DTYPE_MAX,
        FP8_MIN=_FP8_DTYPE_MIN,
        num_warps=_GEMMA_RMSNORM_PT_FP8_NUM_WARPS,
    )
    return out_fp8, out_scale, out_bf16


def _triton_gemma_rmsnorm_pt_fp8_res_fake(
    x_2d: torch.Tensor, weight: torch.Tensor, residual_2d: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    M, N = x_2d.shape
    return (
        torch.empty((M, N), dtype=aiter.dtypes.fp8, device=x_2d.device),
        torch.empty((M, 1), dtype=torch.float32, device=x_2d.device),
        torch.empty((M, N), dtype=x_2d.dtype, device=x_2d.device),
    )


@torch_compile_guard(gen_fake=_triton_gemma_rmsnorm_pt_fp8_res_fake)
def _triton_gemma_rmsnorm_pt_fp8_res(
    x_2d: torch.Tensor, weight: torch.Tensor, residual_2d: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    if residual_2d.stride(-1) != 1:
        residual_2d = residual_2d.contiguous()
    if weight.stride(-1) != 1:
        weight = weight.contiguous()
    M, N = x_2d.shape
    out_fp8 = torch.empty((M, N), dtype=aiter.dtypes.fp8, device=x_2d.device)
    out_scale = torch.empty((M, 1), dtype=torch.float32, device=x_2d.device)
    res_out = torch.empty((M, N), dtype=x_2d.dtype, device=x_2d.device)
    if M == 0:
        return out_fp8, out_scale, res_out
    _gemma_rmsnorm_pt_fp8_triton_kernel[(M,)](
        x_2d,
        residual_2d,
        weight,
        out_fp8,
        out_scale,
        x_2d,
        res_out,
        x_2d.stride(0),
        residual_2d.stride(0),
        out_fp8.stride(0),
        x_2d.stride(0),
        res_out.stride(0),
        N,
        eps,
        HAS_RESIDUAL=True,
        WRITE_BF16=False,
        BLOCK_N=max(16, triton.next_power_of_2(N)),
        FP8_MAX=_FP8_DTYPE_MAX,
        FP8_MIN=_FP8_DTYPE_MIN,
        num_warps=_GEMMA_RMSNORM_PT_FP8_NUM_WARPS,
    )
    return out_fp8, out_scale, res_out


def _triton_gemma_rmsnorm_pt_fp8_res_bf16_fake(
    x_2d: torch.Tensor, weight: torch.Tensor, residual_2d: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    M, N = x_2d.shape
    return (
        torch.empty((M, N), dtype=aiter.dtypes.fp8, device=x_2d.device),
        torch.empty((M, 1), dtype=torch.float32, device=x_2d.device),
        torch.empty((M, N), dtype=x_2d.dtype, device=x_2d.device),
        torch.empty((M, N), dtype=x_2d.dtype, device=x_2d.device),
    )


@torch_compile_guard(gen_fake=_triton_gemma_rmsnorm_pt_fp8_res_bf16_fake)
def _triton_gemma_rmsnorm_pt_fp8_res_bf16(
    x_2d: torch.Tensor, weight: torch.Tensor, residual_2d: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    if residual_2d.stride(-1) != 1:
        residual_2d = residual_2d.contiguous()
    if weight.stride(-1) != 1:
        weight = weight.contiguous()
    M, N = x_2d.shape
    out_fp8 = torch.empty((M, N), dtype=aiter.dtypes.fp8, device=x_2d.device)
    out_scale = torch.empty((M, 1), dtype=torch.float32, device=x_2d.device)
    out_bf16 = torch.empty((M, N), dtype=x_2d.dtype, device=x_2d.device)
    res_out = torch.empty((M, N), dtype=x_2d.dtype, device=x_2d.device)
    if M == 0:
        return out_fp8, out_scale, out_bf16, res_out
    _gemma_rmsnorm_pt_fp8_triton_kernel[(M,)](
        x_2d,
        residual_2d,
        weight,
        out_fp8,
        out_scale,
        out_bf16,
        res_out,
        x_2d.stride(0),
        residual_2d.stride(0),
        out_fp8.stride(0),
        out_bf16.stride(0),
        res_out.stride(0),
        N,
        eps,
        HAS_RESIDUAL=True,
        WRITE_BF16=True,
        BLOCK_N=max(16, triton.next_power_of_2(N)),
        FP8_MAX=_FP8_DTYPE_MAX,
        FP8_MIN=_FP8_DTYPE_MIN,
        num_warps=_GEMMA_RMSNORM_PT_FP8_NUM_WARPS,
    )
    return out_fp8, out_scale, out_bf16, res_out


@triton.jit
def _rmsnorm_gated_pt_fp8_triton_kernel(
    x_ptr,
    z_ptr,
    w_ptr,
    out_fp8_ptr,
    out_scale_ptr,
    x_stride_m,
    x_stride_h,
    z_stride_m,
    z_stride_h,
    fp8_stride_m,
    eps,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    FP8_MAX: tl.constexpr,
    FP8_MIN: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, NUM_HEADS)[:, None].to(tl.int64)
    d = tl.arange(0, HEAD_DIM)[None, :].to(tl.int64)
    x = tl.load(x_ptr + row * x_stride_m + h * x_stride_h + d).to(tl.float32)
    z = tl.load(z_ptr + row * z_stride_m + h * z_stride_h + d).to(tl.float32)
    w = tl.load(w_ptr + d).to(tl.float32)
    var = tl.sum(x * x, axis=1) / HEAD_DIM
    rstd = tl.rsqrt(var + eps)[:, None]
    y = x * rstd * w * (z * tl.sigmoid(z))
    amax = tl.max(tl.abs(y))
    scale = tl.maximum(amax, 1e-10) / FP8_MAX
    q = tl.clamp(y / scale, FP8_MIN, FP8_MAX).to(out_fp8_ptr.dtype.element_ty)
    tl.store(out_fp8_ptr + row * fp8_stride_m + h * HEAD_DIM + d, q)
    tl.store(out_scale_ptr + row, scale)


@triton.jit
def _rmsnorm_gated_bf16_triton_kernel(
    x_ptr,
    z_ptr,
    w_ptr,
    out_ptr,
    x_stride_m,
    x_stride_h,
    z_stride_m,
    z_stride_h,
    out_stride_m,
    eps,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, NUM_HEADS)[:, None].to(tl.int64)
    d = tl.arange(0, HEAD_DIM)[None, :].to(tl.int64)
    x = tl.load(x_ptr + row * x_stride_m + h * x_stride_h + d).to(tl.float32)
    z = tl.load(z_ptr + row * z_stride_m + h * z_stride_h + d).to(tl.float32)
    w = tl.load(w_ptr + d).to(tl.float32)
    var = tl.sum(x * x, axis=1) / HEAD_DIM
    rstd = tl.rsqrt(var + eps)[:, None]
    y = x * rstd * w * (z * tl.sigmoid(z))
    tl.store(
        out_ptr + row * out_stride_m + h * HEAD_DIM + d,
        y.to(out_ptr.dtype.element_ty),
    )


def _triton_rmsnorm_gated_pt_fp8_fake(
    x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    M, H, D = x.shape
    return (
        torch.empty((M, H * D), dtype=aiter.dtypes.fp8, device=x.device),
        torch.empty((M, 1), dtype=torch.float32, device=x.device),
    )


@torch_compile_guard(gen_fake=_triton_rmsnorm_gated_pt_fp8_fake)
def _triton_rmsnorm_gated_pt_fp8(
    x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    x_c = x if x.stride(-1) == 1 else x.contiguous()
    z_c = z if z.stride(-1) == 1 else z.contiguous()
    w_c = weight if weight.stride(-1) == 1 else weight.contiguous()
    M, H, D = x_c.shape
    out_fp8 = torch.empty((M, H * D), dtype=aiter.dtypes.fp8, device=x_c.device)
    out_scale = torch.empty((M, 1), dtype=torch.float32, device=x_c.device)
    if M == 0:
        return out_fp8, out_scale
    _rmsnorm_gated_pt_fp8_triton_kernel[(M,)](
        x_c,
        z_c,
        w_c,
        out_fp8,
        out_scale,
        x_c.stride(0),
        x_c.stride(1),
        z_c.stride(0),
        z_c.stride(1),
        out_fp8.stride(0),
        eps,
        NUM_HEADS=H,
        HEAD_DIM=D,
        FP8_MAX=_FP8_DTYPE_MAX,
        FP8_MIN=_FP8_DTYPE_MIN,
        num_warps=_RMSNORM_GATED_TRITON_NUM_WARPS,
    )
    return out_fp8, out_scale


def _triton_rmsnorm_gated_bf16_fake(
    x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    M, H, D = x.shape
    return torch.empty((M, H * D), dtype=x.dtype, device=x.device)


@torch_compile_guard(gen_fake=_triton_rmsnorm_gated_bf16_fake)
def _triton_rmsnorm_gated_bf16(
    x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    x_c = x if x.stride(-1) == 1 else x.contiguous()
    z_c = z if z.stride(-1) == 1 else z.contiguous()
    w_c = weight if weight.stride(-1) == 1 else weight.contiguous()
    M, H, D = x_c.shape
    out = torch.empty((M, H * D), dtype=x_c.dtype, device=x_c.device)
    if M == 0:
        return out
    _rmsnorm_gated_bf16_triton_kernel[(M,)](
        x_c,
        z_c,
        w_c,
        out,
        x_c.stride(0),
        x_c.stride(1),
        z_c.stride(0),
        z_c.stride(1),
        out.stride(0),
        eps,
        NUM_HEADS=H,
        HEAD_DIM=D,
        num_warps=_RMSNORM_GATED_TRITON_NUM_WARPS,
    )
    return out


class GemmaRMSNorm(nn.Module):
    """RMS normalization for Gemma.

    Two differences from the above RMSNorm:
        1. x * (1 + w) instead of x * w.
        2. (x * w).to(orig_dtype) instead of x.to(orig_dtype) * w.
    """

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        quant_config: LayerQuantConfig | None = None,
        write_bf16: bool = False,
        fused_allreduce: bool = False,
        mxfp8_out: bool = False,
    ) -> None:
        super().__init__()
        self.weight = atom_parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps
        self.use_fused_quant = False
        self.per_token_quant = False
        # per_1x32 FP8 (MXFP8: E4M3 values, an E8M0 scale per 32 columns), the
        # input of a native MXFP8 linear (`gemma_rmsnorm_mxfp8`). Opt-in
        # (`mxfp8_out`): a per_1x32 FP8 quant config alone keeps the bf16 norm,
        # as for every caller whose next consumer wants bf16 (Qwen3-Next's
        # `write_bf16` / `fused_allreduce` norms).
        self.mxfp8_quant = False
        self.write_bf16 = write_bf16
        if quant_config is not None:
            from aiter import QuantType

            if quant_config.quant_type == QuantType.per_1x128:
                self.use_fused_quant = True
            elif mxfp8_out and _is_mxfp8(
                quant_config.quant_type.value, quant_config.quant_dtype
            ):
                self.use_fused_quant = True
                self.mxfp8_quant = True
            elif quant_config.quant_type == QuantType.per_Token and (
                envs.ATOM_FUSED_NORM_PER_TOKEN_QUANT
                or (
                    not envs.is_set("ATOM_FUSED_NORM_PER_TOKEN_QUANT")
                    and quant_config.quant_dtype == aiter.dtypes.fp8
                    and _is_rdna4_fused_norm_arch()
                )
            ):
                self.use_fused_quant = True
                self.per_token_quant = True
        # Fold the TP all-reduce of the input (the un-reduced output of the
        # previous row-parallel layer) into this norm.
        self.fused_allreduce = (
            fused_allreduce and get_tensor_model_parallel_world_size() > 1
        )
        if mxfp8_out and (not self.mxfp8_quant or write_bf16):
            raise ValueError(
                "GemmaRMSNorm(mxfp8_out=True) needs a per_1x32 FP8 quant config "
                "and writes no bf16 copy"
            )
        # A folded all-reduce with an MXFP8 output takes aiter's AR + Gemma
        # RMSNorm + MXFP8 op (`fused_allreduce_gemma_rms_norm_quant`); a caller
        # checks `fused_allreduce_gemma_rms_norm_mxfp8_served` first.
        if self.fused_allreduce and self.mxfp8_quant and not fused_ar_mxfp8_served():
            raise ValueError(
                "GemmaRMSNorm(fused_allreduce=True, mxfp8_out=True) needs aiter's "
                "AR + Gemma RMSNorm + MXFP8 op on this arch and TP size "
                "(fused_ar_mxfp8_served)"
            )
        if self.fused_allreduce and self.use_fused_quant and not self.mxfp8_quant:
            granularity = "per-token" if self.per_token_quant else "per-group"
            supported = (
                fused_ar_gemma_per_token_supported()
                if self.per_token_quant
                else fused_ar_gemma_per_group_supported()
            )
            if not supported:
                raise ValueError(
                    f"GemmaRMSNorm(fused_allreduce=True) with {granularity} FP8 "
                    f"quant needs an aiter whose fused AR + RMSNorm + "
                    f"{granularity} quant takes gemma_norm; this one would "
                    "silently normalize with x * w"
                )
        # Prime the cached GPU arch probe outside forward() so the first
        # torch.compile trace never invokes get_gfx_runtime() (which can shell
        # out) inside a Dynamo frame.
        _gemma_rmsnorm_hip_supported()
        _is_rdna4_fused_norm_arch()

    @staticmethod
    def forward_static(
        weight: torch.Tensor,
        variance_epsilon: float,
        x: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """PyTorch-native implementation equivalent to forward()."""
        orig_dtype = x.dtype
        if residual is not None:
            x = (
                x.float() + residual.float()
                if orig_dtype == torch.float16
                else x + residual
            )
            residual = x

        x = x.float()
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(variance + variance_epsilon)
        # Llama does x.to(float16) * w whilst Gemma is (x * w).to(float16)
        # See https://github.com/huggingface/transformers/pull/29402
        x = x * (1.0 + weight.float())
        x = x.to(orig_dtype)
        return x if residual is None else (x, residual)

    def forward_native(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """PyTorch-native implementation equivalent to forward()."""
        return self.forward_static(self.weight.data, self.variance_epsilon, x, residual)

    def forward_cuda(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return gemma_rms_norm(x, residual, self.weight.data, self.variance_epsilon)

    def _forward_fused_fp8(self, x, residual=None):
        if self.mxfp8_quant:
            from atom.model_ops.gemma_rmsnorm_mxfp8 import gemma_rmsnorm_mxfp8

            out_fp8, out_scale, res_out = gemma_rmsnorm_mxfp8(
                x, self.weight, self.variance_epsilon, residual
            )
            if residual is not None:
                return out_fp8, out_scale, None, res_out
            return out_fp8, out_scale, None

        if self.per_token_quant:
            if _is_rdna4_fused_norm_arch() and x.shape[-1] <= 16384:
                ori_shape = x.shape
                x_2d = x.reshape(-1, ori_shape[-1])
                if residual is not None:
                    res_2d = residual.reshape(-1, ori_shape[-1])
                    if self.write_bf16:
                        out_fp8, out_scale, out_bf16, res_out = (
                            _triton_gemma_rmsnorm_pt_fp8_res_bf16(
                                x_2d, self.weight, res_2d, self.variance_epsilon
                            )
                        )
                        return (
                            out_fp8.view(ori_shape),
                            out_scale,
                            out_bf16.view(ori_shape),
                            res_out.view(ori_shape),
                        )
                    out_fp8, out_scale, res_out = _triton_gemma_rmsnorm_pt_fp8_res(
                        x_2d, self.weight, res_2d, self.variance_epsilon
                    )
                    return (
                        out_fp8.view(ori_shape),
                        out_scale,
                        None,
                        res_out.view(ori_shape),
                    )
                if self.write_bf16:
                    out_fp8, out_scale, out_bf16 = (
                        _triton_gemma_rmsnorm_pt_fp8_nores_bf16(
                            x_2d, self.weight, self.variance_epsilon
                        )
                    )
                    return (
                        out_fp8.view(ori_shape),
                        out_scale,
                        out_bf16.view(ori_shape),
                    )
                out_fp8, out_scale = _triton_gemma_rmsnorm_pt_fp8_nores(
                    x_2d, self.weight, self.variance_epsilon
                )
                return out_fp8.view(ori_shape), out_scale, None

            # No gemma_norm on aiter's rmsnorm_quant, so the norm and the quant
            # stay two kernels here -- the same two this path runs today. The
            # saving is on `_forward_fused_allreduce`, which has a one-kernel
            # per-token variant; this branch exists so layer 0 and any
            # all-reduce-free configuration return the same contract.
            return per_token_fp8_quant(self.forward_cuda(x, residual), self.write_bf16)
        return rms_norm_per_group_fp8_quant(
            x,
            residual,
            self.weight,
            self.variance_epsilon,
            group_size=128,
            transpose_scale=envs.ATOM_FP8_BLOCKSCALE_WEIGHT_PRESHUFFLE,
            emit_bf16=self.write_bf16,
            gemma_norm=True,
        )

    def _forward_fused_allreduce(self, x, residual):
        # Same return contracts as _forward_fused_fp8 / forward_cuda. The kernel
        # reads the raw weight and applies (1 + w) itself (gemma_norm), so an
        # in-place weight update (rollout sync) is seen on the next call.
        # Note: TP>1 fused all-reduce GemmaRMSNorm uses CDNA HIP kernels and is
        # not supported on RDNA (gfx11*/gfx120*).
        if self.mxfp8_quant:
            out_fp8, out_scale, res_out = fused_allreduce_gemma_rms_norm_quant(
                x, residual, self, "per_1x32", torch.float8_e4m3fn
            )
            return out_fp8, out_scale, None, res_out
        if self.use_fused_quant:
            # group_size stays at aiter's default 128 for per-token: its fast
            # one-kernel branch is keyed on `quant_type == "per_token" and
            # group_size == 128`, and the value is unused there. transpose_scale
            # is per-group only -- a per-token scale is one column.
            quant_kwargs = (
                {"quant_type": "per_token"}
                if self.per_token_quant
                else {
                    "quant_type": "per_group",
                    "group_size": 128,
                    "transpose_scale": envs.ATOM_FP8_BLOCKSCALE_WEIGHT_PRESHUFFLE,
                }
            )
            outs = tensor_model_parallel_fused_allreduce_rmsnorm_quant(
                x.contiguous(),
                residual,
                self.weight,
                self.variance_epsilon,
                emit_bf16=self.write_bf16,
                gemma_norm=True,
                **quant_kwargs,
            )
            out_fp8, res_out, out_scale = outs[:3]
            out_bf16 = outs[3] if self.write_bf16 else None
            return out_fp8, out_scale, out_bf16, res_out
        return tensor_model_parallel_fused_allreduce_rmsnorm(
            x.contiguous(),
            residual,
            self.weight,
            self.variance_epsilon,
            gemma_norm=True,
        )

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self.fused_allreduce:
            assert residual is not None, "fused all-reduce norm needs a residual"
            return self._forward_fused_allreduce(x, residual)
        if self.use_fused_quant:
            return self._forward_fused_fp8(x, residual)
        return self.forward_cuda(x, residual)


def gemma_rms_norm(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Gemma RMSNorm, ``x * (1 + w)`` from the raw weight, after an optional
    residual add: ``out``, or ``(out, residual_out)``."""
    ori_shape = x.shape
    if not _gemma_rmsnorm_hip_supported():
        x_2d = x.reshape(-1, ori_shape[-1])
        if residual is not None:
            residual_2d = residual.reshape(-1, ori_shape[-1])
            out, res_out = _triton_gemma_rmsnorm_res(x_2d, weight, residual_2d, eps)
            return out.view(ori_shape), res_out.view(ori_shape)
        out = _triton_gemma_rmsnorm_nores(x_2d, weight, eps)
        return out.view(ori_shape)

    # Use the aiter HIP fused_qk_rmsnorm_group_quant kernel in no-quant mode
    # (q_out_scale=None) to perform Gemma RMSNorm + optional residual add.
    # Same math as the Triton kernel: out = rmsnorm(x [+ residual]) * (1 + w),
    # but executed by the aiter kernel for higher achieved bandwidth.
    x_2d = x.view(-1, ori_shape[-1])

    out = torch.empty_like(x_2d)
    if residual is not None:
        residual_2d = residual.view(-1, ori_shape[-1])
        res_out = torch.empty_like(x_2d)
    else:
        residual_2d = None
        res_out = None

    fused_qk_rmsnorm_group_quant(
        q=x_2d,
        q_weight=weight,
        q_epsilon=eps,
        q_out_unquantized=out,
        q_res_out=res_out,
        q_residual=residual_2d,
        gemma_norm=True,
    )

    out = out.view(ori_shape)
    if residual is not None:
        return out, res_out.view(ori_shape)
    return out


def add_rms_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    gemma_norm: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(norm(x + residual), x + residual)``: RMSNorm with ``x * w``, or
    Gemma's ``x * (1 + w)``."""
    if gemma_norm:
        return gemma_rms_norm(x, residual, weight, eps)
    return rmsnorm2d_fwd_with_add_(x, weight, residual, eps, x.shape[-1])


def per_token_fp8_quant(
    norm_out: torch.Tensor | tuple[torch.Tensor, torch.Tensor], emit_bf16: bool
) -> tuple[torch.Tensor, ...]:
    """A norm's output -- ``normed``, or ``(normed, residual_out)`` -- FP8
    quantized per token: ``(fp8, scale, bf16)``, plus ``residual_out`` if the
    norm added a residual. ``bf16`` is ``normed`` if ``emit_bf16``, else None."""
    from aiter import get_hip_quant
    from aiter.utility.dtypes import fp8

    normed, res_out = norm_out if isinstance(norm_out, tuple) else (norm_out, None)
    out_fp8, out_scale = get_hip_quant(QuantType.per_Token)(normed, quant_dtype=fp8)
    out_bf16 = normed if emit_bf16 else None
    if res_out is not None:
        return out_fp8, out_scale, out_bf16, res_out
    return out_fp8, out_scale, out_bf16


def rms_norm_per_group_fp8_quant(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    weight: torch.Tensor,
    eps: float,
    *,
    group_size: int,
    transpose_scale: bool,
    emit_bf16: bool,
    gemma_norm: bool,
) -> tuple[torch.Tensor, ...]:
    """RMSNorm (Gemma's if ``gemma_norm``) after an optional residual add, FP8
    quantized per group of ``group_size`` in one kernel: ``(fp8, scale,
    bf16)``, plus ``residual_out`` after a residual add. ``bf16`` is the normed
    activation if ``emit_bf16``, else None; ``transpose_scale`` lays ``scale``
    out column-major."""
    from aiter.utility.dtypes import fp8

    if gemma_norm and not _gemma_rmsnorm_hip_supported():
        raise NotImplementedError(
            "GemmaRMSNorm per-group fused FP8 quant requires aiter's HIP "
            "fused_qk_rmsnorm_group_quant kernel (CDNA v_pk_mul_f32), "
            "which is unsupported on RDNA (gfx11*/gfx120*) architectures."
        )

    M = x.shape[0]
    N = x.shape[1]
    num_groups = N // group_size

    out_fp8 = torch.empty((M, N), dtype=fp8, device=x.device)
    if transpose_scale:
        # column-major, stride (1, M), as aiter's fused all-reduce returns it
        out_scale = torch.empty(
            (num_groups, M), dtype=torch.float32, device=x.device
        ).transpose(0, 1)
    else:
        # row-major: allocate (M, num_groups) directly
        out_scale = torch.empty((M, num_groups), dtype=torch.float32, device=x.device)
    out_bf16 = (
        torch.empty((M, N), dtype=x.dtype, device=x.device) if emit_bf16 else None
    )
    res_out = torch.empty_like(x) if residual is not None else None

    fused_qk_rmsnorm_group_quant(
        out_fp8,
        out_scale,
        x,
        weight,
        eps,
        q_out_unquantized=out_bf16,
        q_res_out=res_out,
        q_residual=residual,
        group_size=group_size,
        transpose_scale=transpose_scale,
        gemma_norm=gemma_norm,
    )
    if residual is not None:
        return out_fp8, out_scale, out_bf16, res_out
    return out_fp8, out_scale, out_bf16


def add_rms_norm_per_token_fp8_quant(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    emit_bf16: bool,
    gemma_norm: bool,
) -> tuple[torch.Tensor, ...]:
    """Residual add, RMSNorm (Gemma's if ``gemma_norm``) and per-token FP8 quant
    in one kernel: ``(fp8, scale, bf16, residual_out)``. ``bf16`` is the normed
    activation if ``emit_bf16``, else None."""
    from aiter.utility.dtypes import fp8

    if gemma_norm and not _gemma_rmsnorm_hip_supported():
        raise NotImplementedError(
            "GemmaRMSNorm per-token fused FP8 quant requires aiter's HIP "
            "fused_qk_rmsnorm_per_token_quant kernel (CDNA v_pk_mul_f32), "
            "which is unsupported on RDNA (gfx11*/gfx120*) architectures."
        )

    out_fp8 = torch.empty(x.shape, dtype=fp8, device=x.device)
    out_scale = torch.empty((x.shape[0], 1), dtype=torch.float32, device=x.device)
    out_bf16 = torch.empty_like(x) if emit_bf16 else None
    res_out = torch.empty_like(x)
    fused_qk_rmsnorm_per_token_quant(
        out_fp8,
        out_scale,
        x,
        weight,
        eps,
        q_out_unquantized=out_bf16,
        q_res_out=res_out,
        q_residual=residual,
        gemma_norm=gemma_norm,
    )
    return out_fp8, out_scale, out_bf16, res_out


def fused_allreduce_gemma_rms_norm(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    norm: GemmaRMSNorm,
    reduced: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """MiniMax-M3 helper for delayed TP all-reduce followed by Gemma RMSNorm.
    ``reduced``: the input is already all-reduced (TP MegaMoE)."""
    if get_tensor_model_parallel_world_size() > 1 and not reduced:
        return tensor_model_parallel_fused_allreduce_rmsnorm(
            hidden_states.contiguous(),
            residual,
            norm.weight,
            norm.variance_epsilon,
            gemma_norm=True,
        )
    return norm(hidden_states, residual)


def fused_allreduce_gemma_rms_norm_quant(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    norm: GemmaRMSNorm,
    quant_type: str = "per_token",
    quant_dtype: torch.dtype | None = None,
    *,
    reduced: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """MiniMax-M3 helper for AR + Gemma RMSNorm + quant: (values, scales,
    residual). ``(quant_type, quant_dtype)`` as aiter's fused op takes them:
    ``"per_token"`` FP8 (the default, one scale a row), or ``"per_1x32"`` with
    ``torch.float8_e4m3fn``, MXFP8 (row-major group-32 E8M0 scales).
    At TP 1, or when ``reduced``, the norm and then the same quant, in launches
    of their own."""
    mxfp8 = quant_type == "per_1x32" and quant_dtype == torch.float8_e4m3fn
    if not mxfp8 and (quant_type, quant_dtype) != ("per_token", None):
        raise ValueError(
            f"no fused AR + Gemma RMSNorm quant {quant_type} {quant_dtype}: "
            "per_token FP8, or per_1x32 float8_e4m3fn (MXFP8)"
        )
    if get_tensor_model_parallel_world_size() > 1 and not reduced:
        out_fp8, residual_out, scale_out = (
            tensor_model_parallel_fused_allreduce_rmsnorm_quant(
                hidden_states.contiguous(),
                residual,
                norm.weight,
                norm.variance_epsilon,
                quant_type=quant_type,
                gemma_norm=True,
                quant_dtype=quant_dtype,
            )
        )
        return out_fp8, scale_out, residual_out

    if mxfp8:
        # add + norm + MXFP8 quant in one launch (the bytes of the norm, then
        # ``quantize_fp8``)
        from atom.model_ops.gemma_rmsnorm_mxfp8 import gemma_rmsnorm_mxfp8

        out_fp8, scale_out, residual_out = gemma_rmsnorm_mxfp8(
            hidden_states.contiguous(), norm.weight, norm.variance_epsilon, residual
        )
    else:
        normed, residual_out = norm(hidden_states, residual)
        from aiter import get_hip_quant
        from aiter.utility.dtypes import fp8

        out_fp8, scale_out = get_hip_quant(QuantType.per_Token)(
            normed,
            quant_dtype=fp8,
        )
    return out_fp8, scale_out, residual_out


def fused_allreduce_gemma_rms_norm_mxfp8_supported(linear: nn.Module) -> bool:
    """Whether aiter's AR + Gemma RMSNorm + MXFP8 op can feed ``linear``: this
    is the arch it was validated on (its E4M3 / E8M0 bytes
    equal the separate norm and ``quantize_fp8``), and ``linear`` reads native
    E4M3FN with row-major group-32 E8M0 scales.

    Everything read here is fixed when the linear is built: ``LinearBase`` sets
    ``native_a8_group_rows`` only for native ``per_1x32`` E4M3FN and W4A8 FP4
    weights (never FNUZ), and the dtype check leaves out the FP4 ones."""
    return (
        is_gfx1250_family(get_gfx_runtime())
        and linear.native_a8_group_rows is not None
        and linear.params_dtype == torch.float8_e4m3fn
        and not linear.runs_bf16
    )


@functools.cache
def _aiter_pull_mxfp8() -> bool:
    """Whether this aiter's pull AR + Gemma RMSNorm (gfx950 TP4, inside a
    registered graph capture) has the MXFP8 output its group-32 MXFP8 fused op
    routes to; elsewhere that op still runs, as the AR + RMSNorm and then the
    quant. Opt-in on the aiter side (``AITER_FLY_AR_PULL_MXFP8=1`` builds those
    kernels)."""
    try:
        from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce
        from aiter.dist.device_communicators.flydsl_backends import (
            pull_mxfp8_enabled,
        )
    except ImportError:
        return False
    return hasattr(CustomAllreduce, "fly_pull_rmsnorm_mxfp8") and pull_mxfp8_enabled()


def fused_ar_mxfp8_served() -> bool:
    """Whether aiter's AR + Gemma RMSNorm + MXFP8 op serves a folded norm here:
    gfx950 at TP4, where its pull AR + Gemma RMSNorm writes the MXFP8 output in
    the same launch (`_aiter_pull_mxfp8`; inside a registered graph capture,
    else the op is the AR + RMSNorm and then aiter's ``per_1x32_mx_quant_hip``,
    the same E4M3 / row-major E8M0 bytes). The configuration it was measured
    on; gfx1250's fused op is not served to these callers until it is."""
    return (
        get_gfx_runtime() == "gfx950"
        and get_tensor_model_parallel_world_size() == 4
        and _aiter_pull_mxfp8()
    )


def fused_allreduce_gemma_rms_norm_mxfp8_served(linear: nn.Module) -> bool:
    """`fused_ar_mxfp8_served` for ``linear``: it reads native E4M3FN with
    row-major group-32 E8M0 scales (`fused_allreduce_gemma_rms_norm_mxfp8_supported`'s
    linear checks). For a caller whose linear has no other MXFP8 input path
    that this would displace (the DSpark draft's layers; MiniMax-M3.1's target
    QKV keeps its own chain on gfx950)."""
    return (
        fused_ar_mxfp8_served()
        and linear.native_a8_group_rows is not None
        and linear.params_dtype == torch.float8_e4m3fn
        and not linear.runs_bf16
    )


# ---------------------------------------------------------------------------
# Fused Q/K RMSNorm Triton kernel
# ---------------------------------------------------------------------------


@triton.jit
def _fused_qk_norm_single_kernel(
    q_ptr,
    k_ptr,
    q_out_ptr,
    k_out_ptr,
    q_weight_ptr,
    k_weight_ptr,
    eps,
    num_tokens,
    head_dim,
    q_in_stride0,
    k_in_stride0,
    q_out_stride0,
    k_out_stride0,
    num_q_heads,
    num_k_heads,
    ADD_UNIT_OFFSET: tl.constexpr,
    Q_HAS_WEIGHT: tl.constexpr,
    RBLOCK: tl.constexpr,
    XBLOCK: tl.constexpr,
):
    """Fused Q/K RMSNorm in a single kernel launch (out-of-place)."""
    num_q_rows = num_tokens * num_q_heads
    total_rows = num_tokens * (num_q_heads + num_k_heads)

    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < total_rows
    cols = tl.arange(0, RBLOCK)[None, :]
    col_mask = cols < head_dim

    is_q = xindex < num_q_rows
    row_in_section = tl.where(is_q, xindex, xindex - num_q_rows)
    cur_num_heads = tl.where(is_q, num_q_heads, num_k_heads)

    tokens = row_in_section // cur_num_heads
    heads = row_in_section % cur_num_heads

    in_stride = tl.where(is_q, q_in_stride0, k_in_stride0)
    in_bases = tokens * in_stride + heads * head_dim

    # Output: contiguous, stride(1) = head_dim
    out_stride0 = tl.where(is_q, q_out_stride0, k_out_stride0)
    out_bases = tokens * out_stride0 + heads * head_dim

    mask = xmask & col_mask

    # Weight: load both (or use ones for Q when Q_HAS_WEIGHT=False), select via is_q.
    # Q_HAS_WEIGHT=False is for callers whose Q-side norm has implicit identity
    # weight (e.g. V4's per-head Q normalization, equivalent to the prior
    # `_rmsnorm_nw` helper) — saves a load + register row.
    if Q_HAS_WEIGHT:
        qw = tl.load(
            q_weight_ptr + cols, mask=col_mask, other=0.0, eviction_policy="evict_last"
        ).to(tl.float32)
        if ADD_UNIT_OFFSET:
            qw = qw + 1.0
    else:
        qw = tl.full((RBLOCK,), 1.0, tl.float32)
    kw = tl.load(
        k_weight_ptr + cols, mask=col_mask, other=0.0, eviction_policy="evict_last"
    ).to(tl.float32)
    if ADD_UNIT_OFFSET:
        kw = kw + 1.0
    w = tl.where(is_q, qw, kw)

    # Use runtime branching for pointer selection (avoids tl.where on pointers)
    # Since all threads in a program have the same is_q value (XBLOCK rows are
    # consecutive and Q/K boundary is far apart), this branch is uniform.
    # For the rare program straddling Q/K boundary, both branches execute.
    x = tl.load(
        q_ptr + in_bases + cols,
        mask=mask & is_q,
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    x = x + tl.load(
        k_ptr + in_bases + cols,
        mask=mask & ~is_q,
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)

    var = tl.sum(x * x, 1)[:, None]
    rstd = tl.rsqrt(var / head_dim + eps)

    out = (x * rstd * w).to(q_out_ptr.dtype.element_ty)
    tl.store(
        q_out_ptr + out_bases + cols,
        out,
        mask=mask & is_q,
        eviction_policy="evict_first",
    )
    tl.store(
        k_out_ptr + out_bases + cols,
        out,
        mask=mask & ~is_q,
        eviction_policy="evict_first",
    )


_fused_qk_norm_single = fast_launch(
    _fused_qk_norm_single_kernel, by_specialization=True
)


def fused_qk_norm(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor | None,
    k_weight: torch.Tensor,
    eps: float,
    add_unit_offset: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Q/K RMSNorm in a single Triton kernel launch.

    Args:
        q: [num_tokens, num_heads, head_dim]
        k: [num_tokens, num_kv_heads, head_dim]
        q_weight: [head_dim] norm weight, or None for an implicit ones weight
                  (skips the Q-side weight load — for callers whose Q norm
                  is the identity, e.g. V4's per-head Q normalization).
        k_weight: [head_dim] norm weight (always required)
        eps: epsilon for numerical stability
        add_unit_offset: True for GemmaRMSNorm (w+1), False for standard
    """
    head_dim = k_weight.shape[0]
    if q_weight is not None:
        assert (
            q_weight.shape[0] == head_dim
        ), f"q_weight head_dim {q_weight.shape[0]} != k_weight {head_dim}"
    num_tokens = q.shape[0]
    num_q_heads = q.shape[1]
    num_k_heads = k.shape[1]
    total_rows = num_tokens * (num_q_heads + num_k_heads)
    RBLOCK = triton.next_power_of_2(head_dim)

    q_out = torch.empty_like(q)
    k_out = torch.empty_like(k)

    # Adaptive XBLOCK based on batch size.
    # Small batch: XBLOCK=1 minimizes register pressure per program.
    # Large batch: XBLOCK=2 amortizes overhead, but XBLOCK>2 hurts due to
    # cross-token stride jumps in non-contiguous split views.
    # num_warps=1 is universally optimal for head_dim=256 workloads on MI355X.
    XBLOCK = 2 if total_rows > 8192 else 1
    NUM_WARPS = 1
    # When q_weight is None pass k_weight as a placeholder pointer (the
    # kernel won't load from it — Q_HAS_WEIGHT=False gates the load).
    q_weight_arg = q_weight if q_weight is not None else k_weight
    _fused_qk_norm_single[((total_rows + XBLOCK - 1) // XBLOCK,)](
        q,
        k,
        q_out,
        k_out,
        q_weight_arg,
        k_weight,
        eps,
        num_tokens,
        head_dim,
        q.stride(0),
        k.stride(0),
        q_out.stride(0),
        k_out.stride(0),
        num_q_heads,
        num_k_heads,
        ADD_UNIT_OFFSET=add_unit_offset,
        Q_HAS_WEIGHT=q_weight is not None,
        RBLOCK=RBLOCK,
        XBLOCK=XBLOCK,
        num_warps=NUM_WARPS,
    )
    return q_out, k_out


class DualRMSNorm:
    """Fused Q/K RMSNorm — single Triton kernel launch.

    Not an nn.Module. References existing q_norm/k_norm for weights.

    Q-side weightless mode: when `q_norm.weight is None`, the Q-side norm
    is treated as the identity (implicit ones weight). The kernel skips
    the q_weight load entirely (Q_HAS_WEIGHT=False). Use this when the
    checkpoint does not ship a Q weight (e.g. V4's per-head Q normalization,
    equivalent to the prior `_rmsnorm_nw` helper).
    """

    def __init__(
        self,
        q_norm: nn.Module,
        k_norm: nn.Module,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        prefix: str,
    ) -> None:
        self.q_norm = q_norm
        self.k_norm = k_norm
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        # add_unit_offset only applies when q has a real weight; the kernel's
        # weightless path (q_norm.weight is None) emits qw=1.0 directly with
        # no offset, so the GemmaRMSNorm test is gated on weight existence.
        self.add_unit_offset = getattr(
            q_norm, "weight", None
        ) is not None and isinstance(q_norm, GemmaRMSNorm)
        # Resolve eps once. Different RMSNorm implementations name the
        # attribute differently — `variance_epsilon` (HF/Gemma style) or
        # `eps` (ATOM RMSNorm). Cache to avoid the lookup per forward call.
        self._eps = getattr(q_norm, "variance_epsilon", None) or getattr(
            q_norm, "eps", None
        )
        assert self._eps is not None, (
            f"q_norm {type(q_norm).__name__} must expose `eps` or "
            f"`variance_epsilon`"
        )
        self.prefix = prefix

    @mark_trace
    def __call__(
        self, q: torch.Tensor, k: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            q: [num_tokens, num_q_heads * head_dim]
            k: [num_tokens, num_kv_heads * head_dim]
        Returns:
            (q_normed, k_normed) same shapes as input
        """
        # `self.q_norm.weight` is None for weightless q_norm (e.g. V4
        # `q_norm2`); fused_qk_norm forwards that None to the kernel which
        # takes the Q_HAS_WEIGHT=False fast path.
        q, k = fused_qk_norm(
            q.view(-1, self.num_q_heads, self.head_dim),
            k.view(-1, self.num_kv_heads, self.head_dim),
            self.q_norm.weight,
            self.k_norm.weight,
            self._eps,
            add_unit_offset=self.add_unit_offset,
        )
        return (
            q.view(-1, self.num_q_heads * self.head_dim),
            k.view(-1, self.num_kv_heads * self.head_dim),
        )


class DualRMSNormMXFP8:
    """Two RMSNorms in one launch, Q landing in MXFP8 and K in its own dtype.

    Not an nn.Module; it reads the weights off the two norms it is handed, as
    `DualRMSNorm` does. Unlike that one the widths are independent and only
    the token count is shared, which is what a Q latent normed beside a KV
    latent needs. Q comes back as the ``(e4m3, e8m0 group-32)`` pair a
    native-quant GEMM reads without quantizing again. RoPE is the caller's.
    ``amax_floor``: each Q group's amax floor (0: none).
    """

    def __init__(
        self,
        q_norm: nn.Module,
        k_norm: nn.Module,
        prefix: str,
        amax_floor: float = 0.0,
    ) -> None:
        assert _is_mxfp8(q_norm.quant_type.value, q_norm.params_dtype), (
            f"{prefix}: Q emits MXFP8, not "
            f"{q_norm.quant_type}/{q_norm.params_dtype}"
        )
        self.q_norm = q_norm
        self.k_norm = k_norm
        self.prefix = prefix
        self.amax_floor = amax_floor

    @mark_trace
    def __call__(
        self, q: torch.Tensor, k: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # The kernel takes matrices; fold the leading dims away and give them
        # back, as the RMSNorm branches do, so a caller does not.
        lead = q.shape[:-1]
        q_fp8, q_scale, k_out = fused_dual_rmsnorm_mxfp8_quant(
            q.reshape(-1, q.shape[-1]),
            k.reshape(-1, k.shape[-1]),
            self.q_norm.weight,
            self.k_norm.weight,
            self.q_norm.eps,
            eps_k=self.k_norm.eps,
            amax_floor=self.amax_floor,
        )
        # The kernel types the scale by its bytes; its readers read e8m0.
        q_scale = q_scale.view(torch.float8_e8m0fnu)
        if len(lead) > 1:
            q_fp8 = q_fp8.view(*lead, -1)
            q_scale = q_scale.view(*lead, -1)
            k_out = k_out.view(*lead, -1)
        return q_fp8, q_scale, k_out


def _rows(x: torch.Tensor) -> torch.Tensor:
    """`x` as unit-stride rows."""
    x = x.reshape(-1, x.shape[-1])
    return x if x.stride(-1) == 1 else x.contiguous()


class DualRMSNormBF16:
    """BF16 `DualRMSNormMXFP8`: both norms in one launch (AITER's
    `fused_qk_rmsnorm_group_quant` without a quant), Q unquantized (scale
    None), for where the Q GEMMs run in BF16."""

    def __init__(self, q_norm: nn.Module, k_norm: nn.Module, prefix: str = "") -> None:
        self.q_norm = q_norm
        self.k_norm = k_norm
        self.prefix = prefix

    @mark_trace
    def __call__(self, q: torch.Tensor, k: torch.Tensor):
        lead = q.shape[:-1]
        q2, k2 = _rows(q), _rows(k)
        yk = torch.empty(k2.shape, dtype=k.dtype, device=k.device)
        yq, sq = self._norm(q2, k2, yk)
        sq = None if sq is None else sq.view(*lead, 1)
        return yq.view(*lead, -1), sq, yk.view(*lead, -1)

    def _norm(self, q2, k2, yk):
        """The launch over rows, K into `yk`; returns Q and its scale."""
        yq = torch.empty(q2.shape, dtype=q2.dtype, device=q2.device)
        if q2.shape[0]:
            fused_qk_rmsnorm_group_quant(
                q=q2,
                q_weight=self.q_norm.weight,
                q_epsilon=self.q_norm.eps,
                q_out_unquantized=yq,
                k=k2,
                k_weight=self.k_norm.weight,
                k_epsilon=self.k_norm.eps,
                k_out=yk,
            )
        return yq, None


class DualRMSNormPerToken(DualRMSNormBF16):
    """`DualRMSNormBF16` with Q quantized per token in the same launch (AITER's
    `fused_qk_rmsnorm_per_token_quant`, one F32 scale a row), so per-channel
    Q readers share one quantization."""

    def __init__(
        self,
        q_norm: nn.Module,
        k_norm: nn.Module,
        prefix: str = "",
        *,
        quant_dtype: torch.dtype,
    ) -> None:
        super().__init__(q_norm, k_norm, prefix)
        self.quant_dtype = quant_dtype

    def _norm(self, q2, k2, yk):
        yq = torch.empty(q2.shape, dtype=self.quant_dtype, device=q2.device)
        sq = torch.empty((q2.shape[0], 1), dtype=torch.float32, device=q2.device)
        if q2.shape[0]:
            fused_qk_rmsnorm_per_token_quant(
                yq,
                sq,
                q2,
                self.q_norm.weight,
                self.q_norm.eps,
                k=k2,
                k_weight=self.k_norm.weight,
                k_epsilon=self.k_norm.eps,
                k_out=yk,
            )
        return yq, sq


# ---------------------------------------------------------------------------
# Fused dual RMSNorm + concat — single Triton launch.
#
# Two independent RMSNorms over the SAME hidden dim (different inputs, different
# weights, shared eps) whose bf16 results are concatenated on the last axis:
#     out = cat([rmsnorm(xe, we), rmsnorm(xh, wh)], dim=-1)   # [M, 2H]
# One program per row does both norms and writes each into its half of the
# [M, 2H] output, so the concat is free — it eliminates the separate cat
# kernel's read+write of 2*M*H (halving traffic vs two norms + torch.cat) and
# folds three launches (enorm, hnorm, cat) into one. Used by the DeepSeek/GLM
# MTP eh_proj input (enorm(embed) ++ hnorm(prev_hidden)).
# ---------------------------------------------------------------------------


@triton.jit
def _fused_dual_rmsnorm_cat_kernel(
    xe_ptr,
    xh_ptr,
    we_ptr,
    wh_ptr,
    out_ptr,
    H,
    stride_xe_m,
    stride_xh_m,
    stride_out_m,
    eps,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < H

    # enorm half -> out[row, :H]
    xe = tl.load(xe_ptr + row * stride_xe_m + cols, mask=mask, other=0.0).to(tl.float32)
    we = tl.load(we_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rstd_e = tl.rsqrt(tl.sum(xe * xe, axis=-1) / H + eps)
    out_e = (xe * rstd_e * we).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * stride_out_m + cols, out_e, mask=mask)

    # hnorm half -> out[row, H:2H]
    xh = tl.load(xh_ptr + row * stride_xh_m + cols, mask=mask, other=0.0).to(tl.float32)
    wh = tl.load(wh_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rstd_h = tl.rsqrt(tl.sum(xh * xh, axis=-1) / H + eps)
    out_h = (xh * rstd_h * wh).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * stride_out_m + H + cols, out_h, mask=mask)


def _fused_dual_rmsnorm_cat_fake(
    xe: torch.Tensor,
    we: torch.Tensor,
    xh: torch.Tensor,
    wh: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    M, H = xe.shape
    return torch.empty((M, 2 * H), dtype=xe.dtype, device=xe.device)


@torch_compile_guard(gen_fake=_fused_dual_rmsnorm_cat_fake)
def fused_dual_rmsnorm_cat(
    xe: torch.Tensor,
    we: torch.Tensor,
    xh: torch.Tensor,
    wh: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """cat([rmsnorm(xe, we), rmsnorm(xh, wh)], dim=-1) in one Triton launch.

    Args:
        xe, xh: (M, H) bf16/fp16 inputs (same shape).
        we, wh: (H,) RMSNorm weights (one per input).
        eps: shared RMSNorm epsilon.
    Returns:
        (M, 2H) tensor: [:, :H] = rmsnorm(xe, we), [:, H:] = rmsnorm(xh, wh).
    """
    assert xe.shape == xh.shape, f"shape mismatch {xe.shape} vs {xh.shape}"
    assert xe.dim() == 2, f"expected 2-D inputs, got {xe.dim()}-D"
    xe = xe.contiguous()
    xh = xh.contiguous()
    M, H = xe.shape
    out = torch.empty((M, 2 * H), dtype=xe.dtype, device=xe.device)
    if M == 0:
        return out
    BLOCK_H = triton.next_power_of_2(H)
    num_warps = 8 if BLOCK_H >= 4096 else 4
    _fused_dual_rmsnorm_cat_kernel[(M,)](
        xe,
        xh,
        we,
        wh,
        out,
        H,
        xe.stride(0),
        xh.stride(0),
        out.stride(0),
        eps,
        BLOCK_H=BLOCK_H,
        num_warps=num_warps,
        num_stages=2,
    )
    return out


@torch_compile_guard()
def layernorm2d_fwd_(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float, dim: int
) -> torch.Tensor:
    ori_shape = x.shape
    x = x.reshape(-1, dim)
    return layernorm2d_fwd(x, weight, bias, eps).view(ori_shape)


@torch_compile_guard()
def layernorm2d_fwd_with_add_(
    x: torch.Tensor,
    weight: torch.Tensor,
    residual: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
    dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    ori_shape = x.shape
    x = x.reshape(-1, dim)
    out = torch.empty_like(x)
    residual_out = torch.empty_like(x)
    layernorm2d_fwd_with_add(out, x, residual, residual_out, weight, bias, eps)
    return out.view(ori_shape), residual_out.view(ori_shape)


class LayerNorm(nn.Module):
    def __init__(
        self,
        dim: int,
        eps: float = 1e-6,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = atom_parameter(torch.ones(dim, dtype=dtype))
        self.bias = atom_parameter(torch.zeros(dim, dtype=dtype))

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # aiter layernorm kernels require weight/bias to match the input dtype;
        # cast here (no-op when they already match) since params may be stored in
        # a different dtype (e.g. fp32 for a fused kernel that reads them directly).
        weight = self.weight.to(x.dtype)
        bias = self.bias.to(x.dtype)
        if residual is None:
            return layernorm2d_fwd_(x, weight, bias, self.eps, self.dim)
        else:
            return layernorm2d_fwd_with_add_(
                x, weight, residual, bias, self.eps, self.dim
            )
