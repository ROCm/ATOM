# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Process-wide Lumen routes for Hugging Face/PyTorch SDPA callers."""

from __future__ import annotations

import logging
import math
import os

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

_original_sdpa = None
_active_mode = None
_min_seq = 1024
_stats = {"routed": 0, "stock": 0}
_sdpa_calls = 0

_BACKEND_ALIASES = {
    "": "auto",
    "auto": "auto",
    "csrc": "aiter_csrc",
    "aiter_csrc": "aiter_csrc",
    "opus": "aiter_opus",
    "aiter_opus": "aiter_opus",
    "triton": "aiter_triton",
    "aiter_triton": "aiter_triton",
}


def _resolve_backend() -> str:
    raw = os.environ.get("LUMEN_ATTN_BACKEND", "").strip().lower()
    backend = _BACKEND_ALIASES.get(raw)
    if backend is None:
        raise ValueError(
            f"LUMEN_ATTN_BACKEND={raw!r} is not one of "
            f"{sorted(set(_BACKEND_ALIASES) - {''})}"
        )
    return backend


def _claim_mode(mode: str) -> bool:
    """Claim the one process-wide SDPA replacement."""
    global _active_mode, _original_sdpa
    if _active_mode == mode:
        return False
    if _active_mode is not None:
        raise RuntimeError(
            f"SDPA is already patched in {_active_mode!r} mode; "
            f"cannot also install {mode!r}"
        )
    _original_sdpa = F.scaled_dot_product_attention
    _active_mode = mode
    return True


def keep_mask_to_bias(
    query: torch.Tensor, key: torch.Tensor, attn_mask: torch.Tensor | None
) -> torch.Tensor | None:
    """Turn an SDPA mask into the additive ``(B, H, Sq, Sk)`` bias Lumen takes.

    A bool mask means True = attend. Broadcast axes are expanded rather than
    unsqueezed: the attention kernel indexes heads with the bias stride, and a
    size-1 axis from ``unsqueeze`` keeps a non-zero stride, which reads past
    the allocation; ``expand`` gives those axes stride 0.
    """
    if attn_mask is None:
        return None
    attn_mask = attn_mask.to(query.device)
    b, h, sq, _ = query.shape
    target = (b, h, sq, key.shape[-2])
    if attn_mask.dtype == torch.bool:
        bias = torch.zeros(attn_mask.shape, dtype=query.dtype, device=query.device)
        bias = bias.masked_fill(~attn_mask, torch.finfo(query.dtype).min)
    else:
        bias = attn_mask
    if tuple(bias.shape) == target:
        return bias
    view = bias
    while view.dim() < 4:
        view = view.unsqueeze(0)
    if view.dim() != 4 or any(
        size not in (1, want) for size, want in zip(view.shape, target)
    ):
        raise ValueError(
            f"attn_mask shape {tuple(attn_mask.shape)} is not broadcastable to {target}"
        )
    return view.expand(target)


def _fully_masked_rows(
    query: torch.Tensor, attn_mask: torch.Tensor | None
) -> torch.Tensor | None:
    """``(B?, H?, Sq?, 1)`` True where a bool keep-mask hides every key of a query row, or None.

    The bias of such a row is the finite ``finfo.min`` everywhere, so the softmax still averages
    the values; PyTorch SDPA returns zeros there.
    """
    if attn_mask is None or attn_mask.dtype != torch.bool:
        return None
    rows = ~attn_mask.to(query.device).any(dim=-1, keepdim=True)
    while rows.dim() < 4:
        rows = rows.unsqueeze(0)
    return rows


def patch_sdpa() -> None:
    """Route every PyTorch SDPA call through Lumen attention.

    A float ``attn_mask`` goes to Lumen attention as the additive bias it is,
    and other keywords are dropped (Lumen takes fewer K/V heads natively). A
    bool keep-mask (True = attend, what Hugging Face passes for padded
    batches) becomes an additive bias; masked calls that need a gradient stay
    on PyTorch, since the Lumen/AITER backward does not apply an additive bias
    (the Triton backward kernels have no bias argument, and CK's bias backward
    is wrong for short query lengths); rows whose mask hides every key return
    zeros, as in PyTorch.
    """
    if not _claim_mode("lumen"):
        return
    from atomrl.lumen.ops.attention import attention as lumen_attention

    backend = _resolve_backend()
    torch_sdpa = _original_sdpa

    def _bool_masked(query, key, value, attn_mask, dropout_p, is_causal, scale, kwargs):
        if torch.is_grad_enabled() and (
            query.requires_grad or key.requires_grad or value.requires_grad
        ):
            _stats["stock"] += 1
            return torch_sdpa(
                query,
                key,
                value,
                attn_mask=attn_mask,
                dropout_p=dropout_p,
                is_causal=is_causal,
                scale=scale,
                **kwargs,
            )
        # The kernels assert a contiguous last dimension in (B, T, H, D).
        q = query.transpose(1, 2).contiguous()
        k = key.transpose(1, 2).contiguous()
        v = value.transpose(1, 2).contiguous()
        bias = keep_mask_to_bias(query, key, attn_mask)
        _stats["routed"] += 1
        # The Triton forward adds the head stride to the bias pointer and
        # ignores the batch stride, so a per-batch bias is launched one batch
        # at a time.
        if q.shape[0] > 1 and bias.stride(0) != 0:
            output = torch.cat(
                [
                    lumen_attention(
                        q[i : i + 1],
                        k[i : i + 1],
                        v[i : i + 1],
                        dropout_p=dropout_p,
                        softmax_scale=scale,
                        causal=is_causal,
                        bias=bias[i : i + 1],
                        backend_type=backend,
                    )
                    for i in range(q.shape[0])
                ],
                dim=0,
            )
        else:
            output = lumen_attention(
                q,
                k,
                v,
                dropout_p=dropout_p,
                softmax_scale=scale,
                causal=is_causal,
                bias=bias,
                backend_type=backend,
            )
        return output.transpose(1, 2).masked_fill(
            _fully_masked_rows(query, attn_mask), 0
        )

    def _lumen_sdpa(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        dropout_p: float = 0.0,
        is_causal: bool = False,
        scale: float | None = None,
        **_kwargs,
    ) -> torch.Tensor:
        global _sdpa_calls
        _sdpa_calls += 1
        if attn_mask is not None and attn_mask.dtype == torch.bool:
            return _bool_masked(
                query, key, value, attn_mask, dropout_p, is_causal, scale, _kwargs
            )
        # The Triton fallback asserts contiguous (B, T, H, D) inputs; Hugging Face's
        # q/k/v already are, so this copies nothing for them.
        output = lumen_attention(
            query.transpose(1, 2).contiguous(),
            key.transpose(1, 2).contiguous(),
            value.transpose(1, 2).contiguous(),
            dropout_p=dropout_p,
            softmax_scale=scale,
            causal=is_causal,
            bias=attn_mask,
            backend_type=backend,
        )
        return output.transpose(1, 2)

    F.scaled_dot_product_attention = _lumen_sdpa
    logger.info(
        "Patched SDPA with the general Lumen/AITER attention route (backend=%s)",
        backend,
    )


def get_sdpa_patch_calls() -> int:
    """Return the number of calls routed through the general Lumen patch."""
    return _sdpa_calls


def patch_hf_sdpa() -> None:
    """Compatibility alias for the general Lumen route."""
    patch_sdpa()


def prefer_efficient_backend() -> None:
    """Prefer PyTorch's ROCm mem-efficient backward over flash backward."""
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(True)
    logger.info("SDPA flash backend disabled; mem-efficient backend preferred")


def _triton_forward(q, k, v, scale):
    """Run AITER's public Triton forward and return SDPA-layout output/LSE."""
    from aiter.ops.triton.attention.mha import flash_attn_func

    qs, ks, vs = (tensor.transpose(1, 2) for tensor in (q, k, v))
    output, lse = flash_attn_func(
        qs,
        ks,
        vs,
        dropout_p=0.0,
        softmax_scale=scale,
        causal=False,
        return_lse=True,
        backend="triton",
    )
    return output.transpose(1, 2), lse


class TritonFwdEfficientBwd(torch.autograd.Function):
    """AITER Triton forward joined to PyTorch's efficient SDPA backward."""

    @staticmethod
    def forward(ctx, q, k, v, scale):
        output, lse = _triton_forward(q, k, v, scale)
        ctx.save_for_backward(q, k, v, output, lse)
        ctx.scale = scale
        return output

    @staticmethod
    def backward(ctx, grad_output):
        q, k, v, output, lse = ctx.saved_tensors
        zero = torch.zeros((), dtype=torch.int64)
        dq, dk, dv, _ = torch.ops.aten._scaled_dot_product_efficient_attention_backward(
            grad_output.contiguous() if grad_output.stride(-1) != 1 else grad_output,
            q,
            k,
            v,
            None,
            output,
            lse,
            zero,
            zero,
            0.0,
            [True, True, True, False],
            False,
            scale=ctx.scale,
        )
        return dq, dk, dv, None


def _dit_eligible(q, k, v, attn_mask, dropout_p, is_causal, enable_gqa):
    return (
        attn_mask is None
        and dropout_p == 0.0
        and not is_causal
        and not enable_gqa
        and q.dim() == 4
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and q.shape[-1] == k.shape[-1] == v.shape[-1] == 128
        and q.shape[1] == k.shape[1] == v.shape[1]
        and q.shape[2] >= _min_seq
        and q.is_cuda
    )


def dit_scaled_dot_product_attention(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    scale=None,
    enable_gqa=False,
):
    """Route eligible DiT attention through AITER forward/efficient backward."""
    if _dit_eligible(query, key, value, attn_mask, dropout_p, is_causal, enable_gqa):
        _stats["routed"] += 1
        softmax_scale = scale if scale is not None else 1.0 / math.sqrt(query.shape[-1])
        if torch.is_grad_enabled() and (
            query.requires_grad or key.requires_grad or value.requires_grad
        ):
            return TritonFwdEfficientBwd.apply(query, key, value, softmax_scale)
        return _triton_forward(query, key, value, softmax_scale)[0]
    _stats["stock"] += 1
    return _original_sdpa(
        query,
        key,
        value,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
        is_causal=is_causal,
        scale=scale,
        enable_gqa=enable_gqa,
    )


def install_triton_forward(min_seq: int = 1024) -> None:
    """Install the selective DiT SDPA route."""
    global _min_seq
    _min_seq = int(min_seq)
    if not _claim_mode("dit"):
        return
    from aiter.ops.triton.attention.mha import flash_attn_func  # noqa: F401

    F.scaled_dot_product_attention = dit_scaled_dot_product_attention
    logger.info("Installed Lumen DiT SDPA route for sequence lengths >= %d", _min_seq)


class FlashFwdAiterBwd(torch.autograd.Function):
    """PyTorch's flash SDPA forward joined to AITER's flash-attention backward."""

    @staticmethod
    def forward(ctx, q, k, v, scale, deterministic):
        r = torch.ops.aten._scaled_dot_product_flash_attention(
            q, k, v, 0.0, False, False, scale=scale
        )
        out, lse = r[0], r[1]
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.scale = scale
        ctx.deterministic = deterministic
        return out

    @staticmethod
    def backward(ctx, dout):
        from aiter.ops import mha

        q, k, v, out, lse = ctx.saved_tensors

        def t(x):
            # aiter takes [B, S, H, D]
            return x.transpose(1, 2)

        dq = torch.empty(t(q).shape, dtype=q.dtype, device=q.device)
        dk = torch.empty(t(k).shape, dtype=k.dtype, device=k.device)
        dv = torch.empty(t(v).shape, dtype=v.dtype, device=v.device)
        mha._flash_attn_backward(
            t(dout),
            t(q),
            t(k),
            t(v),
            t(out),
            lse,
            dq,
            dk,
            dv,
            None,
            0.0,
            ctx.scale,
            False,
            -1,
            -1,
            None,
            None,
            ctx.deterministic,
        )
        return t(dq), t(dk), t(dv), None, None


_aiter_bwd_stats = {"aiter_backward": 0, "torch": 0}


def _on_gpu(t) -> bool:
    return t.is_cuda


def _aiter_bwd_eligible(q, k, v, attn_mask, dropout_p, is_causal, kwargs):
    # PyTorch's flash forward and AITER's backward: same head dim (at most 256)
    # and head count for q, k and v, bf16 or fp16, and nothing to mask
    return (
        attn_mask is None
        and not dropout_p
        and not is_causal
        and not set(kwargs) - {"scale"}
        and q.dim() == 4
        and q.dtype == k.dtype == v.dtype
        and q.dtype in (torch.bfloat16, torch.float16)
        and q.shape[-1] == k.shape[-1] == v.shape[-1] <= 256
        and q.shape[1] == k.shape[1] == v.shape[1]
        and _on_gpu(q)
    )


def install_aiter_backward() -> None:
    """DiT SDPA ``aiter_backward``: unmasked calls on PyTorch's flash forward, and
    AITER's deterministic flash-attention backward when they need a gradient.

    Wraps whatever ``F.scaled_dot_product_attention`` is installed instead of
    claiming the SDPA mode, so it combines with ``patch_sdpa``; flash stays on
    and no sequence length is required. A call it does not take (a mask,
    dropout, ``is_causal``, other head dims or dtypes) goes to the route below.
    """
    prev = F.scaled_dot_product_attention
    if getattr(prev, "_lumen_aiter_backward", False):
        return
    torch_sdpa = torch._C._nn.scaled_dot_product_attention

    def sdpa(query, key, value, attn_mask=None, *args, **kwargs):
        opts = dict(zip(("dropout_p", "is_causal", "scale"), args))
        opts.update(kwargs)
        dropout_p = opts.pop("dropout_p", 0.0)
        is_causal = opts.pop("is_causal", False)
        if not _aiter_bwd_eligible(
            query, key, value, attn_mask, dropout_p, is_causal, opts
        ):
            return prev(query, key, value, attn_mask, *args, **kwargs)
        scale = opts.get("scale")
        if torch.is_grad_enabled() and (
            query.requires_grad or key.requires_grad or value.requires_grad
        ):
            _aiter_bwd_stats["aiter_backward"] += 1
            return FlashFwdAiterBwd.apply(
                query,
                key,
                value,
                scale if scale is not None else query.shape[-1] ** (-0.5),
                True,
            )
        _aiter_bwd_stats["torch"] += 1
        return torch_sdpa(query, key, value, None, scale=scale)

    sdpa._lumen_aiter_backward = True
    sdpa._lumen_inner = prev
    F.scaled_dot_product_attention = sdpa
    logger.info(
        "DiT SDPA: unmasked calls on PyTorch's flash forward and AITER's deterministic backward"
    )


def uninstall_aiter_backward() -> None:
    """Remove the ``install_aiter_backward`` wrapper if it is outermost."""
    current = F.scaled_dot_product_attention
    if getattr(current, "_lumen_aiter_backward", False):
        F.scaled_dot_product_attention = current._lumen_inner


def aiter_backward_stats() -> dict[str, int]:
    """Calls ``install_aiter_backward`` took: AITER backward, and no-grad ones on PyTorch."""
    return dict(_aiter_bwd_stats)


def uninstall_sdpa_patch() -> None:
    """Restore PyTorch's original SDPA function."""
    global _active_mode, _original_sdpa
    if _original_sdpa is not None:
        F.scaled_dot_product_attention = _original_sdpa
    _original_sdpa = None
    _active_mode = None


def uninstall_triton_forward() -> None:
    """Compatibility name for removing the DiT route."""
    if _active_mode == "dit":
        uninstall_sdpa_patch()


def stats() -> dict[str, int]:
    """Return SDPA calls routed to Lumen/AITER and left on stock SDPA."""
    return dict(_stats)


__all__ = [
    "FlashFwdAiterBwd",
    "TritonFwdEfficientBwd",
    "aiter_backward_stats",
    "dit_scaled_dot_product_attention",
    "install_aiter_backward",
    "install_triton_forward",
    "keep_mask_to_bias",
    "patch_hf_sdpa",
    "patch_sdpa",
    "prefer_efficient_backend",
    "stats",
    "uninstall_aiter_backward",
    "uninstall_sdpa_patch",
    "uninstall_triton_forward",
]
