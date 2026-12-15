# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Process-wide Lumen replacement of ``F.scaled_dot_product_attention``.

One entry point serves every SDPA caller and picks a kernel per call:

1. the AITER Triton forward (with PyTorch's efficient backward) when it is enabled
   (``install_triton_forward``) and the call qualifies: unmasked, no dropout, not
   causal, no GQA, BF16, head dim 128, the same head count, sequence length at least
   the threshold, CUDA;
2. otherwise Lumen attention when the Lumen route is enabled (``patch_sdpa``);
3. otherwise PyTorch's SDPA.

With one of the two enabled this is exactly the former ``lumen`` or ``dit`` mode.
"""

from __future__ import annotations

import logging
import math
import os

import torch
import torch.nn.functional as F

from atomrl.lumen.sdpa_switches import ENV_ATTN_BACKEND, SDPA_ROUTE_BACKENDS

logger = logging.getLogger(__name__)

_original_sdpa = None
_lumen_attention = None
_lumen_backend = None
_triton_on = False
_min_seq = 1024
_stats = {"routed": 0, "stock": 0}
_sdpa_calls = 0

_BACKEND_ALIASES = SDPA_ROUTE_BACKENDS


def _resolve_backend() -> str:
    raw = os.environ.get(ENV_ATTN_BACKEND, "").strip().lower()
    backend = _BACKEND_ALIASES.get(raw)
    if backend is None:
        raise ValueError(
            f"{ENV_ATTN_BACKEND}={raw!r} is not one of "
            f"{sorted(set(_BACKEND_ALIASES) - {''})} (the FP8 and asm kernels are "
            "for Lumen's Megatron attention modules, not the SDPA route)"
        )
    return backend


def dispatch_decision(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    enable_gqa=False,
) -> str:
    """Where :func:`lumen_sdpa` sends this call: ``triton``, ``lumen`` or ``stock``."""
    if _triton_on and _dit_eligible(
        query, key, value, attn_mask, dropout_p, is_causal, enable_gqa
    ):
        return "triton"
    if _lumen_backend is not None:
        return "lumen"
    return "stock"


def lumen_sdpa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
    enable_gqa: bool = False,
) -> torch.Tensor:
    """The process-wide SDPA: Triton forward, Lumen attention or PyTorch, per call."""
    global _sdpa_calls
    route = dispatch_decision(
        query, key, value, attn_mask, dropout_p, is_causal, enable_gqa
    )
    if route == "triton":
        return _triton_sdpa(query, key, value, scale)
    if route == "lumen":
        _sdpa_calls += 1
        output = _lumen_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            dropout_p=dropout_p,
            softmax_scale=scale,
            causal=is_causal,
            bias=attn_mask,
            backend_type=_lumen_backend,
        )
        return output.transpose(1, 2)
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


def _install() -> None:
    """Make :func:`lumen_sdpa` the process-wide SDPA, once."""
    global _original_sdpa
    if _original_sdpa is None:
        _original_sdpa = F.scaled_dot_product_attention
        F.scaled_dot_product_attention = lumen_sdpa


def patch_sdpa() -> None:
    """Route SDPA calls the Triton forward does not take through Lumen attention."""
    global _lumen_attention, _lumen_backend
    if _lumen_backend is not None:
        return
    from atomrl.lumen.ops.attention import attention as lumen_attention

    backend = _resolve_backend()
    _lumen_attention, _lumen_backend = lumen_attention, backend
    _install()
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


def _triton_sdpa(query, key, value, scale):
    _stats["routed"] += 1
    softmax_scale = scale if scale is not None else 1.0 / math.sqrt(query.shape[-1])
    if torch.is_grad_enabled() and (
        query.requires_grad or key.requires_grad or value.requires_grad
    ):
        return TritonFwdEfficientBwd.apply(query, key, value, softmax_scale)
    return _triton_forward(query, key, value, softmax_scale)[0]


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
        return _triton_sdpa(query, key, value, scale)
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
    """Send qualifying SDPA calls of at least ``min_seq`` tokens to the Triton forward."""
    global _min_seq, _triton_on
    _min_seq = int(min_seq)
    if _triton_on:
        return
    from aiter.ops.triton.attention.mha import flash_attn_func  # noqa: F401

    _triton_on = True
    _install()
    logger.info("Installed Lumen DiT SDPA route for sequence lengths >= %d", _min_seq)


def uninstall_sdpa_patch() -> None:
    """Restore PyTorch's original SDPA function."""
    global _original_sdpa, _lumen_attention, _lumen_backend, _triton_on
    if _original_sdpa is not None:
        F.scaled_dot_product_attention = _original_sdpa
    _original_sdpa = None
    _lumen_attention = _lumen_backend = None
    _triton_on = False


def uninstall_triton_forward() -> None:
    """Stop sending calls to the Triton forward; restore SDPA if nothing else is on."""
    global _triton_on
    _triton_on = False
    if _lumen_backend is None:
        uninstall_sdpa_patch()


def stats() -> dict[str, int]:
    """Return DiT calls routed to AITER and left on stock SDPA."""
    return dict(_stats)


__all__ = [
    "TritonFwdEfficientBwd",
    "dispatch_decision",
    "dit_scaled_dot_product_attention",
    "install_triton_forward",
    "lumen_sdpa",
    "patch_hf_sdpa",
    "patch_sdpa",
    "prefer_efficient_backend",
    "stats",
    "uninstall_sdpa_patch",
    "uninstall_triton_forward",
]
