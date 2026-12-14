# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Process-wide Lumen routes for Hugging Face/PyTorch SDPA callers."""

from __future__ import annotations

import contextlib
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

    ``attn_mask`` goes to Lumen attention as it is; Lumen takes ``enable_gqa``
    (fewer K/V heads) natively, and any other keyword goes to PyTorch.
    """
    _install_sdpa(mask_fallback=False)


def patch_sdpa_mask_fallback() -> None:
    """``patch_sdpa`` that converts a bool keep-mask to an additive bias and keeps
    masked calls that need a gradient, and calls with extra kwargs, on PyTorch.
    Rows whose mask hides every key return zeros, as in PyTorch.

    The Lumen/AITER backward does not apply an additive bias (the Triton backward
    kernels have no bias argument, and CK's bias backward is wrong for short
    query lengths), so a mask that blocks keys gives wrong gradients that can
    overflow in bf16.
    """
    _install_sdpa(mask_fallback=True)


def _install_sdpa(mask_fallback: bool) -> None:
    if not _claim_mode("lumen"):
        return
    from atomrl.lumen.ops.attention import attention as lumen_attention

    backend = _resolve_backend()

    if not mask_fallback:

        def _plain_sdpa(
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            attn_mask: torch.Tensor | None = None,
            dropout_p: float = 0.0,
            is_causal: bool = False,
            scale: float | None = None,
            enable_gqa: bool = False,
            **kwargs,
        ) -> torch.Tensor:
            global _sdpa_calls
            _sdpa_calls += 1
            if kwargs:
                # not an SDPA argument Lumen takes: PyTorch handles it (or rejects it) instead of dropping it
                return _original_sdpa(
                    query,
                    key,
                    value,
                    attn_mask=attn_mask,
                    dropout_p=dropout_p,
                    is_causal=is_causal,
                    scale=scale,
                    enable_gqa=enable_gqa,
                    **kwargs,
                )
            # enable_gqa needs nothing more: Lumen takes fewer K/V heads than query heads as GQA
            output = lumen_attention(
                query.transpose(1, 2),
                key.transpose(1, 2),
                value.transpose(1, 2),
                dropout_p=dropout_p,
                softmax_scale=scale,
                causal=is_causal,
                bias=attn_mask,
                backend_type=backend,
            )
            return output.transpose(1, 2)

        F.scaled_dot_product_attention = _plain_sdpa
        logger.info(
            "Patched SDPA with the general Lumen/AITER attention route (backend=%s)",
            backend,
        )
        return

    def _lumen_sdpa(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        dropout_p: float = 0.0,
        is_causal: bool = False,
        scale: float | None = None,
        **kwargs,
    ) -> torch.Tensor:
        global _sdpa_calls
        _sdpa_calls += 1
        if kwargs or (
            attn_mask is not None
            and torch.is_grad_enabled()
            and (query.requires_grad or key.requires_grad or value.requires_grad)
        ):
            _stats["stock"] += 1
            return _original_sdpa(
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
        if bias is not None and q.shape[0] > 1 and bias.stride(0) != 0:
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
        output = output.transpose(1, 2)
        dead = _fully_masked_rows(query, attn_mask)
        return output if dead is None else output.masked_fill(dead, 0)

    F.scaled_dot_product_attention = _lumen_sdpa
    logger.info(
        "Patched SDPA with the Lumen/AITER attention route "
        "(mask fallback to PyTorch, backend=%s)",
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


_masks_all_true = [False]
_drop_stats = {"dropped": 0, "masked": 0, "aiter_backward": 0}


@contextlib.contextmanager
def sdpa_masks_all_true(flag: bool = True):
    """Declare that every bool SDPA mask inside the block is all True.

    The caller knows this (e.g. checked once per batch, outside any CUDA graph);
    checking each call would sync the host and could not be captured.
    """
    previous = _masks_all_true[0]
    _masks_all_true[0] = bool(flag)
    try:
        yield
    finally:
        _masks_all_true[0] = previous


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


def _aiter_backward_sdpa(query, key, value, args, kwargs):
    # SDPA's positional order after attn_mask: dropout_p, is_causal, scale
    opts = dict(zip(("dropout_p", "is_causal", "scale"), args))
    opts.update(kwargs)
    if (
        set(opts) - {"dropout_p", "is_causal", "scale"}
        or opts.get("dropout_p")
        or opts.get("is_causal")
        or not torch.is_grad_enabled()
        or not (query.requires_grad or key.requires_grad or value.requires_grad)
    ):
        return None
    _drop_stats["aiter_backward"] += 1
    scale = opts.get("scale")
    return FlashFwdAiterBwd.apply(
        query,
        key,
        value,
        scale if scale is not None else query.shape[-1] ** (-0.5),
        True,
    )


def install_drop_true_masks(aiter_backward: bool = False) -> None:
    """Drop bool SDPA masks the caller declared all True (``sdpa_masks_all_true``).

    Wraps whatever ``F.scaled_dot_product_attention`` is installed, without
    claiming a mode, so it combines with ``patch_sdpa``. A dropped call goes to
    PyTorch's SDPA without a mask (its flash path); with ``aiter_backward`` a
    grad-enabled dropped call keeps the flash forward and runs AITER's
    flash-attention backward in its deterministic mode. Everything else, and
    every call outside a declaration, passes through unchanged.
    """
    prev = F.scaled_dot_product_attention
    if getattr(prev, "_lumen_drop_masks", False):
        return
    torch_sdpa = torch._C._nn.scaled_dot_product_attention

    def sdpa(query, key, value, attn_mask=None, *args, **kwargs):
        if (
            _masks_all_true[0]
            and attn_mask is not None
            and attn_mask.dtype == torch.bool
        ):
            _drop_stats["dropped"] += 1
            if aiter_backward:
                out = _aiter_backward_sdpa(query, key, value, args, kwargs)
                if out is not None:
                    return out
            return torch_sdpa(query, key, value, None, *args, **kwargs)
        if attn_mask is not None:
            _drop_stats["masked"] += 1
        return prev(query, key, value, attn_mask, *args, **kwargs)

    sdpa._lumen_drop_masks = True
    sdpa._lumen_inner = prev
    F.scaled_dot_product_attention = sdpa
    logger.info(
        "Declared all-True SDPA masks are dropped (AITER backward: %s)", aiter_backward
    )


def uninstall_drop_true_masks() -> None:
    """Remove the ``install_drop_true_masks`` wrapper if it is outermost."""
    current = F.scaled_dot_product_attention
    if getattr(current, "_lumen_drop_masks", False):
        F.scaled_dot_product_attention = current._lumen_inner


def drop_masks_stats() -> dict[str, int]:
    """Return dropped, still-masked and AITER-backward call counts."""
    return dict(_drop_stats)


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
    "dit_scaled_dot_product_attention",
    "drop_masks_stats",
    "install_drop_true_masks",
    "install_triton_forward",
    "keep_mask_to_bias",
    "patch_hf_sdpa",
    "patch_sdpa",
    "prefer_efficient_backend",
    "sdpa_masks_all_true",
    "stats",
    "uninstall_drop_true_masks",
    "uninstall_sdpa_patch",
    "uninstall_triton_forward",
]
