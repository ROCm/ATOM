# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Class-level norm routes: patch a norm class's ``forward`` instead of replacing modules.

Only torch is imported here; the AITER kernels are imported on the first eligible call.
"""

import logging

import torch
from torch import nn

logger = logging.getLogger(__name__)


def _is_cuda(x) -> bool:
    # the AITER kernels run on the GPU only; a separate function so CPU tests can stand in for the device
    return x.is_cuda


# ---------------------------------------------------------------------------
# torch.nn.LayerNorm class-level route
# ---------------------------------------------------------------------------

_torch_ln_original_forward = None
_torch_ln_stats = {"aiter": 0, "torch": 0}


def patch_torch_layernorm() -> None:
    """Route affine ``nn.LayerNorm`` calls (bf16, CUDA, last dim) to AITER's Triton ``layer_norm``.

    Patches the class method, so every instance in the process is covered and no module is
    replaced; affine-free norms and other dtypes keep PyTorch's forward. AITER's kernel has its
    own backward. Not bit-identical to PyTorch's LayerNorm.
    """
    global _torch_ln_original_forward
    if _torch_ln_original_forward is not None:
        return
    _torch_ln_original_forward = nn.LayerNorm.forward
    previous = _torch_ln_original_forward
    state = {"fn": None}

    def forward(self, x):
        w, b = self.weight, self.bias
        if (
            w is not None
            and b is not None
            and _is_cuda(x)
            and x.dtype == torch.bfloat16
            and w.dtype == x.dtype
            and b.dtype == x.dtype
            and len(self.normalized_shape) == 1
            and x.shape[-1] == w.shape[0]
        ):
            if state["fn"] is None:
                # imported on first use, after the trainer has set the device
                from atomrl.lumen.ops.normalization.layernorm import (
                    _get_triton_layer_norm,
                )

                state["fn"] = _get_triton_layer_norm()
            _torch_ln_stats["aiter"] += 1
            n = x.shape[-1]
            return state["fn"](x.reshape(-1, n), w, b, self.eps).view(x.shape)
        _torch_ln_stats["torch"] += 1
        return previous(self, x)

    nn.LayerNorm.forward = forward
    logger.info("nn.LayerNorm with weights runs AITER's Triton layer_norm")


def unpatch_torch_layernorm() -> None:
    """Restore ``nn.LayerNorm.forward``."""
    global _torch_ln_original_forward
    if _torch_ln_original_forward is not None:
        nn.LayerNorm.forward = _torch_ln_original_forward
        _torch_ln_original_forward = None


def torch_layernorm_stats() -> dict[str, int]:
    """Return AITER and PyTorch call counts of the ``nn.LayerNorm`` route."""
    return dict(_torch_ln_stats)


# ---------------------------------------------------------------------------
# Class-level route for a model's own RMSNorm
# ---------------------------------------------------------------------------


class _CKRMSNorm(torch.autograd.Function):
    """AITER ``rms_norm`` forward; the backward is the RMSNorm formula in fp32."""

    @staticmethod
    def forward(ctx, x, weight, eps, fn):
        ctx.save_for_backward(x, weight)
        ctx.eps = eps
        return fn(x, weight, eps)

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        xf = x.float()
        gw = grad.float() * weight.float()
        r = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + ctx.eps)
        dx = r * gw - xf * r.pow(3) * (gw * xf).mean(dim=-1, keepdim=True)
        dw = None
        if ctx.needs_input_grad[1]:
            dw = (
                (grad.float() * xf * r)
                .reshape(-1, x.shape[-1])
                .sum(dim=0)
                .to(weight.dtype)
            )
        return dx.to(x.dtype), dw, None, None


def patch_rmsnorm_class(cls, widths=None) -> bool:
    """Route ``cls.forward`` (an RMSNorm with ``weight`` and ``eps``) to AITER's ``rms_norm``.

    For models whose RMSNorm class only the caller knows; ``widths`` limits the route to
    those hidden sizes. bf16 input and weight on the GPU only; other calls keep the original forward.
    The input goes to the kernel as ``(rows, n)``: AITER sends 2-D bf16 input to its tuned
    HIP kernel and any other rank to a slower generic one. The kernel normalizes and
    multiplies by the weight in one pass without the bf16 rounding in between, so it is
    not bit-identical to the eager formula. It has no backward: grad-enabled calls
    compute the gradients from the formula in fp32.
    Returns False if ``cls`` was already patched.
    """
    if getattr(cls.forward, "_lumen_ck_rmsnorm", False):
        return False
    previous = cls.forward
    allowed = None if widths is None else frozenset(int(w) for w in widths)
    state = {"rms": None}

    def forward(self, x):
        if (
            not _is_cuda(x)
            or x.dtype != torch.bfloat16
            or self.weight.dtype != torch.bfloat16
            or (allowed is not None and x.shape[-1] not in allowed)
        ):
            return previous(self, x)
        if state["rms"] is None:
            # imported on first use, after the trainer has set the device
            from aiter.ops.rmsnorm import rms_norm

            state["rms"] = rms_norm
        shape = x.shape
        rows = x.contiguous().view(-1, shape[-1])
        if torch.is_grad_enabled() and (x.requires_grad or self.weight.requires_grad):
            y = _CKRMSNorm.apply(rows, self.weight, float(self.eps), state["rms"])
        else:
            y = state["rms"](rows, self.weight, float(self.eps))
        return y.view(shape)

    forward._lumen_ck_rmsnorm = True
    forward._lumen_previous = previous
    cls.forward = forward
    logger.info("%s runs on AITER's rms_norm", cls.__name__)
    return True


def unpatch_rmsnorm_class(cls) -> None:
    """Restore ``cls.forward`` after ``patch_rmsnorm_class``."""
    if getattr(cls.forward, "_lumen_ck_rmsnorm", False):
        cls.forward = cls.forward._lumen_previous
