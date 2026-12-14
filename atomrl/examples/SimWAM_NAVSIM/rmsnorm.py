# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""SimWAM's ``RMSNorm`` on AITER's ``rms_norm`` (``aiter_rmsnorm``): a class-level route.

Only torch is imported here; the AITER kernel is imported on the first eligible call.
"""

import logging

import torch

logger = logging.getLogger(__name__)


def _is_cuda(x) -> bool:
    # the AITER kernel runs on the GPU only; a separate function so CPU tests can stand in for the device
    return x.is_cuda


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
