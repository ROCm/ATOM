# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Text-only layer-0 router on real inputs. EP placement is identity here."""

# import order kept as in the measured runs (I001)
import torch  # noqa: I001
from atom.model_ops.deepseek_v41.fused_route import _fused_route_kernel

# import kept as in the measured runs (F401)
from atom.model_ops.deepseek_v41.router import (
    router_logits,  # noqa: F401
    router_supported,  # noqa: F401
)

from router_tiles import tiles as fixed_logits


def route(logits, bias, scale):
    # Same kernel as ATOM FusedRoute with no replicas, no padding, no fused shared expert.
    n, e = logits.shape
    assert n > 0 and e == 384 and bias.shape == (384,) and bias.dtype == torch.float32
    v = torch.empty((n, 6), device=logits.device, dtype=torch.float32)
    ids = torch.empty((n, 6), device=logits.device, dtype=torch.int32)
    _fused_route_kernel[(n,)](
        logits.contiguous(),
        bias,
        logits,
        v,
        ids,
        n,
        float(scale),
        384,
        1,
        0,
        0.0,
        None,
        None,
        None,
        None,
        0,
        0,
        0,
        1,
        1,
        0,
        None,
        N=384,
        NP=512,
        TOP_K=6,
        NUM_SHARED=0,
        OUT_P=8,
        HAS_NUM_VALID=False,
        MAP=False,
        RECORD=False,
        num_warps=1,
    )
    assert ((ids >= 0) & (ids < 384) & torch.isfinite(v)).all()
    return v, ids


class GateFunction(torch.autograd.Function):
    """Frozen gate, differentiable weights for the selected six experts."""

    @staticmethod
    def forward(ctx, x, w, bias, scale):
        if w.requires_grad or bias.requires_grad:
            raise RuntimeError("The LoRA router must be frozen")
        shape = x.shape
        raw = fixed_logits(x.reshape(-1, shape[-1]), w)
        weights, ids = route(raw, bias, scale)
        ctx.save_for_backward(raw, ids, w)
        ctx.shape = shape
        ctx.scale = scale
        ctx.mark_non_differentiable(ids)
        return weights, ids

    @staticmethod
    def backward(ctx, g, unused):
        raw, ids, w = ctx.saved_tensors
        with torch.enable_grad():
            vals = raw.detach().float().requires_grad_(True)
            scores = torch.nn.functional.softplus(vals).sqrt().gather(1, ids.long())
            weights = scores / (scores.sum(-1, keepdim=True) + 1e-20) * ctx.scale
            (dz,) = torch.autograd.grad(weights, vals, g)
        return (dz @ w.float()).view(ctx.shape).to(w.dtype), None, None, None
