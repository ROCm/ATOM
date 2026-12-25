# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Local adapter for the two frozen layer-0 mHC projections only."""

# import order kept as in the measured runs (I001)
import os  # noqa: I001
import torch


class FrozenSeam(torch.autograd.Function):
    @staticmethod
    def forward(ctx, block, side, res, pre, *post):
        norm = getattr(block, side + "_norm")
        if (
            any(
                getattr(block, "hc_" + side + "_" + k).requires_grad
                for k in ("fn", "base", "scale")
            )
            or norm.weight.requires_grad
        ):
            raise RuntimeError("trainable mHC parameters are not supported")
        ctx.block, ctx.side = block, side
        ctx.save_for_backward(res, pre, *post)
        kw = dict(zip(("sublayer_output", "post_mix", "combination"), post))
        return tuple(block._seam(side, res, pre, norm, **kw))

    @staticmethod
    def backward(ctx, *derivs):
        # With frozen mHC parameters, differentiate the network expression
        # for the input, carried gates and any outstanding sublayer result.
        block = ctx.block
        with torch.enable_grad():
            args = tuple(v.detach().requires_grad_() for v in ctx.saved_tensors)
            x, pre, *pending = args
            if pending:
                y, g, c = pending
                x = block._post(y, x, g, c)
            h, a, b, c = block._mix_pre(ctx.side, x, pre)
            z = getattr(block, ctx.side + "_norm")(h)
            gradients = torch.autograd.grad((x, z, a, b, c), args, derivs)
        return None, None, *gradients


def front(block, x, pre, shared):
    if block.attn.spec.original_layer not in (0, 1) or int(
        os.environ.get("KL_MHC_SPLIT", "0")
    ) not in (1, 8):
        raise ValueError("Require layer 0 and a fixed HIP split")
    r, z, a, b, c = FrozenSeam.apply(block, "attn", x, pre)
    o = block.attn(z, shared)
    return FrozenSeam.apply(block, "ffn", r, a, o, b, c)


class NativePost(torch.autograd.Function):
    """Apply the inference post exactly. Differentiate the same weighted sum."""

    @staticmethod
    def forward(ctx, x, r, p, c):
        from atom.model_ops.deepseek_v41.mhc import expand_residual

        ctx.save_for_backward(x, r, p, c)
        return expand_residual(
            x.contiguous(), r.contiguous(), p.contiguous(), c.contiguous()
        )

    @staticmethod
    def backward(ctx, dy):
        x, r, p, c = ctx.saved_tensors
        g = dy.float()
        dx = (g * p.unsqueeze(-1)).sum(-2)
        # Keep the reference reduction order in the four-stream expression.
        dr, dc = [], []
        for a, b, h in zip(r.split(512, 1), c.split(512, 1), g.split(512, 1)):
            dr.append((b.unsqueeze(-1) * h.unsqueeze(-3)).sum(-2))
            dc.append((a.float().unsqueeze(-2) * h.unsqueeze(-3)).sum(-1))
        dr = torch.cat(dr, 1)
        dp = (g * x.float().unsqueeze(-2)).sum(-1)
        dc = torch.cat(dc, 1)
        return dx.to(x), dr.to(r), dp.to(p), dc.to(c)


def forward(block, x, pre, shared, routes):
    r, z, a, b, c = front(block, x, pre, shared)
    v = block._ffn(z, routes)
    if os.getenv("KL_L0_POST") == "1":
        return NativePost.apply(v, r, b, c), a
    return block._post(v, r, b, c), a
