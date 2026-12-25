# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Block 0 RoPE, sliding KV and sparse attention. Distinct from the livea run.
All ROCm kernels use the same BF16 paths as the ATOM TP4 implementation.
"""

# import order kept as in the measured runs (I001)
import torch  # noqa: I001
import os as _os

_C36 = frozenset(_os.environ.get("KL_C36", "c3,c4,c5").replace(" ", "").split(","))
C5 = "c5" in _C36
from atom.model_ops.deepseek_v41.rope_window import rope_quant_window
from atom.model_ops.deepseek_v41.rotary import RotaryEmbedding
from atom.model_ops.v4_kernels.paged_2src import sparse_attn_v4_paged_2src


def rope_table(rope_dim, base, length, device):
    with torch.device(device):
        return RotaryEmbedding(rope_dim, length, base=base)


def rotate_vjp(d, cos, sin):
    # Adjoint of interleaved rotation. STE for KV's MXFP8 rounding.
    c = cos[: d.shape[1]].float()
    s = sin[: d.shape[1]].float()
    if d.ndim == 4:
        c, s = c[:, None, :], s[:, None, :]
    n = c.size(-1) * 2
    u, v = d[..., -n:].float().unflatten(-1, (-1, 2)).unbind(-1)
    result = torch.stack((u * c + v * s, v * c - u * s), -1).flatten(-2)
    return torch.cat((d[..., :-n], result.to(d.dtype)), -1)


def rotate_vjp_(d, cos, sin):
    # KL_C36 c5: the values of rotate_vjp, written into d's last 64 columns instead of a full cat
    # copy. Only for a contiguous d (then the result has the cat's shape and strides); the caller
    # must own d (no other reader after this call, checked at every call site).
    if not d.is_contiguous():
        return rotate_vjp(d, cos, sin)
    c = cos[: d.shape[1]].float()
    s = sin[: d.shape[1]].float()
    if d.ndim == 4:
        c, s = c[:, None, :], s[:, None, :]
    n = c.size(-1) * 2
    u, v = d[..., -n:].float().unflatten(-1, (-1, 2)).unbind(-1)
    result = torch.stack((u * c + v * s, v * c - u * s), -1).flatten(-2)
    d[..., -n:] = result.to(d.dtype)
    return d


class Window(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, cos, sin):
        b, t, h, d = q.shape
        assert k.shape == (b, t, d) and cos.shape[0] >= t and h % 4 == 0
        ctx.save_for_backward(cos, sin)
        idx = torch.arange(t, dtype=torch.int64, device=q.device).repeat(b)
        kv = k.contiguous().view(b * t, d)
        full = torch.empty_like(kv)
        parts = []
        for j, x in enumerate(q.chunk(4, dim=2)):
            z = x.reshape(b * t, h // 4, d).clone(memory_format=torch.contiguous_format)
            rope_quant_window(
                z,
                kv if j == 0 else None,
                cos,
                sin,
                idx,
                rope_dim=cos.shape[1] * 2,
                qat=full if j == 0 else None,
            )
            parts.append(z)
        return torch.cat(parts, 1).view_as(q), full.view_as(k)

    @staticmethod
    def backward(ctx, dq, dk):
        c, s = ctx.saved_tensors
        if C5:
            return rotate_vjp_(dq, c, s), rotate_vjp_(dk, c, s), None, None
        return rotate_vjp(dq, c, s), rotate_vjp(dk, c, s), None, None


class Attend(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, kv, indices, sink, scale):
        b, t, h, d = q.shape
        assert h == 64 and d == 512 and kv.shape == (b, t, d)
        assert indices.shape[:2] == (b, t)
        valid = indices >= 0
        ptr = torch.zeros(b * t + 1, device=q.device, dtype=torch.int32)
        ptr[1:] = valid.reshape(b * t, -1).sum(-1).cumsum(0)
        idx = (indices + (torch.arange(b, device=q.device) * t)[:, None, None])[
            valid
        ].to(torch.int32)
        kvflat = kv.reshape(-1, d).contiguous()
        empty = torch.zeros_like(ptr)
        outs = []
        # In DSv4.1 a window-only layer uses the second source for the
        # sliding cache, including during decode.
        for qt, st in zip(q.chunk(4, 2), sink.chunk(4)):
            z = qt.reshape(b * t, h // 4, d).contiguous()
            outs.append(
                sparse_attn_v4_paged_2src(
                    z,
                    kvflat[:1],
                    idx[:0],
                    empty,
                    kvflat,
                    idx,
                    ptr,
                    st.float().contiguous(),
                    scale,
                )
            )
        ctx.save_for_backward(q, kv, indices, sink)
        ctx.scale = scale
        return torch.cat(outs, 1).view_as(q)

    @staticmethod
    def backward(ctx, g):
        # Recompute the differentiable sparse attention over the same rows.
        from atomrl.models.deepseek_v41.kernels.sparse_attention import sparse_attention

        q, k, indices, sink = ctx.saved_tensors
        with torch.enable_grad():
            x, y, z = (v.detach().requires_grad_(True) for v in (q, k, sink))
            out = sparse_attention(x, y, z, indices, ctx.scale)
            a, b, c = torch.autograd.grad(out, (x, y, z), g)
        return a, b, None, c, None


def window_attention(attn, q, k, indices):
    if attn.spec.original_layer not in (0, 1) or attn.ratio:
        raise ValueError("Only block 0 with no compressed KV")
    dim, orig, base, *_ = attn._rope
    if orig:
        raise ValueError("Window layer cannot have YaRN")
    if not hasattr(attn, "_kl_rope"):
        attn._kl_rope = rope_table(dim, base, 4096, q.device)
    table = attn._kl_rope
    q, k = Window.apply(q, k, table.cos_cache, table.sin_cache)
    return Attend.apply(q, k, indices, attn.attn_sink, attn.softmax_scale)
