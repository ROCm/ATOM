# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Independent, two-source BF16 sparse attention for CSA2."""

# import order kept as in the measured runs (I001)
import hashlib  # noqa: I001
import torch
from atom.model_ops.v4_kernels.paged_2src import sparse_attn_v4_paged_2src
import os as _os

C1 = _os.environ.get("KL_C1", "1") == "1"
_C1_PRIO = int(_os.environ.get("KL_C1_PRIO", "0"))
_C1_DEFER = _os.environ.get("KL_C1_DEFER", "0") == "1"
_C1_SA_SHA = "65a22d85d1f76f1bb537bb64bb9074f23ffa6485e54b53f736097964b9c13911"
# fwd: prepared in a recompute, launched: side launches, late: deferred ones first launched by their backward,
# bwd: backwards served, pending: deferred, not yet launched; side: one stream per device; sa: checked kernel module
_C1_STATE = {
    "fwd": 0,
    "launched": 0,
    "late": 0,
    "bwd": 0,
    "pending": [],
    "side": {},
    "sa": None,
}


class _C1Cuda:
    """KL_C1 side-stream primitives (a CPU test can swap this object for a recording fake)."""

    @staticmethod
    def usable(q):
        return q.is_cuda

    @staticmethod
    def current(dev):
        return torch.cuda.current_stream(dev)

    @staticmethod
    def side(dev):
        s = _C1_STATE["side"].get(dev)
        if s is None:
            s = _C1_STATE["side"][dev] = torch.cuda.Stream(
                device=dev, priority=_C1_PRIO
            )
        return s

    @staticmethod
    def on(stream):
        return torch.cuda.stream(stream)

    @staticmethod
    def event():
        return torch.cuda.Event()

    @staticmethod
    def keep(x, stream):
        x.record_stream(stream)


_C1_IO = _C1Cuda


def _c1_sa():
    """The training kernel module Dual.backward imports, checked once against the file C1 was written for."""
    m = _C1_STATE["sa"]
    if m is None:
        from atomrl.models.deepseek_v41.kernels import sparse_attention as m

        with open(m.__file__, "rb") as f:
            h = hashlib.sha256(f.read()).hexdigest()
        if h != _C1_SA_SHA or m.BACKWARD != "sorted":
            raise RuntimeError(
                f"KL_C1: {m.__file__} sha {h} / BACKWARD {m.BACKWARD} is not the kernel C1 was written for"
            )
        _C1_STATE["sa"] = m
        print("C37_C1_READY", m.__file__, h[:16], "prio", _C1_PRIO, flush=True)
    return m


def _c1_forward(q, w, c, l, i, s, scale):
    """C1: Dual.backward's inner _SparseAttention.forward, prepared on the current stream and run on a side stream."""
    sa = _c1_sa()
    indices = torch.cat((torch.where(i >= 0, i + w.size(1), i), l), -1).contiguous()
    u, kvcat = q.detach(), torch.cat([w.detach(), c.detach()], 1)
    sa._check(u, kvcat, s, indices)
    qc, kv = u.contiguous(), kvcat.contiguous()
    sink = s.detach().float().contiguous()
    idx = indices.to(torch.int32).contiguous()
    b, n, h, _d = qc.shape
    out = torch.empty_like(qc)
    lse = torch.empty(b * n, h, device=qc.device, dtype=torch.float32)
    pre = [qc, kv, sink, idx, out, lse, None, float(scale)]
    _C1_STATE["fwd"] += 1
    if _C1_DEFER:
        _C1_STATE["pending"].append(pre)
    else:
        _c1_launch(pre, scale)
    return pre


def _c1_launch(pre, scale):
    """The kernel launch of sparse_attention._forward on the side stream, after everything queued on the current stream."""
    sa = _C1_STATE["sa"]
    qc, kv, sink, idx, out, lse = pre[:6]
    b, n, h, d = qc.shape
    side = _C1_IO.side(qc.device)
    side.wait_stream(_C1_IO.current(qc.device))
    block_h, block_t, warps, waves = sa.FORWARD_CONFIG
    with _C1_IO.on(side):
        sa._forward_kernel[(b * n, -(-h // block_h))](
            qc,
            kv,
            idx,
            sink,
            out,
            lse,
            n,
            kv.shape[1],
            idx.shape[-1],
            h,
            d,
            float(scale),
            BLOCK_H=block_h,
            BLOCK_T=block_t,
            num_warps=warps,
            waves_per_eu=waves,
        )
    done = _C1_IO.event()
    done.record(side)
    for x in (qc, kv, sink, idx, out, lse):
        _C1_IO.keep(x, side)
    pre[6] = (done, float(scale))
    _C1_STATE["launched"] += 1


def c1_flush():
    """KL_C1_DEFER: launch every prepared, not yet launched C1 kernel now. The overlay calls this at the entry of
    ep_packed.route8, so in a recompute the side kernel starts where the FFN's expert exchange begins.
    """
    p = _C1_STATE["pending"]
    while p:
        pre = p.pop(0)
        _c1_launch(pre, pre[7])


def _c1_unpend(pre):
    p = _C1_STATE["pending"]
    for j, x in enumerate(p):
        if x is pre:
            del p[j]
            return True
    return False


def _c1_backward(ctx, pre, dy):
    sa = _c1_sa()
    _q, w, c, _l, _i, s = ctx.saved_tensors
    if (
        pre[6] is None
    ):  # deferred and never flushed: launch it now (then it runs serially, as in the original)
        _c1_unpend(pre)
        _c1_launch(pre, pre[7])
        _C1_STATE["late"] += 1
    qc, kv, sink, idx, out, lse = pre[:6]
    done = pre[6][0]
    _C1_IO.current(dy.device).wait_event(done)
    dq, dkv, dsink = sa._backward(
        qc, kv, sink, idx, out, lse, dy.contiguous(), ctx.scale
    )
    g = dkv.to(kv.dtype)
    t = w.size(1)
    _C1_STATE["bwd"] += 1
    return (
        dq,
        g.narrow(1, 0, t),
        g.narrow(1, t, c.size(1)),
        None,
        None,
        dsink.to(s.dtype),
        None,
    )


def csr(indices, rows):
    b, t, _ = indices.shape
    mask = indices >= 0
    offsets = (
        torch.arange(b, device=indices.device, dtype=torch.int32).view(b, 1, 1) * rows
    )
    ix = (indices + offsets)[mask].int().contiguous()
    ptr = torch.zeros(b * t + 1, device=indices.device, dtype=torch.int32)
    ptr[1:] = mask.reshape(b * t, -1).sum(1).cumsum(0)
    return ix, ptr


class Dual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, win, comp, local, selected, sink, scale):
        b, t, h, d = q.shape
        assert (h, d) == (64, 512) and win.shape == (b, t, d) and comp.shape[0] == b
        ci, cp = csr(selected, comp.size(1))
        wi, wp = csr(local, t)
        comp_flat = comp.contiguous().view(-1, d)
        win_flat = win.contiguous().view(-1, d)
        result = []
        for a, s in zip(q.chunk(4, 2), sink.chunk(4)):
            z = a.reshape(b * t, 16, d).contiguous()
            result.append(
                sparse_attn_v4_paged_2src(
                    z,
                    comp_flat,
                    ci,
                    cp,
                    win_flat,
                    wi,
                    wp,
                    s.float().contiguous(),
                    scale,
                )
            )
        ctx.save_for_backward(q, win, comp, local, selected, sink)
        ctx.scale = scale
        ctx.c1 = None
        if C1 and q.requires_grad and _C1_IO.usable(q):
            ctx.c1 = _c1_forward(q, win, comp, local, selected, sink, scale)
        return torch.cat(result, 1).view_as(q)

    @staticmethod
    def backward(ctx, dy):
        pre = getattr(ctx, "c1", None)
        if pre is not None:
            ctx.c1 = None
            return _c1_backward(ctx, pre, dy)
        from atomrl.models.deepseek_v41.kernels.sparse_attention import sparse_attention

        q, w, c, l, i, s = ctx.saved_tensors
        # The same two sources, in prefix-then-window order, in the training kernel.
        indices = torch.cat((torch.where(i >= 0, i + w.size(1), i), l), -1).contiguous()
        with torch.enable_grad():
            u, v, x, z = (a.detach().requires_grad_() for a in (q, w, c, s))
            out = sparse_attention(u, torch.cat([v, x], 1), z, indices, ctx.scale)
            a, b, d, e = torch.autograd.grad(out, (u, v, x, z), dy)
        return a, b, d, None, None, e, None
