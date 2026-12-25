# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Native ATOM BF16/MXFP8 low-rank forward with a trainable VJP.
Weight gradients are for the unfused, rank-32 LoRA parameters. A packed pair
is built with cat/block_diag in the autograd graph and mapped back through it.
"""

# import order kept as in the measured runs (I001)
import torch  # noqa: I001
import triton
import os as _os

_C36 = frozenset(_os.environ.get("KL_C36", "c3,c4,c5").replace(" ", "").split(","))
C3 = "c3" in _C36
C4 = "c4" in _C36
# import order kept as in the measured runs (I001)
from atom.model_ops.lora import dequantize_mxfp8  # noqa: I001
from atom.model_ops.lora_kernels import lora_apply, _shrink_kernel, _splits, _BLOCK_K
from atom.model_ops.blockscale import native_quant_linear, quantize_fp8
from aiter.ops.triton.quant.fused_mxfp8_quant import fused_dual_rmsnorm_mxfp8_quant
from atom.model_ops.blockscale_kernels.quantization import AMAX_FLOOR_VALUE


def shrink(x, s, a):
    # Recreate the exact rounded intermediate from ATOM for dB.
    k = a.size(1)
    r = a.size(0)
    splits = _splits(k)
    xx = x.reshape(-1, k)
    ss = xx if s is None else s.view(torch.uint8).reshape(-1, k // 32)
    rows = len(xx)
    block = 16 if rows <= 64 else 64
    tmp = torch.empty((splits, rows, r), device=x.device, dtype=torch.float32)
    _shrink_kernel[(triton.cdiv(rows, block), splits)](
        xx,
        ss,
        a,
        tmp,
        rows,
        k,
        k // splits,
        xx.stride(0),
        ss.stride(0),
        MXFP8=s is not None,
        R=r,
        BLOCK_M=block,
        BLOCK_K=_BLOCK_K,
    )
    total = tmp[0]
    for i in range(1, splits):
        total = total + tmp[i]
    return total.bfloat16()


class Share:
    # KL_C36 c3: wq_b's four blocks save the same (q, s) and the same lora_A. The first of their
    # backwards computes x.float(), t, t.float() and a.float() once; the other three reuse them.
    # Same op on the same input, so the same bytes; dt/dx/da/db stay per block and autograd adds
    # da as before. Dropped after the fourth use.
    def __init__(self, n):
        self.n, self.key, self.val = n, None, None


def _shared(share, xx, ss, a, groups):
    key = (
        xx.data_ptr(),
        ss.data_ptr(),
        a.data_ptr(),
        xx._version,
        ss._version,
        a._version,
        xx.shape,
        a.shape,
        groups,
    )
    if share.val is None:
        x = (dequantize_mxfp8(xx, ss) if ss is not None else xx).reshape(-1, a.size(1))
        t = shrink(xx, ss, a)
        share.key, share.val = key, (
            t,
            x.float(),
            t.view(-1, groups, a.size(0)).float(),
            a.float(),
        )
        del x
    elif share.key != key:
        return None
    val = share.val
    share.n -= 1
    if share.n <= 0:
        share.key, share.val = None, None
    return val


class Adapter(torch.autograd.Function):
    @staticmethod
    def forward(ctx, base, x, a, b, scale, packed, groups, share=None):
        # x is a differentiable BF16 value; packed, if supplied, was freshly
        # computed by this side's preceding norm/quantizer.
        assert base.dtype == x.dtype == a.dtype == b.dtype == torch.bfloat16
        xx, ss = packed if packed is not None else (x, None)
        out = base.clone(memory_format=torch.contiguous_format)
        if not lora_apply(xx, ss, a, b, out, scale, groups):
            raise RuntimeError(
                "Activation, rank or layout unsupported by the actual ATOM kernel"
            )
        ctx.groups, ctx.scale, ctx.input_shape = groups, float(scale), x.shape
        ctx.share = share
        ctx.save_for_backward(xx, ss, a, b)
        return out

    @staticmethod
    def backward(ctx, dy):
        xx, ss, a, b = ctx.saved_tensors
        groups = ctx.groups
        if C3 and ctx.share is not None and ss is not None:
            hit = _shared(ctx.share, xx, ss, a, groups)
            if hit is not None:
                t, xf, tf, af = hit
                if C4 and ctx.scale == 1.0:
                    go = dy.reshape(-1, groups, b.size(0) // groups).float()
                else:
                    go = dy.reshape(-1, groups, b.size(0) // groups).float() * ctx.scale
                bw = b.view(groups, -1, a.size(0))
                dt = torch.einsum("mgn,gnr->mgr", go, bw.float()).reshape_as(t)
                dx = (dt @ af).reshape(ctx.input_shape)
                da = dt.T @ xf
                db = torch.einsum("mgn,mgr->gnr", go, tf).reshape_as(b)
                return (
                    dy,
                    dx.to(xx.device, torch.bfloat16),
                    da.to(a),
                    db.to(b),
                    None,
                    None,
                    None,
                    None,
                )
        x = (dequantize_mxfp8(xx, ss) if ss is not None else xx).reshape(-1, a.size(1))
        t = shrink(xx, ss, a)
        if C4 and ctx.scale == 1.0:
            # KL_C36 c4: x*1.0 == x bit for bit (incl. -0, inf); skips one fp32 [N, out] pass.
            go = dy.reshape(-1, groups, b.size(0) // groups).float()
        else:
            go = dy.reshape(-1, groups, b.size(0) // groups).float() * ctx.scale
        bw = b.view(groups, -1, a.size(0))
        dt = torch.einsum("mgn,gnr->mgr", go, bw.float()).reshape_as(t)
        dx = (dt @ a.float()).reshape(ctx.input_shape)
        da = dt.T @ x.float()
        db = torch.einsum(
            "mgn,mgr->gnr", go, t.view(-1, groups, a.size(0)).float()
        ).reshape_as(b)
        return (
            dy,
            dx.to(xx.device, torch.bfloat16),
            da.to(a),
            db.to(b),
            None,
            None,
            None,
            *((None,) if ctx.share is not None else ()),
        )


class FrozenLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, packed, real):
        assert not real.requires_grad
        ctx.save_for_backward(real)
        a, s = packed if packed is not None else (x, None)
        return native_quant_linear(
            a,
            w[0],
            w[1],
            x_scale=s,
            weight_group_rows=32,
            weight_preshuffled=True,
            dtype=torch.bfloat16,
        )

    @staticmethod
    def backward(ctx, g):
        (w,) = ctx.saved_tensors
        return g @ w, None, None, None


class DualNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, qn, kn):
        x, y = z.split((1280, 512), -1)
        q, s, k = fused_dual_rmsnorm_mxfp8_quant(
            x,
            y,
            qn.weight,
            kn.weight,
            qn.eps,
            eps_k=kn.eps,
            amax_floor=AMAX_FLOOR_VALUE,
        )
        ctx.qn, ctx.kn = qn, kn
        ctx.save_for_backward(z)
        ctx.mark_non_differentiable(q, s)
        return dequantize_mxfp8(q, s), k, q, s

    @staticmethod
    def backward(ctx, du, dv, *unused):
        (z,) = ctx.saved_tensors
        with torch.enable_grad():
            raw = z.detach().requires_grad_()
            u, v = raw.split((1280, 512), -1)
            (dz,) = torch.autograd.grad((ctx.qn(u), ctx.kn(v)), raw, (du, dv))
        return dz, None, None


def packed_adapt(x, base, real, packed, aa, bb, share=None):
    v = FrozenLinear.apply(x, base, packed, real)
    return Adapter.apply(
        v,
        x,
        aa.contiguous(),
        bb.contiguous(),
        1.0,
        packed,
        1,
        *(() if share is None else (share,)),
    )


def qkv(m, x, base):
    w, mats = base
    left, right = m.wq_a.lora, m.wkv.lora
    both_a = torch.cat((left.lora_A.weight, right.lora_A.weight))
    both_b = torch.block_diag(left.lora_B.weight, right.lora_B.weight)
    z = packed_adapt(
        x, w, torch.cat([m.wq_a.weight, m.wkv.weight]), quantize_fp8(x), both_a, both_b
    )
    qr, k, q, s = DualNorm.apply(z, m.q_norm, m.kv_norm)
    module = m.wq_b
    share = Share(4) if C3 else None
    y = torch.cat(
        [
            packed_adapt(qr, wb, real, (q, s), module.lora.lora_A.weight, b, share)
            for wb, real, b in zip(
                mats, module.weight.chunk(4), module.lora.lora_B.weight.chunk(4)
            )
        ],
        1,
    )
    return z, y, k
