# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DeepSeek-V4.1's hyper-connections (mHC) as fused Triton kernels, forward and backward.

`hc_mix_pre(x, pre_mix, fn, scale, base, norm_eps, hc_eps, sinkhorn_iters)` returns
`(Block.hc_pre(x, pre_mix), *Block.hc_mixes(x, fn, scale, base))`: x [B, S, hc, D] the residual
stream, pre_mix [B, S, hc] fp32 the pre-mix the side before computed; out [B, S, D] in x's dtype,
then pre and post [B, S, hc] and the doubly stochastic comb [B, S, hc, hc], fp32.
`hc_post(x, residual, post, comb)` is `Block.hc_post`: [B, S, hc, D] in x's dtype.

hc_mix_pre, forward: a program per block of positions streams x once for the hc_pre sum, the
RMS and the [mix, hc * D] projection (an fp32 dot), then a small kernel splits the mixes and runs
the Sinkhorn iterations. Backward: the small kernel runs the iterations backward, recomputing
each one's input from the softmax rather than keeping all of them, and a streaming kernel
writes dx and d(pre_mix). The parameters' gradients, when they are wanted (they are frozen under
LoRA), are reductions over the positions done in torch.

hc_post: a program per position, forward and backward.

AITER has no kernel for this backward. Its DSv4 mHC is another function: `mhc_pre_dsv4` collapses the copies with the pre-mix of the
same residual, where V4.1 collapses with the one the sublayer before computed, and its backward and
that of `mhc_post_dsv4` recompute in torch. Its V4.1 seam (`mega_mhc`) is forward only.

Every sum runs in fp32 in the reference's order where it has one (hc_pre over the copies,
hc_post over the residual copies); outputs in x's dtype are rounded once.
"""

import torch
import triton
import triton.language as tl

HC = 4
MIX_PAD = 32  # (2 + hc) * hc = 24 mixes, padded for the dot
# Launch configurations, the fastest of a sweep on MI355X at the trainer's shape (x [4, 2309, 4,
# 5120]). (positions a program, columns a step, splits of D,
# num_warps): D is split so that enough programs run to hide the loads' latency, their partial
# sums added in a fixed order.
MIX_PRE_FWD_CONFIG = (32, 64, 5, 2)
MIX_PRE_BWD_CONFIG = (32, 64, 5, 2)
SPLIT_CONFIG = (16, 4)
POST_CONFIG = (512, 1)  # (columns a step, num_warps); a program per position


@triton.jit
def _mix_pre_fwd_kernel(
    x_ptr,  # [N, HC, D]
    pre_ptr,  # [N, HC] fp32
    fn_ptr,  # [MIX, HC * D] fp32
    out_ptr,  # [N, D]
    part_ptr,  # [SPLIT, N, MIX] fp32: this split's x . fn
    sq_ptr,  # [SPLIT, N] fp32: this split's sum of x^2
    N,
    D: tl.constexpr,
    HC: tl.constexpr,
    MIX: tl.constexpr,
    MIX_PAD: tl.constexpr,
    BM: tl.constexpr,
    BD: tl.constexpr,
    SPLIT: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    split = tl.program_id(1)
    rmask = rows < N
    cols = tl.arange(0, BD)
    m = tl.arange(0, MIX_PAD)
    mmask = m < MIX
    K: tl.constexpr = HC * D
    SPAN: tl.constexpr = D // SPLIT
    acc = tl.zeros([BM, MIX_PAD], tl.float32)
    sq = tl.zeros([BM], tl.float32)
    for d0 in range(split * SPAN, (split + 1) * SPAN, BD):
        out = tl.zeros([BM, BD], tl.float32)
        for h in tl.static_range(HC):
            k = h * D + d0 + cols
            xt = tl.load(
                x_ptr + rows[:, None] * K + k[None, :], mask=rmask[:, None], other=0.0
            ).to(tl.float32)
            sq += tl.sum(xt * xt, axis=1)
            w = tl.load(
                fn_ptr + m[None, :] * K + k[:, None], mask=mmask[None, :], other=0.0
            )
            acc += tl.dot(xt, w, input_precision="ieee")
            p = tl.load(pre_ptr + rows * HC + h, mask=rmask, other=0.0)
            out += p[:, None] * xt
        tl.store(
            out_ptr + rows[:, None] * D + d0 + cols[None, :],
            out.to(out_ptr.dtype.element_ty),
            mask=rmask[:, None],
        )
    tl.store(
        part_ptr + (split * N + rows[:, None]) * MIX + m[None, :],
        acc,
        mask=rmask[:, None] & mmask[None, :],
    )
    tl.store(sq_ptr + split * N + rows, sq, mask=rmask)


@triton.jit
def _mix_offsets(rows, HC: tl.constexpr):
    """Each block of positions' pre, post and comb columns of a [.., MIX] row: [BM, HC] twice and
    [BM, HC, HC], with the masks to load them."""
    c = tl.arange(0, HC)
    ij = c[None, :, None] * HC + c[None, None, :]
    return c[None, :], HC + c[None, :], 2 * HC + ij


@triton.jit
def _load_mixes(ptr, rows, rmask, MIX: tl.constexpr, HC: tl.constexpr):
    o_pre, o_post, o_comb = _mix_offsets(rows, HC)
    m_pre = tl.load(ptr + rows[:, None] * MIX + o_pre, mask=rmask[:, None], other=0.0)
    m_post = tl.load(ptr + rows[:, None] * MIX + o_post, mask=rmask[:, None], other=0.0)
    m_comb = tl.load(
        ptr + rows[:, None, None] * MIX + o_comb, mask=rmask[:, None, None], other=0.0
    )
    return m_pre, m_post, m_comb


@triton.jit
def _logits(m_pre, m_post, m_comb, scale_ptr, base_ptr, HC: tl.constexpr):
    """The pre, post and comb logits from the mixes: [BM, HC], [BM, HC], [BM, HC, HC]."""
    c = tl.arange(0, HC)
    i = c[None, :, None]
    j = c[None, None, :]
    s_pre = tl.load(scale_ptr)
    s_post = tl.load(scale_ptr + 1)
    s_comb = tl.load(scale_ptr + 2)
    z_pre = m_pre * s_pre + tl.load(base_ptr + c)[None, :]
    z_post = m_post * s_post + tl.load(base_ptr + HC + c)[None, :]
    z_comb = m_comb * s_comb + tl.load(base_ptr + 2 * HC + i * HC + j)
    return z_pre, z_post, z_comb, s_pre, s_post, s_comb


@triton.jit
def _softmax_rows(z):
    z = z - tl.max(z, axis=2)[:, :, None]
    e = tl.exp(z)
    return e / tl.sum(e, axis=2)[:, :, None]


@triton.jit
def _split_fwd_kernel(
    part_ptr,  # [SPLIT, N, MIX] fp32
    sq_ptr,  # [SPLIT, N] fp32
    mix_ptr,  # [N, MIX] fp32: the mixes, written
    rs_ptr,  # [N] fp32: 1 / RMS, written
    scale_ptr,  # [3] fp32
    base_ptr,  # [MIX] fp32
    pre_ptr,  # [N, HC] fp32
    post_ptr,  # [N, HC] fp32
    comb_ptr,  # [N, HC, HC] fp32
    N,
    norm_eps,
    eps,
    iters,
    K: tl.constexpr,
    MIX: tl.constexpr,
    HC: tl.constexpr,
    BM: tl.constexpr,
    SPLIT: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    rmask = rows < N
    m_pre = tl.zeros([BM, HC], tl.float32)
    m_post = tl.zeros([BM, HC], tl.float32)
    m_comb = tl.zeros([BM, HC, HC], tl.float32)
    sq = tl.zeros([BM], tl.float32)
    for split in tl.static_range(SPLIT):
        p_pre, p_post, p_comb = _load_mixes(
            part_ptr + split * N * MIX, rows, rmask, MIX, HC
        )
        m_pre += p_pre
        m_post += p_post
        m_comb += p_comb
        sq += tl.load(sq_ptr + split * N + rows, mask=rmask, other=0.0)
    rs = tl.rsqrt(sq / K + norm_eps)
    m_pre = m_pre * rs[:, None]
    m_post = m_post * rs[:, None]
    m_comb = m_comb * rs[:, None, None]
    o_pre, o_post, o_comb = _mix_offsets(rows, HC)
    tl.store(mix_ptr + rows[:, None] * MIX + o_pre, m_pre, mask=rmask[:, None])
    tl.store(mix_ptr + rows[:, None] * MIX + o_post, m_post, mask=rmask[:, None])
    tl.store(
        mix_ptr + rows[:, None, None] * MIX + o_comb, m_comb, mask=rmask[:, None, None]
    )
    tl.store(rs_ptr + rows, rs, mask=rmask)
    z_pre, z_post, z_comb, _, _, _ = _logits(
        m_pre, m_post, m_comb, scale_ptr, base_ptr, HC
    )
    c = tl.arange(0, HC)
    tl.store(
        pre_ptr + rows[:, None] * HC + c[None, :],
        tl.sigmoid(z_pre) + eps,
        mask=rmask[:, None],
    )
    tl.store(
        post_ptr + rows[:, None] * HC + c[None, :],
        2 * tl.sigmoid(z_post),
        mask=rmask[:, None],
    )
    comb = _softmax_rows(z_comb) + eps
    comb = comb / (tl.sum(comb, axis=1)[:, None, :] + eps)
    for _ in range(iters - 1):
        comb = comb / (tl.sum(comb, axis=2)[:, :, None] + eps)
        comb = comb / (tl.sum(comb, axis=1)[:, None, :] + eps)
    ij = c[None, :, None] * HC + c[None, None, :]
    tl.store(
        comb_ptr + rows[:, None, None] * HC * HC + ij, comb, mask=rmask[:, None, None]
    )


@triton.jit
def _split_bwd_kernel(
    mix_ptr,  # [N, MIX] fp32
    scale_ptr,  # [3] fp32
    base_ptr,  # [MIX] fp32
    dpre_ptr,  # [N, HC] fp32
    dpost_ptr,  # [N, HC] fp32
    dcomb_ptr,  # [N, HC, HC] fp32
    dmix_ptr,  # [N, MIX] fp32: the gradient of the mixes
    dz_ptr,  # [N, MIX] fp32: of the logits, for the parameters' gradients
    N,
    eps,
    iters,
    MIX: tl.constexpr,
    HC: tl.constexpr,
    BM: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    rmask = rows < N
    m_pre, m_post, m_comb = _load_mixes(mix_ptr, rows, rmask, MIX, HC)
    z_pre, z_post, z_comb, s_pre, s_post, s_comb = _logits(
        m_pre, m_post, m_comb, scale_ptr, base_ptr, HC
    )
    c = tl.arange(0, HC)
    ij = c[None, :, None] * HC + c[None, None, :]
    sg = tl.sigmoid(z_pre)
    dz_pre = (
        tl.load(
            dpre_ptr + rows[:, None] * HC + c[None, :], mask=rmask[:, None], other=0.0
        )
        * sg
        * (1 - sg)
    )
    sg = tl.sigmoid(z_post)
    dz_post = (
        tl.load(
            dpost_ptr + rows[:, None] * HC + c[None, :], mask=rmask[:, None], other=0.0
        )
        * 2
        * sg
        * (1 - sg)
    )
    soft = _softmax_rows(z_comb)
    start = soft + eps
    grad = tl.load(
        dcomb_ptr + rows[:, None, None] * HC * HC + ij,
        mask=rmask[:, None, None],
        other=0.0,
    )
    # The forward's normalizations: step 0 over the columns, then rows and columns in turn.
    for back in range(2 * iters - 1):
        k = 2 * iters - 2 - back
        comb = start
        for t in range(k):
            if t % 2 == 0:
                comb = comb / (tl.sum(comb, axis=1)[:, None, :] + eps)
            else:
                comb = comb / (tl.sum(comb, axis=2)[:, :, None] + eps)
        if k % 2 == 0:
            col = tl.sum(comb, axis=1)[:, None, :] + eps
            grad = grad / col - tl.sum(grad * comb, axis=1)[:, None, :] / (col * col)
        else:
            row = tl.sum(comb, axis=2)[:, :, None] + eps
            grad = grad / row - tl.sum(grad * comb, axis=2)[:, :, None] / (row * row)
    dz_comb = soft * (grad - tl.sum(grad * soft, axis=2)[:, :, None])
    base = rows[:, None] * MIX + c[None, :]
    tl.store(dz_ptr + base, dz_pre, mask=rmask[:, None])
    tl.store(dz_ptr + base + HC, dz_post, mask=rmask[:, None])
    tl.store(
        dz_ptr + rows[:, None, None] * MIX + 2 * HC + ij,
        dz_comb,
        mask=rmask[:, None, None],
    )
    tl.store(dmix_ptr + base, dz_pre * s_pre, mask=rmask[:, None])
    tl.store(dmix_ptr + base + HC, dz_post * s_post, mask=rmask[:, None])
    tl.store(
        dmix_ptr + rows[:, None, None] * MIX + 2 * HC + ij,
        dz_comb * s_comb,
        mask=rmask[:, None, None],
    )


@triton.jit
def _mix_pre_bwd_kernel(
    x_ptr,  # [N, HC, D]
    pre_ptr,  # [N, HC] fp32: the pre_mix hc_pre took
    fn_ptr,  # [MIX, HC * D] fp32
    mix_ptr,  # [N, MIX] fp32
    rs_ptr,  # [N] fp32
    dmix_ptr,  # [N, MIX] fp32
    dout_ptr,  # [N, D]
    dx_ptr,  # [N, HC, D]
    dpre_ptr,  # [SPLIT, N, HC] fp32: this split's d(pre_mix)
    N,
    D: tl.constexpr,
    HC: tl.constexpr,
    MIX: tl.constexpr,
    MIX_PAD: tl.constexpr,
    BM: tl.constexpr,
    BD: tl.constexpr,
    SPLIT: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    split = tl.program_id(1)
    SPAN: tl.constexpr = D // SPLIT
    rmask = rows < N
    cols = tl.arange(0, BD)
    m = tl.arange(0, MIX_PAD)
    mmask = m < MIX
    c = tl.arange(0, HC)
    K: tl.constexpr = HC * D
    tile = rmask[:, None] & mmask[None, :]
    dmix = tl.load(dmix_ptr + rows[:, None] * MIX + m[None, :], mask=tile, other=0.0)
    mix = tl.load(mix_ptr + rows[:, None] * MIX + m[None, :], mask=tile, other=0.0)
    rs = tl.load(rs_ptr + rows, mask=rmask, other=0.0)
    # mixes = (x . fn) * rs with rs = (mean(x^2) + eps)^-1/2: through rs, d(x) gets
    # -rs^3 / K * sum(dmix * x . fn) * x = -rs^2 / K * sum(dmix * mixes) * x.
    coef = rs * rs / K * tl.sum(dmix * mix, axis=1)
    dlin = dmix * rs[:, None]
    dpre = tl.zeros([BM, HC], tl.float32)
    for d0 in range(split * SPAN, (split + 1) * SPAN, BD):
        dout = tl.load(
            dout_ptr + rows[:, None] * D + d0 + cols[None, :],
            mask=rmask[:, None],
            other=0.0,
        ).to(tl.float32)
        for h in tl.static_range(HC):
            k = h * D + d0 + cols
            xt = tl.load(
                x_ptr + rows[:, None] * K + k[None, :], mask=rmask[:, None], other=0.0
            ).to(tl.float32)
            w = tl.load(
                fn_ptr + m[:, None] * K + k[None, :], mask=mmask[:, None], other=0.0
            )
            p = tl.load(pre_ptr + rows * HC + h, mask=rmask, other=0.0)
            dx = (
                tl.dot(dlin, w, input_precision="ieee")
                - coef[:, None] * xt
                + p[:, None] * dout
            )
            tl.store(
                dx_ptr + rows[:, None] * K + k[None, :],
                dx.to(dx_ptr.dtype.element_ty),
                mask=rmask[:, None],
            )
            dpre += tl.where(c[None, :] == h, tl.sum(dout * xt, axis=1)[:, None], 0.0)
    tl.store(
        dpre_ptr + (split * N + rows[:, None]) * HC + c[None, :],
        dpre,
        mask=rmask[:, None],
    )


@triton.jit
def _post_fwd_kernel(
    x_ptr,  # [N, D]
    res_ptr,  # [N, HC, D]
    post_ptr,  # [N, HC] fp32
    comb_ptr,  # [N, HC, HC] fp32
    y_ptr,  # [N, HC, D]
    D: tl.constexpr,
    HC: tl.constexpr,
    BD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, HC)
    cols = tl.arange(0, BD)
    post = tl.load(post_ptr + row * HC + c)
    for d0 in range(0, D, BD):
        xt = tl.load(x_ptr + row * D + d0 + cols).to(tl.float32)
        mixed = tl.zeros([HC, BD], tl.float32)
        for i in tl.static_range(HC):
            ri = tl.load(res_ptr + (row * HC + i) * D + d0 + cols).to(tl.float32)
            mixed += tl.load(comb_ptr + (row * HC + i) * HC + c)[:, None] * ri[None, :]
        y = post[:, None] * xt[None, :] + mixed
        tl.store(
            y_ptr + (row * HC + c[:, None]) * D + d0 + cols[None, :],
            y.to(y_ptr.dtype.element_ty),
        )


@triton.jit
def _post_bwd_kernel(
    x_ptr,  # [N, D]
    res_ptr,  # [N, HC, D]
    post_ptr,  # [N, HC] fp32
    comb_ptr,  # [N, HC, HC] fp32
    dy_ptr,  # [N, HC, D]
    dx_ptr,  # [N, D]
    dres_ptr,  # [N, HC, D]
    dpost_ptr,  # [N, HC] fp32
    dcomb_ptr,  # [N, HC, HC] fp32
    D: tl.constexpr,
    HC: tl.constexpr,
    BD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, HC)
    cols = tl.arange(0, BD)
    post = tl.load(post_ptr + row * HC + c)
    dpost = tl.zeros([HC], tl.float32)
    dcomb = tl.zeros([HC, HC], tl.float32)
    for d0 in range(0, D, BD):
        dy = tl.load(dy_ptr + (row * HC + c[:, None]) * D + d0 + cols[None, :]).to(
            tl.float32
        )
        xt = tl.load(x_ptr + row * D + d0 + cols).to(tl.float32)
        tl.store(
            dx_ptr + row * D + d0 + cols,
            tl.sum(post[:, None] * dy, axis=0).to(dx_ptr.dtype.element_ty),
        )
        dpost += tl.sum(dy * xt[None, :], axis=1)
        for i in tl.static_range(HC):
            comb_i = tl.load(comb_ptr + (row * HC + i) * HC + c)
            dres_i = tl.sum(comb_i[:, None] * dy, axis=0)
            tl.store(
                dres_ptr + (row * HC + i) * D + d0 + cols,
                dres_i.to(dres_ptr.dtype.element_ty),
            )
            ri = tl.load(res_ptr + (row * HC + i) * D + d0 + cols).to(tl.float32)
            dcomb += tl.where(
                c[:, None] == i, tl.sum(dy * ri[None, :], axis=1)[None, :], 0.0
            )
    tl.store(dpost_ptr + row * HC + c, dpost)
    tl.store(dcomb_ptr + row * HC * HC + c[:, None] * HC + c[None, :], dcomb)


def _splits(d, bd, splits):
    """The most splits of D up to `splits` that each take a whole number of `bd` columns."""
    for n in range(splits, 0, -1):
        if d % (bd * n) == 0:
            return n
    raise ValueError(f"hc_mix_pre takes D a multiple of {bd}, got {d}")


def _grad_or_zeros(grad, like):
    return torch.zeros_like(like) if grad is None else grad.float().contiguous()


class _MixPre(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, pre_mix, fn, scale, base, norm_eps, hc_eps, iters):
        b, s, hc, d = x.shape
        mix = fn.shape[0]
        if hc != HC or mix != (2 + hc) * hc or fn.shape[1] != hc * d:
            raise ValueError(
                f"hc_mix_pre takes hc {HC} and fn [{(2 + HC) * HC}, {HC} * D], got x {tuple(x.shape)}, fn {tuple(fn.shape)}"
            )
        n = b * s
        x, pre_mix = x.contiguous(), pre_mix.float().contiguous()
        fn, scale, base = (
            fn.float().contiguous(),
            scale.float().contiguous(),
            base.float().contiguous(),
        )
        out = x.new_empty(b, s, d)
        bm, bd, splits, warps = MIX_PRE_FWD_CONFIG
        splits = _splits(d, bd, splits)
        part = torch.empty(splits, n, mix, device=x.device, dtype=torch.float32)
        sq = torch.empty(splits, n, device=x.device, dtype=torch.float32)
        _mix_pre_fwd_kernel[(triton.cdiv(n, bm), splits)](
            x,
            pre_mix,
            fn,
            out,
            part,
            sq,
            n,
            D=d,
            HC=HC,
            MIX=mix,
            MIX_PAD=MIX_PAD,
            BM=bm,
            BD=bd,
            SPLIT=splits,
            num_warps=warps,
        )
        mixes = torch.empty(n, mix, device=x.device, dtype=torch.float32)
        rs = torch.empty(n, device=x.device, dtype=torch.float32)
        pre = torch.empty(b, s, hc, device=x.device, dtype=torch.float32)
        post = torch.empty_like(pre)
        comb = torch.empty(b, s, hc, hc, device=x.device, dtype=torch.float32)
        bm, warps = SPLIT_CONFIG
        _split_fwd_kernel[(triton.cdiv(n, bm),)](
            part,
            sq,
            mixes,
            rs,
            scale,
            base,
            pre,
            post,
            comb,
            n,
            norm_eps,
            hc_eps,
            iters,
            K=hc * d,
            MIX=mix,
            HC=HC,
            BM=bm,
            SPLIT=splits,
            num_warps=warps,
        )
        ctx.save_for_backward(x, pre_mix, fn, scale, base, mixes, rs)
        ctx.hc_eps, ctx.iters = hc_eps, iters
        return out, pre, post, comb

    @staticmethod
    def backward(ctx, dout, dpre, dpost, dcomb):
        x, pre_mix, fn, scale, base, mixes, rs = ctx.saved_tensors
        b, s, hc, d = x.shape
        n, mix = mixes.shape
        like = pre_mix
        dpre, dpost = _grad_or_zeros(dpre, like), _grad_or_zeros(dpost, like)
        dcomb = (
            torch.zeros(b, s, hc, hc, device=x.device)
            if dcomb is None
            else dcomb.float().contiguous()
        )
        dout = (
            torch.zeros(b, s, d, device=x.device, dtype=x.dtype)
            if dout is None
            else dout.contiguous()
        )
        dmix = torch.empty_like(mixes)
        dz = torch.empty_like(mixes)
        bm, warps = SPLIT_CONFIG
        _split_bwd_kernel[(triton.cdiv(n, bm),)](
            mixes,
            scale,
            base,
            dpre,
            dpost,
            dcomb,
            dmix,
            dz,
            n,
            ctx.hc_eps,
            ctx.iters,
            MIX=mix,
            HC=HC,
            BM=bm,
            num_warps=warps,
        )
        dx = torch.empty_like(x)
        bm, bd, splits, warps = MIX_PRE_BWD_CONFIG
        splits = _splits(d, bd, splits)
        dpre_parts = torch.empty(splits, b, s, hc, device=x.device, dtype=torch.float32)
        _mix_pre_bwd_kernel[(triton.cdiv(n, bm), splits)](
            x,
            pre_mix,
            fn,
            mixes,
            rs,
            dmix,
            dout,
            dx,
            dpre_parts,
            n,
            D=d,
            HC=HC,
            MIX=mix,
            MIX_PAD=MIX_PAD,
            BM=bm,
            BD=bd,
            SPLIT=splits,
            num_warps=warps,
        )
        dpre_mix = dpre_parts[0] if splits == 1 else dpre_parts.sum(0)
        dfn = dscale = dbase = None
        if ctx.needs_input_grad[2]:
            dfn = (dmix * rs[:, None]).t() @ x.view(n, hc * d).float()
        if ctx.needs_input_grad[3]:
            raw = mixes.view(n, mix)
            dscale = torch.stack(
                [
                    (dz[:, :hc] * raw[:, :hc]).sum(),
                    (dz[:, hc : 2 * hc] * raw[:, hc : 2 * hc]).sum(),
                    (dz[:, 2 * hc :] * raw[:, 2 * hc :]).sum(),
                ]
            )
        if ctx.needs_input_grad[4]:
            dbase = dz.sum(0)
        return dx, dpre_mix, dfn, dscale, dbase, None, None, None


class _Post(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, residual, post, comb):
        b, s, hc, d = residual.shape
        if hc != HC:
            raise ValueError(
                f"hc_post takes hc {HC}, got residual {tuple(residual.shape)}"
            )
        bd, warps = POST_CONFIG
        bd = min(bd, d)
        if d % bd:
            raise ValueError(f"hc_post takes D a multiple of {bd}, got {d}")
        x, residual = x.contiguous(), residual.contiguous()
        post, comb = post.float().contiguous(), comb.float().contiguous()
        y = torch.empty(b, s, hc, d, device=x.device, dtype=x.dtype)
        _post_fwd_kernel[(b * s,)](
            x, residual, post, comb, y, D=d, HC=HC, BD=bd, num_warps=warps
        )
        ctx.save_for_backward(x, residual, post, comb)
        ctx.bd = bd
        return y

    @staticmethod
    def backward(ctx, dy):
        x, residual, post, comb = ctx.saved_tensors
        b, s, _, d = residual.shape
        dy = dy.contiguous()
        dx, dres = torch.empty_like(x), torch.empty_like(residual)
        dpost, dcomb = torch.empty_like(post), torch.empty_like(comb)
        _post_bwd_kernel[(b * s,)](
            x,
            residual,
            post,
            comb,
            dy,
            dx,
            dres,
            dpost,
            dcomb,
            D=d,
            HC=HC,
            BD=ctx.bd,
            num_warps=POST_CONFIG[1],
        )
        return dx, dres, dpost, dcomb


def hc_mix_pre(
    x, pre_mix, fn, scale, base, norm_eps: float, hc_eps: float, sinkhorn_iters: int
):
    """`(Block.hc_pre(x, pre_mix), *Block.hc_mixes(x, fn, scale, base))` in fused kernels."""
    return _MixPre.apply(x, pre_mix, fn, scale, base, norm_eps, hc_eps, sinkhorn_iters)


def hc_post(x, residual, post, comb):
    """`Block.hc_post(x, residual, post, comb)` in fused kernels."""
    return _Post.apply(x, residual, post, comb)
