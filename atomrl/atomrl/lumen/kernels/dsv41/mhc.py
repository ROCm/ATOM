# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DeepSeek-V4.1's hyper-connections, forward and backward, through AITER's `mhc_pre_dsv4` and
`mhc_post_dsv4`, which take the batch and the positions as one dimension."""


def hc_mix_pre(x, pre_mix, fn, scale, base, norm_eps, hc_eps, iters):
    """`Block.hc_pre(x, pre_mix)` and `Block.hc_mixes(x, fn, scale, base)`: x [b, s, hc, d] and the
    pre-mix [b, s, hc] the sublayer before computed; (out [b, s, d], pre [b, s, hc], post
    [b, s, hc], comb [b, s, hc, hc]), the mixes in fp32."""
    from aiter.ops.triton.fusions.mhc import mhc_pre_dsv4

    b, s = x.shape[:2]
    post, comb, out, pre = mhc_pre_dsv4(
        x.flatten(0, 1).contiguous(),
        fn.float().contiguous(),
        scale.float().contiguous(),
        base.float().contiguous(),
        rms_eps=norm_eps,
        hc_pre_eps=hc_eps,
        hc_sinkhorn_eps=hc_eps,
        sinkhorn_repeat=iters,
        pre_mix=pre_mix.flatten(0, 1).float().contiguous(),
    )
    return tuple(t.unflatten(0, (b, s)) for t in (out, pre, post.squeeze(-1), comb))


def hc_post(x, residual, post, comb):
    """`_hc_post`: x [b, s, d], residual [b, s, hc, d], post [b, s, hc], comb [b, s, hc, hc];
    [b, s, hc, d]."""
    from aiter.ops.triton.fusions.mhc import mhc_post_dsv4

    out = mhc_post_dsv4(
        *(t.flatten(0, 1).contiguous() for t in (x, residual)),
        *(t.flatten(0, 1).float().contiguous() for t in (post, comb)),
    )
    return out.unflatten(0, x.shape[:2])
