# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The gfx1250 QSA fused tail (`gfx1250_qsa/attn.py`) against the production path.

`qsa_gated_sparse_gqa` folds the group expansion, the split-K reduce and the
sigmoid output gate into the sparse attention; it must give the bytes
`qsa_expand_block_indices` + `qsa_sparse_paged_gqa` + `sigmoid_mul` give, for
one split and for many, narrow widths, invalid and padded rows, and the int64
metadata the server passes. Runs on gfx1250 only.
"""

import pytest
import torch

try:
    from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime

    _GFX1250 = torch.cuda.is_available() and get_gfx_runtime() == "gfx1250"
except Exception:  # noqa: BLE001 -- no aiter / no device
    _GFX1250 = False

pytestmark = pytest.mark.skipif(not _GFX1250, reason="needs a gfx1250 device")

H, KVH, D, PAGE, RATIO, TOPK = 24, 2, 256, 16, 4, 2048
BT = TOPK // RATIO
FULL_WIDTH = BT * RATIO + RATIO - 1


def _case(reqs, per, max_ctx, width, wide, pages=4096, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dev = "cuda"
    ctx = torch.randint(1, max_ctx, (reqs,), device=dev, dtype=torch.int32, generator=g)
    ctx[0] = max_ctx
    if reqs > 1:
        ctx[1] = 3  # shorter than one group
    tokens = reqs * per
    t2r = torch.arange(reqs, device=dev, dtype=torch.int32).repeat_interleave(per)
    pos = (ctx[t2r.long()] - per + torch.arange(per, device=dev).repeat(reqs)).to(
        torch.int32
    )
    pos[-1] = -1  # padded row
    if tokens > 2:
        t2r[-2] = -1  # row of no request
    max_pages = (max_ctx + PAGE - 1) // PAGE
    table = torch.full((reqs, max_pages + 3), -1, device=dev, dtype=torch.int32)
    perm = torch.randperm(pages, device=dev, generator=g).to(torch.int32)
    for r in range(reqs):
        n = (int(ctx[r]) + PAGE - 1) // PAGE
        start = (r * max_pages) % (pages - n)
        table[r, :n] = perm[start : start + n]
    groups = torch.full((tokens, BT), -1, device=dev, dtype=torch.int32)
    for t in range(tokens):
        full = (max(int(pos[t]), -1) + 1) // RATIO
        k = min(full, BT)
        if k:
            picked = torch.randperm(full, device=dev, generator=g)[:k]
            groups[t, :k] = picked.sort().values.to(torch.int32)
    k_cache = torch.randn(
        pages, PAGE, KVH, D, device=dev, dtype=torch.bfloat16, generator=g
    )
    v_cache = torch.randn(
        pages, PAGE, KVH, D, device=dev, dtype=torch.bfloat16, generator=g
    )
    q = torch.randn(tokens, H, D, device=dev, dtype=torch.bfloat16, generator=g)
    qkv = 3 * torch.randn(tokens, 13312, device=dev, dtype=torch.bfloat16, generator=g)
    if wide:
        pos, ctx, t2r = pos.long(), ctx.long(), t2r.long()
    return q, k_cache, v_cache, groups, width, ctx, pos, table, t2r, qkv[:, : H * D]


def _native(q, k_cache, v_cache, groups, width, ctx, pos, table, t2r, gate):
    from atom.model_ops.qwen4_exp.ops.gated import sigmoid_mul
    from atom.model_ops.qwen4_exp.ops.qsa import (
        qsa_expand_block_indices,
        qsa_sparse_paged_gqa,
    )

    selected = qsa_expand_block_indices(
        groups, pos, ctx, t2r, RATIO, TOPK, output_width=width
    )
    out = qsa_sparse_paged_gqa(
        q,
        k_cache,
        v_cache,
        selected,
        table,
        t2r,
        softmax_scale=D**-0.5,
        num_decode_requests=table.shape[0],
    )
    return sigmoid_mul(out.reshape(out.shape[0], -1), gate)


@pytest.mark.parametrize("wide", [False, True], ids=["int32", "int64"])
@pytest.mark.parametrize(
    "reqs,per,max_ctx,width",
    [
        (10, 1, 30000, FULL_WIDTH),  # decode: 64 splits
        (10, 4, 30000, FULL_WIDTH),  # MTP3 verify: 16 splits
        (4, 1, 3000, FULL_WIDTH),
        (10, 4, 1500, 1503),  # narrowed width
        (8, 1, 400, 403),  # under 512 columns: one split, gate in the epilogue
        (10, 4, 60, 67),
        (150, 4, 9000, FULL_WIDTH),  # 600 rows: one split
    ],
)
def test_fused_tail_is_bit_exact(reqs, per, max_ctx, width, wide):
    from atom.model_ops.qwen4_exp.ops.qsa import _table_width_bucket
    from atom.models.qwen38.mono.gfx1250_qsa.attn import qsa_gated_sparse_gqa

    args = _case(reqs, per, max_ctx, width, wide)
    q, k_cache, v_cache, groups, width, ctx, pos, table, t2r, gate = args
    ref = _native(*args)
    out = qsa_gated_sparse_gqa(
        q,
        k_cache,
        v_cache,
        groups,
        width,
        ctx,
        pos,
        table,
        t2r,
        gate,
        D**-0.5,
        RATIO,
        _table_width_bucket(table.shape[1]),
        get_cu_num(),
    )
    torch.cuda.synchronize()
    assert out.shape == ref.shape and out.dtype == ref.dtype
    assert torch.equal(out, ref)


def test_fused_tail_replays_in_a_graph():
    from atom.model_ops.qwen4_exp.ops.qsa import _table_width_bucket
    from atom.models.qwen38.mono.gfx1250_qsa.attn import qsa_gated_sparse_gqa

    args = list(_case(10, 4, 30000, FULL_WIDTH, wide=True))
    q, k_cache, v_cache, groups, width, ctx, pos, table, t2r, gate = args

    def fused():
        return qsa_gated_sparse_gqa(
            q,
            k_cache,
            v_cache,
            groups,
            width,
            ctx,
            pos,
            table,
            t2r,
            gate,
            D**-0.5,
            RATIO,
            _table_width_bucket(table.shape[1]),
            get_cu_num(),
        )

    fused()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fused()
    for seed in (1, 2):
        new = _case(10, 4, 30000, FULL_WIDTH, wide=True, seed=seed)
        q.copy_(new[0])
        groups.copy_(new[3])
        gate.copy_(new[9])
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, _native(*args))
