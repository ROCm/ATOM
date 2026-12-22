# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The Gluon QSA attention's paired-tile schedule (FP8 cache, no split) against
its single-tile schedule. The dispatch and workspace checks need no GPU:
tests/model_ops/test_qsa_paired_tiles_host.py."""

import pytest
import torch
from aiter.jit.utils.chip_info import get_cu_num

from atom.model_ops.qwen4_exp.ops import qsa
from atom.model_ops.qwen4_exp.ops.qsa_gluon_gfx950 import (
    _num_splits,
    qsa_gluon_paged_gqa_gfx950,
)
from gpu.model_ops.test_qsa_gluon_gfx950 import _ATTN_CASES, _attn_case, _fp8_rows

# No-split calls (rows x KV heads above two per CU) beside _ATTN_CASES's two
# prefill chunks: several requests, a TP2 head group, a short tail width.
_NO_SPLIT_CASES = [
    (2048, 8, 4096, 2051, 0.02, (12, 1)),
    (1100, 4, 8192, 2051, 0.02, (6, 1)),
    (2100, 3, 1000, 257, 0.1, (12, 1)),
]


@pytest.mark.arch("gfx950")
@pytest.mark.parametrize("page", [16, 64])  # kv_cache_block_size
@pytest.mark.parametrize("case", _ATTN_CASES + _NO_SPLIT_CASES)
def test_paired_tiles_are_bit_identical(case, page):
    """Split calls keep the single-tile schedule either way; calls without a
    split (prefill chunks) take the paired one and must match it bit for bit,
    including odd tile counts (an all-masked trailing tile)."""
    *shape, heads = case
    q, k, v, idx, table, token_to_req = _attn_case(
        *shape, heads, seed=shape[0] + shape[3] + 1, page=page
    )
    token_to_req[min(1, q.shape[0] - 1)] = -1
    if case in _NO_SPLIT_CASES:
        assert _num_splits(q.shape[0] * heads[1], idx.shape[1], get_cu_num()) == 1
    k, k_scale = _fp8_rows(k)
    v, v_scale = _fp8_rows(v)

    def run(paired):
        return qsa_gluon_paged_gqa_gfx950(
            q,
            k,
            v,
            idx,
            table,
            token_to_req,
            256**-0.5,
            qsa._table_width_bucket(table.shape[1]),
            get_cu_num(),
            k_scale=k_scale,
            v_scale=v_scale,
            paired_tiles=paired,
        )

    assert torch.equal(run(True), run(False))


@pytest.mark.arch("gfx950")
def test_paired_tiles_read_pages_within_the_table_row():
    """Selections pointing past a request's pages are dropped (-1) as before:
    the clamped page reads stay inside the row and the mask still applies."""
    q, k, v, idx, table, token_to_req = _attn_case(
        2100, 1, 4096, 2051, 0.0, (12, 1), seed=9
    )
    assert _num_splits(q.shape[0], idx.shape[1], get_cu_num()) == 1
    # Positions beyond the table's 4096 / 16 pages and negative ones.
    idx[:, :64] = 4096 + torch.arange(64, device="cuda", dtype=torch.int32) * 16
    idx[:, 64:96] = -5
    k, k_scale = _fp8_rows(k)
    v, v_scale = _fp8_rows(v)
    args = (q, k, v, idx, table, token_to_req, 256**-0.5)
    tail = (qsa._table_width_bucket(table.shape[1]), get_cu_num())
    scales = {"k_scale": k_scale, "v_scale": v_scale}
    paired = qsa_gluon_paged_gqa_gfx950(*args, *tail, **scales, paired_tiles=True)
    single = qsa_gluon_paged_gqa_gfx950(*args, *tail, **scales, paired_tiles=False)
    assert torch.equal(paired, single)
