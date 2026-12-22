# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The Gluon QSA attention's paired-tile schedule (FP8 cache, no split) against
its single-tile schedule, and the KV-budget reserve for the index-logits
workspace.

The dispatch and workspace tests need no GPU but stay here: importing `qsa`
needs Triton's GPU driver (it fails with "0 active drivers" in the
compile-only suite)."""

from types import SimpleNamespace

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


@pytest.mark.parametrize("paired_tiles", [None, False, True])
def test_only_prefill_callers_ask_for_paired_tiles(monkeypatch, paired_tiles):
    """`qsa_sparse_paged_gqa` passes `paired_tiles` through and defaults to
    the single-tile schedule (decode, MTP verify, the mono draft)."""
    seen = []

    def spy(*args, **kwargs):
        seen.append(kwargs["paired_tiles"])
        return args[0]

    monkeypatch.setattr(qsa.envs, "ATOM_QSA_GLUON_ATTN", True)
    monkeypatch.setattr(qsa, "_gluon_on_gfx950", lambda: True)
    monkeypatch.setattr(qsa, "_is_gfx1250", lambda: False)
    monkeypatch.setattr(qsa, "gluon_qsa_supports", lambda *a: True)
    monkeypatch.setattr(qsa, "get_cu_num", lambda: 256)
    monkeypatch.setattr(qsa, "qsa_gluon_paged_gqa_gfx950", spy)
    q = torch.zeros(2, 16, 256, dtype=torch.bfloat16)
    cache = torch.zeros(4, 16, 1, 256, dtype=torch.bfloat16)
    kwargs = {} if paired_tiles is None else {"paired_tiles": paired_tiles}
    qsa.qsa_sparse_paged_gqa(
        q,
        cache,
        cache,
        torch.zeros(2, 16, dtype=torch.int32),
        torch.zeros(1, 4, dtype=torch.int32),
        torch.zeros(2, dtype=torch.int32),
        **kwargs,
    )
    assert seen == [bool(paired_tiles)]


def test_logits_workspace_reserve():
    # Hosts that reserve nothing keep 128 MiB; ATOM's runner reserves 1 GiB.
    assert qsa.DEFAULT_LOGITS_WORKSPACE_BYTES == 128 << 20
    cap = qsa.RESERVED_LOGITS_WORKSPACE_BYTES
    assert cap == 1024 << 20  # ATOM_QSA_LOGITS_WORKSPACE_MB default
    # 16k rows at 128k context (32768 scored columns) would take 2 GiB.
    assert qsa.logits_workspace_reserve(16384, 131072, 4) == cap
    # Short contexts and small batches need less: rows x pow2 columns x 4 B.
    assert qsa.logits_workspace_reserve(256, 8192, 4) == 256 * 2048 * 4
    assert qsa.logits_workspace_reserve(256, 8193, 4) == 256 * 4096 * 4


def test_the_indexer_raises_its_cap_only_when_reserved():
    """The SGLang / RTP-LLM plugins never call `reserve_transient_workspace`,
    so their layers keep the 128 MiB cap; ATOM's runner calls it before the
    KV cache is sized (tests/test_mixed_kv_reserve.py drives that)."""
    from atom.model_ops.qwen4_exp.qsa_attention import Qwen4ExpIndexer

    indexer = SimpleNamespace(
        compress_ratio=4, logits_workspace_bytes=qsa.DEFAULT_LOGITS_WORKSPACE_BYTES
    )
    reserved = Qwen4ExpIndexer.reserve_transient_workspace(indexer, 8192, 131072)
    assert reserved == qsa.logits_workspace_reserve(8192, 131072, 4)
    assert indexer.logits_workspace_bytes == qsa.RESERVED_LOGITS_WORKSPACE_BYTES
