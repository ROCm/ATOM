# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Host side of the QSA paired-tile schedule and the index-logits workspace:
who asks for paired tiles, and the logits cap a layer uses with and without a
KV-budget reserve."""

import sys
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def modules():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            qsa=load("atom.model_ops.qwen4_exp.ops.qsa"),
            qsa_attention=load("atom.model_ops.qwen4_exp.qsa_attention"),
        )


@pytest.mark.parametrize("is_prefill", [False, True])
def test_the_layer_asks_for_paired_tiles_on_prefill_steps(
    modules, monkeypatch, is_prefill
):
    """Decode and MTP verify keep the single-tile schedule at any batch size."""
    qa = modules.qsa_attention
    seen = []

    def spy(*args, **kwargs):
        seen.append(kwargs["paired_tiles"])
        return args[0]

    context = SimpleNamespace(is_prefill=is_prefill)
    monkeypatch.setattr(qa, "qsa_sparse_paged_gqa", spy)
    monkeypatch.setattr(
        qa, "get_forward_context", lambda: SimpleNamespace(context=context)
    )
    layer = SimpleNamespace(
        k_cache=None, v_cache=None, scaling=1.0, k_scale_cache=None, v_scale_cache=None
    )
    q = torch.zeros(2, 12, 256)
    qa.Qwen4ExpAttention._attend(layer, q, None, None, None, 2)
    assert seen == [is_prefill]


@pytest.mark.parametrize("paired_tiles", [None, False, True])
def test_only_prefill_callers_ask_for_paired_tiles(modules, monkeypatch, paired_tiles):
    """`qsa_sparse_paged_gqa` passes `paired_tiles` through and defaults to
    the single-tile schedule (decode, MTP verify, the mono draft)."""
    qsa = modules.qsa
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


def test_logits_workspace_reserve(modules):
    qsa = modules.qsa
    # Hosts that reserve nothing keep 128 MiB; ATOM's runner reserves 1 GiB.
    assert qsa.DEFAULT_LOGITS_WORKSPACE_BYTES == 128 << 20
    cap = qsa.reserved_logits_workspace_bytes()
    assert cap == 1024 << 20  # ATOM_QSA_LOGITS_WORKSPACE_MB default
    # 16k rows at 128k context (32768 scored columns) would take 2 GiB.
    assert qsa.logits_workspace_reserve(16384, 131072, 4) == cap
    # Short contexts and small batches need less: rows x pow2 columns x 4 B.
    assert qsa.logits_workspace_reserve(256, 8192, 4) == 256 * 2048 * 4
    assert qsa.logits_workspace_reserve(256, 8193, 4) == 256 * 4096 * 4


def test_logits_workspace_reserve_follows_the_chunks(modules, monkeypatch):
    """The cap is read per call, and the reserve is what one chunk of rows
    allocates: whole rows within the cap, or one row wider than it."""
    qsa = modules.qsa
    monkeypatch.setenv("ATOM_QSA_LOGITS_WORKSPACE_MB", "3")
    assert qsa.reserved_logits_workspace_bytes() == 3 << 20
    # 2048 columns (8 KiB a row): 384 rows fit in 3 MiB.
    assert qsa.logits_workspace_reserve(1000, 8192, 4) == 384 * 2048 * 4
    # 3 MiB is not a whole number of 2 MiB rows: one row a chunk.
    assert qsa.logits_workspace_reserve(4, 2 << 20, 4) == 2 << 20
    # One 4 MiB row (2^20 columns) is scored whole, past the 3 MiB cap.
    assert qsa.logits_workspace_reserve(4, 4 << 20, 4) == 4 << 20


def test_the_indexer_raises_its_cap_only_when_reserved(modules):
    """The SGLang / RTP-LLM plugins never call `reserve_transient_workspace`,
    so their layers keep the 128 MiB cap; ATOM's runner calls it before the
    KV cache is sized (tests/test_mixed_kv_reserve.py drives that)."""
    qsa = modules.qsa
    Qwen4ExpIndexer = modules.qsa_attention.Qwen4ExpIndexer
    indexer = SimpleNamespace(
        compress_ratio=4, logits_workspace_bytes=qsa.DEFAULT_LOGITS_WORKSPACE_BYTES
    )
    reserved = Qwen4ExpIndexer.reserve_transient_workspace(indexer, 8192, 131072)
    assert reserved == qsa.logits_workspace_reserve(8192, 131072, 4)
    assert indexer.logits_workspace_bytes == qsa.reserved_logits_workspace_bytes()


@pytest.mark.parametrize("gluon_topk", [False, True], ids=["triton", "gluon-topk"])
def test_selection_keeps_one_logits_chunk_live(modules, monkeypatch, gluon_topk):
    """Both chunk loops of `qsa_select_paged_groups` drop a chunk's logits
    before scoring the next, so `logits_workspace_reserve`'s one chunk bounds
    what the call holds (FP8 / FP4 index caches, gfx942, the decode-shaped
    Gluon top-k; the BF16 Gluon block scorer reuses one buffer itself)."""
    import weakref

    qsa = modules.qsa
    rows, columns = 4, 8192
    live_at_call, refs = [], []

    def scorer(q, *args, max_columns=None, row_starts=None, **kwargs):
        live_at_call.append(sum(ref() is not None for ref in refs))
        logits = torch.empty(q.shape[0], max_columns)
        refs.append(weakref.ref(logits))
        return logits, torch.empty(q.shape[0], dtype=torch.int32)

    monkeypatch.setattr(qsa, "qsa_paged_mqa_logits", scorer)
    monkeypatch.setattr(qsa, "top_k_per_row_prefill", lambda *a, **k: None)
    monkeypatch.setattr(qsa, "qsa_gluon_block_topk_gfx950", lambda *a, **k: None)
    monkeypatch.setattr(qsa.envs, "ATOM_QSA_GLUON_INDEXER", gluon_topk)
    monkeypatch.setattr(qsa, "_gluon_on_gfx950", lambda: gluon_topk)
    monkeypatch.setattr(qsa, "gluon_indexer_supports", lambda *a: gluon_topk)
    # One row per request, as the Gluon top-k-only branch needs.
    qsa.qsa_select_paged_groups(
        torch.zeros(rows, 4, 128, dtype=torch.bfloat16),
        torch.zeros(1, 64, 1, 128, dtype=torch.bfloat16),
        torch.zeros(rows, columns // 64, dtype=torch.int32),
        torch.arange(rows, dtype=torch.int32),
        torch.zeros(rows, dtype=torch.int32),
        torch.ones(rows, dtype=torch.int32),
        token_topk=2048,
        logits_workspace_bytes=columns * 4,  # one row a chunk
        max_seq_len=4 * columns,
    )
    assert live_at_call == [0] * rows


class _Launches:
    """Stands in for a JIT kernel: `kernel[grid](...)` records its keywords."""

    def __init__(self):
        self.kwargs = []

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.kwargs.append(kwargs)


@pytest.mark.parametrize(
    "case, paired",
    [
        ("fp8", True),
        ("bf16", False),
        ("split", False),
        ("not_asked", False),
        ("empty_table", False),
    ],
)
def test_paired_schedule_launch_keywords(modules, monkeypatch, case, paired):
    """Only an FP8 call asked for paired tiles, with no split and a non-empty
    block table, launches PAIRED_TILES at two waves per SIMD."""
    launcher = modules.qsa.qsa_gluon_paged_gqa_gfx950
    # The CPU job's stand-ins and a GPU host's Triton 3.9 both load it.
    assert launcher is not None
    mod = sys.modules[launcher.__module__]
    # The CPU job loads Triton as a stand-in: give the host-side math real ints.
    monkeypatch.setattr(
        mod,
        "triton",
        SimpleNamespace(
            cdiv=lambda a, b: -(-a // b),
            next_power_of_2=lambda n: 1 << (n - 1).bit_length(),
        ),
    )
    attn, merge = _Launches(), _Launches()
    monkeypatch.setattr(mod, "_qsa_gluon_paged_gqa_gfx950", attn)
    monkeypatch.setattr(mod, "_qsa_gluon_merge_gfx950", merge)
    rows = 64
    q = torch.zeros(rows, 12, 256, dtype=torch.bfloat16)
    cache = torch.zeros(8, 16, 1, 256, dtype=torch.bfloat16)
    scale = torch.ones(8, 16, 1)
    table = torch.zeros(2, 0 if case == "empty_table" else 4, dtype=torch.int32)
    kwargs = {"k_scale": scale, "v_scale": scale, "paired_tiles": case != "not_asked"}
    if case == "bf16":
        del kwargs["k_scale"], kwargs["v_scale"]
    num_cu = 256 if case == "split" else 16  # 4 * num_cu // 64 programs splits
    launcher(
        q,
        cache,
        cache,
        torch.zeros(rows, 2051, dtype=torch.int32),
        table,
        torch.zeros(rows, dtype=torch.int32),
        1.0,
        4,
        num_cu,
        **kwargs,
    )
    (launch,) = attn.kwargs
    assert launch["PAIRED_TILES"] is paired
    assert launch.get("waves_per_eu") == (2 if paired else None)
    assert launch["SPLIT"] is (case == "split")
    assert len(merge.kwargs) == (case == "split")
