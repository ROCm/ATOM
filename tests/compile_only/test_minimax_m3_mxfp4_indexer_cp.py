# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Indexer-only CP over MiniMax-M3's MXFP4 index cache: the wiring that needs the
aiter stack but no GPU -- the shard's map, bound and workspace, what the scorer is
handed and what it refuses, and that the installed aiter's signatures take those
calls. The rest (which scorer the CP decode runs and the page geometry its merge
emits, the builder's shard, and the gfx950 selection against the native TP
selector) is tests/gpu/test_minimax_m3_mxfp4_indexer_cp.py, whose config helper
and case constants these share.
"""

import inspect
import types

import pytest
import torch
from aiter.ops import flydsl
from gpu.test_minimax_m3_mxfp4_indexer_cp import (
    BOUND,
    DIM,
    PREFILL_ROWS,
    SM_SCALE,
    WORLD,
    _config,
)

from atom.model_ops.minimax_m3 import index_topk, sparse_attn
from atom.model_ops.minimax_m3 import indexer_context_parallel as icp
from atom.model_ops.minimax_m3.index_buffers import (
    IndexScoreBuffers,
    allocate_index_scorers,
)
from atom.model_ops.sparse_indexer_chunk import LogitsWorkspace

MAX_BS, MAX_QLEN = 16, 8


@pytest.mark.parametrize("cp", [(1, 0), (WORLD, 0), (WORLD, WORLD - 1)])
def test_a_shard_sizes_its_map_bound_and_workspace(monkeypatch, cp):
    """Under CP the decode scorer runs every index head over ceil(blocks / P) local
    blocks: the map's capacity is the shard's, the record's bound the local count,
    and the workspace tall enough for that as well as for a prefill chunk's rows over
    every block (a prefill stays TP). Without CP nothing changes: no shard is named."""
    calls = []

    def capacity(*args, **shard):
        calls.append((args, shard))
        return 100

    monkeypatch.setattr(
        "aiter.ops.flydsl.minimax_m3_index_score_work_map_capacity",
        capacity,
        raising=False,
    )
    world, rank = cp
    record = allocate_index_scorers(
        _config(), "cpu", max_bs=MAX_BS, max_qlen=MAX_QLEN, num_idx_heads=1, cp=cp
    )[""]
    local = -(-BOUND // world)
    shard = {} if world == 1 else {"cp_world": world, "cp_rank": rank}
    assert calls == [((MAX_BS, local, MAX_QLEN, world), shard)]
    assert (record.max_block, record.shard) == (local, shard)
    assert (record.cp_world, record.cp_rank) == cp
    assert record.work_map.shape == (100, 2)
    prefill = max(MAX_BS * MAX_QLEN, PREFILL_ROWS) * BOUND
    decode = world * MAX_BS * MAX_QLEN * local
    assert record.scores.capacity == max(prefill, decode)
    if world > 1:
        # 4 heads x 128 rows x 16 blocks outgrow 1 head x 128 rows x 63 blocks
        assert decode > prefill


def test_the_decode_metadata_builds_the_shards_map(monkeypatch):
    """The step's map covers every index head (this rank's times the world) over the
    record's shard, at its local bound; the step record keeps the shard."""
    built = []

    def work_map(seq_lens, max_block, q, heads, out=None, **shard):
        built.append((max_block, q, heads, shard))
        return out[:3]

    monkeypatch.setattr(
        sparse_attn,
        "flydsl_ops",
        lambda: types.SimpleNamespace(minimax_m3_index_score_work_map=work_map),
    )
    monkeypatch.setattr(
        sparse_attn, "build_n_valid_column_per_row", lambda *a, **k: None
    )
    record = IndexScoreBuffers(
        LogitsWorkspace(4, "cpu"), torch.zeros(8, 2), 16, cp_world=WORLD, cp_rank=2
    )
    md = sparse_attn.make_sparse_decode_metadata(
        seq_lens=torch.ones(2, dtype=torch.int32),
        block_table=None,
        slot_mapping=None,
        max_seq_len=5,
        num_idx_heads=1,
        max_query_len=4,
        index_scorer=record,
    )
    assert built == [(16, 4, WORLD, {"cp_world": WORLD, "cp_rank": 2})]
    assert md.index_scorer.shard == record.shard
    assert md.index_scorer.work_map.shape == (3, 2)


def _cp_scorer(monkeypatch):
    """`indexer_context_scores_fp4` with aiter's scorer doubled; returns it and
    what the double was handed."""
    seen = {}

    def scorer(*args, **kwargs):
        seen.update(args=args, **kwargs)
        return kwargs["out"]

    ops = types.SimpleNamespace(
        minimax_m3_index_score_prefill_fp4_flydsl=None,
        minimax_m3_index_score_fp4_flydsl=None,
        minimax_m3_index_score_flydsl=scorer,
    )
    monkeypatch.setattr(index_topk, "flydsl_ops", lambda: ops)
    monkeypatch.setattr(icp, "flydsl_ops", lambda: ops)
    monkeypatch.setattr(index_topk, "page_views", lambda cache: ("data", "scale"))
    return icp.indexer_context_scores_fp4, seen


def test_the_cp_scorer_writes_the_shard_into_the_workspace(monkeypatch):
    """aiter's decode scorer with the shard: every index head of the step's rows over
    the local blocks, into a contiguous view of the shared workspace's head, on the
    step's map and the cache's two page views."""
    score, seen = _cp_scorer(monkeypatch)
    batch, S, local, rank = 3, 2, 5, 1
    rows = batch * S
    ws = LogitsWorkspace(WORLD * rows * local + 7, "cpu")  # sized for more
    wmap = torch.zeros(4, 2, dtype=torch.int32)
    q = torch.zeros(rows, WORLD, DIM)
    table = torch.zeros(batch, WORLD * local, dtype=torch.int32)
    seq = torch.ones(batch, dtype=torch.int32)
    record = IndexScoreBuffers(ws, wmap, local, cp_world=WORLD, cp_rank=rank)

    out = score(q, "cache", table, seq, WORLD * local * 128, S, 0.5, record)
    assert out.shape == (WORLD, rows, local) and out.is_contiguous()
    assert out.data_ptr() == ws.logits(1, 1).data_ptr()
    args = seen["args"]
    assert args[0] is q and args[2] is table and args[3] is seq
    assert args[1] == "data" and args[4:] == (S, WORLD, 0.5, local)
    assert seen["work_map"] is wmap and seen["k_scale"] == "scale"
    assert (seen["cp_world"], seen["cp_rank"]) == (WORLD, rank)


def test_the_cp_scorer_refuses_what_it_cannot_score(monkeypatch):
    """No quiet allocation: a record without the step's map (a prefill's), a context
    wider than the shard's bound and a workspace too small for the step are refused."""
    score, _ = _cp_scorer(monkeypatch)
    batch, S, local = 2, 1, 3
    q = torch.zeros(batch * S, WORLD, DIM)
    table = torch.zeros(batch, WORLD * local, dtype=torch.int32)
    seq = torch.ones(batch, dtype=torch.int32)
    wmap = torch.zeros(1, 2)
    fits = WORLD * local * 128  # 12 blocks, 3 a shard

    def call(ws, work_map=wmap, max_seq_len=fits):
        record = IndexScoreBuffers(ws, work_map, local, cp_world=WORLD, cp_rank=0)
        return score(q, None, table, seq, max_seq_len, S, 1.0, record)

    ws = LogitsWorkspace(WORLD * batch * S * local, "cpu")
    assert call(ws).shape == (WORLD, batch * S, local)
    with pytest.raises(ValueError, match="needs the step's index_scorer"):
        call(ws, work_map=None)
    with pytest.raises(ValueError, match="wider than the 3 blocks a shard"):
        call(ws, max_seq_len=fits + 1)
    with pytest.raises(ValueError, match="exceeds its workspace"):
        call(LogitsWorkspace(WORLD * batch * S * local - 1, "cpu"))


def test_the_installed_aiter_takes_the_shards_calls(monkeypatch):
    """Each FlyDSL call a shard's decode makes binds to the installed aiter's
    signature, so an aiter that does not take one fails here, with no GPU, rather
    than at the first MXFP4 CP decode. The scorer's `k_scale` needs aiter#7060, the
    PR that added the MXFP4 scorer itself; its `cp_world` / `cp_rank` are older."""
    bound = {}

    def binding(name, result):
        signature = inspect.signature(getattr(flydsl, name))

        def call(*args, **kwargs):
            bound[name] = signature.bind(*args, **kwargs).arguments
            return result(kwargs)

        return call

    capacity = "minimax_m3_index_score_work_map_capacity"
    monkeypatch.setattr(flydsl, capacity, binding(capacity, lambda kw: 4))
    ops = types.SimpleNamespace(
        minimax_m3_index_score_work_map=binding(
            "minimax_m3_index_score_work_map", lambda kw: kw["out"][:3]
        ),
        minimax_m3_index_score_flydsl=binding(
            "minimax_m3_index_score_flydsl", lambda kw: kw["out"]
        ),
    )
    monkeypatch.setattr(sparse_attn, "flydsl_ops", lambda: ops)
    monkeypatch.setattr(
        sparse_attn, "build_n_valid_column_per_row", lambda *a, **k: None
    )
    monkeypatch.setattr(icp, "flydsl_ops", lambda: ops)
    monkeypatch.setattr(index_topk, "page_views", lambda cache: ("data", "scale"))

    seq = torch.ones(2, dtype=torch.int32)
    record = allocate_index_scorers(
        _config(), "cpu", max_bs=2, max_qlen=1, num_idx_heads=1, cp=(WORLD, 1)
    )[""]
    step = sparse_attn.make_sparse_decode_metadata(
        seq_lens=seq,
        block_table=None,
        slot_mapping=None,
        max_seq_len=128,
        num_idx_heads=1,
        index_scorer=record,
    ).index_scorer
    table = torch.zeros(2, BOUND, dtype=torch.int32)
    q = torch.zeros(2, WORLD, DIM)
    icp.indexer_context_scores_fp4(q, "cache", table, seq, 128, 1, SM_SCALE, step)
    assert bound.keys() == {
        capacity,
        "minimax_m3_index_score_work_map",
        "minimax_m3_index_score_flydsl",
    }
    scorer = bound["minimax_m3_index_score_flydsl"]
    assert (scorer["k_scale"], scorer["cp_world"], scorer["cp_rank"]) == (
        "scale",
        WORLD,
        1,
    )
