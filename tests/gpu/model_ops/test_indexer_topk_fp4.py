# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""An FP4 prefill step through the engine, from the builder's plan to the ids, once by
the launches of ATOM_INDEX_SCORE_TOPK_PREFILL and once by AITER's bands: both against
an exact top-k of exact logits. The plan itself: tests/test_index_topk_fp4.py."""

import index_topk_fp4_reference as reference
import pytest
import torch

from atom.model_ops.attentions import aiter_mla
from atom.model_ops.index_stream import prefill_topk_fp4 as kernels
from atom.model_ops.indexer.rows import IndexCache
from atom.model_ops.indexer.score import score_topk
from atom.model_ops.sparse_indexer_chunk import LogitsWorkspace

TOPK, WEIGHT_SCALE = 2048, 0.015625
# How far below a row's K-th best an id may lie, in the row's largest logit: FP32 sums
# on both sides, and what the launches' linear term leaves out.
CLOSE = 2e-6
STEPS = {
    "a prefix before it": ((60000,), (1500,)),
    "requests of any length": (
        (9000, 40000, 2500, 3000, 70000, 129),
        (40, 700, 5, 17, 600, 1),
    ),
    "fewer keys than are asked for": ((1500, 30000), (600, 700)),
}

pytestmark = pytest.mark.arch("gfx950")


@pytest.fixture
def step(monkeypatch):
    """`step(launches, contexts, counts, block)`: a step's inputs, its ids, and the rows
    of each launch it took, whose calls are held to the engine's side of the contract.
    """
    taken, launch = [], kernels.topk_prefill_fp4

    def checked(*args, **host):
        reference.check_call(kernels.workspace_elements, *args, **host)
        taken.append(len(args[0]))
        return launch(*args, **host)

    monkeypatch.setattr(aiter_mla, "get_pcp_world_size", lambda: 1)
    monkeypatch.setattr(kernels, "topk_prefill_fp4", checked)
    monkeypatch.setattr(kernels, "MIN_ROWS", 1)
    monkeypatch.setattr(kernels, "MIN_WORK", 0)

    def run(launches, contexts, counts, block, room=None):
        why = kernels.config_refusal(reference.HEADS, reference.DIM, TOPK, block)
        if why is not None:
            pytest.skip(why)
        taken.clear()
        monkeypatch.setenv("ATOM_INDEX_SCORE_TOPK_PREFILL", str(int(launches)))
        generator = torch.Generator().manual_seed(11)
        pages = reference.key_pages(contexts, block, generator, behind=0)
        rows = reference.query_rows(sum(counts), generator)
        kv_cache, kv_scale, tables = (t.cuda() for t in pages)
        q, q_scale, weights = (t.cuda() for t in rows)
        builder = reference.index_builder(aiter_mla, topk=TOPK, block_rows=block)
        room = room or kernels.workspace_elements(sum(counts), len(counts))
        plane = LogitsWorkspace(max(room, max(contexts)), "cuda")
        builder.index_prefill_logits_workspace = plane
        ids = torch.full((sum(counts), TOPK), -7, dtype=torch.int32, device="cuda")
        score_topk(
            (q.unsqueeze(1), q_scale.unsqueeze(1)),
            weights,
            IndexCache(kv_cache, kv_scale, block, "mfma"),
            reference.index_rows(aiter_mla, builder, contexts, counts, tables),
            topk=TOPK,
            weight_scale=WEIGHT_SCALE,
            out=ids,
            request_local=False,
        )
        return (q, q_scale, weights), (kv_cache, kv_scale, tables), ids, list(taken)

    return run


def check_ids(rows, pages, ids, contexts, counts, block):
    """Each row holds as many different keys of its own as there are, up to K, -1 behind
    them, and none whose exact logit is below the K-th best by more than `CLOSE`."""
    (q, q_scale, weights), (kv_cache, kv_scale, tables) = rows, pages
    column, first = torch.arange(TOPK, device="cuda"), 0
    for table, context, count in zip(tables, contexts, counts, strict=True):
        span = slice(first, first + count)
        logits = reference.exact_logits(
            reference.query_values(q[span], q_scale[span]),
            weights[span],
            reference.request_keys_of(kv_cache, kv_scale, table, context, block),
        )
        ends = torch.arange(context - count, context, device="cuda") + 1
        seen = torch.arange(context, device="cuda") < ends[:, None]
        largest = (logits * seen).abs().amax(1, keepdim=True)
        logits.masked_fill_(~seen, -torch.inf)
        held = column < ends.clamp(max=TOPK)[:, None]
        mine = ids[span].long()
        assert (mine[~held] == -1).all() and (mine[held] >= 0).all()
        assert (mine < ends[:, None]).all()
        distinct = torch.where(held, mine, -1 - column).sort(1).values
        assert (distinct[:, 1:] != distinct[:, :-1]).all()
        best = logits.topk(min(TOPK, context), 1).values
        last = ends.clamp(max=best.shape[1])[:, None] - 1
        picked = logits.gather(1, mine.clamp_min(0))
        below = torch.where(held, best.gather(1, last) - picked, 0.0)
        assert (below <= CLOSE * largest).all(), float((below / largest).max())
        first += count


@pytest.mark.parametrize("launches", [True, False], ids=["launches", "bands"])
@pytest.mark.parametrize("block", [64, 128])
@pytest.mark.parametrize("name", STEPS)
def test_a_step_selects_the_best_keys(step, name, block, launches):
    contexts, counts = STEPS[name]
    rows, pages, ids, taken = step(launches, contexts, counts, block)
    assert taken == [sum(counts)] * launches
    check_ids(rows, pages, ids, contexts, counts, block)


@pytest.mark.parametrize("block", [64, 128])
def test_a_step_in_several_launches_selects_the_best_keys(step, block):
    contexts, counts = STEPS["requests of any length"]
    room = kernels.workspace_elements(20 * kernels.BLOCK_ROWS, 1)
    rows, pages, ids, taken = step(True, contexts, counts, block, room)
    assert len(taken) >= 3 and sum(taken) == sum(counts)
    check_ids(rows, pages, ids, contexts, counts, block)
