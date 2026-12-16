# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`PlacedTopk` (aiter's `sqrtsoftplus_topk` writing the EPLB physical slots)
against the two launches it replaces -- aiter `topk_gating`, then
`eplb._eplb_route_kernel` -- bit for bit: ids, weights and expert-load counts,
with redundant experts (some forced remote, spread over their replicas), pad
rows, ties and NaN rows, the record on, switched off on device, and absent."""

from types import SimpleNamespace

import aiter
import pytest
import torch

from atom.model_ops import eplb
from atom.model_ops.deepseek_v41 import fused_route
from atom.utils import forward_context

pytest.importorskip("aiter.ops.flydsl.sqrtsoftplus_topk")
if fused_route._aiter_placement() is None:
    pytest.skip("aiter without the placed sqrtsoftplus_topk", allow_module_level=True)

pytestmark = pytest.mark.arch("gfx950")

SCALE, EP = 2.5, 4


def _layer(experts, top_k):
    return SimpleNamespace(
        expert_layout=SimpleNamespace(num_routed=experts),
        top_k=top_k,
    )


def _tables(experts, redundant, replicas, rank, record, flag):
    """A redundant placement over EP ranks: every logical expert once, the
    `redundant` first of a random order once more (up to `replicas`); this
    rank's dispatch is its local copy, else -1 (forced remote)."""
    g = torch.Generator().manual_seed(experts + redundant + rank)
    num_physical = experts + redundant
    per_rank = num_physical // EP
    p2l = torch.cat(
        (torch.arange(experts), torch.randperm(experts, generator=g)[:redundant])
    )
    p2l = p2l[torch.randperm(num_physical, generator=g)]
    l2p = torch.full((experts, replicas), -1, dtype=torch.int32)
    cnt = torch.zeros(experts, dtype=torch.int32)
    for p, e in enumerate(p2l.tolist()):
        if cnt[e] < replicas:
            l2p[e, cnt[e]] = p
            cnt[e] += 1
    dispatch = torch.full((experts,), -1, dtype=torch.int32)
    for e in range(experts):
        for r in range(int(cnt[e])):
            if rank * per_rank <= l2p[e, r] < (rank + 1) * per_rank:
                dispatch[e] = l2p[e, r]
                break
    return eplb.EplbRouteTables(
        dispatch=dispatch.cuda(),
        l2p=l2p.cuda(),
        cnt=cnt.cuda(),
        load=(
            torch.zeros(num_physical, dtype=torch.int32, device="cuda")
            if record
            else None
        ),
        num_logical=experts,
        id_delta=redundant,
        num_physical=num_physical,
        num_replicas=replicas,
        record_on=(
            torch.tensor([int(flag)], dtype=torch.int32, device="cuda")
            if record
            else None
        ),
        recording=bool(record and flag),
    )


def _reference(logits, bias, num_valid, tables, top_k, dp):
    rows = logits.shape[0]
    ids = torch.empty(rows, top_k, dtype=torch.int32, device="cuda")
    weights = torch.empty(rows, top_k, dtype=torch.float32, device="cuda")
    aiter.topk_gating(
        weights, ids, logits, bias, True, SCALE, score_func="sqrtsoftplus",
        num_valid_rows=num_valid,
    )  # fmt: skip
    phys = torch.empty_like(ids)
    record = tables.load is not None
    load = torch.zeros_like(tables.load) if record else None
    numel = ids.numel()
    eplb._eplb_route_kernel[((numel + 255) // 256,)](
        ids, None, phys, None, tables.dispatch, tables.l2p, tables.cnt, load,
        tables.num_logical, tables.id_delta, tables.num_physical,
        tables.num_replicas, numel, 0, 0.0, *dp, tables.record_on,
        BLOCK=256, TOP_K=top_k, NUM_SHARED=0, MAP=True, RECORD=record,
        NUM_BINS=1 << tables.num_physical.bit_length() if record else 1,
        RECORD_GATED=record,
    )  # fmt: skip
    return weights, phys, load


CASES = [
    # rows, pad rows, ties
    (1, 0, None),
    (7, 2, "across"),
    (100, 0, None),
    (100, 9, "nan"),
    (600, 0, "lane"),
    (600, 41, None),
    (1024, 0, "across"),
]


def _with_ties(logits, ties):
    if ties == "across":
        logits[:, ::7] = logits[:, :1]
    elif ties == "lane":
        logits = (torch.randint_like(logits, 0, 4) * 0.5).to(logits.dtype)
    elif ties == "nan":
        logits[::9] = float("nan")
        logits[4::9] = float("inf")
    return logits


@pytest.mark.parametrize("rows, pad, ties", CASES)
@pytest.mark.parametrize("experts, top_k, redundant", [(384, 6, 8), (128, 3, 4)])
@pytest.mark.parametrize("record, flag", [(True, True), (True, False), (False, False)])
@pytest.mark.parametrize("rank", [0, 3])
def test_routes_match_the_separate_launches(
    monkeypatch, rows, pad, ties, experts, top_k, redundant, record, flag, rank
):
    torch.manual_seed(rows * 31 + rank + experts)
    logits = (torch.randn(rows, experts, device="cuda") * 2).to(torch.bfloat16)
    logits = _with_ties(logits, ties)
    bias = (torch.randn(experts, device="cuda") * 0.05).float()
    num_valid = (
        torch.tensor([rows - pad], dtype=torch.int32, device="cuda") if pad else None
    )
    tables = _tables(experts, redundant, 2, rank, record, flag)
    dp = (EP, rank)
    monkeypatch.setattr(eplb, "eplb_route_tables", lambda *_: tables)
    monkeypatch.setattr(eplb, "_replica_spread", lambda gathered=False: dp)
    monkeypatch.setattr(
        forward_context, "pass_scheduled_tokens_gpu", lambda _rows: num_valid
    )

    w_ref, id_ref, load_ref = _reference(logits, bias, num_valid, tables, top_k, dp)
    out = fused_route.PlacedTopk(_layer(experts, top_k), bias, SCALE)(logits)
    if tables.recording and rows > fused_route.PLACED_RECORD_MAX_ROWS:
        assert out is None  # the separate launches record a wide step
        return
    assert out is not None
    w, ids = out
    torch.cuda.synchronize()

    assert torch.equal(ids, id_ref)
    assert torch.equal(w.view(torch.int32), w_ref.view(torch.int32))
    if record:
        assert torch.equal(tables.load, load_ref)
        if not flag:
            assert int(tables.load.abs().sum()) == 0


def test_a_captured_graph_follows_the_record_flag(monkeypatch):
    rows, experts, top_k = 600, 384, 6
    tables = _tables(experts, 8, 2, 1, True, True)
    monkeypatch.setattr(eplb, "eplb_route_tables", lambda *_: tables)
    monkeypatch.setattr(eplb, "_replica_spread", lambda gathered=False: (EP, 1))
    monkeypatch.setattr(forward_context, "pass_scheduled_tokens_gpu", lambda _r: None)
    logits = (torch.randn(rows, experts, device="cuda") * 2).to(torch.bfloat16)
    bias = torch.zeros(experts, device="cuda")
    route = fused_route.PlacedTopk(_layer(experts, top_k), bias, SCALE)
    route(logits)  # build outside the capture
    torch.cuda.synchronize()
    tables.load.zero_()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _w, _ids = route(logits)
    g.replay()
    torch.cuda.synchronize()
    assert int(tables.load.sum()) == rows * top_k
    tables.record_on.fill_(0)
    g.replay()
    torch.cuda.synchronize()
    assert int(tables.load.sum()) == rows * top_k
    tables.record_on.fill_(1)
    g.replay()
    torch.cuda.synchronize()
    assert int(tables.load.sum()) == 2 * rows * top_k


def test_wider_steps_keep_the_separate_launches(monkeypatch):
    tables = _tables(384, 8, 2, 0, True, True)
    monkeypatch.setattr(eplb, "eplb_route_tables", lambda *_: tables)
    route = fused_route.PlacedTopk(
        _layer(384, 6), torch.zeros(384, device="cuda"), SCALE
    )
    logits = torch.zeros(fused_route.PLACED_MAX_ROWS + 1, 384, device="cuda").to(
        torch.bfloat16
    )
    assert route(logits) is None
