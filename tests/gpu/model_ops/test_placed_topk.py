# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`PlacedTopk` (aiter's `topk_gating_placed` writing the EPLB physical slots)
against the two launches it replaces -- aiter `topk_gating`, then
`eplb._eplb_route_kernel` -- bit for bit: ids, weights and expert-load counts,
with redundant experts (some forced remote, spread over their replicas), pad
rows, ties and NaN rows, the record on, switched off on device, and absent."""

from types import SimpleNamespace

import aiter
import pytest
import torch
from aiter.ops.topk import topk_gating_placed_supported

from atom.model_ops import eplb
from atom.model_ops.deepseek_v41 import fused_route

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
    )


def _reference(logits, bias, num_valid, tables, top_k, dp):
    rows = logits.shape[0]
    ids = torch.empty(rows, top_k, dtype=torch.int32, device="cuda")
    weights = torch.empty(rows, top_k, dtype=torch.float32, device="cuda")
    aiter.topk_gating(
        weights,
        ids,
        logits,
        bias,
        True,
        SCALE,
        score_func="sqrtsoftplus",
        num_valid_rows=num_valid,
    )
    phys = torch.empty_like(ids)
    record = tables.load is not None
    load = torch.zeros_like(tables.load) if record else None
    numel = ids.numel()
    eplb._eplb_route_kernel[((numel + 255) // 256,)](
        ids,
        None,
        phys,
        None,
        tables.dispatch,
        tables.l2p,
        tables.cnt,
        load,
        tables.num_logical,
        tables.id_delta,
        tables.num_physical,
        tables.num_replicas,
        numel,
        0,
        0.0,
        *dp,
        tables.record_on,
        BLOCK=256,
        TOP_K=top_k,
        NUM_SHARED=0,
        MAP=True,
        RECORD=record,
        NUM_BINS=1 << tables.num_physical.bit_length() if record else 1,
    )
    return weights, phys, load


def _spread(dp):
    """`eplb._replica_spread` for a route's own rows: never gathered ones."""

    def spread(gathered=False):
        assert gathered is False
        return dp

    return spread


@pytest.fixture(autouse=True)
def placed_topk_on_this_gpu():
    """After the arch marker: this gfx950's stack must take V4.1's placed
    top-k (aiter's `topk_gating_placed`, ROCm/aiter#9826) for both its shapes,
    the record on; a stack without it fails here, nothing skips."""
    for experts, top_k in ((384, 6), (128, 3)):
        tables = _tables(experts, 8, 2, 0, True, True)
        logits = torch.zeros(1, experts, dtype=torch.bfloat16, device="cuda")
        assert topk_gating_placed_supported(
            torch.empty(1, top_k, dtype=torch.float32, device="cuda"),
            torch.empty(1, top_k, dtype=torch.int32, device="cuda"),
            logits,
            torch.zeros(experts, device="cuda"),
            tables.dispatch,
            tables.cnt,
            tables.l2p,
            load=tables.load,
            record_on=tables.record_on,
            dp_size=EP,
            dp_rank=0,
            need_renorm=True,
            routed_scaling_factor=SCALE,
            score_func="sqrtsoftplus",
        ), f"aiter refuses the placed top-k for {experts} experts top-{top_k}"


CASES = [
    # rows, pad rows, ties
    (1, 0, None),
    (7, 2, "across"),
    (100, 0, None),
    (100, 9, "nan"),
    (512, 3, None),
    (600, 0, "lane"),
    (600, 41, None),
    (1024, 0, "across"),
]


def _with_ties(logits, ties):
    if ties == "across":
        # Every 7th expert ties at the row's top logit: more tied experts than
        # top_k, so the tie decides who takes the last slots.
        logits[:, ::7] = logits.amax(dim=1, keepdim=True)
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
    if ties == "across":
        bias[::7] = bias.max()  # equal logits + equal bias = equal scores
    elif ties == "lane":
        bias.fill_(float(bias[0]))
    num_valid = (
        torch.tensor([rows - pad], dtype=torch.int32, device="cuda") if pad else None
    )
    tables = _tables(experts, redundant, 2, rank, record, flag)
    dp = (EP, rank)
    monkeypatch.setattr(fused_route, "eplb_places", lambda _layer: True)
    monkeypatch.setattr(fused_route, "eplb_records", lambda _layer: record and flag)
    monkeypatch.setattr(fused_route, "eplb_route_tables", lambda *_: tables)
    monkeypatch.setattr(fused_route, "_replica_spread", _spread(dp))
    monkeypatch.setattr(
        fused_route, "pass_scheduled_tokens_gpu", lambda _rows: num_valid
    )

    w_ref, id_ref, load_ref = _reference(logits, bias, num_valid, tables, top_k, dp)
    out = fused_route.PlacedTopk(_layer(experts, top_k), bias, SCALE)(logits)
    if record and flag and rows > fused_route.PLACED_RECORD_MAX_ROWS:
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
    """Recording on, off, on again: the counts stop and resume, the routes
    stay the same."""
    rows, experts, top_k = fused_route.PLACED_RECORD_MAX_ROWS, 384, 6
    tables = _tables(experts, 8, 2, 1, True, True)
    monkeypatch.setattr(fused_route, "eplb_places", lambda _layer: True)
    monkeypatch.setattr(fused_route, "eplb_records", lambda _layer: True)
    monkeypatch.setattr(fused_route, "eplb_route_tables", lambda *_: tables)
    monkeypatch.setattr(fused_route, "_replica_spread", _spread((EP, 1)))
    monkeypatch.setattr(fused_route, "pass_scheduled_tokens_gpu", lambda _r: None)
    logits = (torch.randn(rows, experts, device="cuda") * 2).to(torch.bfloat16)
    bias = torch.zeros(experts, device="cuda")
    route = fused_route.PlacedTopk(_layer(experts, top_k), bias, SCALE)
    w_ref, ids_ref = (t.clone() for t in route(logits))  # build outside the capture
    torch.cuda.synchronize()
    tables.load.zero_()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        w, ids = route(logits)
    counts = []
    for value in (1, 0, 1):
        tables.record_on.fill_(value)
        w.zero_()
        ids.fill_(-2)
        g.replay()
        torch.cuda.synchronize()
        counts.append(int(tables.load.sum()))
        assert torch.equal(ids, ids_ref)
        assert torch.equal(w.view(torch.int32), w_ref.view(torch.int32))
    per_pass = rows * top_k
    assert counts == [per_pass, per_pass, 2 * per_pass]


def test_wider_steps_keep_the_separate_launches(monkeypatch):
    tables = _tables(384, 8, 2, 0, True, True)
    monkeypatch.setattr(fused_route, "eplb_places", lambda _layer: True)
    monkeypatch.setattr(fused_route, "eplb_records", lambda _layer: True)
    monkeypatch.setattr(fused_route, "eplb_route_tables", lambda *_: tables)
    route = fused_route.PlacedTopk(
        _layer(384, 6), torch.zeros(384, device="cuda"), SCALE
    )
    logits = torch.zeros(fused_route.PLACED_MAX_ROWS + 1, 384, device="cuda").to(
        torch.bfloat16
    )
    assert route(logits) is None
