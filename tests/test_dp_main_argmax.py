# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU checks for the DP greedy argmax head, with external kernels stubbed.

The real head exchange runs without AITER or a GPU. The
exchange's pack boundary uses a CPU reference; tests/gpu/test_lm_head_argmax.py covers
the actual Triton kernel separately. Startup and request admission are in
test_dp_main_argmax_init.py, the sampler bypass in
test_token_constraint_wiring.py.
"""

import threading
import types
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter

from atom.model_engine.kv_block import STATE_SLOT_CLASS

eh = None  # bound against the CPU stand-ins by `_modules`
load_module = None  # imports against the same stand-ins


@pytest.fixture(scope="module", autouse=True)
def _modules():
    global eh, load_module
    with atom_without_aiter() as load:
        eh = load("atom.model_ops.embed_head")
        load_module = load
        yield


DP, VOCAB_SHARD_SIZE = 4, 129280 // 4


@pytest.fixture(autouse=True)
def _dp_lockstep(monkeypatch):
    """The heads built here belong to DP engines that step together (not
    DWDP); `test_dwdp_head_has_no_bound` covers the other case."""
    monkeypatch.setattr(eh, "get_current_atom_config", lambda: None)
    monkeypatch.setattr(eh, "dp_lockstep", lambda config: True)
    monkeypatch.setattr(eh, "get_pcp_world_size", lambda: 1)


# ---------------------------------------------------------------- bitwise ---
def _logits_with_ties(num_tokens, seed=0):
    g = torch.Generator().manual_seed(seed)
    v = DP * VOCAB_SHARD_SIZE
    logits = (torch.randint(-4, 4, (num_tokens, v), generator=g).float() * 0.5).to(
        torch.bfloat16
    )
    special = [
        torch.full((v,), 1.25),  # all equal -> id 0
        torch.full((v,), -float("inf")),  # all -inf -> id 0
    ]
    r = torch.full((v,), -3.0)
    r[[VOCAB_SHARD_SIZE + 7, 3 * VOCAB_SHARD_SIZE + 1, 2 * VOCAB_SHARD_SIZE - 1]] = (
        9.0  # tie across shards
    )
    special.append(r)
    r = torch.full((v,), -1.0)
    r[[5, VOCAB_SHARD_SIZE + 2]] = -0.0
    r[[3, 2 * VOCAB_SHARD_SIZE]] = 0.0  # signed-zero tie -> id 3
    special.append(r)
    r = torch.full((v,), -2.0)
    r[v - 1] = 4.0  # last id
    special.append(r)
    r = torch.full((v,), -float("inf"))
    r[2 * VOCAB_SHARD_SIZE + 11] = -7.0
    special.append(r)
    for i, s in enumerate(special):
        if i < num_tokens:
            logits[i] = s.to(torch.bfloat16)
    return logits


def _lowest_max_id(logits):
    f = logits.float()
    hit = f == f.max(dim=1, keepdim=True).values
    return torch.where(hit, torch.arange(f.shape[1]), f.shape[1]).min(dim=1).values


def _cpu_pack(logits, vocab_start):
    """Reference for the external pack boundary, with first-index tie breaking."""
    values, indices = logits.float().max(dim=1)
    return torch.stack((values, (indices + vocab_start).float()), dim=1)


@pytest.mark.parametrize("num_local_tokens", [3, 2])
def test_dp_argmax_matches_lowest_id_of_full_vocab(monkeypatch, num_local_tokens):
    """The real exchange chooses the lowest global max id across vocab shards,
    including padding, cross-shard ties, signed zero and all-negative-infinity
    tokens. Only the external GEMM and pack kernels are replaced."""
    max_num_tokens = 3
    # the (DP * max_num_tokens, vocab_size) logits every path sees
    full = _logits_with_ties(DP * max_num_tokens)
    ref = _lowest_max_id(full)
    shards = [
        full[:, r * VOCAB_SHARD_SIZE : (r + 1) * VOCAB_SHARD_SIZE].contiguous()
        for r in range(DP)
    ]
    packs = [_cpu_pack(shards[r], r * VOCAB_SHARD_SIZE) for r in range(DP)]

    monkeypatch.setattr(
        eh, "envs", types.SimpleNamespace(ATOM_USE_CUSTOM_ALL_GATHER=False)
    )
    monkeypatch.setattr(eh, "lm_head_argmax_pack", _cpu_pack)
    for rank in range(DP):
        monkeypatch.setattr(
            eh, "tgemm", types.SimpleNamespace(mm=lambda *a, _r=rank, **k: shards[_r])
        )

        def gather(x, dim=0, use_custom=False, _r=rank):
            if x.shape[-1] == 2 and x.dtype == torch.float32:
                assert torch.equal(x, packs[_r])
                return torch.cat(packs, dim=0)
            return torch.cat([x] * DP, dim=0)

        group = types.SimpleNamespace(
            world_size=DP, rank_in_group=rank, all_gather=gather
        )
        monkeypatch.setattr(eh, "get_dp_group", lambda _g=group: _g)
        ctx = types.SimpleNamespace(running_tokens=max_num_tokens)
        monkeypatch.setattr(
            eh, "get_forward_context", lambda _c=ctx: types.SimpleNamespace(context=_c)
        )
        head = eh.ParallelLMHead.__new__(eh.ParallelLMHead)
        torch.nn.Module.__init__(head)
        head.tp_size, head.num_embeddings = 1, DP * VOCAB_SHARD_SIZE
        head.weight = torch.nn.Parameter(torch.empty(DP * VOCAB_SHARD_SIZE, 4), False)
        head.bias = None
        got = head._dp_sharded_logits(torch.zeros(num_local_tokens, 4), "argmax")
        assert got.dtype == torch.float32 and got.shape == (num_local_tokens,)
        start = rank * max_num_tokens
        assert (
            got.to(torch.int32).tolist()
            == ref[start : start + num_local_tokens].tolist()
        )


# ----------------------------------------------------------- head choice ---
@pytest.mark.parametrize(
    "mode, ctx, dp_meta, expect, bound",
    [
        ("argmax", {}, True, "argmax", 0),
        ("all2all", {}, True, "all2all", 0),
        ("allgather", {}, True, "allgather", 0),
        ("default", {}, True, None, 0),
        ("argmax", {"is_draft": True}, True, None, 0),
        ("argmax", {"is_prefill": True}, True, None, 0),
        ("argmax", {"running_tokens_are_unified": False}, True, None, 0),
        ("argmax", {}, False, None, 0),
        # ATOM_DP_LM_HEAD_MAX_TOKENS: running_tokens (8) above the threshold
        # runs the replicated GEMM; at or below it, or under argmax, stays
        # sharded.
        ("all2all", {}, True, None, 7),
        ("allgather", {}, True, None, 7),
        ("all2all", {}, True, "all2all", 8),
        ("all2all", {}, True, "all2all", 64),
        ("argmax", {}, True, "argmax", 7),
        ("default", {}, True, None, 7),
        ("all2all", {"is_draft": True}, True, None, 64),
    ],
)
def test_forward_takes_the_modes_exchange(
    monkeypatch, mode, ctx, dp_meta, expect, bound
):
    """A sharded decode exchanges what `ATOM_DP_LM_HEAD_MODE` names (greedy
    ids under `argmax`) up to `ATOM_DP_LM_HEAD_MAX_TOKENS` DP-agreed tokens;
    any other step runs the replicated GEMM."""
    c = types.SimpleNamespace(
        is_prefill=False,
        is_draft=False,
        running_tokens_are_unified=True,
        running_tokens=8,
        scheduled_bs=2,
    )
    for k, v in ctx.items():
        setattr(c, k, v)
    monkeypatch.setattr(eh, "is_plugin_mode", lambda: False)
    monkeypatch.setattr(eh, "sp_is_enabled", lambda: False)
    monkeypatch.setattr(eh, "sp_gather_rows", lambda x, idx: x)
    monkeypatch.setattr(
        eh,
        "envs",
        types.SimpleNamespace(
            ATOM_DP_LM_HEAD_MODE=mode, ATOM_DP_LM_HEAD_MAX_TOKENS=bound
        ),
    )
    monkeypatch.setattr(
        eh, "get_dp_group", lambda: types.SimpleNamespace(world_size=DP)
    )
    meta = types.SimpleNamespace(cu_seqlens_q=torch.tensor([0, 1, 2]), is_mixed=False)
    monkeypatch.setattr(
        eh,
        "get_forward_context",
        lambda: types.SimpleNamespace(
            context=c, attn_metadata=meta, dp_metadata=object() if dp_meta else None
        ),
    )
    replicated = torch.zeros(2, 8)
    monkeypatch.setattr(
        eh, "tgemm", types.SimpleNamespace(mm=lambda *a, **k: replicated)
    )
    head = eh.ParallelLMHead.__new__(eh.ParallelLMHead)
    torch.nn.Module.__init__(head)
    head.tp_size, head.num_embeddings = 1, DP * VOCAB_SHARD_SIZE
    head.weight, head.bias = None, None
    head._init_dp_head()
    calls = []
    ids = torch.tensor([5.0, 7.0])

    def sharded(x, m):
        calls.append(m)
        return ids if m == "argmax" else torch.ones(2, 8)

    head._dp_sharded_logits = sharded
    out = head(torch.zeros(2, 4))
    assert calls == ([expect] if expect else [])
    if expect == "argmax":
        assert out is ids
    elif expect is None:
        # One vocab shard a token, a view of the GEMM's output.
        assert out.shape == (2, 1, 8) and out.data_ptr() == replicated.data_ptr()


def _set_head_envs(monkeypatch, mode, bound):
    monkeypatch.setattr(
        eh,
        "envs",
        types.SimpleNamespace(
            ATOM_DP_LM_HEAD_MODE=mode, ATOM_DP_LM_HEAD_MAX_TOKENS=bound
        ),
    )


def _threshold_head(monkeypatch, mode, bound, running_tokens, measured=None):
    """A pure-DP head, built with ``mode`` / ``bound`` in the env, whose step
    is a unified decode at ``running_tokens``; a head left to calibrate takes
    ``measured`` as its warmup measurement would (None: not calibrated)."""
    c = types.SimpleNamespace(
        is_prefill=False,
        is_draft=False,
        running_tokens_are_unified=True,
        running_tokens=running_tokens,
    )
    _set_head_envs(monkeypatch, mode, bound)
    monkeypatch.setattr(eh, "is_plugin_mode", lambda: False)
    monkeypatch.setattr(
        eh, "get_dp_group", lambda: types.SimpleNamespace(world_size=DP)
    )
    monkeypatch.setattr(
        eh,
        "get_forward_context",
        lambda: types.SimpleNamespace(context=c, dp_metadata=object()),
    )
    head = eh.ParallelLMHead.__new__(eh.ParallelLMHead)
    head.tp_size, head.num_embeddings = 1, DP * VOCAB_SHARD_SIZE
    head._init_dp_head()
    if head.dp_head_calibrate:
        head.dp_head_max_tokens = measured
        head.dp_head_calibrate = False
    return head, c


@pytest.mark.parametrize(
    "mode, bound, measured, running_tokens, sharded",
    [
        # Unset: the warmup measurement's bound. At and below it stays
        # sharded, above it runs the replicated GEMM.
        ("all2all", None, 64, 1, True),
        ("all2all", None, 64, 64, True),
        ("all2all", None, 64, 65, False),
        ("all2all", None, 64, 630, False),
        ("allgather", None, 16, 16, True),
        ("allgather", None, 16, 17, False),
        # Measured 0: the sharded head lost at one token, so nothing shards.
        ("all2all", None, 0, 1, False),
        # Never calibrated (no warmup ran): the old always-sharded head.
        ("all2all", None, None, 4096, True),
        # A set value overrides the measurement, for both modes.
        ("all2all", 96, 8, 96, True),
        ("all2all", 96, 8, 97, False),
        ("allgather", 64, 8, 64, True),
        ("allgather", 64, 8, 65, False),
        # 0 is the old always-sharded behaviour, with no measurement.
        ("all2all", 0, 8, 65, True),
        ("all2all", 0, 8, 4096, True),
        ("allgather", 0, 8, 4096, True),
        # argmax's sampler needs the sharded head's ids: never bounded.
        ("argmax", None, 8, 4096, True),
        ("argmax", 64, 8, 65, True),
        ("argmax", 1, 8, 4096, True),
    ],
)
def test_head_token_threshold(
    monkeypatch, mode, bound, measured, running_tokens, sharded
):
    """The mode's token bound splits unified decodes on either side of it by
    DP-agreed ``running_tokens``."""
    head, c = _threshold_head(monkeypatch, mode, bound, running_tokens, measured)
    assert head._can_use_dp_sharded_head(c) is sharded


@pytest.mark.parametrize(
    "mode, bound, expected, calibrate",
    [
        ("all2all", None, None, True),
        ("allgather", None, None, True),
        ("argmax", None, None, False),
        ("default", None, None, False),
        ("all2all", 0, None, False),
        ("allgather", 100, 100, False),
        ("argmax", 100, None, False),
    ],
)
def test_head_bound_is_resolved_once_per_mode(
    monkeypatch, mode, bound, expected, calibrate
):
    """The head resolves its mode, its bound and whether warmup measures it
    at init: an env changed afterwards does not move a step's verdict (no env
    parse per decode step)."""
    _set_head_envs(monkeypatch, mode, bound)
    monkeypatch.setattr(eh, "is_plugin_mode", lambda: False)
    monkeypatch.setattr(
        eh, "get_dp_group", lambda: types.SimpleNamespace(world_size=DP)
    )
    head = eh.ParallelLMHead.__new__(eh.ParallelLMHead)
    head.tp_size, head.num_embeddings = 1, DP * VOCAB_SHARD_SIZE
    head._init_dp_head()
    assert head.dp_head_mode == mode
    assert head.dp_head_max_tokens == expected
    assert head.dp_head_calibrate is calibrate
    head, c = _threshold_head(monkeypatch, mode, bound, 65, measured=64)
    verdict = head._can_use_dp_sharded_head(c)
    _set_head_envs(monkeypatch, "allgather" if mode == "all2all" else "all2all", 1)
    assert head._can_use_dp_sharded_head(c) is verdict
    assert head.dp_head_mode == mode


def test_head_without_dp_shards_has_no_bound(monkeypatch):
    """A head that does not shard the vocab (TP > 1 here) is unbounded and
    left out of the calibration, so the mixed profile adds no at-bound probe
    for it and warmup times nothing."""
    _set_head_envs(monkeypatch, "all2all", None)
    monkeypatch.setattr(eh, "is_plugin_mode", lambda: False)
    monkeypatch.setattr(
        eh, "get_dp_group", lambda: types.SimpleNamespace(world_size=DP)
    )
    head = eh.ParallelLMHead.__new__(eh.ParallelLMHead)
    head.tp_size, head.num_embeddings = 2, DP * VOCAB_SHARD_SIZE
    head._init_dp_head()
    assert not head.dp_shards_vocab
    assert head.dp_head_max_tokens is None and not head.dp_head_calibrate


def test_dwdp_head_has_no_bound(monkeypatch):
    """A DWDP engine steps alone (`dp_lockstep` False), so its head never
    shards the vocab: no bound, no warmup calibration (a collective its peers
    would not join) and no at-bound probe."""
    _set_head_envs(monkeypatch, "all2all", None)
    monkeypatch.setattr(eh, "is_plugin_mode", lambda: False)
    monkeypatch.setattr(
        eh, "get_dp_group", lambda: types.SimpleNamespace(world_size=DP)
    )
    monkeypatch.setattr(eh, "dp_lockstep", lambda config: False)
    head = eh.ParallelLMHead.__new__(eh.ParallelLMHead)
    head.tp_size, head.num_embeddings = 1, DP * VOCAB_SHARD_SIZE
    head._init_dp_head()
    assert not head.dp_shards_vocab
    assert head.dp_head_max_tokens is None and not head.dp_head_calibrate


@pytest.mark.parametrize("bound", [None, 64])
def test_head_that_bypasses_the_dispatch_has_no_bound(monkeypatch, bound):
    """A head whose own forward never takes the DP-sharded dispatch
    (`dp_sharded_dispatch = False`, e.g. MuseSparkLMHead) gets no bound and is
    not calibrated at warmup, even where the vocab would shard over DP."""
    from atom.models.muse_spark.model import MuseSparkLMHead

    _set_head_envs(monkeypatch, "all2all", bound)
    monkeypatch.setattr(eh, "is_plugin_mode", lambda: False)
    monkeypatch.setattr(
        eh, "get_dp_group", lambda: types.SimpleNamespace(world_size=DP)
    )
    assert MuseSparkLMHead.dp_sharded_dispatch is False
    head = MuseSparkLMHead.__new__(MuseSparkLMHead)
    head.tp_size, head.num_embeddings = 1, DP * VOCAB_SHARD_SIZE
    head._init_dp_head()
    assert head.dp_shards_vocab
    assert head.dp_head_max_tokens is None and not head.dp_head_calibrate


@pytest.mark.parametrize("running_tokens", [63, 64, 65, 96, 630])
def test_head_threshold_verdict_is_dp_consistent(monkeypatch, running_tokens):
    """Every DP rank of one step reaches the same verdict, whatever its own row
    count: ranks hold anywhere from 0 to ``running_tokens`` real rows, but the
    threshold reads only the DP-agreed ``running_tokens``, the height the
    sharded head's collective pads every rank to. A split verdict would leave
    the sharded ranks waiting in that collective forever."""
    verdicts = set()
    for local_rows in sorted({0, 1, running_tokens // 2, running_tokens}):
        head, c = _threshold_head(
            monkeypatch, "all2all", None, running_tokens, measured=64
        )
        c.scheduled_bs = local_rows
        c.scheduled_tokens = local_rows
        verdicts.add(head._can_use_dp_sharded_head(c))
    assert verdicts == {running_tokens <= 64}


# ------------------------------------------------------ warmup calibration ---
@pytest.mark.parametrize(
    "max_tokens, expected",
    [
        (0, [1]),
        (1, [1]),
        (7, [1, 2, 4, 7]),
        (64, [1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 56, 64]),
        (63, [1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 56, 63]),
        (256, None),
        (896, None),
    ],
)
def test_calibration_ladder_ends_at_the_largest_decode(max_tokens, expected):
    """The ladder stops at the rank's largest decode (no larger step exists)
    and is the full ladder beyond it."""
    full = list(eh.DP_LM_HEAD_CALIBRATION_LADDER)
    if expected is None:
        expected = full
    assert eh.dp_lm_head_ladder(max_tokens) == expected


@pytest.mark.parametrize(
    "sharded, replicated, expected",
    [
        # Sharded wins through 32, loses from 48: the last win.
        ([1, 2, 3, 9], [5, 5, 5, 5], 32),
        # Never loses within the ladder: its maximum.
        ([1, 2, 3, 4], [5, 5, 5, 5], 48),
        # Loses at the first count: never shard.
        ([6, 2, 3, 4], [5, 5, 5, 5], 0),
        # A tie goes to the replicated GEMM (no collective).
        ([1, 5, 3, 4], [5, 5, 5, 5], 8),
        # A noisy win past the first loss does not lift the bound.
        ([1, 6, 3, 4], [5, 5, 5, 5], 8),
    ],
)
def test_bound_is_the_last_win_before_the_first_loss(sharded, replicated, expected):
    ladder = [8, 16, 32, 48]
    table = list(zip(ladder, sharded, replicated))
    assert eh.pick_dp_head_bound(table) == expected


def _rank_timings(rank, ladder):
    """A made-up per-rank (sharded, replicated) us at each count: sharded
    grows with the tokens, replicated is flat; rank 3's GPU runs the
    replicated GEMM slower, so on its own timings it would shard further."""
    replicated = 200.0 + (60.0 if rank == 3 else 0.0) + rank
    return {m: (90.0 + 2.0 * m + rank, replicated) for m in ladder}


def test_calibration_bound_agrees_across_dp_ranks():
    """Each rank times its own (different) costs, but picks the bound only
    from the DP maximum of every point, so all ranks pick the same bound and
    run the same points (each point is a collective)."""
    ladder = eh.dp_lm_head_ladder(256)
    timings = [_rank_timings(r, ladder) for r in range(8)]
    local = [
        eh.pick_dp_head_bound([(m, *timings[r][m]) for m in ladder]) for r in range(8)
    ]
    assert len(set(local)) > 1  # the ranks' own timings disagree
    results = []
    for rank in range(8):
        current = []

        def time_point(tokens, rank=rank, current=current):
            current[:] = [tokens]
            return list(timings[rank][tokens])

        def dp_max(values, current=current):
            tokens = current[0]
            return [max(t[tokens][i] for t in timings) for i in range(len(values))]

        results.append(eh.calibrate_dp_head_bound(ladder, time_point, dp_max))
    assert all(r == results[0] for r in results)
    bound, table = results[0]
    # DP max: sharded 97 + 2m vs replicated 263 (rank 3) -> wins through
    # m = 80, loses at 88; one more point (96) is timed for the log.
    assert bound == 80
    assert [row[0] for row in table] == [m for m in ladder if m <= 96]


def test_calibration_stops_one_point_past_the_first_loss():
    """A loss that repeats fixes the bound; one more point is timed for the
    log, then the ladder stops."""
    ladder = [1, 2, 4, 8, 12, 16]
    timed = []

    def time_point(tokens):
        timed.append(tokens)
        return [10.0 * tokens, 45.0]

    bound, table = eh.calibrate_dp_head_bound(ladder, time_point, lambda v: v)
    # 8 loses, and again each time after the next two counts ran.
    assert bound == 4 and timed == [1, 2, 4, 8] + [12, 16, 8] * 3 + [12]
    assert table[-1] == (12, 120.0, 45.0)


def _calibrate_on_ranks(ladder, cost, slow=lambda call, rank: 1.0, ranks=8):
    """`calibrate_dp_head_bound` on ``ranks`` ranks: rank r's call number c takes
    ``cost(tokens)``, its sharded time times ``slow(c, r)``. Every rank must time
    the same points in the same order: each one is a collective, and so is the
    reduction. -> ``(bound, table, losses, timed)``."""
    results = []
    for rank in range(ranks):
        timed, reduced, losses = [], [], []

        def times(call, of_rank, timed=timed):
            sharded, replicated = cost(timed[call])
            return [sharded * slow(call, of_rank) + of_rank, replicated + of_rank]

        def time_point(tokens, rank=rank, timed=timed, times=times):
            timed.append(tokens)
            return times(len(timed) - 1, rank)

        def dp_max(values, rank=rank, timed=timed, reduced=reduced, times=times):
            call = len(timed) - 1
            assert values == times(call, rank)  # reduces the timing just made
            reduced.append(call)
            return [max(times(call, r)[i] for r in range(ranks)) for i in (0, 1)]

        bound, table = eh.calibrate_dp_head_bound(ladder, time_point, dp_max, losses)
        results.append((bound, table, losses, timed, reduced))
    assert all(r == results[0] for r in results)
    return results[0][:4]


def _usual_cost(tokens):
    """Made-up us: sharded grows with the tokens and wins through 48 of them,
    replicated is flat."""
    return 100.0 + 2.0 * tokens, 200.0


@pytest.mark.parametrize("slow_rank", [None, 3])
@pytest.mark.parametrize("first, count", [(0, 1), (0, 2), (0, 4), (4, 1), (5, 3)])
def test_a_slow_spell_does_not_end_the_calibration(first, count, slow_rank):
    """The sharded head at 3 times its time for ``count`` timings from number
    ``first`` on, on all ranks or on one: the bound is the usual one, on every
    rank, and the slow timings are there for the log."""

    def slow(call, rank):
        hit = first <= call < first + count and slow_rank in (None, rank)
        return 3.0 if hit else 1.0

    ladder = eh.dp_lm_head_ladder(256)
    usual, usual_table, usual_losses, _ = _calibrate_on_ranks(ladder, _usual_cost)
    bound, table, losses, _ = _calibrate_on_ranks(ladder, _usual_cost, slow)
    assert usual == bound == 48 and table == usual_table
    assert {m for m, *_ in usual_losses} == {56}  # the real loss alone
    assert losses[0][0] == ladder[first] and losses[0][1] >= 3.0 * 102
    assert losses[-len(usual_losses) :] == usual_losses


@pytest.mark.parametrize("ladder_max", [1, 2, 96, 256])
def test_a_real_loss_at_the_first_count_never_shards(ladder_max):
    """Where sharding loses everywhere the bound stays 0, after a few points,
    also on a ladder with no other count to run in between."""
    ladder = eh.dp_lm_head_ladder(ladder_max)
    bound, table, losses, timed = _calibrate_on_ranks(ladder, lambda m: (200.0, 150.0))
    assert bound == 0 and [row[0] for row in table] == ladder[:2]
    assert losses == [(1, 207.0, 157.0)] * eh.DP_LM_HEAD_LOSS_RETIMES
    assert len(timed) <= 11


def test_a_repeat_won_by_chance_does_not_save_a_count():
    """The two paths' best times are compared, not the last timing of each and
    not the sharded best against the last replicated one: the second timing
    alone would win, and so would 160 against the third's 170."""
    timings = iter([(200.0, 150.0), (160.0, 165.0)] + [(200.0, 170.0)] * 2)

    def time_point(tokens):
        return next(timings) if tokens == 1 else (200.0, 170.0)

    losses = []
    bound, table = eh.calibrate_dp_head_bound([1, 2, 4], time_point, tuple, losses)
    assert bound == 0 and table[0] == (1, 160.0, 150.0)
    assert losses == [(1, 200.0, 150.0), (1, 160.0, 165.0), (1, 200.0, 170.0)]


def test_a_real_loss_at_the_last_count():
    """No count follows the ladder's last one: the ones before it run between."""
    ladder = [1, 2, 4, 8]

    def cost(tokens):
        return 100.0 if tokens < 8 else 200.0, 150.0

    bound, table, _, timed = _calibrate_on_ranks(ladder, cost)
    assert bound == 4 and len(table) == 4
    assert timed == ladder + [2, 4, 8] * eh.DP_LM_HEAD_LOSS_RETIMES


@pytest.mark.parametrize("ladder", [[1, 2, 4, 8], [1, 2], [1]])
def test_the_time_of_a_repeat_counts_all_it_ran(monkeypatch, ladder):
    """A repeat's seconds hold the counts run before it, its own timing and the
    reduction; the first timing of a count is not in them."""
    clock = [0.0]
    fake = types.SimpleNamespace(perf_counter=lambda: clock[0])
    monkeypatch.setattr(eh, "time", fake)

    def time_point(tokens):
        clock[0] += tokens
        return 200.0, 150.0

    def dp_max(values):
        clock[0] += 0.5
        return values

    repeat_s = []
    eh.calibrate_dp_head_bound(ladder, time_point, dp_max, repeat_s=repeat_s)
    one = sum(ladder[1:3]) + 1 + 0.5
    assert repeat_s == [one] * eh.DP_LM_HEAD_LOSS_RETIMES
    # Nothing lost, nothing repeated.
    won = []
    eh.calibrate_dp_head_bound(ladder, lambda m: (1.0, 2.0), dp_max, repeat_s=won)
    assert won == []


def test_calibrate_dp_head_times_the_real_paths(monkeypatch):
    """`calibrate_dp_head` times this head's own sharded path at the ladder's
    height on every rank (`max_num_tokens`), against `local_logits`, sets the bound
    from the DP-reduced table and stops asking for calibration."""
    _set_head_envs(monkeypatch, "all2all", None)
    monkeypatch.setattr(eh, "is_plugin_mode", lambda: False)
    monkeypatch.setattr(
        eh,
        "get_dp_group",
        lambda: types.SimpleNamespace(world_size=DP, device_group=None),
    )
    head = eh.ParallelLMHead.__new__(eh.ParallelLMHead)
    torch.nn.Module.__init__(head)
    head.tp_size, head.num_embeddings = 1, DP * VOCAB_SHARD_SIZE
    head.weight = torch.zeros(8, 4, dtype=torch.bfloat16)
    head.bias = None
    head._init_dp_head()
    assert head.dp_head_calibrate
    calls = []

    def sharded_path(x, mode, max_num_tokens=None):
        calls.append(("sharded", mode, x.shape[0], max_num_tokens))
        # all2all's layout: the shards strided, so the sampler's reshape copies
        return torch.zeros(DP, x.shape[0], VOCAB_SHARD_SIZE).transpose(0, 1)

    def local_logits(x, out=None):
        calls.append(("replicated", x.shape[0]))
        return torch.zeros(x.shape[0], DP * VOCAB_SHARD_SIZE)

    head._dp_sharded_logits = sharded_path
    head.local_logits = local_logits

    def fake_time(fn, x, align, warmup, iters, rounds):
        logits = fn(x)
        m = x.shape[0]
        # Both paths are timed up to the sampler's input: each token's logits
        # contiguous (`Sampler.forward`'s reshape, a copy for all2all's shards).
        assert logits.shape == (m, DP * VOCAB_SHARD_SIZE) and logits.is_contiguous()
        return [10.0 * m if fn.__name__ == "sharded" else 100.0]

    reduced = []
    monkeypatch.setattr(eh, "_time_us", fake_time)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(
        torch.distributed,
        "all_reduce",
        lambda t, op=None, group=None: reduced.append((t.clone(), op)),
    )
    ladder = [1, 4, 8, 12, 16, 24]
    bound, table = head.calibrate_dp_head(ladder, warmup=2)
    assert bound == head.dp_head_max_tokens == 8
    assert not head.dp_head_calibrate
    # Stops one point past the first loss (12).
    assert [row[0] for row in table] == [1, 4, 8, 12, 16]
    # One MAX reduction of (sharded, replicated) per timed point, 12's repeats
    # included; the losses it repeated are kept for the log.
    maxes = [t for t, op in reduced if op is not None]
    retimes = eh.DP_LM_HEAD_LOSS_RETIMES
    assert len(maxes) == len(table) + retimes
    assert all(t.shape == (2, 1) for t in maxes)
    assert head.dp_head_losses == [(12, 120.0, 100.0)] * retimes
    assert len(head.dp_head_repeat_s) == retimes
    assert ("sharded", "all2all", 12, 12) in calls and ("replicated", 12) in calls
    # The untimed warm pass covers the whole ladder, both paths, before timing.
    warm = calls[: 2 * 2 * len(ladder)]
    assert [c for c in warm if c[0] == "replicated"] == [
        ("replicated", m) for m in ladder for _ in range(2)
    ]


def test_calibration_reduces_each_round_over_dp_before_the_best(monkeypatch):
    """A lockstep round costs its slowest rank: each round's times are reduced
    over DP first, then the best reduced round is the path's time. Replicated
    rounds (100, 200, 200) here and (200, 100, 200) on the peer cost 200 every
    round, so a sharded head at 150 wins; each rank's own best (100) first
    would have it lose."""
    _set_head_envs(monkeypatch, "all2all", None)
    monkeypatch.setattr(eh, "is_plugin_mode", lambda: False)
    monkeypatch.setattr(
        eh,
        "get_dp_group",
        lambda: types.SimpleNamespace(world_size=DP, device_group=None),
    )
    head = eh.ParallelLMHead.__new__(eh.ParallelLMHead)
    torch.nn.Module.__init__(head)
    head.tp_size, head.num_embeddings = 1, DP * VOCAB_SHARD_SIZE
    head.weight = torch.zeros(8, 4, dtype=torch.bfloat16)
    head.bias = None
    head._init_dp_head()
    head._dp_sharded_logits = lambda x, mode, max_num_tokens=None: x
    head.local_logits = lambda x, out=None: x

    def fake_time(fn, x, align, warmup, iters, rounds):
        if fn.__name__ == "sharded":
            return [150.0, 150.0, 150.0]
        return [100.0, 200.0, 200.0]

    peer = torch.tensor([[150.0, 150.0, 150.0], [200.0, 100.0, 200.0]])

    def all_reduce(t, op=None, group=None):
        if op is not None:
            t.copy_(torch.maximum(t, peer.to(t.dtype)))

    monkeypatch.setattr(eh, "_time_us", fake_time)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    bound, table = head.calibrate_dp_head([1, 2], warmup=0)
    assert table[0] == (1, 150.0, 200.0)
    assert bound == 2


def test_calibration_agrees_over_the_cp_group(monkeypatch):
    """Context parallelism puts each CP peer in its own DP group, yet the
    peers run the same probes: each round is MAX-reduced over the DP group,
    then over the CP group, so two DP groups with different crossovers (here
    this group's sharded head wins through 2 tokens, the peer group's only
    through 1) read one table and pick one bound."""
    _set_head_envs(monkeypatch, "all2all", None)
    monkeypatch.setattr(eh, "is_plugin_mode", lambda: False)
    monkeypatch.setattr(eh, "get_pcp_world_size", lambda: 2)
    monkeypatch.setattr(
        eh, "get_pcp_group", lambda: types.SimpleNamespace(device_group="cp")
    )
    monkeypatch.setattr(
        eh,
        "get_dp_group",
        lambda: types.SimpleNamespace(world_size=DP, device_group="dp"),
    )
    head = eh.ParallelLMHead.__new__(eh.ParallelLMHead)
    torch.nn.Module.__init__(head)
    head.tp_size, head.num_embeddings = 1, DP * VOCAB_SHARD_SIZE
    head.weight = torch.zeros(8, 4, dtype=torch.bfloat16)
    head.bias = None
    head._init_dp_head()
    head._dp_sharded_logits = lambda x, mode, max_num_tokens=None: x
    head.local_logits = lambda x, out=None: x

    def fake_time(fn, x, align, warmup, iters, rounds):
        m = x.shape[0]
        return [40.0 * m] if fn.__name__ == "sharded" else [100.0]

    peer_sharded = {1: 60.0, 2: 120.0, 4: 240.0}  # the peer DP group's max
    groups = []

    def all_reduce(t, op=None, group=None):
        if op is None:
            return
        groups.append(group)
        if group == "cp":
            peer = torch.tensor([[peer_sharded[current[0]]], [100.0]])
            t.copy_(torch.maximum(t, peer.to(t.dtype)))

    current = [0]

    def timed(fn, x, *args):
        current[0] = x.shape[0]
        return fake_time(fn, x, *args)

    monkeypatch.setattr(eh, "_time_us", timed)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    bound, table = head.calibrate_dp_head([1, 2, 4], warmup=0)
    # Own group alone: 40/80 < 100 -> bound 2; with the peer: 60 wins, 120 loses.
    assert bound == 1
    assert table[1] == (2, 120.0, 100.0)
    assert groups[:2] == ["dp", "cp"]


class _ThreadDP:
    """DP ranks as threads: `torch.distributed.all_reduce` over every rank's
    tensor (MAX or SUM), each rank its own `get_dp_group()`."""

    def __init__(self, size):
        self.size = size
        self.local = threading.local()
        self.barrier = threading.Barrier(size, timeout=20)
        self.slots = [None] * size

    def group(self):
        return self.local.group

    def all_reduce(self, t, op=None, group=None):
        self.slots[group.rank] = t.clone()
        self.barrier.wait()
        stacked = torch.stack(self.slots)
        is_max = op == torch.distributed.ReduceOp.MAX
        out = stacked.amax(0) if is_max else stacked.sum(0)
        self.barrier.wait()
        t.copy_(out)

    def run(self, fn):
        """``fn(rank)`` on every rank at once -> each rank's result. A rank
        that fails breaks the barrier, so its peers stop waiting for it; the
        failure re-raised is that rank's own, not a peer's BrokenBarrierError."""

        def worker(rank):
            self.local.group = types.SimpleNamespace(
                world_size=self.size,
                rank_in_group=rank,
                device_group=types.SimpleNamespace(rank=rank),
            )
            returned = False
            try:
                result = fn(rank)
                returned = True
                return result
            finally:
                if not returned:
                    self.barrier.abort()

        with ThreadPoolExecutor(max_workers=self.size) as pool:
            futures = [pool.submit(worker, rank) for rank in range(self.size)]
        errors = [f.exception() for f in futures if f.exception() is not None]
        for e in errors:
            if not isinstance(e, threading.BrokenBarrierError):
                raise e
        return [f.result() for f in futures]


# Made-up per-rank us at ``m`` tokens per rank, replicated flat at 100: rank 0
# alone would shard through 24 tokens, rank 1 only through 16. The DP-max
# table (sharded 6m) gives 16 on every rank.
_SHARDED_US = (4.0, 6.0)


@pytest.mark.parametrize("env_bound", [None, 24])
@pytest.mark.parametrize("mtp_k, ladder_max", [(0, 32), (3, 96)])
def test_maybe_warmup_calibrates_dp_heads_before_warmup(
    monkeypatch, env_bound, mtp_k, ladder_max
):
    """The real `_maybe_warmup` path on 2 DP ranks (GPU timing and the DP
    all-reduce faked): calibration runs before `warmup_model`, only for the
    `ParallelLMHead` that takes the DP-sharded dispatch and has no env bound,
    with the ladder capped at the largest decode a rank can schedule (32 x 1
    tokens without a drafter; 96 // 4 = 24 x 4 with MTP3), and every rank
    ends with the same bound from the DP-reduced timings. Warmup's decodes
    then see that bound, the sharded head's at-bound probe included."""
    mr = load_module("atom.model_engine.model_runner")
    dp = _ThreadDP(2)
    _set_head_envs(monkeypatch, "all2all", env_bound)
    monkeypatch.setattr(eh, "is_plugin_mode", lambda: False)
    monkeypatch.setattr(eh, "get_dp_group", dp.group)
    monkeypatch.setattr(mr, "get_dp_group", dp.group)
    monkeypatch.setattr(
        mr, "get_tp_group", lambda: types.SimpleNamespace(rank_in_group=0)
    )
    monkeypatch.setattr(torch.distributed, "all_reduce", dp.all_reduce)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(mr.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(mr.torch.cuda, "reset_peak_memory_stats", lambda: None)

    clock = threading.local()  # each rank's own: 1 ms for each path timed
    now = types.SimpleNamespace(perf_counter=lambda: getattr(clock, "ms", 0) / 1000)
    monkeypatch.setattr(eh, "time", now)

    def fake_time(fn, x, align, warmup, iters, rounds):
        align()  # the real per-round DP alignment, a collective
        clock.ms = getattr(clock, "ms", 0) + 1
        if fn.__name__ == "replicated":
            return [100.0]
        return [_SHARDED_US[dp.group().rank_in_group] * x.shape[0]]

    monkeypatch.setattr(eh, "_time_us", fake_time)
    logged = []
    monkeypatch.setattr(mr.logger, "info", lambda msg, *args: logged.append(msg))

    class _BypassHead(eh.ParallelLMHead):
        dp_sharded_dispatch = False  # e.g. MuseSparkLMHead

    def new_head(cls):
        head = cls.__new__(cls)
        torch.nn.Module.__init__(head)
        head.tp_size, head.num_embeddings = 1, DP * VOCAB_SHARD_SIZE
        head.weight = torch.nn.Parameter(torch.zeros(8, 4), False)
        head.bias = None
        head._dp_sharded_logits = lambda x, mode, max_num_tokens=None: x
        head.local_logits = lambda x, out=None: x
        head._init_dp_head()
        return head

    def rank_main(rank):
        events = []
        head, bypass = new_head(eh.ParallelLMHead), new_head(_BypassHead)
        for h, name in ((head, "head"), (bypass, "bypass")):
            real = h.calibrate_dp_head

            def calibrate(ladder, _real=real, _name=name, **kw):
                events.append(("calibrate", _name, list(ladder)))
                return _real(ladder, **kw)

            h.calibrate_dp_head = calibrate
        runner = mr.ModelRunner.__new__(mr.ModelRunner)
        runner.config = types.SimpleNamespace(
            model="test",
            max_model_len=128,
            max_num_seqs=32,
            max_num_batched_tokens=96,
            enable_dp_attention=True,
            enable_mixed_prefill_decode=False,
            enable_tbo_decode=False,
            prefill_context_parallel_size=1,
            parallel_config=types.SimpleNamespace(data_parallel_size=2),
            enable_dwdp=False,
            pipeline_parallel_size=1,
            speculative_config=(
                types.SimpleNamespace(
                    use_dspark=lambda: False, num_speculative_tokens=mtp_k
                )
                if mtp_k
                else None
            ),
        )
        if mtp_k:
            runner.drafter = types.SimpleNamespace(mtp_k=mtp_k, is_block_drafter=False)
        runner.block_size, runner.label = 16, f"rank{rank}"
        runner.model = torch.nn.Sequential(head, bypass)
        runner.tokenID_processor = types.SimpleNamespace(
            clean=lambda: None, is_pd_producer=False
        )
        runner.forward = lambda batch: events.append(
            (
                "forward",
                batch.total_tokens_num if not batch.has_prefill else None,
                head.dp_head_max_tokens,
            )
        )
        runner._maybe_warmup()
        return events, head.dp_head_max_tokens, bypass.dp_head_max_tokens

    results = dp.run(rank_main)
    width = 1 + mtp_k
    ladder = eh.dp_lm_head_ladder(ladder_max)
    assert ladder[-1] == ladder_max
    bound = 16 if env_bound is None else env_bound
    # Rank 0 alone logs it, with the timings that led to the repeats: 24 loses.
    lines = [m for m in logged if m.startswith("DP lm_head all2all calibration")]
    assert len(lines) == (env_bound is None)
    if lines:
        assert "; bound 16 (" in lines[0]
        repeats = ", ".join(["24: 144/100"] * eh.DP_LM_HEAD_LOSS_RETIMES)
        # Two paths for 24 and for each of the up to two counts after it.
        after = len(ladder[ladder.index(24) + 1 :][:2])
        repeat_ms = eh.DP_LM_HEAD_LOSS_RETIMES * 2 * (after + 1)
        assert lines[0].endswith(
            f" ms, {repeat_ms} ms of it in repeats); "
            f"timings that led to a repeat: {repeats}"
        )
    for events, head_bound, bypass_bound in results:
        assert head_bound == bound and bypass_bound is None
        forwards = [e for e in events if e[0] == "forward"]
        if env_bound is None:
            # Calibrated once, the dispatch-taking head only, before any
            # warmup forward, with the capped ladder.
            assert events[0] == ("calibrate", "head", ladder)
            assert [e for e in events if e[0] == "calibrate"] == [events[0]]
        else:
            assert all(e[0] == "forward" for e in events)
        # Every warmup forward already sees the final bound.
        assert {e[2] for e in forwards} == {bound}
        # Prefill, the maximum decode (replicated), then the sharded head's
        # largest decode, within the bound.
        decode_tokens = [e[1] for e in forwards[1:]]
        assert decode_tokens == [ladder_max, bound // width * width]


# ------------------------------------- PP + DP probes through prepare_model ---
_PROBE_DP, _PROBE_SEQS, _PROBE_TOKENS = 8, 64, 4096


def _fake_step_sync(monkeypatch, mr):
    """Every DP peer schedules the same batch (the DP all-gather returns this
    rank's row for each), before graph capture, and the head's step context
    carries DP metadata."""

    def all_gather(outputs, local, group=None):
        for output in outputs:
            output.copy_(local)

    monkeypatch.setattr(torch.distributed, "all_gather", all_gather)
    monkeypatch.setattr(
        mr,
        "get_dp_group",
        lambda: types.SimpleNamespace(world_size=_PROBE_DP, cpu_group=None),
    )
    monkeypatch.setattr(
        mr, "get_forward_context", lambda: types.SimpleNamespace(context=None)
    )
    monkeypatch.setattr(
        eh,
        "get_forward_context",
        lambda: types.SimpleNamespace(dp_metadata=object()),
    )
    monkeypatch.setattr(
        load_module("atom.utils.region_graph").TokenGraph,
        "captured_sizes",
        staticmethod(lambda phase=None: ()),
    )
    for name in ("empty_cache", "reset_peak_memory_stats", "synchronize"):
        monkeypatch.setattr(torch.cuda, name, lambda: None)


def _bounded_head(bound):
    head = eh.ParallelLMHead.__new__(eh.ParallelLMHead)
    torch.nn.Module.__init__(head)
    head.dp_shards_vocab, head.dp_head_max_tokens = True, bound
    return head


def _probe_runner(mr, *, pp_size, spec_k, head, drafter):
    """A DP8 runner on one PP stage (``head`` and ``drafter`` None on a stage
    without them) whose `forward` is the real `prepare_model`, host staging
    faked. Returns ``(runner, settled)``: each decode forward's batch and the
    mode `ForwardMode.decide` settled for it (ladder [0], eager)."""
    runner = mr.ModelRunner.__new__(mr.ModelRunner)
    runner.config = types.SimpleNamespace(
        model="test",
        max_model_len=8192,
        max_num_seqs=_PROBE_SEQS,
        max_num_batched_tokens=_PROBE_TOKENS,
        enable_dp_attention=True,
        enable_mixed_prefill_decode=False,
        enable_tbo=False,
        enable_tbo_decode=False,
        prefill_context_parallel_size=1,
        parallel_config=types.SimpleNamespace(data_parallel_size=_PROBE_DP),
        enable_dwdp=False,
        pipeline_parallel_size=pp_size,
        speculative_config=(
            types.SimpleNamespace(
                num_speculative_tokens=spec_k,
                use_dspark=lambda: bool(drafter and drafter.is_block_drafter),
            )
            if spec_k
            else None
        ),
    )
    if drafter is not None:
        runner.drafter = drafter
    runner.block_size, runner.label, runner.device = 16, "stage", "cpu"
    runner.model = torch.nn.Sequential(
        head if head is not None else torch.nn.Linear(2, 2)
    )
    runner.pool_plan = types.SimpleNamespace(entries_per_req={STATE_SLOT_CLASS: 2})
    runner.tokenID_processor = types.SimpleNamespace(
        clean=lambda: None,
        is_pd_producer=False,
        prepare_input_ids=lambda batch, q, group, **kw: None,
    )
    runner.enforce_eager = True
    runner.capture_sizes_np = np.asarray([0], dtype=np.int32)
    runner.running_tokens_per_dp_rank = np.zeros(_PROBE_DP, dtype=np.int32)
    runner.tbo_decode_graphs = False
    runner.prepare_sample = lambda batch, group, *_: (None, None, None, True, False)
    runner.h2d_groups = {"token_inputs": Mock()}
    runner.attn_metadata_builder = Mock(
        step_needs_eager=Mock(return_value=False),
        consumes_device_verdict=Mock(return_value=False),
        settles_spec_status=Mock(return_value=False),
        query_lengths=lambda batch, is_prefill, running_tokens: (
            np.asarray(batch.num_scheduled_tokens[: batch.total_seqs_num], np.int32),
            False,
        ),
    )
    modes, settled = [], []
    runner.prepare_inputs = lambda batch, ids, *, forward_mode, **kw: modes.append(
        forward_mode
    )

    def forward(batch):
        if not batch.has_prefill:
            runner.prepare_model(batch)
            settled.append((batch, modes[-1]))

    runner.forward = forward
    return runner, settled


def _assert_probes_settle(results, head, spec_k, bound):
    """Every stage ran the same two DP probes; the maximum decode keeps its
    full ``1 + spec_k`` span and settles above the bound (replicated head);
    the at-bound probe settles within it, so `_can_use_dp_sharded_head` takes
    the sharded path on every stage's settled mode."""
    width = 1 + spec_k
    at_bound = bound // width
    for settled in results:
        assert [(b.total_seqs_num_decode, m.max_seqlen_q) for b, m in settled] == [
            (_PROBE_SEQS, width),
            (at_bound, width),
        ]
        assert [b.num_spec_step for b, _ in settled] == [spec_k] * 2
        (top, top_mode), (_, probe_mode) = settled
        assert list(top.num_scheduled_tokens) == [width] * _PROBE_SEQS
        if spec_k:
            assert all(len(d) == spec_k for d in top.scheduled_spec_decode_tokens)
        assert top_mode.running_tokens == _PROBE_SEQS * width > bound
        assert not head._can_use_dp_sharded_head(top_mode)
        assert probe_mode.running_tokens_are_unified and not probe_mode.is_prefill
        assert probe_mode.running_tokens == at_bound * width <= bound
        assert head._can_use_dp_sharded_head(probe_mode)


@pytest.mark.parametrize("bound", [16, 18])
def test_pp_dp_spec_warmup_probes_settle_through_prepare_model(monkeypatch, bound):
    """Default warmup, PP2 x DP8 with MTP3: only the last stage holds the
    head and the drafter. Both stages run as threads, the PP MAX is a real
    all-reduce between them, and each stage's DP decode probes
    (`dp_decode_probe_shapes`) go through the real `prepare_model` /
    `ForwardMode.decide`. The stage without the drafter still schedules the
    full draft span, and the at-bound probe is eligible for the sharded head
    on both stages."""
    mr = load_module("atom.model_engine.model_runner")
    mp = load_module("atom.model_engine.mixed_profile")
    pp = _ThreadDP(2)
    monkeypatch.setattr(mp, "_pp_group", pp.group)
    monkeypatch.setattr(torch.distributed, "all_reduce", pp.all_reduce)
    _fake_step_sync(monkeypatch, mr)
    spec_k, head = 3, _bounded_head(bound)

    def stage_main(stage):
        last = stage == 1
        runner, settled = _probe_runner(
            mr,
            pp_size=2,
            spec_k=spec_k,
            head=head if last else None,
            drafter=(
                types.SimpleNamespace(
                    mtp_k=spec_k, is_block_drafter=False, uses_confidence_schedule=False
                )
                if last
                else None
            ),
        )
        runner.warmup_model()
        return settled

    _assert_probes_settle(pp.run(stage_main), head, spec_k, bound)


@pytest.mark.parametrize("pp_size, spec_k", [(2, 0), (1, 3)])
def test_mixed_profile_dp_probes_settle_through_batch_and_prepare_model(
    monkeypatch, pp_size, spec_k
):
    """Mixed memory profile: the DP decode probes it profiles
    (`_profile_shapes`, from `dp_decode_probe_shapes`) built by the real
    `_batch` and run by `_run_synthetic_sequence` through the real
    `prepare_model`. PP2 x DP8 runs both stages as threads (the PP MAX a real
    all-reduce); speculation is DSpark K=3 on one stage, since the config
    refuses mixed speculative decoding with PP
    (`Config._validate_mixed_prefill_decode`). The maximum decode keeps its
    full draft span and lookahead pages; the at-bound probe is eligible for
    the sharded head on every stage."""
    mr = load_module("atom.model_engine.model_runner")
    mp = load_module("atom.model_engine.mixed_profile")
    pp = _ThreadDP(pp_size)
    monkeypatch.setattr(mp, "_pp_group", pp.group)
    monkeypatch.setattr(torch.distributed, "all_reduce", pp.all_reduce)
    _fake_step_sync(monkeypatch, mr)
    # 20 // width requests (20 x 1, 5 x 4) is no intermediate decode sample
    # (multiples of 16 // width), so only the DP probe list covers it.
    bound, head = 20, _bounded_head(20)

    def stage_main(stage):
        last = stage == pp_size - 1
        runner, settled = _probe_runner(
            mr,
            pp_size=pp_size,
            spec_k=spec_k,
            head=head if last else None,
            drafter=(
                types.SimpleNamespace(
                    mtp_k=spec_k,
                    is_block_drafter=True,
                    uses_confidence_schedule=False,
                    verify_scheduler=None,
                )
                if spec_k and last
                else None
            ),
        )
        runner.config.enable_mixed_prefill_decode = True
        profile = mp._profile_shapes(runner)
        probes = mp.dp_decode_probe_shapes(runner)
        assert len(probes) == 2 and set(probes) <= set(profile)
        mp._run_synthetic_sequence(
            runner, probes, lambda *a: None, long_context=False, pages=1 << 30
        )
        return settled

    results = pp.run(stage_main)
    _assert_probes_settle(results, head, spec_k, bound)
    lookahead = mp.draft_kv_lookahead(spec_k, block_drafter=True)
    for settled in results:
        top = settled[0][0]
        for context, table in zip(top.context_lens, top.block_tables):
            assert len(table) * 16 >= context + lookahead


@pytest.mark.parametrize(
    "raw, expected",
    [
        (None, None),
        ("", None),
        ("0", 0),
        ("12", 12),
        ("64", 64),
        ("256", 256),
        ("-3", None),
        ("abc", None),
    ],
)
def test_dp_lm_head_max_tokens_env(monkeypatch, raw, expected):
    """Unset (or unparsable / negative) is None: warmup measures the bound
    (`calibrate_dp_head`). A set value overrides that; 0 keeps every unified
    decode sharded."""
    from atom.utils import envs

    if raw is None:
        monkeypatch.delenv("ATOM_DP_LM_HEAD_MAX_TOKENS", raising=False)
    else:
        monkeypatch.setenv("ATOM_DP_LM_HEAD_MAX_TOKENS", raw)
    assert envs.ATOM_DP_LM_HEAD_MAX_TOKENS == expected
