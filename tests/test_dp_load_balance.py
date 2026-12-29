# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# Unit tests for CoreManager DP request load-balancing (engine_core_mgr).
#
# These exercise the pure routing/bookkeeping helpers in isolation via
# ``CoreManager.__new__`` — no engine cores, sockets, or GPU are created.
# CoreManager gets ``EngineCoreRequestType`` from the lightweight
# ``engine_core_protocol`` module and only lazy-imports the heavy ``EngineCore``
# (which pulls aiter) inside ``launch_engine_core``, so importing CoreManager
# here works on the CPU-only / mocked CI runner without any sys.modules stub;
# conftest.py supplies the atom.* / zmq stubs the import chain needs.

import pickle
from threading import Event, Lock, Thread

import pytest
from conftest import atom_config_double, with_min_load
from wait_helpers import WAIT_S

from atom.kv_transfer.offload.tier import OffloadTierProfile, PoolSharing
from atom.model_engine.dp_routing.backlog import BacklogLedger
from atom.model_engine.dp_routing.policies import PrefixCredit
from atom.model_engine.engine_core_mgr import (
    DP_LB_STRATEGIES,
    CoreManager,
)

# ── Helpers ────────────────────────────────────────────────────────────────


class _FakeSeq:
    """Minimal stand-in for Sequence: routing only reads id/num_prompt_tokens."""

    def __init__(
        self,
        seq_id,
        num_prompt_tokens=1,
        data_parallel_rank=None,
        dp_session_id=None,
        dp_parent_session_id=None,
    ):
        self.id = seq_id
        self.num_prompt_tokens = num_prompt_tokens
        self.prompt_hash_chain = None
        self.cache_seed = -1
        self.dp_session_id = dp_session_id
        self.dp_parent_session_id = dp_parent_session_id
        if data_parallel_rank is not None:
            self.data_parallel_rank = data_parallel_rank


def _make_mgr(
    n_ranks,
    strategy="least_tokens",
    req_equiv=512,
    session_affinity=False,
):
    """Build a bare CoreManager with just the routing state initialized."""
    mgr = CoreManager.__new__(CoreManager)
    mgr.label = "Engine Core Mgr"
    mgr.local_engine_count = n_ranks
    mgr._dp_lb_strategy = strategy
    mgr._dp_lb_req_equiv = req_equiv
    mgr._dp_session_affinity_enabled = session_affinity
    mgr._dp_session_owners = {}
    mgr._dp_session_prompt_tokens = {}
    mgr._dp_route_counters = {
        "affinity_new_total": 0,
        "affinity_owner_hit_total": 0,
        "affinity_spill_total": 0,
        "affinity_parent_ignored_total": 0,
        "explicit_total": 0,
        "load_balanced_total": 0,
    }
    mgr._rank_routed_total = [0] * n_ranks
    mgr._rank_rotation_cursor = 0
    mgr._rank_reqs = [0] * n_ranks
    mgr._rank_tokens = [0] * n_ranks
    mgr._seq_load = {}
    mgr._seq_id_to_callback = {}
    mgr._prefix_router = None
    mgr._lb_lock = Lock()
    mgr._backlog = BacklogLedger(n_ranks) if strategy == "share_cache" else None
    return mgr


def _note_charged(mgr, seq, rank):
    entry = mgr._seq_load.get(seq.id)
    mgr._backlog.note_charged(seq, rank, entry[2] if entry else 0)


def _route(mgr, seqs):
    """Replicate add_request's per-seq selection loop (hint > strategy)."""
    assigned = []
    with mgr._lb_lock:
        for seq in seqs:
            hint = getattr(seq, "data_parallel_rank", None)
            hint = int(hint) if hint is not None else None
            route = mgr._select_dp_rank_for_seq_locked(seq, hint)
            mgr._charge_seq_load_locked(seq, route.rank, credit=route.credit)
            assigned.append(route.rank)
    return assigned


# ── Tests ──────────────────────────────────────────────────────────────────


def test_least_requests_spreads_uniformly():
    mgr = _make_mgr(4, strategy="least_requests")
    seqs = [_FakeSeq(i, num_prompt_tokens=10) for i in range(8)]
    _route(mgr, seqs)
    # 8 uniform requests across 4 ranks -> 2 each.
    assert mgr._rank_reqs == [2, 2, 2, 2]


def test_least_requests_tiebreak_prefers_fewer_prompt_tokens():
    # Equal in-flight request count -> the prompt-token load breaks the tie.
    mgr = _make_mgr(2, strategy="least_requests")
    mgr._rank_reqs = [1, 1]
    mgr._rank_tokens = [500, 100]
    with mgr._lb_lock:
        rank = mgr._select_dp_rank_locked()
    assert rank == 1  # equal reqs -> pick the lighter-token rank


def test_least_requests_count_dominates_token_tiebreak():
    # Request count is the primary key: a rank with fewer requests wins even
    # when it carries far more prompt tokens.
    mgr = _make_mgr(2, strategy="least_requests")
    mgr._rank_reqs = [1, 3]
    mgr._rank_tokens = [10_000, 100]
    with mgr._lb_lock:
        rank = mgr._select_dp_rank_locked()
    assert rank == 0  # fewer requests wins despite the larger token load


def test_least_requests_tiebreak_then_count_primacy_over_route():
    # Seed equal counts but skewed tokens; routing should first even the token
    # load (tie-break), then request-count primacy takes over.
    mgr = _make_mgr(2, strategy="least_requests")
    mgr._rank_reqs = [1, 1]
    mgr._rank_tokens = [1000, 100]
    ranks = _route(mgr, [_FakeSeq("a", 100), _FakeSeq("b", 100)])
    # a: reqs tie (1,1) -> tokens 1000 vs 100 -> rank 1; now reqs=[1,2].
    # b: reqs 1 vs 2 -> rank 0 has fewer requests -> rank 0 (count primary).
    assert ranks == [1, 0]


def test_least_tokens_avoids_heavy_rank():
    # Pure token balance (req_equiv=0): a long prompt should keep that rank out
    # of rotation until the others accumulate comparable token load.
    mgr = _make_mgr(2, strategy="least_tokens", req_equiv=0)
    first = _route(mgr, [_FakeSeq("big", num_prompt_tokens=1000)])[0]
    other = 1 - first
    # Next several small requests must all go to the lighter rank.
    ranks = _route(mgr, [_FakeSeq(f"s{i}", num_prompt_tokens=100) for i in range(5)])
    assert all(r == other for r in ranks)
    assert mgr._rank_tokens[other] == 500
    assert mgr._rank_tokens[first] == 1000


def test_least_tokens_combined_signal_counts_requests():
    # With req_equiv>0 a rank holding many tiny requests still looks loaded, so
    # routing balances request count even when token counts are equal-ish.
    mgr = _make_mgr(2, strategy="least_tokens", req_equiv=512)
    ranks = _route(mgr, [_FakeSeq(i, num_prompt_tokens=1) for i in range(6)])
    # 6 near-zero-token requests -> alternate evenly by the req_equiv term.
    assert mgr._rank_reqs == [3, 3]
    assert sorted(ranks) == [0, 0, 0, 1, 1, 1]


def test_affinity_new_session_uses_token_load_before_stable_tiebreak():
    mgr = _make_mgr(3, session_affinity=True)
    expected = mgr._stable_session_rank("session-root")
    mgr._rank_tokens[expected] = 500_000
    rank = _route(
        mgr,
        [_FakeSeq("root", 1000, dp_session_id="session-root")],
    )[0]
    assert rank != expected
    assert mgr._rank_tokens[rank] == 1000
    assert mgr._dp_session_owners["session-root"] == rank


def test_affinity_hash_is_deterministic_across_managers():
    first = _make_mgr(8, session_affinity=True)
    second = _make_mgr(8, session_affinity=True)
    assert first._stable_session_rank("stable-correlation-id") == (
        second._stable_session_rank("stable-correlation-id")
    )
    assert first._select_new_session_rank_locked("stable-correlation-id") == (
        second._select_new_session_rank_locked("stable-correlation-id")
    )


def test_affinity_existing_session_always_uses_cache_owner():
    mgr = _make_mgr(2, session_affinity=True)
    mgr._dp_session_owners["s"] = 0
    # Even extreme transient backlog cannot move an existing session. Replaying
    # a long agent prefix is more expensive than waiting for its cache owner.
    mgr._rank_tokens = [10_000_000, 0]
    rank = _route(mgr, [_FakeSeq("turn", 1000, dp_session_id="s")])[0]
    assert rank == 0
    assert mgr._dp_route_counters["affinity_spill_total"] == 0


def test_affinity_later_turn_charges_only_prompt_growth():
    mgr = _make_mgr(2, session_affinity=True, req_equiv=512)
    first = _FakeSeq("first", 100_000, dp_session_id="s")
    second = _FakeSeq("second", 101_500, dp_session_id="s")

    owner = _route(mgr, [first])[0]
    mgr._mark_seq_prefill_complete(first.id)
    assert mgr._rank_tokens[owner] == 0

    assert _route(mgr, [second]) == [owner]
    assert mgr._rank_tokens[owner] == 1_500
    assert mgr._seq_load[second.id][2] == 1_500


def test_affinity_new_session_accounts_for_decode_pressure():
    mgr = _make_mgr(2, session_affinity=True, req_equiv=512)
    mgr._rank_reqs = [4, 0]
    mgr._rank_tokens = [0, 1_000]

    rank = _route(mgr, [_FakeSeq("new", 100, dp_session_id="new-session")])[0]
    # score(rank0)=2048, score(rank1)=1000 before the new request is charged.
    assert rank == 1


def test_affinity_routes_across_global_ranks_on_multinode_coordinator():
    mgr = _make_mgr(2, session_affinity=True)
    # A coordinator owns two local engines but routes across all four global
    # ranks. Routing state must use the global width so a remote rank can win.
    mgr.global_engine_count = 4
    mgr._rank_reqs = [0, 0, 0, 0]
    mgr._rank_tokens = [1000, 1000, 1000, 0]
    mgr._rank_routed_total = [0, 0, 0, 0]

    rank = _route(mgr, [_FakeSeq("new", 100, dp_session_id="global-session")])[0]

    assert rank == 3
    assert mgr._dp_session_owners["global-session"] == 3
    assert len(mgr.get_dp_router_statistics()["requests_per_rank"]) == 4


def test_affinity_child_is_independent_of_parent_cache_owner():
    mgr = _make_mgr(4, session_affinity=True)
    parent_owner = 0
    mgr._dp_session_owners["parent"] = parent_owner
    mgr._rank_tokens[parent_owner] = 100_000
    rank = _route(
        mgr,
        [
            _FakeSeq(
                "child-seq",
                100,
                dp_session_id="child",
                dp_parent_session_id="parent",
            )
        ],
    )[0]
    assert rank != parent_owner
    assert mgr._dp_session_owners["child"] == rank
    assert mgr._dp_session_owners["parent"] == parent_owner
    assert mgr._dp_route_counters["affinity_parent_ignored_total"] == 1


def test_affinity_child_does_not_reserve_parent_owner():
    mgr = _make_mgr(3, session_affinity=True)
    child_rank = _route(
        mgr,
        [
            _FakeSeq(
                "child-seq",
                100,
                dp_session_id="child",
                dp_parent_session_id="parent",
            )
        ],
    )[0]
    parent_rank = _route(
        mgr,
        [_FakeSeq("parent-seq", 100, dp_session_id="parent")],
    )[0]
    # The child's first-turn charge participates in the parent's independent
    # placement instead of reserving or forcing the parent owner.
    assert parent_rank != child_rank
    assert mgr._dp_session_owners["parent"] == parent_rank


def test_explicit_rank_is_authoritative_and_becomes_session_owner():
    mgr = _make_mgr(4, session_affinity=True)
    mgr._rank_tokens = [0, 0, 0, 100_000]
    rank = _route(
        mgr,
        [
            _FakeSeq(
                "explicit",
                100,
                data_parallel_rank=3,
                dp_session_id="s",
            )
        ],
    )[0]
    assert rank == 3
    assert mgr._dp_session_owners["s"] == 3


def test_dp_router_statistics_exposes_locality_and_rank_load():
    mgr = _make_mgr(4, session_affinity=True)
    session = "observed-session"
    ranks = _route(
        mgr,
        [
            _FakeSeq("first", 100, dp_session_id=session),
            _FakeSeq("second", 200, dp_session_id=session),
        ],
    )
    owner = ranks[0]

    stats = mgr.get_dp_router_statistics()
    assert stats["affinity_new_total"] == 1
    assert stats["affinity_owner_hit_total"] == 1
    assert stats["affinity_spill_total"] == 0
    assert stats["requests_per_rank"][owner] == 2
    assert stats["inflight_requests_per_rank"][owner] == 2
    # First turn charges 100; the sticky second turn charges only its 100-token
    # growth, not the full cached 200-token prompt.
    assert stats["queued_prefill_tokens_per_rank"][owner] == 200
    assert stats["session_count_per_rank"][owner] == 1


def test_release_restores_counts():
    mgr = _make_mgr(3, strategy="least_tokens")
    seqs = [_FakeSeq(i, num_prompt_tokens=50) for i in range(6)]
    _route(mgr, seqs)
    for seq in seqs:
        mgr._release_seq(seq.id)
    assert mgr._rank_reqs == [0, 0, 0]
    assert mgr._rank_tokens == [0, 0, 0]
    assert mgr._seq_load == {}


def test_release_is_idempotent_no_leak_no_negative():
    mgr = _make_mgr(2, strategy="least_tokens")
    _route(mgr, [_FakeSeq("a", num_prompt_tokens=20)])
    mgr._release_seq("a")
    # Second release (e.g. abort after finish) must be a no-op.
    mgr._release_seq("a")
    # Unknown id must also be a no-op.
    mgr._release_seq("never-seen")
    assert mgr._rank_reqs == [0, 0]
    assert mgr._rank_tokens == [0, 0]


def test_first_output_releases_prefill_tokens_but_not_request_count():
    mgr = _make_mgr(2, strategy="least_tokens")
    seq = _FakeSeq("a", num_prompt_tokens=20)
    _route(mgr, [seq])
    rank = mgr._seq_load[seq.id][0]

    mgr._mark_seq_prefill_complete(seq.id)
    mgr._mark_seq_prefill_complete(seq.id)  # idempotent across stream chunks
    assert mgr._rank_tokens[rank] == 0
    assert mgr._rank_reqs[rank] == 1

    mgr._release_seq(seq.id)
    assert mgr._rank_reqs == [0, 0]


def test_burst_does_not_dogpile_one_rank():
    mgr = _make_mgr(4, strategy="least_tokens")
    # A burst of identical requests dispatched back-to-back (optimistic +1 in
    # the same locked loop) must spread, not all land on rank 0.
    _route(mgr, [_FakeSeq(i, num_prompt_tokens=128) for i in range(4)])
    assert mgr._rank_reqs == [1, 1, 1, 1]


def test_round_robin_ignores_load():
    mgr = _make_mgr(3, strategy="round_robin")
    # Pre-skew load; round_robin must still rotate purely by cursor.
    mgr._rank_tokens = [10_000, 0, 0]
    mgr._rank_reqs = [50, 0, 0]
    ranks = _route(mgr, [_FakeSeq(i) for i in range(6)])
    assert ranks == [0, 1, 2, 0, 1, 2]


def test_explicit_hint_takes_priority_and_is_charged():
    mgr = _make_mgr(4, strategy="least_tokens")
    ranks = _route(
        mgr,
        [
            _FakeSeq("h", num_prompt_tokens=30, data_parallel_rank=2),
            _FakeSeq("auto", num_prompt_tokens=30),
        ],
    )
    assert ranks[0] == 2
    # Hinted rank's load is counted so it participates in future balancing.
    assert mgr._rank_reqs[2] >= 1
    assert mgr._rank_tokens[2] >= 30


def test_dispatch_sends_explicit_hint_to_exact_engine_rank():
    class _RecordingSocket:
        def __init__(self):
            self.messages = []

        def send_multipart(self, parts, copy=False):
            self.messages.append(parts)

    mgr = _make_mgr(4, strategy="least_requests")
    mgr.engine_core_identities = [b"e0", b"e1", b"e2", b"e3"]
    mgr.input_sockets = [_RecordingSocket() for _ in range(4)]
    # Make rank 3 the least attractive load-balanced destination. An explicit
    # mesh hint must still route there exactly.
    mgr._rank_reqs = [0, 0, 0, 10]
    mgr._rank_tokens = [0, 0, 0, 10_000]

    seq = _FakeSeq("sticky", num_prompt_tokens=100, data_parallel_rank=3)
    mgr._dispatch_to_dp_ranks([seq])

    assert [len(sock.messages) for sock in mgr.input_sockets] == [0, 0, 0, 1]
    request_type, dispatched = pickle.loads(mgr.input_sockets[3].messages[0][1])
    assert request_type.name == "ADD"
    assert [item.id for item in dispatched] == [seq.id]


def _least_kv_mgr(n_ranks, max_num_seqs, pools=(1_000,)):
    """A least_kv manager set up as at startup, each pool in `pools` reported
    by one rank's READY."""
    mgr = CoreManager.__new__(CoreManager)
    mgr._init_shared_state(
        atom_config_double(dp_load_balance="least_kv", max_num_seqs=max_num_seqs),
        label="Engine Core Mgr",
        local_engine_count=n_ranks,
    )
    for pool in pools:
        mgr._record_ready_payload({"max_pool_tokens": pool})
    return mgr


def _kv_seq(seq_id, prompt, max_tokens, rank=None):
    seq = _FakeSeq(seq_id, num_prompt_tokens=prompt, data_parallel_rank=rank)
    seq.max_tokens = max_tokens
    return seq


def _rank_kv(mgr):
    return mgr._get_dp_policy().rank_kv


def test_least_kv_places_by_the_fuller_of_slots_and_pool():
    # Rank 0 runs fewer requests but its pool is nearly full: least_requests
    # would pick it, least_kv places the long request on rank 1.
    mgr = _least_kv_mgr(2, max_num_seqs=8)
    _route(mgr, [_kv_seq("big", 800, 100, rank=0)])
    _route(mgr, [_kv_seq(f"s{i}", 50, 50, rank=1) for i in range(3)])
    assert (mgr._rank_reqs, _rank_kv(mgr)) == ([1, 3], [900, 300])
    assert _route(mgr, [_kv_seq("long", 200, 100)]) == [1]
    # Equal pools: the request slots decide.
    mgr = _least_kv_mgr(2, max_num_seqs=4)
    _route(mgr, [_kv_seq(f"t{i}", 10, 10, rank=0) for i in range(3)])
    _route(mgr, [_kv_seq("u", 10, 10, rank=1)])
    assert _route(mgr, [_kv_seq("small", 10, 10)]) == [1]


def test_least_kv_scores_every_rank_against_the_smallest_pool():
    mgr = _least_kv_mgr(2, max_num_seqs=8, pools=(2_000, 1_000))
    assert mgr._get_dp_policy().pool_tokens() == 1_000


def test_least_kv_without_a_reported_pool_places_by_slots():
    mgr = _least_kv_mgr(2, max_num_seqs=8, pools=())
    _route(mgr, [_kv_seq("big", 100_000, 100, rank=0)])
    _route(mgr, [_kv_seq(f"s{i}", 10, 10, rank=1) for i in range(2)])
    assert _route(mgr, [_kv_seq("next", 10, 10)]) == [0]


def test_least_kv_finish_abort_and_reset_release_its_charge():
    mgr = _least_kv_mgr(2, max_num_seqs=4)
    big = _kv_seq("big", 700, 100, rank=0)
    _route(mgr, [big])
    assert _route(mgr, [_kv_seq("x", 50, 50)]) == [1]
    # Finishing the big request frees rank 0's pool: it takes the next one.
    mgr._release_seq(big.id)
    assert _rank_kv(mgr) == [0, 100]
    assert _route(mgr, [_kv_seq("y", 50, 50)]) == [0]
    assert _rank_kv(mgr) == [100, 100]
    # An abort releases the load alone; the KV charge goes with it.
    mgr._release_load("y")
    assert _rank_kv(mgr) == [0, 100]
    mgr._release_load("y")  # idempotent
    assert _rank_kv(mgr) == [0, 100]
    mgr.reset_dp_router()
    policy = mgr._get_dp_policy()
    assert policy.rank_kv == [0, 0] and policy.seq_kv == {}


def test_least_kv_breaks_ties_by_requests_then_kv_then_turns():
    # Equal fill from the slots, equal request counts: the lighter KV wins.
    mgr = _least_kv_mgr(2, max_num_seqs=4)
    _route(mgr, [_kv_seq("a", 250, 50, rank=0)])
    _route(mgr, [_kv_seq("b", 50, 50, rank=1)])
    assert _route(mgr, [_kv_seq("c", 10, 10)]) == [1]
    # Equal fill (0.5), rank 0 by its slots, rank 1 by its KV: fewer requests
    # win over less KV.
    mgr = _least_kv_mgr(2, max_num_seqs=8)
    _route(mgr, [_kv_seq(f"s{i}", 20, 10, rank=0) for i in range(3)])
    _route(mgr, [_kv_seq("long", 300, 100, rank=1)])
    assert _route(mgr, [_kv_seq("next", 50, 50)]) == [1]
    # A full tie on an idle manager: the ranks take turns.
    mgr = _least_kv_mgr(2, max_num_seqs=4)
    placed = []
    for i in range(4):
        seq = _kv_seq(f"t{i}", 10, 10)
        placed += _route(mgr, [seq])
        mgr._release_seq(seq.id)
    assert placed == [0, 1, 0, 1]


def test_least_kv_runs_a_router_named_rank_there_and_charges_its_kv():
    mgr = _least_kv_mgr(2, max_num_seqs=4)
    _route(mgr, [_kv_seq(f"s{i}", 400, 50, rank=1) for i in range(2)])
    assert _route(mgr, [_kv_seq("named", 50, 10, rank=1)]) == [1]
    assert (mgr._rank_reqs, _rank_kv(mgr)) == ([0, 3], [0, 960])
    assert mgr._dp_route_counters["explicit_total"] == 3


def test_least_kv_refuses_session_affinity(monkeypatch):
    monkeypatch.setenv("ATOM_DP_SESSION_AFFINITY", "1")
    with pytest.raises(ValueError, match="least_kv and ATOM_DP_SESSION_AFFINITY"):
        _least_kv_mgr(2, max_num_seqs=4)


@pytest.mark.parametrize(
    "setup", [{"pipeline_parallel_size": 2}, {"enable_rapidserve": True}]
)
def test_least_kv_with_session_affinity_starts_without_dp_ranks(monkeypatch, setup):
    # Two engines that are stages of one replica: nothing to route between,
    # so the affinity refusal must not stop the server.
    monkeypatch.setenv("ATOM_DP_SESSION_AFFINITY", "1")
    mgr = CoreManager.__new__(CoreManager)
    mgr._init_shared_state(
        atom_config_double(dp_load_balance="least_kv", max_num_seqs=4, **setup),
        label="Engine Core Mgr",
        local_engine_count=2,
    )


def test_invalid_hint_still_supported_via_add_request_validation():
    # _route mimics add_request; out-of-range hints are validated in
    # add_request itself, so here we only assert a valid hint routes exactly.
    mgr = _make_mgr(2, strategy="least_tokens")
    ranks = _route(mgr, [_FakeSeq("x", data_parallel_rank=1)])
    assert ranks == [1]


def test_reset_dp_router_clears_all_state():
    mgr = _make_mgr(3, strategy="least_tokens")
    mgr._dp_session_owners["session"] = 1
    mgr._dp_session_prompt_tokens["session"] = 1234
    _route(mgr, [_FakeSeq(i, num_prompt_tokens=40) for i in range(5)])
    mgr.reset_dp_router()
    assert mgr._rank_rotation_cursor == 0
    assert mgr._rank_reqs == [0, 0, 0]
    assert mgr._rank_tokens == [0, 0, 0]
    assert mgr._seq_load == {}
    assert mgr._dp_session_owners == {}
    assert mgr._dp_session_prompt_tokens == {}


def test_tie_break_rotates_starting_rank():
    # All ranks equal load -> successive picks rotate rather than always rank 0.
    mgr = _make_mgr(3, strategy="least_tokens")
    ranks = [mgr._select_dp_rank_locked() for _ in range(6)]
    assert ranks == [0, 1, 2, 0, 1, 2]


@pytest.mark.parametrize("strategy", ["round_robin", "least_requests", "least_tokens"])
def test_all_strategies_route_within_range(strategy):
    mgr = _make_mgr(4, strategy=strategy)
    ranks = _route(mgr, [_FakeSeq(i, num_prompt_tokens=i + 1) for i in range(20)])
    assert all(0 <= r < 4 for r in ranks)
    # Every dispatched request is accounted for.
    assert sum(mgr._rank_reqs) == 20


def test_resolve_and_validate_hints_rejects_out_of_range_without_side_effects():
    # An invalid hint anywhere in the batch must raise BEFORE any load is
    # charged, so a rejected batch cannot leak partial in-flight load.
    mgr = _make_mgr(4, strategy="least_requests")
    seqs = [_FakeSeq("ok", 100), _FakeSeq("bad", 100, data_parallel_rank=9)]
    with pytest.raises(ValueError):
        mgr._resolve_and_validate_hints(seqs)
    assert mgr._rank_reqs == [0, 0, 0, 0]
    assert mgr._rank_tokens == [0, 0, 0, 0]
    assert mgr._seq_load == {}


def test_a_batch_with_a_bad_rank_hint_registers_no_callback():
    # No engine receives the batch, so a callback registered for it would never
    # see a terminal output to retire it.
    mgr = _make_mgr(2, strategy="least_requests")
    mgr.pp_size = 1
    mgr._seq_id_to_callback = {}
    seq = _FakeSeq("bad", 10, data_parallel_rank=2)
    seq.stream_callback = lambda output: None
    with pytest.raises(ValueError, match="data_parallel_rank=2"):
        mgr._add_prepared_requests([seq])
    assert mgr._seq_id_to_callback == {}


def test_resolve_and_validate_hints_accepts_and_returns_resolved():
    mgr = _make_mgr(4, strategy="least_requests")
    # In-range hint and no-hint (None) are both fine, and the resolved hints are
    # returned in order for the dispatch loop to reuse.
    hints = mgr._resolve_and_validate_hints(
        [_FakeSeq("a", 10, data_parallel_rank=3), _FakeSeq("b", 10)]
    )
    assert hints == [3, None]


def test_send_failure_rolls_back_undispatched_charge():
    # If a rank's send_multipart raises mid-batch, the seqs on ranks that were
    # NOT successfully handed off were charged but will never emit a finished
    # output to release them. Dispatch must roll those back so routing does not
    # skew permanently; already-sent ranks keep their (legitimate) charge.
    # dispatch pickles (EngineCoreRequestType.ADD, seqs) with the real enum.
    class _FakeSocket:
        def __init__(self, fail=False):
            self.fail = fail

        def send_multipart(self, parts, copy=False):
            if self.fail:
                raise RuntimeError("send failed")

    mgr = _make_mgr(4, strategy="least_requests")
    mgr.engine_core_identities = [b"e0", b"e1", b"e2", b"e3"]
    # Rank 2 fails; ranks 0/1 send first, rank 3 is never attempted.
    mgr.input_sockets = [
        _FakeSocket(),
        _FakeSocket(),
        _FakeSocket(fail=True),
        _FakeSocket(),
    ]
    seqs = [_FakeSeq(i, num_prompt_tokens=10) for i in range(4)]
    with pytest.raises(RuntimeError):
        mgr._dispatch_to_dp_ranks(seqs)
    # Ranks 0,1 dispatched -> stay charged; ranks 2 (failed) and 3 (never
    # attempted) -> rolled back to zero.
    assert mgr._rank_reqs == [1, 1, 0, 0]
    assert mgr._rank_tokens == [10, 10, 0, 0]
    assert set(mgr._seq_load.keys()) == {0, 1}


class _SendSocket:
    def __init__(self, fail=False):
        self.fail = fail

    def send_multipart(self, parts, copy=False):
        if self.fail:
            raise RuntimeError("send failed")


@pytest.mark.parametrize("strategy", ["least_requests", "round_robin"])
def test_a_failed_send_drops_the_callbacks_of_seqs_no_rank_received(strategy):
    # No terminal output ever reaches a seq no rank received, so nothing else
    # would retire its callback; a dispatched rank's seqs keep theirs.
    mgr = _make_mgr(4, strategy=strategy)
    mgr.pp_size = 1
    mgr.engine_core_identities = [b"e0", b"e1", b"e2", b"e3"]
    mgr.input_sockets = [_SendSocket(), _SendSocket(), _SendSocket(fail=True)]
    mgr.input_sockets.append(_SendSocket())
    seqs = [_FakeSeq(i, num_prompt_tokens=10, data_parallel_rank=i) for i in range(4)]
    for seq in seqs:
        seq.stream_callback = lambda output: None
    with pytest.raises(RuntimeError):
        mgr._add_prepared_requests(seqs)
    assert set(mgr._seq_id_to_callback) == {0, 1}

    one = _make_mgr(1, strategy=strategy)
    one.pp_size = 1
    one.engine_core_identities, one.input_sockets = [b"e0"], [_SendSocket(fail=True)]
    seq = _FakeSeq("only", num_prompt_tokens=10)
    seq.stream_callback = lambda output: None
    with pytest.raises(RuntimeError):
        one._add_prepared_requests([seq])
    assert one._seq_id_to_callback == {}


def test_reset_clears_even_with_charged_in_flight():
    # reset must fully clear counters even if requests are still charged (it
    # warns, but state must not be left dirty or go negative).
    mgr = _make_mgr(2, strategy="least_requests")
    _route(mgr, [_FakeSeq(i, num_prompt_tokens=50) for i in range(3)])
    assert mgr._seq_load  # charged
    mgr.reset_dp_router()
    assert mgr._rank_reqs == [0, 0]
    assert mgr._rank_tokens == [0, 0]
    assert mgr._seq_load == {}


def test_dp_lb_strategies_constant():
    assert DP_LB_STRATEGIES == (
        "round_robin",
        "least_requests",
        "least_tokens",
        "share_cache",
        "prefix_spread",
        "least_kv",
    )
    assert "least_request" not in DP_LB_STRATEGIES  # guards against typos


def test_decode_bookkeeping_does_not_wait_for_an_unrelated_router_lock():
    mgr = _make_mgr(2, strategy="least_tokens")
    seq = _FakeSeq("a", num_prompt_tokens=20)
    _route(mgr, [seq])
    assert sum(mgr._rank_reqs) == 1
    assert sum(mgr._rank_tokens) == 20
    mgr._mark_seq_prefill_complete(seq.id)
    assert sum(mgr._rank_tokens) == 0
    completed = Event()

    def receive_decode_token():
        mgr._mark_seq_prefill_complete(seq.id)
        completed.set()

    with mgr._lb_lock:
        worker = Thread(target=receive_decode_token)
        worker.start()
        progressed_while_router_locked = completed.wait(timeout=WAIT_S)
    worker.join(timeout=WAIT_S)
    assert progressed_while_router_locked
    assert sum(mgr._rank_reqs) == 1
    assert sum(mgr._rank_tokens) == 0


def test_concurrent_store_dispatch_accounts_in_socket_send_order():
    import pickle
    import time
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from atom.kv_transfer.offload.tier import OffloadTierProfile
    from atom.model_engine.dp_routing.share_cache import ShareCacheRouter

    mgr = _make_mgr(1, strategy="share_cache")

    mgr._prefix_router = ShareCacheRouter(OffloadTierProfile(True, 0, 256, True))
    first_sent, second_started = Event(), Event()
    order = []

    def send(_rank, payload):
        _, seqs = pickle.loads(payload)
        sid = seqs[0].id
        order.append(("send", sid))
        if sid == "first":
            first_sent.set()
            assert second_started.wait(WAIT_S)
            # Give the concurrent caller a chance to send while the first
            # caller has not returned to its bookkeeping yet.
            time.sleep(0.02)

    original = mgr._backlog.note_sent

    def account(rank, seqs, seq_load):
        order.append(("account", seqs[0].id))
        original(rank, seqs, seq_load)

    mgr._send_request = send
    mgr._backlog.note_sent = account

    def second():
        assert first_sent.wait(WAIT_S)
        second_started.set()
        mgr._dispatch_to_dp_ranks([_FakeSeq("second", 20, data_parallel_rank=0)])

    with ThreadPoolExecutor(2) as pool:
        a = pool.submit(
            mgr._dispatch_to_dp_ranks, [_FakeSeq("first", 10, data_parallel_rank=0)]
        )
        b = pool.submit(second)
        a.result(timeout=WAIT_S)
        b.result(timeout=WAIT_S)
    assert order == [
        ("send", "first"),
        ("account", "first"),
        ("send", "second"),
        ("account", "second"),
    ]
    assert [charge for _, charge in mgr._backlog.unseen[0]] == [10, 20]


# ── Prefix-spread routing ──────────────────────────────────────────────────


def _make_spread_mgr(n_ranks=2, tier=None):
    from atom.kv_transfer.disaggregation.factory import OffloadTierProfile
    from atom.model_engine.dp_routing.prefix_spread import PrefixSpreadRouter

    if tier is None:
        tier = OffloadTierProfile(loads=True, min_load_tokens=8192)
    mgr = _make_mgr(n_ranks, strategy="prefix_spread")
    mgr._prefix_router = PrefixSpreadRouter(32768, tier, max_seqs=256)
    mgr._dp_route_counters.update(
        dict.fromkeys(
            PrefixSpreadRouter.DECISIONS + ("prefix_moved_tokens",),
            0,
        )
    )
    return mgr


def _count(mgr, name):
    return mgr._dp_route_counters[name]


def _est(mgr, seq):
    """The prefix `seq` was credited (its prompt minus its prefill charge)."""
    return seq.num_prompt_tokens - mgr._seq_load[seq.id][2]


def _rank_hits(router, chain, n):
    return router._rank_hits(n, router._path(chain))


def _tier_hit(router, chain):
    return router._tier_hit(router._path(chain))


def _chain_seq(seq_id, tokens, first_block=0, session=None, hbs=128):
    import array

    from atom.model_engine.prefix_hash import ShippedChain

    seq = _FakeSeq(seq_id, num_prompt_tokens=tokens, dp_session_id=session)
    blocks = array.array("Q", range(first_block, first_block + tokens // hbs))
    seq.prompt_hash_chain = ShippedChain(hbs, 0, tokens, 0, blocks)
    return seq


def _hashed_seq(seq_id, tokens, cache_seed=-1, session=None, hbs=128):
    """A request whose chain the frontend's own hashing ships."""
    import array

    from atom.model_engine.prefix_hash import ship_prompt_hash_chain

    seq = _FakeSeq(seq_id, num_prompt_tokens=tokens, dp_session_id=session)
    seq.token_ids = array.array("q", range(tokens))
    seq.cache_seed = cache_seed
    ship_prompt_hash_chain(seq, hbs)
    assert len(seq.prompt_hash_chain.hashes) == tokens // hbs
    return seq


def test_prefix_spread_keeps_prefix_owner_without_a_backlog():
    mgr = _make_spread_mgr()
    first = _chain_seq(1, 100_000, session="s")
    (owner,) = _route(mgr, [first])
    mgr._mark_seq_prefill_complete(1)
    mgr._rank_tokens = [0, 0]
    mgr._rank_reqs = [0, 0]
    mgr._rank_tokens[owner] = 30_000  # busier, but no backlog (<= 2 x idle)
    second = _chain_seq(2, 110_000, session="s")
    assert _route(mgr, [second]) == [owner]
    assert _count(mgr, "prefix_owner_total") == 1
    # Only the uncached extension is charged as prefill debt.
    assert mgr._seq_load[2][2] == 110_000 - 99_968


def test_short_prefix_keeps_affinity_even_below_the_load_threshold():
    mgr = _make_spread_mgr()
    (owner,) = _route(mgr, [_chain_seq(1, 2048)])
    mgr._mark_seq_prefill_complete(1)
    mgr._rank_tokens = [0, 0]
    mgr._rank_tokens[owner] = 30_000
    follower = _chain_seq(2, 3072)
    assert _route(mgr, [follower]) == [owner]
    assert _est(mgr, follower) == 2048
    assert mgr._seq_load[follower.id][2] == 1024


@pytest.mark.parametrize("minimum,moved", [(3072, 3072), (3073, 0), (4096, 0)])
def test_small_missing_prefix_still_places_on_the_idle_partial_holder(minimum, moved):
    from atom.kv_transfer.disaggregation.factory import OffloadTierProfile

    mgr = _make_spread_mgr(tier=OffloadTierProfile(True, minimum, 512))
    for seq_id, rank, length in ((1, 1, 13312), (2, 0, 16384)):
        warm = _chain_seq(seq_id, length)
        placed = mgr._prefix_router.place(warm, rank, 2)
        mgr._charge_seq_load_locked(warm, rank, credit=placed.credit)
        mgr._mark_seq_prefill_complete(seq_id)
    mgr._rank_tokens = [200_000, 0]
    request = _chain_seq(3, 16512)
    assert _route(mgr, [request]) == [1]
    assert _est(mgr, request) == 13312 + moved
    assert mgr._seq_load[request.id][2] == 16512 - 13312 - moved
    assert _count(mgr, "prefix_moved_tokens") == moved


@pytest.mark.parametrize("minimum,moved", [(4095, 4096), (4096, 4096), (4097, 0)])
def test_transfer_threshold_applies_to_the_chunk_aligned_difference(minimum, moved):
    from atom.kv_transfer.disaggregation.factory import OffloadTierProfile

    mgr = _make_spread_mgr(tier=OffloadTierProfile(True, minimum, 512))
    for seq_id, rank, length in ((1, 1, 12288), (2, 0, 16384)):
        warm = _chain_seq(seq_id, length)
        placed = mgr._prefix_router.place(warm, rank, 2)
        mgr._charge_seq_load_locked(warm, rank, credit=placed.credit)
        mgr._mark_seq_prefill_complete(seq_id)
    mgr._rank_tokens = [200_000, 0]
    request = _chain_seq(3, 16512)
    assert _route(mgr, [request]) == [1]
    assert _est(mgr, request) == 12288 + moved
    assert _count(mgr, "prefix_moved_tokens") == moved


def test_prefix_credit_is_not_rounded_to_the_old_sampling_interval():
    mgr = _make_spread_mgr()
    (owner,) = _route(mgr, [_chain_seq(1, 12000)])
    mgr._mark_seq_prefill_complete(1)
    mgr._rank_tokens = [0, 0]
    request = _chain_seq(2, 12544)
    assert _route(mgr, [request]) == [owner]
    # Complete 128-token hash blocks cover 11904 tokens, not 8192.
    assert _est(mgr, request) == 11904


def test_history_eviction_preserves_a_producers_follower_debt():
    mgr = _make_spread_mgr()
    router = mgr._prefix_router
    router.CAP = 4096
    producer = _chain_seq(1, 4096)
    placed = router.place(producer, 0, 2)
    mgr._charge_seq_load_locked(producer, 0, credit=placed.credit)
    follower = _chain_seq(2, 4224)
    mgr._rank_tokens[1] = 40_000
    assert _route(mgr, [follower]) == [0]
    assert _est(mgr, follower) == 4096
    unrelated = _chain_seq(3, 8192, first_block=10000)
    placed = router.place(unrelated, 1, 2)
    mgr._charge_seq_load_locked(unrelated, 1, credit=placed.credit)
    mgr._mark_seq_prefill_complete(unrelated.id)
    assert router.indexed_tokens > router.CAP  # active intervals are pinned
    assert _rank_hits(router, producer.prompt_hash_chain, 2)[0][0] == 4096
    mgr._release_seq(producer.id)
    assert _est(mgr, follower) == 0
    assert mgr._seq_load[follower.id][2] == 4224
    mgr._release_seq(producer.id)
    assert mgr._seq_load[follower.id][2] == 4224
    mgr._mark_seq_prefill_complete(follower.id)
    assert not router.pending


def test_reindexing_an_evicted_prefix_keeps_its_inflight_producer():
    mgr = _make_spread_mgr()
    router = mgr._prefix_router
    router.CAP = 4096
    producer = _chain_seq(1, 4096)
    placed = router.place(producer, 0, 2)
    mgr._charge_seq_load_locked(producer, 0, credit=placed.credit)
    unrelated = _chain_seq(2, 8192, first_block=10000)
    placed = router.place(unrelated, 1, 2)
    mgr._charge_seq_load_locked(unrelated, 1, credit=placed.credit)
    mgr._mark_seq_prefill_complete(unrelated.id)
    newcomer = _chain_seq(3, 4096)
    placed = router.place(newcomer, 0, 2)
    mgr._charge_seq_load_locked(newcomer, 0, credit=placed.credit)
    assert _rank_hits(router, producer.prompt_hash_chain, 2)[1] == 0
    mgr._release_seq(newcomer.id)
    assert _rank_hits(router, producer.prompt_hash_chain, 2)[1] == 0
    mgr._release_seq(producer.id)
    assert not router.pending
    assert not router.seq_hashes


def test_new_follower_discovers_a_pinned_producer_above_the_history_budget():
    import array

    from atom.model_engine.prefix_hash import ShippedChain

    mgr = _make_spread_mgr(n_ranks=8)
    router = mgr._prefix_router
    router.CAP = 131072 * 16
    router.max_seqs = 32

    def request(seq_id, lineage):
        seq = _FakeSeq(seq_id, num_prompt_tokens=65536)
        seq.prompt_hash_chain = ShippedChain(
            16,
            0,
            65536,
            0,
            array.array("Q", range(lineage * 4096, (lineage + 1) * 4096)),
        )
        return seq

    for i in range(40):
        producer = request(i + 1, i)
        placed = router.place(producer, i % 8, 8)
        router.charge(producer.id, placed.credit)
    assert router.indexed_tokens > router.CAP
    mgr._rank_tokens = [65536] * 7 + [0]
    mgr._rank_reqs = [5] * 8
    follower = request(100, 0)
    route = router.select(
        follower, mgr._rank_tokens, mgr._rank_reqs, mgr._rank_load, lambda: 7
    )
    assert route.rank == 0
    assert route.credit == 65536
    router.charge(follower.id, route.credit)
    debt = router.release(1)
    assert debt == {100: (65536, 0)}
    for seq_id in list(router._in_flight):
        router.release(seq_id)
    assert not router.pending
    assert not router.seq_hashes
    assert not router.index
    assert router.indexed_tokens == 0


def test_explicit_placement_uses_the_same_tier_credit_as_a_move():
    from atom.kv_transfer.disaggregation.factory import OffloadTierProfile

    def placed(explicit):
        mgr = _make_spread_mgr(tier=OffloadTierProfile(True, 4096, 512))
        warm = _chain_seq(1, 16384)
        route = mgr._prefix_router.place(warm, 0, 2)
        mgr._prefix_router.charge(warm.id, route.credit)
        mgr._prefix_router.prefill_complete(warm.id)
        seq = _chain_seq(2, 20480)
        if explicit:
            return mgr._prefix_router.place(seq, 1, 2)
        return mgr._prefix_router.select(
            seq, [200000, 0], [0, 0], lambda r: r, lambda: 1
        )

    explicit, moved = placed(True), placed(False)
    assert explicit.rank == moved.rank == 1
    assert explicit.credit == moved.credit == 16384
    assert explicit.moved_tokens == moved.moved_tokens == 16384


def test_compressed_prefix_domains_do_not_mix_seeds_or_block_sizes():
    from atom.model_engine.prefix_hash import ShippedChain

    mgr = _make_spread_mgr()
    seq = _chain_seq(1, 4096)
    router = mgr._prefix_router
    route = router.place(seq, 0, 2)
    router.charge(seq.id, route.credit)
    router.prefill_complete(seq.id)
    chain = seq.prompt_hash_chain
    other_seed = ShippedChain(chain.hash_block_size, 1, 4096, 0, chain.hashes)
    other_blocks = ShippedChain(16, chain.cache_seed, 512, 0, chain.hashes)
    assert _rank_hits(router, other_seed, 2) == ({}, None)
    assert _rank_hits(router, other_blocks, 2) == ({}, None)


def test_reusing_a_completed_request_id_does_not_hide_its_tier_history():
    mgr = _make_spread_mgr()
    router = mgr._prefix_router
    warm = _chain_seq(9, 8192)
    placed = router.place(warm, 0, 2)
    router.charge(warm.id, placed.credit)
    router.prefill_complete(warm.id)
    router.release(warm.id)
    new = _chain_seq(9, 8192, first_block=10000)
    placed = router.place(new, 1, 2)
    router.charge(new.id, placed.credit)
    assert _tier_hit(router, warm.prompt_hash_chain) == 8192
    router.release(new.id)
    assert not router.pending
    assert not router.seq_hashes
    assert not router._produced
    assert not router._active


def test_completed_reuse_does_not_refresh_the_owner_again():
    mgr = _make_spread_mgr()
    router = mgr._prefix_router
    warm = _chain_seq(1, 8192)
    placed = router.place(warm, 0, 2)
    router.charge(warm.id, placed.credit)
    router.prefill_complete(warm.id)
    reuse = _chain_seq(2, 8192)
    placed = router.place(reuse, 0, 2)
    router.charge(reuse.id, placed.credit)
    producer = _chain_seq(3, 8192)
    placed = router.place(producer, 1, 2)
    router.charge(producer.id, placed.credit)
    assert _rank_hits(router, warm.prompt_hash_chain, 2)[1] == 1
    router.prefill_complete(reuse.id)
    assert _rank_hits(router, warm.prompt_hash_chain, 2)[1] == 1


def test_an_older_request_cannot_confirm_a_later_reindexed_producer():
    mgr = _make_spread_mgr()
    router = mgr._prefix_router
    warm = _chain_seq(1, 8192)
    placed = router.place(warm, 0, 2)
    router.charge(warm.id, placed.credit)
    router.prefill_complete(warm.id)
    reuse = _chain_seq(2, 8192)
    placed = router.place(reuse, 0, 2)
    router.charge(reuse.id, placed.credit)
    router.CAP = 0
    router._trim_history()
    assert not router.index
    producer = _chain_seq(3, 8192)
    placed = router.place(producer, 0, 2)
    router.charge(producer.id, placed.credit)
    router.prefill_complete(reuse.id)
    assert router.pending
    assert _tier_hit(router, warm.prompt_hash_chain) == 0
    router.release(producer.id)
    assert not router.pending
    assert not router.index


def test_prefix_spread_ignores_sessions_for_new_prefixes():
    mgr = _make_spread_mgr()
    seqs = [
        _chain_seq(i, 50_000, first_block=10_000 * i, session="same") for i in range(4)
    ]
    assert sorted(_route(mgr, seqs)) == [0, 0, 1, 1]
    assert _count(mgr, "prefix_cold_total") == 4


def test_busy_source_keeps_followers_unless_the_owner_is_backlogged():
    """While the prefix's source still prefills, a follower stays to reuse it
    from HBM -- unless the owner is backlogged and another rank is idle. Then
    it moves anyway and is charged its full prompt: the tier has nothing yet."""
    mgr = _make_spread_mgr()
    (owner,) = _route(mgr, [_chain_seq(1, 100_000)])  # still prefilling
    other = 1 - owner
    mgr._rank_tokens[other] = 40_000  # not idle
    assert _route(mgr, [_chain_seq(2, 110_000)]) == [owner]

    mgr._rank_tokens[other] = 0  # owner backlogged, other idle
    third = _chain_seq(3, 120_000)
    assert _route(mgr, [third]) == [other]
    assert _est(mgr, third) == 0
    assert mgr._seq_load[3][2] == 120_000


def test_a_fully_cached_follower_is_not_the_prefix_source():
    """A follower whose whole prompt is the prefix is charged 0 tokens and is
    still prefilling, but it only reuses the prefix: once the real source is
    done, the next request may move and load the prefix from the tier."""
    mgr = _make_spread_mgr()
    (owner,) = _route(mgr, [_chain_seq(1, 98_304)])
    other = 1 - owner
    mgr._rank_tokens[other] = 40_000
    follower = _chain_seq(2, 98_304)
    assert _route(mgr, [follower]) == [owner]
    assert mgr._seq_load[2][2] == 0
    mgr._mark_seq_prefill_complete(1)  # the source is done; 2 still prefills
    mgr._rank_tokens = [0, 0]
    mgr._rank_tokens[owner] = 200_000
    third = _chain_seq(3, 110_000)
    assert _route(mgr, [third]) == [other]
    assert _est(mgr, third) == 98_304


def test_move_target_is_chosen_by_queued_prefill_not_combined_load():
    """The rank with no prefill work is the target even when its decode load
    makes it look heavier under the combined `least_tokens` score."""
    mgr = _make_spread_mgr()
    (owner,) = _route(mgr, [_chain_seq(1, 100_000)])
    mgr._mark_seq_prefill_complete(1)
    other = 1 - owner
    mgr._rank_tokens = [0, 0]
    mgr._rank_reqs = [0, 0]
    mgr._rank_tokens[owner], mgr._rank_reqs[owner] = 100_000, 10
    mgr._rank_reqs[other] = 250  # 0 queued prefill, many decodes
    assert mgr._rank_load(owner) < mgr._rank_load(other)
    assert _route(mgr, [_chain_seq(2, 110_000)]) == [other]


class _SinkSocket:
    def send_multipart(self, parts, copy=False):
        pass


def test_prefix_spread_tracks_load_through_dispatch():
    """Dispatch charges the in-flight load prefix spread scores ranks by."""
    mgr = _make_spread_mgr()
    mgr.engine_core_identities = [b"e0", b"e1"]
    mgr.input_sockets = [_SinkSocket(), _SinkSocket()]
    first = _chain_seq(1, 100_000)
    mgr._dispatch_to_dp_ranks([first])
    (owner,) = [r for r, n in enumerate(mgr._rank_reqs) if n]
    assert mgr._rank_tokens[owner] == 100_000
    mgr._mark_seq_prefill_complete(1)
    mgr._rank_tokens[owner] = 200_000  # backlogged
    moved = _chain_seq(2, 110_000)
    mgr._dispatch_to_dp_ranks([moved])
    assert mgr._seq_load[2][0] != owner
    assert _count(mgr, "prefix_moved_total") == 1


def test_prefix_spread_charges_full_prompt_when_a_moved_hit_is_not_loaded():
    """The connector only loads a hit of at least its minimum (8192 here,
    `OffloadTierProfile.min_load_tokens`). A smaller one that moves rank is
    recomputed there, so it is not credited."""
    mgr = _make_spread_mgr()
    (owner,) = _route(mgr, [_chain_seq(1, 4_096)])
    mgr._mark_seq_prefill_complete(1)
    mgr._rank_tokens = [0, 0]
    mgr._rank_reqs = [0, 0]
    mgr._rank_tokens[owner] = 200_000
    small = _chain_seq(2, 5_000)
    (rank,) = _route(mgr, [small])
    assert rank != owner
    assert mgr._seq_load[2][2] == 5_000
    # Staying on the owner credits the prefix whatever its size.
    mgr._mark_seq_prefill_complete(2)
    mgr._rank_tokens = [0, 0]
    mgr._rank_reqs = [0, 0]
    stay = _chain_seq(3, 5_000)
    assert _route(mgr, [stay]) == [rank]
    assert mgr._seq_load[3][2] == 5_000 - 4_992


def test_prefix_spread_moves_only_to_an_idle_rank():
    """Leave the prefix's rank only for a rank about to idle, and only from a
    real backlog; with both ranks busy, stay."""
    mgr = _make_spread_mgr()

    def place(case, q_owner, q_other):
        base = 100_000 * case
        mgr._rank_tokens = [0, 0]
        mgr._rank_reqs = [0, 0]
        (owner,) = _route(mgr, [_chain_seq(base, 100_000, first_block=base)])
        mgr._mark_seq_prefill_complete(base)
        other = 1 - owner
        mgr._rank_tokens = [0, 0]
        mgr._rank_reqs = [0, 0]
        mgr._rank_tokens[owner], mgr._rank_tokens[other] = q_owner, q_other
        (rank,) = _route(mgr, [_chain_seq(base + 1, 110_000, first_block=base)])
        mgr._mark_seq_prefill_complete(base + 1)
        return "owner" if rank == owner else "other"

    assert place(1, 100_000, 10_000) == "other"  # other about to idle
    assert place(2, 50_000, 10_000) == "owner"  # owner has no real backlog
    assert place(3, 500_000, 200_000) == "owner"  # both busy: stay
    mgr._prefix_router.idle_tokens = 8192  # the one knob: a smaller idle threshold
    assert place(4, 100_000, 10_000) == "owner"


def _dp4_idle_ratio_mgr(partial_completed=True):
    mgr = _make_spread_mgr(n_ranks=4)
    # rank0 ran the whole 100k prefix, rank2 its first 48k.
    mgr._prefix_router._record(_chain_seq(1, 100_000).prompt_hash_chain, 0, 1, 0)
    mgr._prefix_router._record(_chain_seq(2, 49_152).prompt_hash_chain, 2, 2, 0)
    mgr._prefix_router.prefill_complete(1)
    if partial_completed:
        mgr._prefix_router.prefill_complete(2)
    else:
        mgr._prefix_router.charge(2, 0)
    mgr._rank_tokens = [200_000, 0, 4_096, 8_192]
    mgr._rank_reqs = [0, 0, 0, 0]
    return mgr


def test_idle_ratio_prefers_idle_rank_holding_part_of_the_prefix():
    """Load first; among ranks about as idle, the one with more of the prefix."""
    mgr = _dp4_idle_ratio_mgr()
    seq = _chain_seq(3, 110_000)
    (rank,) = _route(mgr, [seq])
    assert rank == 2  # 4k above the lightest, holds 48k of the prefix
    assert _est(mgr, seq) == 99_968  # Local prefix plus transferable remainder.
    assert _count(mgr, "prefix_moved_tokens") == 99_968 - 49_152


def test_idle_ratio_load_wins_over_a_partial_prefix():
    mgr = _dp4_idle_ratio_mgr()
    mgr._rank_tokens[2] = 24_576  # still idle, but over idle / 2 above the lightest
    (rank,) = _route(mgr, [_chain_seq(3, 110_000)])
    assert rank == 1


def test_partial_holder_still_prefilling_is_not_an_hbm_hit():
    mgr = _dp4_idle_ratio_mgr(partial_completed=False)
    hits, owner = _rank_hits(
        mgr._prefix_router, _chain_seq(3, 110_000).prompt_hash_chain, 4
    )
    assert owner == 0 and 2 not in hits
    (rank,) = _route(mgr, [_chain_seq(3, 110_000)])
    assert rank == 1  # no partial credit: the lightest idle rank


def test_followers_sharing_a_prefix_do_not_convoy_onto_one_rank():
    """Followers that only reuse a prefix the tier holds are not its busy
    source: the idle rule spreads them instead of pinning them all."""
    import array

    from atom.model_engine.prefix_hash import ShippedChain

    mgr = _make_spread_mgr()
    _route(mgr, [_chain_seq(1, 65_536)])
    mgr._mark_seq_prefill_complete(1)

    def follower(i):
        seq = _FakeSeq(100 + i, num_prompt_tokens=65_536 + 8_192)
        blocks = array.array(
            "Q", list(range(512)) + [10**6 + 64 * i + j for j in range(64)]
        )
        seq.prompt_hash_chain = ShippedChain(128, 0, 65_536 + 8_192, 0, blocks)
        return seq

    ranks = _route(mgr, [follower(i) for i in range(32)])
    assert set(ranks) == {0, 1}


def test_a_prefix_record_is_rolled_back_when_its_request_leaves_unprefilled():
    mgr = _make_spread_mgr()
    _route(mgr, [_chain_seq(1, 100_000)])
    mgr._release_seq(1)  # aborted / rejected before its first output
    assert not mgr._prefix_router.index
    second = _chain_seq(2, 100_000)
    _route(mgr, [second])
    assert _est(mgr, second) == 0  # no fake HBM hit
    mgr._mark_seq_prefill_complete(2)
    mgr._release_seq(2)  # finished normally: the record stays
    assert mgr._prefix_router.index


def test_an_aborted_move_leaves_no_hit_on_its_destination():
    """A moved request records the reused prefix on its destination only
    provisionally: aborted before its load and prefill, the destination does
    not keep a hit for KV that never arrived. A later request that completes
    there confirms the entry for good."""
    mgr = _make_spread_mgr()
    (owner,) = _route(mgr, [_chain_seq(1, 100_000)])
    mgr._mark_seq_prefill_complete(1)
    other = 1 - owner

    def moved(seq_id):
        mgr._rank_tokens = [0, 0]
        mgr._rank_reqs = [0, 0]
        mgr._rank_tokens[owner] = 200_000
        seq = _chain_seq(seq_id, 100_000)
        assert _route(mgr, [seq]) == [other]
        return seq

    moved(2)
    mgr._release_seq(2)  # aborted before its load
    hits, _ = _rank_hits(
        mgr._prefix_router, _chain_seq(9, 100_000).prompt_hash_chain, 2
    )
    assert other not in hits

    moved(3)
    mgr._mark_seq_prefill_complete(3)
    mgr._release_seq(3)
    hits, _ = _rank_hits(
        mgr._prefix_router, _chain_seq(9, 100_000).prompt_hash_chain, 2
    )
    assert hits.get(other) == 99_968


def test_a_producer_abort_hands_the_prefix_and_debt_to_its_follower():
    mgr = _make_spread_mgr()
    (owner,) = _route(mgr, [_chain_seq(1, 100_000)])
    other = 1 - owner
    mgr._rank_tokens[other] = 40_000
    follower = _chain_seq(2, 110_000)
    assert _route(mgr, [follower]) == [owner]
    assert _est(mgr, follower) == 99_968
    mgr._release_seq(1)
    assert mgr._seq_load[2][2] == 110_000
    assert mgr._rank_tokens[owner] == 110_000
    router = mgr._prefix_router
    hits, src_owner = _rank_hits(router, follower.prompt_hash_chain, 2)
    assert src_owner == owner and hits[owner] == 109_952
    assert router.pending
    mgr._release_seq(1)  # repeated producer release cannot charge twice
    assert mgr._rank_tokens[owner] == 110_000
    mgr._mark_seq_prefill_complete(2)
    assert not router.pending
    mgr._release_seq(2)
    assert mgr._rank_tokens[owner] == 0
    assert _rank_hits(router, follower.prompt_hash_chain, 2)[0][owner] == 109_952


def test_a_follower_keeps_only_the_resumable_part_when_its_producer_aborts():
    """The follower keeps the part the aborted producer did not compute, as
    far as a resume restores it: 8192 held, its anchor at 7936."""
    mgr = _make_spread_mgr(n_ranks=2, tier=_store_tier())
    mgr._record_ready_payload({"prefix_resume": _resume(8192)})
    (owner,) = _route(mgr, [_chain_seq(1, 8192)])
    mgr._mark_seq_prefill_complete(1)
    assert _route(mgr, [_chain_seq(2, 16384)]) == [owner]
    follower = _chain_seq(3, 20_000)
    assert _route(mgr, [follower]) == [owner]
    assert _est(mgr, follower) == 16128
    mgr._release_seq(2)
    assert mgr._seq_load[3][2] == 20_000 - 7936


def test_an_aborted_move_does_not_replace_a_local_prefill_producer():
    from atom.kv_transfer.disaggregation.factory import OffloadTierProfile

    mgr = _make_spread_mgr(tier=OffloadTierProfile())
    router = mgr._prefix_router
    local = _chain_seq(3, 8192)
    owner = _chain_seq(1, 8192)
    # C computes on rank1; completed A is the newest holder on rank0.
    placed = router.place(local, 1, 2)
    mgr._charge_seq_load_locked(local, 1, credit=placed.credit)
    placed = router.place(owner, 0, 2)
    mgr._charge_seq_load_locked(owner, 0, credit=placed.credit)
    mgr._mark_seq_prefill_complete(1)
    mgr._rank_tokens[0] = 100_000
    moved = _chain_seq(2, 12288)
    assert _route(mgr, [moved]) == [1]
    assert all(
        router.index[edge].get(1) == 3
        for edge, _ in router._path(local.prompt_hash_chain)
    )
    mgr._release_seq(2)
    assert all(
        router.index[edge].get(1) == 3
        for edge, _ in router._path(local.prompt_hash_chain)
    )
    mgr._mark_seq_prefill_complete(3)
    assert _rank_hits(router, local.prompt_hash_chain, 2)[0][1] == 8192


def test_a_follower_branching_inside_a_producers_range_takes_over_the_shared_prefix():
    """B reuses the first four blocks A is still prefilling, then diverges, so
    A's interval is split inside its range. When A leaves unprefilled the shared
    prefix passes to B with the credit B loses; once B leaves too, no hit is
    left on that rank."""
    import array

    from atom.model_engine.prefix_hash import ShippedChain

    def chain(seq_id, shared_blocks, tail_blocks, tail_base):
        seq = _FakeSeq(seq_id, num_prompt_tokens=(shared_blocks + tail_blocks) * 128)
        hashes = list(range(shared_blocks)) + [
            tail_base + k for k in range(tail_blocks)
        ]
        seq.prompt_hash_chain = ShippedChain(
            128, 0, seq.num_prompt_tokens, 0, array.array("Q", hashes)
        )
        return seq

    mgr = _make_spread_mgr()
    (owner,) = _route(mgr, [chain(1, 10, 0, 0)])
    follower = chain(2, 4, 6, 5000)
    assert _route(mgr, [follower]) == [owner]
    assert _est(mgr, follower) == 512  # the four blocks A is still prefilling
    mgr._release_seq(1)  # A leaves before its prefill completed
    # B owns what A would have produced, and the credit it lost is its debt now.
    assert mgr._seq_load[2][2] == follower.num_prompt_tokens
    assert mgr._rank_tokens[owner] == follower.num_prompt_tokens
    router = mgr._prefix_router
    assert router.pending
    mgr._release_seq(2)  # B leaves too
    assert not router.pending and mgr._rank_tokens[owner] == 0
    probe = chain(3, 10, 0, 0)
    _route(mgr, [probe])
    assert _est(mgr, probe) == 0  # nothing was ever prefilled: cold again


def test_successive_producer_aborts_transfer_debt_without_leaking_it():
    mgr = _make_spread_mgr()
    (owner,) = _route(mgr, [_chain_seq(1, 100_000)])
    mgr._rank_tokens[1 - owner] = 40_000
    assert _route(mgr, [_chain_seq(2, 110_000), _chain_seq(3, 120_000)]) == [
        owner,
        owner,
    ]
    mgr._release_load(1)  # API abort precedes terminal output
    mgr._release_seq(1)
    assert mgr._seq_load[2][2] == 110_000
    mgr._release_seq(2)
    assert mgr._seq_load[3][2] == 120_000
    assert mgr._rank_tokens[owner] == 120_000
    mgr._release_seq(2)
    assert mgr._rank_tokens[owner] == 120_000
    mgr._mark_seq_prefill_complete(3)
    mgr._release_seq(3)
    assert mgr._rank_tokens[owner] == 0
    assert not mgr._prefix_router.pending
    assert not mgr._prefix_router._in_flight
    assert mgr._prefix_router.index


def test_producer_handoff_preserves_an_earlier_completed_prefix_credit():
    mgr = _make_spread_mgr()
    (owner,) = _route(mgr, [_chain_seq(1, 4096)])
    mgr._mark_seq_prefill_complete(1)
    mgr._release_seq(1)
    assert _route(mgr, [_chain_seq(2, 8192), _chain_seq(3, 12288)]) == [owner, owner]
    assert mgr._seq_load[3][2] == 4096
    mgr._release_seq(2)
    # Only the provisional 4K..8K part loses credit, not the confirmed first 4K.
    assert mgr._seq_load[3][2] == 8192
    assert mgr._rank_tokens[owner] == 8192
    mgr._mark_seq_prefill_complete(3)
    mgr._release_seq(3)
    assert mgr._rank_tokens[owner] == 0


def test_an_abort_racing_the_first_stream_keeps_the_prefix():
    """The client disconnects after the engine finished the prefill but before
    the output thread saw its first STREAM: the abort (API thread) leaves the
    router alone, the STREAM confirms the prefix, and the terminal output
    releases the request with its prefix kept."""
    mgr = _make_spread_mgr()
    (owner,) = _route(mgr, [_chain_seq(1, 100_000)])
    mgr._release_load(1)  # abort_request
    assert mgr._prefix_router.prefilling(1)
    mgr._mark_seq_prefill_complete(1)  # the STREAM, on the output thread
    mgr._release_seq(1)  # the terminal output
    assert not mgr._prefix_router.prefilling(1)
    hits, src_owner = _rank_hits(
        mgr._prefix_router, _chain_seq(9, 100_000).prompt_hash_chain, 2
    )
    assert src_owner == owner and hits[owner] == 99_968
    assert mgr._rank_reqs == [0, 0] and mgr._rank_tokens == [0, 0]


def test_prefix_spread_records_its_routes_like_every_strategy():
    """Cold requests go where `least_tokens` puts them (the rotation cursor
    advances once) and every decision lands in the route counters and the
    per-rank totals."""
    mgr = _make_spread_mgr()
    mgr._rank_tokens = [10, 0]
    cursor = mgr._rank_rotation_cursor
    (rank,) = _route(mgr, [_chain_seq(1, 4_096)])
    assert rank == 1 and mgr._rank_rotation_cursor == cursor + 1
    assert _count(mgr, "prefix_cold_total") == 1
    assert _count(mgr, "load_balanced_total") == 0
    assert mgr._rank_routed_total == [0, 1]
    assert mgr.get_dp_router_statistics()["prefix_cold_total"] == 1


def test_without_an_offload_tier_a_moved_request_is_charged_its_full_prompt():
    from atom.kv_transfer.disaggregation.factory import OffloadTierProfile

    mgr = _make_spread_mgr(tier=OffloadTierProfile())
    (owner,) = _route(mgr, [_chain_seq(1, 100_000)])
    mgr._mark_seq_prefill_complete(1)
    mgr._rank_tokens = [0, 0]
    mgr._rank_tokens[owner] = 200_000
    moved = _chain_seq(2, 110_000)
    assert _route(mgr, [moved]) == [1 - owner]
    assert _est(mgr, moved) == 0
    assert mgr._seq_load[2][2] == 110_000


def test_offload_tier_profile_reads_the_kv_transfer_config(monkeypatch):
    from types import SimpleNamespace

    from atom.kv_transfer.disaggregation.factory import KVConnectorFactory

    monkeypatch.setenv("OFFLOAD_MIN_LOAD_TOKENS", "4096")

    def tier(kvc):
        return KVConnectorFactory.offload_tier(
            with_min_load(SimpleNamespace(kv_transfer_config=kvc))
        )

    assert not tier({}).loads
    mp = {"kv_connector": "lmcache_mp", "kv_role": "offload"}
    assert tier(mp).loads
    assert tier(mp).min_load_tokens == 4096
    assert not tier({"kv_connector": "lmcache_mp", "kv_role": "kv_producer"}).loads
    assert not tier({"kv_connector": "lmcache_mp", "kv_role": "kv_consumer"}).loads
    assert not tier({"kv_connector": "mooncake_store", "kv_role": "kv_consumer"}).loads
    assert tier({"kv_connector": "lmcache_mp", "kv_role": "kv_both"}).loads
    pd = {"kv_connector": "mooncake", "kv_role": "kv_producer"}
    assert not tier({"kv_connector": "multi", "connectors": [pd]}).loads
    assert tier({"kv_connector": "mooncake_store", "kv_role": "offload"}).loads
    # Per-rank tiers (local CPU / disk): another rank's prefix is not loadable.
    dense = {"kv_connector": "lmcache_offload", "kv_role": "offload"}
    assert not tier(dense).loads
    assert tier(dense).min_load_tokens == 4096
    # Shared-tier recovery also works under `multi`.
    both = tier({"kv_connector": "multi", "connectors": [pd, mp]})
    assert both.loads


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("different", ["master", "metadata", None])
def test_store_prefix_tier_requires_one_pool(nested, multi, different):
    from types import SimpleNamespace

    from atom.kv_transfer.disaggregation.factory import KVConnectorFactory

    first = {"master": "127.0.0.1:50051", "metadata": "http://127.0.0.1:8080"}
    second = dict(first)
    if different:
        second[different] = (
            "127.0.0.1:50052" if different == "master" else "http://127.0.0.1:8081"
        )
    extras = {"mooncake_store.pools": {"rdma0": first, "rdma1": second}}
    leaf = {"kv_connector": "mooncake_store", "kv_role": "offload"}
    leaf.update({"kv_connector_extra_config": extras} if nested else extras)
    kvc = {"kv_connector": "multi", "connectors": [leaf]} if multi else leaf
    config = with_min_load(SimpleNamespace(kv_transfer_config=kvc))
    if different:
        with pytest.raises(ValueError, match="requires one shared Mooncake Store pool"):
            KVConnectorFactory.offload_tier(config)
    else:
        assert KVConnectorFactory.offload_tier(config).loads


@pytest.mark.parametrize("pools", [None, {}, [], "invalid", {"rdma0": {}}])
def test_store_prefix_tier_validates_explicit_pool_config(pools):
    from types import SimpleNamespace

    from atom.kv_transfer.disaggregation.factory import KVConnectorFactory

    config = with_min_load(
        SimpleNamespace(
            kv_transfer_config={
                "kv_connector": "mooncake_store",
                "kv_role": "offload",
                "kv_connector_extra_config": {"mooncake_store.pools": pools},
            }
        )
    )
    with pytest.raises(ValueError):
        KVConnectorFactory.offload_tier(config)


@pytest.mark.parametrize(
    "local,hit,min_load,credit",
    [
        (4096, 8192, 512, 0),
        (4096, 16384, 512, 8192),
        (0, 12288, 512, 8192),
        (8192, 16384, 8192, 8192),
        (4096, 16384, 8193, 0),
    ],
)
def test_store_tier_credit_counts_only_aligned_loads(local, hit, min_load, credit):
    from atom.kv_transfer.disaggregation.factory import OffloadTierProfile

    tier = OffloadTierProfile(True, min_load, load_chunk_tokens=8192)
    assert tier.loadable_tokens(local, hit) == credit


def test_partial_store_hit_does_not_hide_recomputed_prefill(monkeypatch):
    from types import SimpleNamespace

    from atom.kv_transfer.disaggregation.factory import KVConnectorFactory

    monkeypatch.setenv("OFFLOAD_MIN_LOAD_TOKENS", "512")
    kvc = {
        "kv_connector": "mooncake_store",
        "kv_role": "offload",
        "kv_connector_extra_config": {"mooncake_store.chunk_tokens": 8192},
    }
    tier = KVConnectorFactory.offload_tier(
        with_min_load(SimpleNamespace(kv_transfer_config=kvc))
    )
    assert tier.load_chunk_tokens == 8192
    mgr = _make_spread_mgr(n_ranks=3, tier=tier)
    router = mgr._prefix_router
    owner = _chain_seq(1, 8192)
    placed = router.place(owner, 0, 3)
    router.charge(owner.id, placed.credit)
    router.prefill_complete(owner.id)
    partial = _chain_seq(2, 4096)
    placed = router.place(partial, 1, 3)
    router.charge(partial.id, placed.credit)
    router.prefill_complete(partial.id)
    mgr._rank_tokens = [100_000, 0, 0]
    moved = _chain_seq(3, 12288)
    assert _route(mgr, [moved]) == [1]
    # Store reloads the HBM tail from the previous chunk boundary.
    assert _est(mgr, moved) == 8192
    assert mgr._seq_load[moved.id][2] == 4096
    assert _count(mgr, "prefix_moved_tokens") == 8192


def _store_tier():
    """The profile a 256-token-chunk Mooncake Store gives DP routing."""
    from atom.kv_transfer.disaggregation.factory import KVConnectorFactory

    config = atom_config_double(
        kv_transfer_config={
            "kv_connector": "mooncake_store",
            "kv_role": "offload",
            "kv_connector_extra_config": {"mooncake_store.chunk_tokens": 256},
        },
        offload_min_load_tokens=512,
    )
    return KVConnectorFactory.offload_tier(config)


def _moves(tier=None, key="mooncake_store.session_migrate_margin"):
    """A `PoolSharing` with a margin set, as `CoreManager` keeps it: a Store's
    with its `tier`, a copied pool's without."""
    return PoolSharing(0.25, key, tier=tier)


def _resume(
    interval, *, needs=True, tail=0, backoff=128, grid=256, replay=0, kv_only=False
):
    """An engine's `PrefixResume`: by default a state resumed only from a
    checkpoint (Kimi-K3's KDA), 128-token hash blocks, anchors on a 256 grid."""
    from atom.kv_transfer.offload.tier import PrefixResume

    return PrefixResume(needs, interval, tail, backoff, grid, 128, replay, kv_only)


def _moved_charge(tier, resume, history, extended):
    """What a continuation of a `history`-token prompt, moved to a cold rank,
    is queued once every rank's READY reported `resume`."""
    mgr = _make_spread_mgr(n_ranks=2, tier=tier)
    for _rank in range(2):
        mgr._record_ready_payload({"prefix_resume": resume})
    owner = _chain_seq(1, history)
    placed = mgr._prefix_router.place(owner, 0, 2)
    mgr._charge_seq_load_locked(owner, 0, credit=placed.credit)
    mgr._mark_seq_prefill_complete(1)
    mgr._rank_tokens = [100_000, 0]
    seq = _chain_seq(2, extended)
    assert _route(mgr, [seq]) == [1]
    return mgr._seq_load[seq.id][2]


_RESTORABLE_STORE_CASES = [
    # No state: the whole hit loads.
    (_resume(0, needs=False), 256),
    # A replayed state: the load, less the replay below it (`replay_start`).
    (_resume(0, needs=False, replay=128), 384),
    # Rebuilt on a fresh slot `tail` tokens before the prompt's end, floored
    # to the chunk (`_rebuild_boundary`): 8448 - 128 -> 8192, - 512 -> 7936.
    (_resume(0, tail=128), 256),
    (_resume(0, tail=512), 512),
    # Checkpointing off: the connector refuses the KV-only load, and the
    # destination prefills everything.
    (_resume(0), 8448),
    # On: the producer's prompt-end anchor, a hash block below its last
    # full one, floored to the chunk.
    (_resume(8192), 512),
    (_resume(-1), 512),
]


@pytest.mark.parametrize("resume,queued", _RESTORABLE_STORE_CASES)
def test_a_store_hit_is_credited_only_up_to_a_restorable_state(resume, queued):
    """An unchanged 8192-token history extended to 8448 on a cold rank is
    queued what the destination will prefill."""
    assert _moved_charge(_store_tier(), resume, 8192, 8448) == queued


@pytest.mark.parametrize("resume,queued", _RESTORABLE_STORE_CASES)
def test_a_moved_session_is_credited_only_up_to_a_restorable_state(resume, queued):
    """The same continuation as a session moved off its crowded owner by a
    Store's `session_migrate_margin` is queued the same: the move tier is
    narrowed by READY, which here arrives after the session policy is built."""
    mgr = _make_mgr(2, session_affinity=True)
    mgr._prefix_credit = PrefixCredit(move=_moves(_store_tier()))
    (owner,) = _route(mgr, [_chain_seq(1, 8192, session="s")])
    for _rank in range(2):
        mgr._record_ready_payload({"prefix_resume": resume})
    mgr._rank_reqs = [12 if r == owner else 0 for r in range(2)]
    seq = _chain_seq(2, 8448, session="s")
    assert _route(mgr, [seq]) == [1 - owner]
    assert mgr._dp_route_counters["affinity_spill_total"] == 1
    assert mgr._seq_load[seq.id][2] == queued


@pytest.mark.parametrize(
    "resume,warns",
    [
        # Anchors on a 128 grid, rungs every 8064 tokens: neither on the
        # Store's 256-token chunks, so no state image is ever stored there.
        (_resume(8064, backoff=128, grid=128), True),
        (_resume(8192), False),
        # Rebuilt on the load: still credited up to the rebuild.
        (_resume(8064, tail=128, backoff=128, grid=128), False),
        # Nothing credited at all: `PrefixCredit.narrowed` says so instead.
        (_resume(0), False),
    ],
)
def test_session_moves_warn_at_startup_when_no_store_load_can_restore_the_state(
    caplog, resume, warns
):
    mgr = _make_mgr(2, session_affinity=True)
    key = "mooncake_store.session_migrate_margin"
    mgr._prefix_credit = PrefixCredit(move=_moves(_store_tier(), key))
    with caplog.at_level("WARNING", logger="atom"):
        mgr._record_ready_payload({"prefix_resume": resume})
    lines = [r.getMessage() for r in caplog.records]
    assert sum(f"Session moves ({key})" in line for line in lines) == int(warns)


def test_a_replayed_store_hit_at_the_minimum_load_is_loaded_as_the_scheduler_does():
    """The scheduler weighs the 512-token hit against the 512 minimum before
    the replay (`_decide_load_after_alloc`), loads it, and prefills the 600
    tokens from 512 - 128: the router queues the same 216."""
    resume = _resume(0, needs=False, replay=128)
    assert _moved_charge(_store_tier(), resume, 512, 600) == 600 - (512 - 128)


@pytest.mark.parametrize(
    "resume,queued",
    [
        (_resume(8192, needs=False, backoff=128, grid=128), 256),
        # Anchors on a 128 grid, images only at 512-token chunk boundaries: an
        # anchor is never stored, the 8192 rung below the hit is.
        (_resume(8192, backoff=128, grid=128), 16640 - 8192),
        (_resume(-1, backoff=128, grid=128), 16640),
        # Rungs every 8064 = 15 * 512 + 384 tokens are off the chunk grid too:
        # nothing is stored. (Credited on the rung grid instead, the hit would
        # load floor(16256 / 8064) * 8064 = 16128 -> 15872 tokens, queuing 768.)
        (_resume(8064, backoff=128, grid=128), 16640),
        # Hash block as large as the chunk: every anchor is on the grid.
        (_resume(8192, backoff=512, grid=512), 16640 - 15872),
        # Anchors floored to the chunk (`ATOM_SCHED_ANCHOR_TIER_CHUNK`): stored,
        # even with no interval, at 16384 - 128 floored to 512.
        (_resume(-1, backoff=128, grid=512), 16640 - 15872),
    ],
)
def test_an_lmcache_mp_hit_is_credited_only_at_a_stored_state_image(resume, queued):
    from atom.kv_transfer.offload.tier import OffloadTierProfile

    tier = OffloadTierProfile(True, 512, load_chunk_tokens=512)
    assert _moved_charge(tier, resume, 16384, 16640) == queued


_LOCAL_CREDIT_CASES = [
    (_resume(0, needs=False), 8192),
    (_resume(0, needs=False, replay=128), 8064),
    # Checkpointing off: `_gated_hit` finds no checkpoint even in HBM, and a
    # rebuild applies only past the HBM hit (`_rebuild_boundary`).
    (_resume(0), 0),
    (_resume(0, tail=128), 0),
    # On: the producer's prompt-end anchor, as for a tier hit.
    (_resume(8192), 7936),
    # An anchor under one step of its grid stays on its hash block.
    (_resume(8192, grid=16384), 8064),
]


@pytest.mark.parametrize("resume,credit", _LOCAL_CREDIT_CASES)
def test_a_session_moved_over_a_copied_pool_is_credited_what_a_resume_restores(
    resume, credit
):
    """No offload tier (umbp_pool): the moved session's matching history is
    credited as a rank's own prefix, up to where a resume restores it."""
    mgr = _make_mgr(2, session_affinity=True)
    mgr._prefix_credit = PrefixCredit(move=_moves())
    (owner,) = _route(mgr, [_chain_seq(1, 8192, session="s")])
    mgr._record_ready_payload({"prefix_resume": resume})
    mgr._rank_reqs = [12 if r == owner else 0 for r in range(2)]
    seq = _chain_seq(2, 8448, session="s")
    assert _route(mgr, [seq]) == [1 - owner]
    assert mgr._seq_load[seq.id][2] == 8448 - credit


@pytest.mark.parametrize("resume,credit", _LOCAL_CREDIT_CASES)
def test_a_local_hit_is_credited_only_where_its_state_resumes(resume, credit):
    mgr = _make_spread_mgr(n_ranks=2, tier=_store_tier())
    mgr._record_ready_payload({"prefix_resume": resume})
    (owner,) = _route(mgr, [_chain_seq(1, 8192)])
    mgr._mark_seq_prefill_complete(1)
    seq = _chain_seq(2, 8448)
    assert _route(mgr, [seq]) == [owner]
    assert _est(mgr, seq) == credit


@pytest.mark.parametrize("held,credit", [(0, 8192), (8192, 0)])
def test_a_rebuild_is_credited_only_past_the_ranks_own_hbm_hit(held, credit):
    """`_rebuild_boundary` rebuilds only past the HBM hit. With checkpointing
    off a rank already holding the boundary (8448 - 128 floored to 8192)
    resumes nothing, so it is credited no rebuilt load."""
    tier = _store_tier().with_prefix_resume(_resume(0, tail=128))
    router = _make_spread_mgr(n_ranks=2, tier=tier)._prefix_router
    # The last rank to prefill the prefix (rank 0) owns it.
    for seq_id, rank in enumerate([1, 0] if held else [0], 1):
        seq = _chain_seq(seq_id, 8192)
        router.charge(seq.id, router.place(seq, rank, 2).credit)
        router.prefill_complete(seq.id)
    assert router.place(_chain_seq(9, 8448), 1, 2).credit == credit


def test_a_moved_request_goes_to_the_idle_rank_credited_the_most():
    """Rebuilt state, checkpointing off: idle rank 1 holds the whole prefix
    and resumes nothing, cold rank 2 loads 8192 and rebuilds past it."""
    mgr = _make_spread_mgr(n_ranks=3, tier=_store_tier())
    mgr._record_ready_payload({"prefix_resume": _resume(0, tail=128)})
    # The last rank to prefill the prefix (rank 0) owns it.
    for seq_id, rank in ((1, 1), (2, 0)):
        seq = _chain_seq(seq_id, 8192)
        placed = mgr._prefix_router.place(seq, rank, 3)
        mgr._charge_seq_load_locked(seq, rank, credit=placed.credit)
        mgr._mark_seq_prefill_complete(seq_id)
    mgr._rank_tokens = [100_000, 0, 0]
    seq = _chain_seq(3, 8448)
    assert _route(mgr, [seq]) == [2]
    assert mgr._seq_load[seq.id][2] == 256


@pytest.mark.parametrize(
    "store,kv_only,credit,loaded",
    [(False, False, 8064, 3840), (True, False, 8064, 4096), (False, True, 4096, 0)],
)
def test_a_replayed_load_on_a_rank_holding_part_of_the_prefix_starts_at_its_hit(
    store, kv_only, credit, loaded
):
    """A 4224-token hit, off the 256-token chunk grid. A tier that keeps the
    HBM hit (LMCache MP) loads from its next chunk, 4352, to 8192; the Store
    lowers it to 4096 and loads from there. Either way the prefill starts the
    replay below the load's end, 8192 - 128. A bounded replay's KV-only load
    is refused there (`replay_unaligned_hbm`): it replays from the hit."""
    from atom.kv_transfer.offload.tier import OffloadTierProfile

    tier = _store_tier() if store else OffloadTierProfile(True, 512, 256)
    resume = _resume(0, needs=False, replay=128, kv_only=kv_only)
    tier = tier.with_prefix_resume(resume)
    router = _make_spread_mgr(n_ranks=2, tier=tier)._prefix_router
    for seq_id, rank, tokens in ((1, 0, 8192), (2, 1, 4224)):
        seq = _chain_seq(seq_id, tokens)
        router.charge(seq.id, router.place(seq, rank, 2).credit)
        router.prefill_complete(seq.id)
    route = router.place(_chain_seq(3, 8448), 1, 2)
    assert (route.credit, route.moved_tokens) == (credit, loaded)


def test_ranks_reporting_different_prefix_resumes_refuse_to_start():
    mgr = _make_spread_mgr(n_ranks=2, tier=_store_tier())
    mgr._record_ready_payload({"prefix_resume": _resume(8192)})
    with pytest.raises(ValueError, match="DP ranks disagree"):
        mgr._record_ready_payload({"prefix_resume": _resume(-1)})


@pytest.mark.parametrize(
    "tier_chunk,resume,warned",
    [
        (None, _resume(0), "least_tokens"),
        (None, _resume(0, tail=128), "rebuilt on the load"),
        (512, _resume(-1, backoff=128, grid=128), "chunk grid only"),
        (512, _resume(-1, tail=128, backoff=128, grid=128), None),
    ],
)
def test_startup_warnings_keep_the_credit_a_rebuilt_state_still_gets(
    caplog, tier_chunk, resume, warned
):
    """A state rebuilt on a tier load is still credited that load: no warning
    says otherwise, or advises a policy that would drop it."""
    from atom.kv_transfer.offload.tier import OffloadTierProfile

    tier = (
        _store_tier()
        if tier_chunk is None
        else OffloadTierProfile(True, 512, load_chunk_tokens=tier_chunk)
    )
    mgr = _make_spread_mgr(n_ranks=2, tier=tier)
    with caplog.at_level("WARNING", logger="atom"):
        mgr._record_ready_payload({"prefix_resume": resume})
    messages = [record.getMessage() for record in caplog.records]
    if warned is None:
        assert not messages
    else:
        assert len(messages) == 1 and warned in messages[0], messages


@pytest.mark.parametrize("strategy", ["prefix_spread", "share_cache"])
def test_the_checkpointing_off_warning_says_what_placement_still_does(caplog, strategy):
    """`prefix_spread` still keeps a request on its prefix's rank, for no
    reuse; `share_cache` places by backlog and cost, so it is not told to
    switch policy."""
    from atom.model_engine.dp_routing.prefix_spread import PrefixSpreadRouter
    from atom.model_engine.dp_routing.share_cache import ShareCacheRouter

    mgr = _make_mgr(2, strategy=strategy)
    if strategy == "prefix_spread":
        mgr._prefix_router = PrefixSpreadRouter(32768, _store_tier(), max_seqs=256)
    else:
        mgr._prefix_router = ShareCacheRouter(_store_tier(), backlog_req_equiv=0)
    with caplog.at_level("WARNING", logger="atom"):
        mgr._record_ready_payload({"prefix_resume": _resume(0)})
    (message,) = [record.getMessage() for record in caplog.records]
    assert message.startswith("Shared-prefix DP routing credits no cached prefix")
    keeps = strategy == "prefix_spread"
    assert ("least_tokens" in message) is keeps
    assert ("requests in flight" in message) is not keeps


def test_a_manager_without_a_prefix_router_records_the_prefix_resume():
    """`least_tokens` builds no router, yet every engine's READY carries a
    `PrefixResume`: it is kept for the placements that credit a session."""
    mgr = _make_mgr(2, strategy="least_tokens")
    assert mgr._prefix_router is None
    for _rank in range(2):
        mgr._record_ready_payload({"prefix_resume": _resume(0)})
    assert mgr._prefix_credit.resume == _resume(0)
    assert mgr._resumable_local(8192) == 0


def test_share_cache_keeps_the_owner_edge_its_local_credit_was_resumed_at():
    """The engine reports the anchor it resumed at as the reuse: a local
    credit above it would read as a stale edge and drop the owner's holder."""
    from atom.model_engine.dp_routing.share_cache import ShareCacheRouter

    router = ShareCacheRouter(
        _store_tier().with_prefix_resume(_resume(8192)), backlog_req_equiv=0
    )
    first = _chain_seq(1, 8192)
    router.charge(first.id, router.place(first, 0, 2).credit)
    router.prefill_complete(first.id)
    seq = _chain_seq(2, 8448)
    assert router.place(seq, 0, 2).credit == 7936
    assert not router.note_reuse(seq.id, 7936)


@pytest.mark.parametrize(
    "resume,credit",
    [(_resume(0, needs=False), 8192), (_resume(0), 0), (_resume(8192), 7936)],
)
def test_share_cache_credits_only_a_restorable_state(resume, credit):
    from atom.model_engine.dp_routing.share_cache import ShareCacheRouter

    router = ShareCacheRouter(
        _store_tier().with_prefix_resume(resume), backlog_req_equiv=0
    )
    first = _chain_seq(1, 8192)
    router.charge(first.id, router.place(first, 0, 2).credit)
    router.prefill_complete(first.id)
    moved = router.place(_chain_seq(2, 8448), 1, 2)
    local = router.place(_chain_seq(3, 8448), 0, 2)
    assert (local.credit, moved.credit, moved.moved_tokens) == (credit,) * 3


def test_reset_keeps_the_prefix_index_across_batches():
    """`reset_dp_router` runs before every offline batch; the ranks' prefix
    caches outlive it, so the second batch still finds the shared prefix."""
    mgr = _make_spread_mgr()
    (owner,) = _route(mgr, [_chain_seq(1, 65_536)])
    mgr._mark_seq_prefill_complete(1)
    mgr._release_seq(1)
    mgr.reset_dp_router()
    second = _chain_seq(2, 70_000)
    assert _route(mgr, [second]) == [owner]
    assert _est(mgr, second) == 65_536
    assert _count(mgr, "prefix_owner_total") == 1


def test_a_rank_full_of_decodes_is_not_idle():
    """A rank at `max_num_seqs` queues no prefill tokens but cannot start the
    request: the owner keeps it."""
    mgr = _make_spread_mgr()
    (owner,) = _route(mgr, [_chain_seq(1, 100_000)])
    mgr._mark_seq_prefill_complete(1)
    other = 1 - owner
    mgr._rank_tokens = [0, 0]
    mgr._rank_tokens[owner] = 200_000
    mgr._rank_reqs = [0, 0]
    mgr._rank_reqs[other] = 256
    assert _route(mgr, [_chain_seq(2, 110_000)]) == [owner]
    mgr._rank_reqs[other] = 255
    assert _route(mgr, [_chain_seq(3, 110_000)]) == [other]


def test_a_terminal_output_completes_the_prefill_only_after_forward():
    """The scheduler's own fact decides (`Sequence.prefill_completed`), not
    whether a token came out. An error mid-prefill left no prefix: the prefix
    entries are dropped. An abort after the last chunk completed did:
    the entries stay, though no first token ever came."""
    from types import SimpleNamespace

    mgr = _make_spread_mgr()
    (owner,) = _route(mgr, [_chain_seq(1, 100_000)])
    mgr._release_terminal_seq(SimpleNamespace(id=1, prefill_completed=False))
    assert not mgr._prefix_router.index  # dropped: its KV was never written

    (owner,) = _route(mgr, [_chain_seq(2, 100_000)])
    mgr._release_terminal_seq(SimpleNamespace(id=2, prefill_completed=True))
    hits, src_owner = _rank_hits(
        mgr._prefix_router, _chain_seq(9, 100_000).prompt_hash_chain, 2
    )
    assert src_owner == owner and hits[owner] == 99_968
    assert mgr._rank_reqs == [0, 0] and mgr._rank_tokens == [0, 0]


def test_an_explicit_rank_indexes_the_prefix_it_lands():
    """A proxy pins a prompt to a rank: that rank caches it, so a later
    unhinted request with the prefix finds its owner instead of going cold."""
    mgr = _make_spread_mgr()
    pinned = _chain_seq(1, 100_000)
    pinned.data_parallel_rank = 1
    assert _route(mgr, [pinned]) == [1]
    assert _count(mgr, "explicit_total") == 1
    mgr._mark_seq_prefill_complete(1)
    follower = _chain_seq(2, 110_000)
    assert _route(mgr, [follower]) == [1]
    assert _count(mgr, "prefix_owner_total") == 1
    assert _est(mgr, follower) == 99_968
    # A second pinned request credits what that rank holds, as a kept one.
    again = _chain_seq(3, 100_000)
    again.data_parallel_rank = 1
    _route(mgr, [again])
    assert _est(mgr, again) == 99_968


def test_reset_removes_provisional_holders_but_keeps_completed():
    mgr = _make_spread_mgr()
    _route(mgr, [_chain_seq(1, 65536)])
    mgr._mark_seq_prefill_complete(1)
    _route(mgr, [_chain_seq(2, 131072, first_block=1000)])
    router = mgr._prefix_router
    completed = {
        h: dict(holders)
        for h, holders in router.index.items()
        if not any((h, rank) in router.pending for rank in holders)
    }
    assert router.pending
    mgr.reset_dp_router()
    assert router.index == completed
    assert not router.pending
    assert not router.seq_hashes


def test_a_pending_restore_makes_its_target_the_provisional_owner():
    mgr = _make_spread_mgr()
    (owner,) = _route(mgr, [_chain_seq(1, 65536)])
    mgr._mark_seq_prefill_complete(1)
    mgr._rank_tokens[owner] = 200000
    # Longer than the prefix, so the whole prefix is the tier hit (a prompt
    # that is entirely a hit steps back one token and recomputes its last).
    moved = _chain_seq(2, 65536 + 4096)
    (target,) = _route(mgr, [moved])
    assert target != owner
    probe = _chain_seq(9, 65536).prompt_hash_chain
    # While the move's load is in flight its target is the prefix's newest
    # (provisional) holder: followers reuse it there instead of loading again.
    hits, actual_owner = _rank_hits(mgr._prefix_router, probe, 2)
    assert actual_owner == target
    assert hits[owner] == 65536
    mgr._mark_seq_prefill_complete(2)
    hits, _ = _rank_hits(mgr._prefix_router, probe, 2)
    assert hits[target] == 65536


def test_a_follower_completing_confirms_the_prefix_it_reused():
    """B reuses the prefix A is still prefilling, then completes: rank0 really
    holds it. The entry must stop naming A as an unfinished producer, and a
    later request that recomputes it and aborts must not delete it."""
    mgr = _make_spread_mgr()
    router = mgr._prefix_router
    a = _chain_seq(1, 8192)
    (owner,) = _route(mgr, [a])
    b = _chain_seq(2, 8192)
    assert _route(mgr, [b]) == [owner]
    mgr._mark_seq_prefill_complete(2)
    assert all(
        seq_id not in router._in_flight
        for holders in router.index.values()
        for seq_id in holders.values()
    ), "a confirmed entry still names an unfinished producer"

    # A recomputes nothing it did not hold; a request charged the full prompt
    # (est_hit 0) joins and aborts, as does A.
    mgr._rank_tokens = [0, 0]
    mgr._rank_tokens[1 - owner] = 200_000
    c = _chain_seq(3, 8192)
    router.place(c, owner, 2)
    mgr._release_seq(1)
    mgr._release_seq(3)
    assert _rank_hits(router, a.prompt_hash_chain, 2)[0].get(owner) == 8192


def test_the_tier_serves_a_prefix_any_finished_holder_put_there():
    """The newest holder of a prefix can be a request still prefilling it on
    another rank while a finished copy has long been in the tier. A request
    moved to an idle rank is credited that prefix."""
    mgr = _make_spread_mgr(n_ranks=3)
    router = mgr._prefix_router
    s = _chain_seq(1, 16384)
    placed = router.place(s, 0, 3)
    mgr._charge_seq_load_locked(s, 0, credit=placed.credit)
    mgr._mark_seq_prefill_complete(1)  # S finished: the tier holds the prefix
    s2 = _chain_seq(2, 16384)
    placed = router.place(s2, 0, 3)
    mgr._charge_seq_load_locked(
        s2, 0, credit=placed.credit
    )  # keeps S's owner busy, never completes
    p = _chain_seq(3, 16384)
    router.place(p, 1, 3)  # P recomputes it on rank1: the newest holder
    mgr._charge_seq_load_locked(p, 1)
    mgr._rank_tokens = [200_000, 200_000, 0]
    r = _chain_seq(4, 20480)
    assert _route(mgr, [r]) == [2]
    assert _est(mgr, r) == 16384


def test_tier_credit_follows_the_offload_schedulers_load_decision():
    """The router credits what the offload scheduler will load: a whole-prompt
    hit steps back one token before flooring to a chunk (G4)."""
    from atom.kv_transfer.disaggregation.factory import OffloadTierProfile
    from atom.kv_transfer.offload.load_math import loadable_hit, tier_load_tokens

    tier = OffloadTierProfile(True, 512, load_chunk_tokens=256)
    # Prompt 8192, fully hit: the scheduler loads 8192 - 256, not 8192.
    assert loadable_hit(8192, 8192, 256) == 7936
    assert tier.loadable_tokens(0, 8192, 8192) == 7936
    assert tier.loadable_tokens(0, 8192) == 8192  # no prompt length: no step back
    # An unaligned local prefix starts the load at the next boundary.
    assert tier_load_tokens(300, 7936, 256, 512) == 7936 - 512
    assert tier_load_tokens(300, 7936, 256, 8192) == 0


def test_lmcache_mp_declares_its_chunk_through_the_registry(monkeypatch):
    from types import SimpleNamespace

    from atom.kv_transfer.disaggregation.factory import KVConnectorFactory

    monkeypatch.delenv("LMCACHE_CHUNK_SIZE", raising=False)
    mp = {
        "kv_connector": "lmcache_mp",
        "kv_role": "offload",
        "kv_connector_extra_config": {"lmcache.chunk_size": 512},
    }
    cfg = with_min_load(SimpleNamespace(kv_transfer_config=mp))
    assert KVConnectorFactory.offload_tier(cfg).load_chunk_tokens == 512
    monkeypatch.setenv("LMCACHE_CHUNK_SIZE", "1024")
    cfg = with_min_load(
        SimpleNamespace(
            kv_transfer_config={"kv_connector": "lmcache_mp", "kv_role": "offload"}
        )
    )
    assert KVConnectorFactory.offload_tier(cfg).load_chunk_tokens == 1024


def test_a_full_length_hit_is_not_credited_when_nothing_would_load():
    """An 8192-token prompt fully hit in an 8192-token-chunk Store: the
    connector steps back a token, floors to a chunk and loads nothing, so the
    moved request is charged its whole prompt."""
    from atom.kv_transfer.disaggregation.factory import OffloadTierProfile

    tier = OffloadTierProfile(True, 512, load_chunk_tokens=8192)
    assert tier.loadable_tokens(0, 8192, 8192) == 0
    mgr = _make_spread_mgr(n_ranks=2, tier=tier)
    owner = _chain_seq(1, 8192)
    placed = mgr._prefix_router.place(owner, 0, 2)
    mgr._charge_seq_load_locked(owner, 0, credit=placed.credit)
    mgr._mark_seq_prefill_complete(1)
    mgr._rank_tokens = [100_000, 0]
    moved = _chain_seq(2, 8192)
    assert _route(mgr, [moved]) == [1]
    assert _est(mgr, moved) == 0


def test_a_moved_request_loading_from_the_tier_is_its_own_holder_on_the_target():
    """M is moved to T and credited a prefix from the tier while another
    request P still prefills it elsewhere (an older finished copy made the tier
    ready). T's entry must name M, not P: when M aborts, followers that joined
    on T are handed the entry and the debt instead of keeping credit for a
    prefix no request is loading."""
    mgr = _make_spread_mgr(n_ranks=3)
    router = mgr._prefix_router
    s = _chain_seq(1, 16384)
    placed = router.place(s, 0, 3)
    mgr._charge_seq_load_locked(s, 0, credit=placed.credit)
    mgr._mark_seq_prefill_complete(1)  # a finished copy: the tier holds it
    p = _chain_seq(2, 16384)
    placed = router.place(p, 1, 3)
    mgr._charge_seq_load_locked(
        p, 1, credit=placed.credit
    )  # P prefills on rank1, the newest holder
    mgr._rank_tokens = [40_000, 200_000, 0]  # only rank2 is idle
    m = _chain_seq(3, 20480)
    assert _route(mgr, [m]) == [2]
    names = [holders[2] for holders in router.index.values() if 2 in holders]
    assert names and all(name == 3 for name in names)


def test_a_shorter_finished_copy_in_the_tier_is_credited():
    """The owner is still prefilling the whole prefix while another rank
    finished a shorter part of it earlier: that shorter part is in the tier and
    a request moved to an idle rank is credited it, not charged its whole
    prompt."""
    mgr = _make_spread_mgr(n_ranks=3)
    router = mgr._prefix_router
    short = _chain_seq(1, 8192)
    placed = router.place(short, 1, 3)
    mgr._charge_seq_load_locked(short, 1, credit=placed.credit)
    mgr._mark_seq_prefill_complete(1)  # 8k of P is in the tier
    full = _chain_seq(2, 16384)
    placed = router.place(full, 0, 3)
    mgr._charge_seq_load_locked(
        full, 0, credit=placed.credit
    )  # rank0 still prefilling all 16k
    mgr._rank_tokens = [200_000, 40_000, 0]  # only rank2 is idle
    moved = _chain_seq(3, 20480)
    assert _route(mgr, [moved]) == [2]
    assert _est(mgr, moved) == 8192


def test_owner_ties_go_to_the_rank_that_used_the_prefix_last():
    """Ranks 0 and 1 both hold P and rank 1 recorded it last; a request that
    then reuses P on rank 0 makes rank 0 the owner on a tie."""
    mgr = _make_spread_mgr()
    router = mgr._prefix_router
    for seq_id, rank in ((1, 0), (2, 1)):
        seq = _chain_seq(seq_id, 8192)
        placed = router.place(seq, rank, 2)
        mgr._charge_seq_load_locked(seq, rank, credit=placed.credit)
        mgr._mark_seq_prefill_complete(seq_id)
    probe = _chain_seq(9, 8192).prompt_hash_chain
    assert _rank_hits(router, probe, 2)[1] == 1
    reuse = _chain_seq(3, 8192)
    placed = router.place(reuse, 0, 2)
    mgr._charge_seq_load_locked(reuse, 0, credit=placed.credit)
    assert _rank_hits(router, probe, 2)[1] == 0


def test_an_owner_with_every_slot_taken_sends_its_prefix_to_an_idle_rank():
    """The owner queues no prefill but runs `max_seqs` decodes, so a request
    could not start there; with another rank idle the prefix's requests go
    there instead of piling onto the full owner."""
    mgr = _make_spread_mgr()
    router = mgr._prefix_router
    router.max_seqs = 32
    (owner,) = _route(mgr, [_chain_seq(1, 100_000)])
    mgr._mark_seq_prefill_complete(1)
    mgr._rank_tokens = [0, 0]
    mgr._rank_reqs = [0, 0]
    mgr._rank_reqs[owner] = 32
    ranks = _route(mgr, [_chain_seq(100 + i, 100_000) for i in range(40)])
    assert ranks.count(owner) == 0
    assert mgr._rank_reqs[owner] == 32


@pytest.mark.parametrize(
    "ranks,pp,builds", [(1, 1, False), (2, 2, False), (2, 1, True)]
)
def test_prefix_spread_is_checked_and_built_only_where_it_routes(
    monkeypatch, ranks, pp, builds
):
    """One DP rank, or pipeline parallelism, routes nothing: the strategy has
    no effect, so a missing prompt hash chain does not stop startup. With DP
    ranks to route between it does."""
    from types import SimpleNamespace

    mgr = _make_mgr(ranks, strategy="prefix_spread")
    mgr.global_engine_count = ranks
    config = with_min_load(
        SimpleNamespace(
            enable_prefix_caching=True,
            dp_load_balance="prefix_spread",
            pipeline_parallel_size=pp,
            max_num_seqs=256,
            kv_transfer_config=None,
        )
    )
    monkeypatch.setenv("ATOM_FRONTEND_PREFIX_HASH", "0")
    if builds:
        with pytest.raises(ValueError, match="ATOM_FRONTEND_PREFIX_HASH"):
            mgr._build_prefix_router(config)
        monkeypatch.setenv("ATOM_FRONTEND_PREFIX_HASH", "1")
        assert mgr._build_prefix_router(config) is not None
    else:
        assert mgr._build_prefix_router(config) is None


@pytest.mark.parametrize("tier_tokens", [0, 3584, 4096, 4608, 16384, 32768])
@pytest.mark.parametrize("finished", [False, True])
@pytest.mark.parametrize("entry", ["place", "select"])
@pytest.mark.parametrize("chunk", [256, 512])
def test_cancel_preserves_only_independent_tier_credit(
    tier_tokens, finished, entry, chunk
):
    from atom.kv_transfer.offload.tier import OffloadTierProfile

    profile = OffloadTierProfile(True, 4096, chunk)
    router = _make_spread_mgr(n_ranks=3, tier=profile)._prefix_router

    def place(seq_id, length, rank):
        seq = _chain_seq(seq_id, length)
        if entry == "select" and seq_id in (4, 5):
            route = router.select(seq, [0, 0, 0], [0, 1, 0], lambda _: 0, lambda: 1)
            assert route.rank == rank
        else:
            route = router.place(seq, rank, 3)
        router.charge(seq_id, route.credit)
        return seq, route.credit

    if tier_tokens:
        warm, _ = place(1, tier_tokens, 2)
        if finished:
            router.prefill_complete(warm.id)
            router.release(warm.id)
    source, _ = place(2, 32768, 0)
    producer, _ = place(3, 32768, 1)
    follower, credited = place(4, 32768, 1)
    later, later_credit = place(5, 32768, 1)
    expected = profile.loadable_tokens(0, tier_tokens if finished else 0, 32768)
    assert router.release(source.id) == {}
    charges = router.release(producer.id)
    assert router._in_flight[follower.id] == expected
    assert charges.get(follower.id, (0, 0))[0] == credited - expected
    assert router.release(producer.id) == {}
    charges = router.release(follower.id)
    assert router._in_flight[later.id] == expected
    assert charges.get(later.id, (0, 0))[0] == later_credit - expected
    router.prefill_complete(later.id)
    router.release(later.id)
    if tier_tokens and not finished:
        router.release(1)
    assert not router._independent_credit
    assert not router._in_flight
    assert not router.pending


def test_cancel_preserves_confirmed_local_credit_without_a_tier():
    from atom.kv_transfer.offload.tier import OffloadTierProfile

    router = _make_spread_mgr(tier=OffloadTierProfile())._prefix_router
    for seq_id, length in [(1, 4096), (2, 8192), (3, 12288)]:
        route = router.place(_chain_seq(seq_id, length), 0, 2)
        router.charge(seq_id, route.credit)
        if seq_id == 1:
            router.prefill_complete(seq_id)
            router.release(seq_id)
    assert router.release(2) == {3: (4096, 4096)}
    assert router._in_flight[3] == 4096
    router.release(3)
    assert not router._independent_credit


def test_independent_credit_does_not_survive_request_id_reuse_or_reset():
    from atom.kv_transfer.offload.tier import OffloadTierProfile

    router = _make_spread_mgr(tier=OffloadTierProfile(True, 4096, 512))._prefix_router
    route = router.place(_chain_seq(1, 8192), 0, 2)
    router.charge(1, route.credit)
    router.prefill_complete(1)
    route = router.place(_chain_seq(2, 8192), 1, 2)
    router.charge(2, route.credit)
    assert router._independent_credit[2] > 0
    router.release(2)
    assert 2 not in router._independent_credit
    route = router.place(_chain_seq(2, 8192, first_block=99999), 1, 2)
    router.charge(2, route.credit)
    assert router._independent_credit[2] == 0
    router.reset()
    assert not router._independent_credit


def _count_router_calls(router, *names):
    """Wrap router methods; returns {name: [kwargs-of-each-call]}."""
    calls = {name: [] for name in names}
    for name in names:
        real = getattr(router, name)

        def wrapper(*args, _real=real, _log=calls[name], **kwargs):
            _log.append(kwargs)
            return _real(*args, **kwargs)

        setattr(router, name, wrapper)
    return calls


def _warm_prefix_on_rank0(mgr, length=8192):
    """A finished prefix on rank 0, then both ranks idle."""
    (owner,) = _route(mgr, [_chain_seq(1, length)])
    assert owner == 0
    mgr._mark_seq_prefill_complete(1)
    mgr._rank_tokens = [0, 0]
    mgr._rank_reqs = [0, 0]


@pytest.mark.parametrize("shape", ["cold", "owner", "moved"])
@pytest.mark.parametrize("loads", [True, False])
def test_prefix_spread_placement_walks_the_hash_chain_one_read_and_one_create(
    shape, loads
):
    from atom.kv_transfer.offload.tier import OffloadTierProfile

    mgr = _make_spread_mgr(tier=OffloadTierProfile(loads, 1024, 512))
    router = mgr._prefix_router
    _warm_prefix_on_rank0(mgr)
    if shape == "moved":
        mgr._rank_tokens = [200_000, 0]
    seq = _chain_seq(2, 8192 + 640, first_block=0 if shape != "cold" else 50_000)
    calls = _count_router_calls(router, "_path")
    before = _count(mgr, f"prefix_{shape}_total")
    _route(mgr, [seq])
    reads = [k for k in calls["_path"] if not k.get("create")]
    creates = [k for k in calls["_path"] if k.get("create")]
    # Lookups share one read-only walk; the only other walk creates/splits edges
    # (two walks in all, down from four or five).
    assert (len(reads), len(creates)) == (1, 1)
    assert _count(mgr, f"prefix_{shape}_total") == before + 1


def test_prefix_spread_explicit_placement_walks_the_hash_chain_one_read_and_one_create():
    from atom.kv_transfer.offload.tier import OffloadTierProfile

    router = _make_spread_mgr(tier=OffloadTierProfile(True, 1024, 512))._prefix_router
    router.place(_chain_seq(1, 8192), 0, 2)
    router.prefill_complete(1)
    calls = _count_router_calls(router, "_path")
    router.place(_chain_seq(2, 8192 + 640), 1, 2)
    assert [bool(k.get("create")) for k in calls["_path"]] == [False, True]


def test_prefix_spread_does_not_ask_the_tier_when_it_cannot_load():
    from atom.kv_transfer.offload.tier import OffloadTierProfile

    for loads, asked in ((False, 0), (True, 2)):
        mgr = _make_spread_mgr(tier=OffloadTierProfile(loads, 1024, 512))
        router = mgr._prefix_router
        _warm_prefix_on_rank0(mgr)
        mgr._rank_tokens = [200_000, 0]  # owner backlogged: the request moves
        calls = _count_router_calls(router, "_tier_hit")
        seq = _chain_seq(2, 8192 + 640)
        assert _route(mgr, [seq]) == [1]
        assert len(calls["_tier_hit"]) == asked
        # No tier: the moved request keeps only what rank 1 holds (nothing).
        assert _est(mgr, seq) == (8192 if loads else 0)


def test_prefix_spread_reset_evicts_history_in_a_repeatable_order():
    """`reset()` drops the in-flight claims; intervals another rank still holds
    stay as history, refreshed oldest-placed first, so the trim that follows
    drops the earliest ones. The same input always evicts the same history,
    whatever the addresses of the edge objects are."""
    import random

    from atom.kv_transfer.offload.tier import OffloadTierProfile

    router = _make_spread_mgr(tier=OffloadTierProfile())._prefix_router

    def place(seq_id, first_block, rank):
        seq = _chain_seq(seq_id, 128, first_block=first_block)
        router.charge(seq_id, router.place(seq, rank, 2).credit)
        return seq

    # Fragment the heap: edges created afterwards reuse freed slots, at
    # addresses unrelated to their creation order (which is what made the old
    # set iteration order vary).
    scratch = list(range(400))
    for i in scratch:
        place(i, 1_000_000 + i, 0)
    random.Random(7).shuffle(scratch)
    for seq_id in scratch[:300]:
        router.release(seq_id)  # unfinished: its provisional interval is dropped
    n, keep = 160, 40
    for i in range(n):  # rank 1 holds finished history ...
        place(1_000 + i, 5_000 + i, 1)
        router.prefill_complete(1_000 + i)
    for i in range(n):  # ... which rank 0 then claims provisionally, in order
        place(2_000 + i, 5_000 + i, 0)
    router.CAP = keep * 128
    router.reset()
    held = [
        _rank_hits(
            router, _chain_seq(0, 128, first_block=5_000 + i).prompt_hash_chain, 2
        )[1]
        is not None
        for i in range(n)
    ]
    assert held == [False] * (n - keep) + [True] * keep


def _finish_turn(mgr, seq):
    mgr._mark_seq_prefill_complete(seq.id)
    mgr._release_seq(seq.id)


def test_prefix_spread_session_growing_each_turn_keeps_a_constant_edge_count():
    import array

    mgr = _make_spread_mgr()
    router = mgr._prefix_router
    for turn in range(1, 61):
        seq = _chain_seq(turn, (8 + turn) * 128 + 5)
        assert _route(mgr, [seq]) == [0]
        assert _est(mgr, seq) == (8 + turn - 1) * 128 * (turn > 1)
        _finish_turn(mgr, seq)
        assert len(router.index) == 1
    assert router.indexed_tokens == 68 * 128
    # Every earlier turn's prompt is still answered exactly across the seam.
    for turn in (1, 17, 59, 60):
        probe = _chain_seq(999, (8 + turn) * 128).prompt_hash_chain
        assert _rank_hits(router, probe, 2) == ({0: (8 + turn) * 128}, 0)
    # A request that diverges inside the merged interval keeps its shared part
    # (hashes are chained: everything after the divergence differs too).
    from atom.model_engine.prefix_hash import ShippedChain

    hashes = array.array("Q", [*range(20), *range(987_654_321, 987_654_331)])
    diverging = ShippedChain(128, 0, 30 * 128 + 5, 0, hashes)
    assert _rank_hits(router, diverging, 2)[0] == {0: 20 * 128}


def _assert_edges_tile_their_chains(router):
    """Every edge starts where its parent ends (roots start at 0)."""
    for edge in router.index:
        assert edge.start == (0 if edge.parent is None else edge.parent.end)
        for child in edge.children.values():
            assert child.parent is edge


def test_prefix_spread_merged_edges_keep_their_place_in_the_tree():
    mgr = _make_spread_mgr()
    router = mgr._prefix_router
    for turn in range(1, 6):
        seq = _chain_seq(turn, (8 + turn) * 128 + 5)
        _route(mgr, [seq])
        _finish_turn(mgr, seq)
        _assert_edges_tile_their_chains(router)
    (edge,) = router.index
    assert (edge.start, edge.end) == (0, 13)
    assert edge.parent is None and not edge.children


def test_prefix_spread_session_with_a_shorter_retry_each_turn_stays_one_edge():
    """Each turn also resends the previous prompt minus its last 32 blocks, which
    splits the session's interval; the next completion must merge it back."""
    mgr = _make_spread_mgr()
    router = mgr._prefix_router
    seq_id = 0
    for turn in range(1, 41):
        blocks = 64 + 32 * turn
        for tokens in (blocks * 128, (blocks - 32) * 128):
            seq_id += 1
            seq = _chain_seq(seq_id, tokens)
            _route(mgr, [seq])
            _finish_turn(mgr, seq)
        _assert_edges_tile_their_chains(router)
        assert len(router.index) <= 2, turn
    assert len(router.index) <= 2


def test_prefix_spread_edges_with_different_recency_order_stay_apart():
    """Both ranks hold both halves, but rank 0 used the first half last and rank 1
    the second: lookups that break ties by recency answer differently on either
    side of the seam, so the halves must not merge."""
    router = _make_spread_mgr()._prefix_router
    whole, half = _chain_seq(1, 8192), _chain_seq(2, 4096)
    for seq, rank in ((whole, 0), (_chain_seq(3, 8192), 1), (half, 0)):
        router.place(seq, rank, 2)
        router.prefill_complete(seq.id)
    assert len(router.index) == 2
    orders = {tuple(h) for h in router.index.values()}
    assert orders == {(1, 0), (0, 1)}  # same ranks, different order


def test_prefix_spread_edges_with_different_holders_stay_apart():
    mgr = _make_spread_mgr()
    router = mgr._prefix_router
    follower = _chain_seq(2, 8192)
    _route(mgr, [_chain_seq(1, 4096)])
    mgr._mark_seq_prefill_complete(1)
    _route(mgr, [follower])
    mgr._mark_seq_prefill_complete(2)
    assert len(router.index) == 1  # the same rank holds both halves
    # Rank 1 holds only the first half: the halves differ, whatever completes.
    router.place(_chain_seq(3, 4096), 1, 2)
    router.prefill_complete(3)
    assert len(router.index) == 2
    router.place(_chain_seq(4, 8192 + 128), 0, 2)
    router.prefill_complete(4)
    assert len(router.index) == 2  # the new tail joined rank 0's half, not rank 1's
    assert _rank_hits(router, follower.prompt_hash_chain, 2) == ({0: 8192, 1: 4096}, 0)
    assert _rank_hits(router, _chain_seq(9, 4096).prompt_hash_chain, 2)[0] == {
        0: 4096,
        1: 4096,
    }


def test_prefix_spread_provisional_edges_are_not_merged():
    mgr = _make_spread_mgr()
    router = mgr._prefix_router
    first, follower = _chain_seq(1, 4096), _chain_seq(2, 8192)
    _route(mgr, [first])
    _route(mgr, [follower])
    mgr._mark_seq_prefill_complete(1)
    assert len(router.index) == 2  # the follower's tail is still provisional
    # The follower aborts before finishing: only what completed stays.
    mgr._release_seq(2)
    assert _rank_hits(router, follower.prompt_hash_chain, 2) == ({0: 4096}, 0)
    assert len(router.index) == 1


def _hit(router, chain, rank):
    return _rank_hits(router, chain, 2)[0].get(rank, 0)


def test_prefix_spread_trim_cuts_the_tail_of_the_oldest_history_and_keeps_its_head():
    router = _make_spread_mgr()._prefix_router
    old = _chain_seq(1, 100 * 128)
    for rank, seq_id in ((0, 1), (1, 2)):  # both ranks hold the same history
        router.place(_chain_seq(seq_id, 100 * 128), rank, 2)
        router.prefill_complete(seq_id)
    router.CAP = 100 * 128
    newcomer = _chain_seq(3, 10 * 128, first_block=5_000)
    router.charge(3, router.place(newcomer, 0, 2).credit)  # 10 blocks over budget
    assert router.indexed_tokens == router.CAP
    # Only the excess is shed, from the tail; every holder keeps the same head.
    assert _hit(router, old.prompt_hash_chain, 0) == 90 * 128
    assert _hit(router, old.prompt_hash_chain, 1) == 90 * 128
    assert _hit(router, newcomer.prompt_hash_chain, 0) == 10 * 128
    router.prefill_complete(3)
    router.CAP = 0
    router.reset()
    assert not router.index and router.indexed_tokens == 0


def test_prefix_spread_small_overages_spread_over_histories():
    router = _make_spread_mgr()._prefix_router
    chains = [_chain_seq(i + 1, 80 * 128, first_block=i * 1_000) for i in range(16)]
    for seq in chains:
        router.place(seq, 0, 2)
        router.prefill_complete(seq.id)
    router.CAP = router.indexed_tokens
    for i in range(16):  # each newcomer is 4 blocks over the budget
        newcomer = _chain_seq(100 + i, 4 * 128, first_block=50_000 + i * 10)
        router.place(newcomer, 0, 2)
        router.prefill_complete(newcomer.id)
        assert router.indexed_tokens == router.CAP
    kept = [_hit(router, seq.prompt_hash_chain, 0) // 128 for seq in chains]
    # No history lost its owner pointer; the cut went round the leaves.
    assert min(kept) > 0 and max(kept) < 80


def test_prefix_spread_a_large_overage_drops_whole_histories_oldest_first():
    router = _make_spread_mgr()._prefix_router
    chains = [_chain_seq(i + 1, 80 * 128, first_block=i * 1_000) for i in range(16)]
    for seq in chains:
        router.place(seq, 0, 2)
        router.prefill_complete(seq.id)
    router.CAP = 16 * 80 * 128 // 2
    drops = []
    real = router._drop_edge
    router._drop_edge = lambda edge: (drops.append(len(edge.hashes)), real(edge))
    router.reset()  # trims to the budget
    kept = [_hit(router, seq.prompt_hash_chain, 0) // 128 for seq in chains]
    assert kept == [0] * 8 + [80] * 8
    # One pass per dropped history, as with whole-interval eviction: no
    # tail-shaving loop that visits a leaf many times.
    assert drops == [80] * 8
    assert router.indexed_tokens == router.CAP


def test_prefix_spread_trim_of_a_short_history_cuts_one_block_or_drops_it():
    router = _make_spread_mgr()._prefix_router
    four, one = _chain_seq(1, 4 * 128), _chain_seq(2, 128, first_block=9_000)
    for seq in (four, one):
        router.place(seq, 0, 2)
        router.prefill_complete(seq.id)
    router.CAP = 4 * 128  # one block over: the oldest, a 4-block leaf, loses 1
    router.reset()
    assert _hit(router, four.prompt_hash_chain, 0) == 3 * 128
    assert _hit(router, one.prompt_hash_chain, 0) == 128
    # The shortened leaf went to the back; the 1-block leaf is now the oldest and
    # one block over cannot be cut from it without emptying it: it goes whole.
    router.CAP = 3 * 128
    router.reset()
    assert _hit(router, one.prompt_hash_chain, 0) == 0
    assert _hit(router, four.prompt_hash_chain, 0) == 3 * 128
    router.CAP = 0
    router.reset()
    assert not router.index and router.indexed_tokens == 0


def test_prefix_spread_trim_never_cuts_an_interval_still_being_prefilled():
    router = _make_spread_mgr()._prefix_router
    history = _chain_seq(1, 50 * 128, first_block=1_000)
    router.place(history, 0, 2)
    router.prefill_complete(1)
    producing = [
        _chain_seq(2, 50 * 128, first_block=2_000),
        _chain_seq(3, 10 * 128, first_block=3_000),
    ]
    router.CAP = 80 * 128
    for seq in producing:
        router.charge(seq.id, router.place(seq, 0, 2).credit)
    # 110 blocks indexed against 80: only the finished history can pay, and 30
    # blocks is far more than an eighth of it, so it goes whole.
    assert _hit(router, history.prompt_hash_chain, 0) == 0
    assert [_hit(router, s.prompt_hash_chain, 0) for s in producing] == [
        50 * 128,
        10 * 128,
    ]
    assert router.indexed_tokens == 60 * 128  # the pinned intervals alone
    # Over budget with nothing finished left to shed: pinned edges stay whole.
    router.CAP = 0
    router.place(_chain_seq(4, 128, first_block=4_000), 1, 2)
    assert [_hit(router, s.prompt_hash_chain, 0) for s in producing] == [
        50 * 128,
        10 * 128,
    ]
    for seq in producing:
        router.release(seq.id)
    router.reset()
    assert not router.index and router.indexed_tokens == 0


def test_prefix_spread_merge_waits_for_another_ranks_provisional_claim():
    """Rank 1 is still computing two intervals (one producer) while rank 0
    confirms the same two. Their holders then read alike -- rank 0 confirmed,
    rank 1 naming the same producer -- but rank 1's claims are provisional and
    keyed by interval, so the intervals must stay apart until rank 1 finishes
    or gives up."""
    router = _make_spread_mgr()._prefix_router
    first, producer, follower = (
        _chain_seq(1, 64 * 128),
        _chain_seq(2, 96 * 128),
        _chain_seq(3, 96 * 128),
    )
    for seq, rank in ((first, 0), (producer, 1), (follower, 0)):
        router.charge(seq.id, router.place(seq, rank, 2).credit)
    assert len(router.index) == 2
    router.prefill_complete(3)  # rank 0 confirms both intervals
    assert len(router.index) == 2
    assert _rank_hits(router, follower.prompt_hash_chain, 2) == ({0: 96 * 128}, 0)
    # Rank 1 gives up: its claims go, rank 0's confirmed history stays intact.
    router.release(2)
    assert _rank_hits(router, follower.prompt_hash_chain, 2) == ({0: 96 * 128}, 0)
    router.release(1)
    router.release(3)
    assert not router.pending and not router._produced and not router._in_flight


def test_prefix_spread_forked_prefix_is_not_merged_into_either_branch():
    router = _make_spread_mgr()._prefix_router
    trunk, left, right = (
        _chain_seq(1, 4096),
        _chain_seq(2, 8192),
        _chain_seq(3, 8192, first_block=0),
    )
    # `right` shares the trunk but then runs on different blocks.
    right.prompt_hash_chain.hashes[32:] = type(right.prompt_hash_chain.hashes)(
        "Q", range(70_000, 70_032)
    )
    for seq in (trunk, left, right):
        router.charge(seq.id, router.place(seq, 0, 2).credit)
        router.prefill_complete(seq.id)
    assert len(router.index) == 3  # the trunk and one edge per branch
    for seq in (left, right):
        assert _rank_hits(router, seq.prompt_hash_chain, 2) == ({0: 8192}, 0)
    assert _rank_hits(router, trunk.prompt_hash_chain, 2) == ({0: 4096}, 0)


def test_share_cache_explicit_rank_records_completed_prefix():
    from atom.kv_transfer.offload.tier import OffloadTierProfile
    from atom.model_engine.dp_routing.policies import ShareCachePolicy
    from atom.model_engine.dp_routing.share_cache import ShareCacheRouter

    router = ShareCacheRouter(OffloadTierProfile(True, 0, 256, True))
    policy = ShareCachePolicy(
        router, lambda: [0, 0], lambda: [0, 0], lambda r: 0, lambda: 0
    )
    first = _chain_seq(1, 768)
    route = policy.select(first, 0)
    policy.charge(first, route.credit, route.rank)
    policy.prefill_complete(first.id)
    route = policy.select(_chain_seq(2, 768), 0)
    assert route.rank == 0 and route.credit == 768
    assert route.decision == "explicit_total"


def test_store_floor_profile_matches_admission_without_double_credit():
    from types import SimpleNamespace

    from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
    from atom.kv_transfer.offload.tier import OffloadTierProfile

    config = with_min_load(
        SimpleNamespace(
            kv_transfer_config={
                "kv_connector": "mooncake_store",
                "kv_role": "offload",
                "kv_connector_extra_config": {"mooncake_store.chunk_tokens": 256},
            }
        )
    )
    tier = KVConnectorFactory.offload_tier(config)
    assert tier.lowers_hbm_hit_to_chunk
    tier = OffloadTierProfile(True, 512, 256, tier.lowers_hbm_hit_to_chunk)
    loaded = tier.loadable_tokens(384, 768, 1024)
    assert loaded == 512
    assert tier.credited_tokens(384, loaded) == 768
    # Other connectors still hand off at the next chunk boundary.
    ceil_tier = OffloadTierProfile(True, 512, 256)
    assert ceil_tier.loadable_tokens(384, 768, 1024) == 0
    assert ceil_tier.credited_tokens(384, 0) == 384


def test_late_reuse_miss_splits_a_merged_placement_credit_boundary():
    from atom.kv_transfer.offload.tier import OffloadTierProfile
    from atom.model_engine.dp_routing.share_cache import ShareCacheRouter

    router = ShareCacheRouter(OffloadTierProfile(True, 0, 1))
    a, b, c = (_chain_seq(11, 1280), _chain_seq(12, 1408), _chain_seq(13, 1408))
    for item in (a,):
        route = router.place(item, 0, 2)
        router.charge(item.id, route.credit)
        router.prefill_complete(item.id)
    route = router.place(b, 0, 2)
    assert route.credit == 1280
    router.charge(b.id, route.credit)
    route = router.place(c, 0, 2)
    router.charge(c.id, route.credit)
    router.prefill_complete(c.id)
    assert router.note_reuse(b.id, 128)
    assert _tier_hit(router, b.prompt_hash_chain) <= 256


def test_share_cache_completed_hit_is_not_a_producing_source():
    from atom.kv_transfer.offload.tier import OffloadTierProfile
    from atom.model_engine.dp_routing.share_cache import ShareCacheRouter

    router = ShareCacheRouter(OffloadTierProfile(True, 128, 256, True))
    first = _chain_seq(21, 768)
    route = router.select(first, [0, 0], [0, 0], None, None)
    router.charge(first.id, route.credit)
    producing = router.select(_chain_seq(22, 768), [0, 0], [0, 0], None, None)
    assert producing.decision == "share_cache_source_rank_total"
    router.prefill_complete(first.id)
    completed = router.select(_chain_seq(23, 768), [0, 0], [0, 0], None, None)
    assert completed.credit > 0
    assert completed.decision == "share_cache_hit_total"


# ── Prefix-spread index counters (trim / evict) ────────────────────

_NO_BUDGET_COUNTERS = (
    "over_budget_total",
    "tail_trim_total",
    "tail_trim_tokens_total",
    "leaf_evict_total",
    "leaf_evict_tokens_total",
    "trim_blocked_total",
)


def test_prefix_spread_index_counters_are_zero_until_something_happens():
    router = _make_spread_mgr()._prefix_router
    fresh = router.index_counters()
    assert set(fresh) == {*_NO_BUDGET_COUNTERS, "indexed_tokens"}
    assert all(fresh[name] == 0 for name in _NO_BUDGET_COUNTERS)
    assert fresh["indexed_tokens"] == 0
    # Placements, completions and releases under the production budget never
    # reach the budget path.
    for sid in range(1, 6):
        seq = _chain_seq(sid, 20 * 128, first_block=sid * 100)
        router.charge(sid, router.place(seq, sid % 2, 2).credit)
        router.prefill_complete(sid)
        router.release(sid)
    quiet = router.index_counters()
    assert all(quiet[name] == 0 for name in _NO_BUDGET_COUNTERS)
    assert quiet["indexed_tokens"] == 5 * 20 * 128


def test_prefix_spread_tail_trim_counts_events_and_tokens():
    router = _make_spread_mgr()._prefix_router
    for rank, seq_id in ((0, 1), (1, 2)):
        router.place(_chain_seq(seq_id, 100 * 128), rank, 2)
        router.prefill_complete(seq_id)
    router.CAP = 100 * 128
    router.charge(
        3, router.place(_chain_seq(3, 10 * 128, first_block=5_000), 0, 2).credit
    )
    got = router.index_counters()
    # 10 blocks over, from a 100-block leaf (<= 1/8): one tail trim, no eviction.
    assert got["tail_trim_total"] == 1
    assert got["tail_trim_tokens_total"] == 10 * 128
    assert got["over_budget_total"] == 1 and got["trim_blocked_total"] == 0
    assert got["leaf_evict_total"] == got["leaf_evict_tokens_total"] == 0
    assert got["indexed_tokens"] == router.CAP


def test_prefix_spread_leaf_evict_counts_events_and_tokens():
    router = _make_spread_mgr()._prefix_router
    for seq_id, blocks in ((1, 4), (2, 1)):
        router.place(_chain_seq(seq_id, blocks * 128, first_block=seq_id * 1_000), 0, 2)
        router.prefill_complete(seq_id)
    router.CAP = 4 * 128  # one block over: the oldest, 4 blocks, loses 1 (tail)
    router.reset()
    mid = router.index_counters()
    assert (mid["tail_trim_total"], mid["tail_trim_tokens_total"]) == (1, 128)
    assert mid["leaf_evict_total"] == 0
    router.CAP = 3 * 128  # the 1-block leaf is oldest now and goes whole
    router.reset()
    mid = router.index_counters()
    assert (mid["leaf_evict_total"], mid["leaf_evict_tokens_total"]) == (1, 128)
    assert mid["tail_trim_total"] == 1
    router.CAP = 0  # the 3-block leaf goes whole, with the blocks it holds now
    router.reset()
    end = router.index_counters()
    assert (end["leaf_evict_total"], end["leaf_evict_tokens_total"]) == (2, 4 * 128)
    assert end["tail_trim_tokens_total"] == 128
    assert end["indexed_tokens"] == 0
    assert end["trim_blocked_total"] == 0  # nothing was pinned: never "blocked"


def test_prefix_spread_dropping_released_empty_edges_is_not_counted_as_eviction():
    router = _make_spread_mgr()._prefix_router
    for seq_id in (1, 2):
        seq = _chain_seq(seq_id, 10 * 128, first_block=seq_id * 1_000)
        router.charge(seq_id, router.place(seq, 0, 2).credit)
    router.release(1)  # unfinished prefill released: its edge empties and goes
    router.reset()  # the other one's pending claim is dropped: same
    got = router.index_counters()
    assert len(router.index) == 0 and got["indexed_tokens"] == 0
    assert got["leaf_evict_total"] == got["tail_trim_total"] == 0
    assert got["over_budget_total"] == got["trim_blocked_total"] == 0
    assert got["leaf_evict_tokens_total"] == got["tail_trim_tokens_total"] == 0


def test_prefix_spread_trim_token_counters_use_the_chains_hash_block_size():
    router = _make_spread_mgr()._prefix_router
    for seq_id, blocks in ((1, 100), (2, 4)):
        seq = _chain_seq(seq_id, blocks * 16, first_block=seq_id * 1_000, hbs=16)
        router.place(seq, 0, 2)
        router.prefill_complete(seq_id)
    router.CAP = 98 * 16  # 6 blocks over: 6 <= 100 / 8 -> one tail trim of 6 blocks
    router.reset()
    got = router.index_counters()
    assert got["tail_trim_total"] == 1
    assert got["tail_trim_tokens_total"] == 6 * 16
    router.CAP = 0  # both leaves go whole: 94 and 4 blocks
    router.reset()
    got = router.index_counters()
    assert got["leaf_evict_total"] == 2
    assert got["leaf_evict_tokens_total"] == 98 * 16
    assert got["trim_blocked_total"] == 0


def test_prefix_spread_trim_blocked_counts_over_budget_with_only_pending_edges():
    router = _make_spread_mgr()._prefix_router
    producing = _chain_seq(1, 10 * 128)
    router.CAP = 5 * 128
    router.charge(1, router.place(producing, 0, 2).credit)
    got = router.index_counters()
    assert got["over_budget_total"] >= 1
    assert got["trim_blocked_total"] == got["over_budget_total"]
    assert got["tail_trim_total"] == got["leaf_evict_total"] == 0
    router.prefill_complete(1)  # finished history can now pay: 5 of 10 blocks over
    got = router.index_counters()
    assert (got["leaf_evict_total"], got["leaf_evict_tokens_total"]) == (1, 10 * 128)
    assert got["tail_trim_total"] == 0 and got["indexed_tokens"] == 0


def test_prefix_spread_trim_blocked_counts_finished_ancestors_of_a_prefilling_leaf():
    router = _make_spread_mgr()._prefix_router
    router.place(_chain_seq(1, 10 * 128), 0, 2)
    router.prefill_complete(1)
    router.CAP = 3 * 128
    # Shares 6 blocks with seq 1 and diverges: the finished 6-block edge gains a
    # child that is still prefilling, so it is not evictable although it is done.
    follower = _chain_seq(2, 10 * 128)
    follower.prompt_hash_chain.hashes[6:] = type(follower.prompt_hash_chain.hashes)(
        "Q", range(50_000, 50_004)
    )
    router.charge(2, router.place(follower, 0, 2).credit)
    got = router.index_counters()
    assert got["leaf_evict_total"] == 1  # seq 1's finished 4-block tail went
    assert got["indexed_tokens"] > router.CAP
    assert got["trim_blocked_total"] >= 1
    finished = [e for e, holders in router.index.items() if e.children]
    assert finished and all(
        not any((e, r) in router.pending for r in router.index[e]) for e in finished
    )
    before = got["trim_blocked_total"]
    router.prefill_complete(2)  # nothing pinned any more: the budget can be met
    after = router.index_counters()
    assert after["indexed_tokens"] <= router.CAP
    assert after["trim_blocked_total"] == before


def test_prefix_spread_index_counters_are_exported_in_router_statistics():
    mgr = _make_spread_mgr()
    router = mgr._prefix_router
    router.CAP = 4 * 128
    for seq_id, blocks in ((1, 4), (2, 1)):
        router.place(_chain_seq(seq_id, blocks * 128, first_block=seq_id * 1_000), 0, 2)
        router.prefill_complete(seq_id)
    router.reset()
    snapshot = mgr.get_dp_router_statistics()
    assert snapshot["prefix_index"] == router.index_counters()
    assert snapshot["prefix_index"]["tail_trim_total"] == 1
    # Without the prefix router the section is absent.
    assert "prefix_index" not in _make_mgr(2).get_dp_router_statistics()


def test_a_pool_sharing_margin_lets_sessions_move():
    """A connector whose ranks share their pools sets the margin; the session
    policy then watches each rank's requests (`SessionPolicy.rank_reqs`)."""
    plain = _make_mgr(4, session_affinity=True)
    assert plain._get_dp_policy().rank_reqs is None
    shared = _make_mgr(4, session_affinity=True)
    shared._prefix_credit = PrefixCredit(move=_moves())
    policy = shared._get_dp_policy()
    assert policy.margin == 0.25
    assert policy.rank_reqs() is shared._rank_reqs


def _session_on_rank(mgr, session, reqs):
    """Pin `session` to a rank, then set every rank's request count."""
    (owner,) = _route(mgr, [_FakeSeq(f"{session}-0", dp_session_id=session)])
    mgr._rank_reqs = list(reqs(owner))
    return owner


def test_a_crowded_rank_moves_its_session_to_the_emptiest_over_a_shared_pool():
    mgr = _make_mgr(4, session_affinity=True)
    mgr._prefix_credit = PrefixCredit(move=_moves())
    owner = _session_on_rank(
        mgr,
        "s",
        lambda o: [12 if r == o else (0 if r == (o + 1) % 4 else 4) for r in range(4)],
    )
    emptiest = (owner + 1) % 4
    (rank,) = _route(mgr, [_FakeSeq("s-1", dp_session_id="s")])
    assert rank == emptiest
    assert mgr._dp_route_counters["affinity_spill_total"] == 1
    # The session now lives there.
    mgr._rank_reqs = [5, 5, 5, 5]
    assert _route(mgr, [_FakeSeq("s-2", dp_session_id="s")]) == [emptiest]


# A Store tier: 512-token load floor, 256-token chunks.
_MOVE_STORE = OffloadTierProfile(
    loads=True,
    min_load_tokens=512,
    load_chunk_tokens=256,
    lowers_hbm_hit_to_chunk=True,
)


@pytest.mark.parametrize(
    "tier, history, prompt, charged",
    [
        # A pool copied between ranks: routing credits the whole history.
        (None, 256, 300, 44),
        # An offload tier loads only past its floor (512) in whole chunks (256).
        ("store", 256, 300, 300),
        ("store", 1000, 1100, 1100 - 768),
        # A compacted context with no hash chains to show what of the
        # history survived: none of it is credited.
        ("store", 2000, 1000, 1000),
        (None, 2000, 1000, 1000),
        # The same prompt again: the tier serves it less one token (767),
        # floored to a chunk.
        ("store", 768, 768, 256),
    ],
)
def test_a_moved_session_is_charged_the_prefill_its_new_rank_runs(
    tier, history, prompt, charged
):
    mgr = _make_mgr(4, session_affinity=True)
    mgr._prefix_credit = PrefixCredit(move=_moves())
    if tier:
        # As `KVConnectorFactory.pool_sharing` reads it for a Store that set
        # the margin.
        mgr._prefix_credit = PrefixCredit(move=_moves(_MOVE_STORE))
    (owner,) = _route(mgr, [_FakeSeq("s-0", history, dp_session_id="s")])
    emptiest = (owner + 1) % 4
    mgr._rank_reqs = [
        12 if r == owner else (0 if r == emptiest else 4) for r in range(4)
    ]
    queued = mgr._rank_tokens[emptiest]
    assert _route(mgr, [_FakeSeq("s-1", prompt, dp_session_id="s")]) == [emptiest]
    assert mgr._rank_tokens[emptiest] - queued == charged


@pytest.mark.parametrize(
    "tier, history, prompt, rewritten, charged",
    [
        # Compacted, keeping the old prompt's start: 896 tokens (7 blocks of
        # 128) match, of which the Store loads 768 (3 chunks of 256).
        ("store", 2000, 1000, False, 1000 - 768),
        # Compacted, its first block rewritten: no chunk matches.
        ("store", 2000, 1000, True, 1000),
        # Grown, but its start rewritten: none of the history is reused.
        ("store", 1000, 1100, True, 1100),
        ("store", 1000, 1100, False, 1100 - 768),
        # A copied pool is credited the matching blocks, no chunk or floor.
        (None, 2000, 1000, False, 1000 - 896),
        (None, 2000, 1000, True, 1000),
    ],
)
def test_a_moved_session_is_credited_the_history_its_prompt_still_starts_with(
    tier, history, prompt, rewritten, charged
):
    mgr = _make_mgr(4, session_affinity=True)
    mgr._prefix_credit = PrefixCredit(move=_moves())
    if tier:
        mgr._prefix_credit = PrefixCredit(move=_moves(_MOVE_STORE))
    (owner,) = _route(mgr, [_chain_seq("s-0", history, session="s")])
    emptiest = (owner + 1) % 4
    mgr._rank_reqs = [
        12 if r == owner else (0 if r == emptiest else 4) for r in range(4)
    ]
    queued = mgr._rank_tokens[emptiest]
    turn = _chain_seq("s-1", prompt, first_block=10**6 if rewritten else 0, session="s")
    assert _route(mgr, [turn]) == [emptiest]
    assert mgr._rank_tokens[emptiest] - queued == charged


@pytest.mark.parametrize("margin", [None, 0.25])
@pytest.mark.parametrize(
    "chained, rewritten, prompt, charged",
    [
        # Grown on its owner: only the growth, as by length.
        (True, False, 2500, 500),
        (False, False, 2500, 500),
        # Compacted, keeping the start: 896 tokens (7 blocks) still cached.
        (True, False, 1000, 1000 - 896),
        # Compacted, its first block rewritten: nothing is reused.
        (True, True, 1000, 1000),
        # Compacted with no chain to show what survived: charged in full.
        (False, False, 1000, 1000),
        # Grown, its start rewritten: nothing is reused.
        (True, True, 2500, 2500),
    ],
)
def test_a_session_on_its_owner_is_credited_the_history_it_reuses(
    margin, chained, rewritten, prompt, charged
):
    """With or without a margin, a later turn that stays on its owner is
    credited the part of the previous prompt it still starts with."""
    mgr = _make_mgr(4, session_affinity=True)
    if margin is not None:
        mgr._prefix_credit = PrefixCredit(move=_moves())

    def turn(seq_id, tokens, first_block=0):
        if chained:
            return _chain_seq(seq_id, tokens, first_block=first_block, session="s")
        return _FakeSeq(seq_id, tokens, dp_session_id="s")

    (owner,) = _route(mgr, [turn("s-0", 2000)])
    queued = mgr._rank_tokens[owner]
    later = turn("s-1", prompt, first_block=10**6 if rewritten else 0)
    assert _route(mgr, [later]) == [owner]
    assert mgr._dp_route_counters["affinity_owner_hit_total"] == 1
    assert mgr._rank_tokens[owner] - queued == charged


@pytest.mark.parametrize("rewritten, charged", [(False, 1000 - 896), (True, 1000)])
def test_a_session_pinned_to_its_owner_is_credited_the_history_it_reuses(
    rewritten, charged
):
    """An explicit rank that is the session's owner reuses its history the
    same way as an owner hit."""
    mgr = _make_mgr(4, session_affinity=True)
    first = _chain_seq("s-0", 2000, session="s")
    first.data_parallel_rank = 1
    assert _route(mgr, [first]) == [1]
    queued = mgr._rank_tokens[1]
    later = _chain_seq("s-1", 1000, first_block=10**6 if rewritten else 0, session="s")
    later.data_parallel_rank = 1
    assert _route(mgr, [later]) == [1]
    assert mgr._rank_tokens[1] - queued == charged


def test_session_chains_stay_within_their_budget(monkeypatch):
    """The sessions' kept chains are bounded; the oldest session's goes
    first, and a session without one is credited as if it had no chain."""
    from atom.model_engine.dp_routing.policies import SessionPolicy

    entry = SessionPolicy.CHAIN_ENTRY_COST
    monkeypatch.setattr(SessionPolicy, "CHAIN_BUDGET", 2 * (8 + entry))
    mgr = _make_mgr(4, session_affinity=True)
    mgr._prefix_credit = PrefixCredit(move=_moves())
    for session in ("a", "b", "c"):
        _route(mgr, [_chain_seq(f"{session}-0", 8 * 128, session=session)])
    policy = mgr._get_dp_policy()
    assert list(policy.chains) == ["b", "c"]
    assert policy.chain_cost == 2 * (8 + entry)
    _route(mgr, [_chain_seq("b-1", 4 * 128, session="b")])
    assert list(policy.chains) == ["c", "b"]
    assert policy.chain_cost == 8 + 4 + 2 * entry
    mgr.reset_dp_router()
    assert not policy.chains and policy.chain_cost == 0


def test_the_chain_budget_counts_each_kept_chain(monkeypatch):
    """A short chain costs mostly the objects that keep it: many one-block
    sessions stay within the budget too."""
    from atom.model_engine.dp_routing.policies import SessionPolicy

    entry = SessionPolicy.CHAIN_ENTRY_COST
    monkeypatch.setattr(SessionPolicy, "CHAIN_BUDGET", 10 * (1 + entry))
    mgr = _make_mgr(4, session_affinity=True)
    for i in range(50):
        _route(mgr, [_hashed_seq(f"{i}-0", 128, session=f"one-{i}")])
    policy = mgr._get_dp_policy()
    assert list(policy.chains) == [f"one-{i}" for i in range(40, 50)]


def test_an_empty_chain_is_not_kept():
    """A prompt under one hash block has a chain of no hashes: nothing to
    match a later turn with."""
    mgr = _make_mgr(4, session_affinity=True)
    for i in range(50):
        _route(mgr, [_hashed_seq(f"{i}-0", 100, session=f"short-{i}")])
    policy = mgr._get_dp_policy()
    assert not policy.chains and policy.chain_cost == 0
    # It also replaces the session's longer chain.
    _route(mgr, [_hashed_seq("s-0", 1024, session="s")])
    assert list(policy.chains) == ["s"]
    _route(mgr, [_hashed_seq("s-1", 100, session="s")])
    assert not policy.chains and policy.chain_cost == 0


@pytest.mark.parametrize(
    "history, old_seed, seed, charged",
    [
        (1024, 7, 7, 1152 - 1024),
        (1024, 7, 8, 1152),
        # An image added to, or dropped from, a text session.
        (1024, -1, 8, 1152),
        (1024, 7, -1, 1152),
        # Under one hash block: no chain is kept, the seed still is.
        (100, 7, 7, 1152 - 100),
        (100, 7, 8, 1152),
    ],
)
@pytest.mark.parametrize("chain_kept", [True, False])
@pytest.mark.parametrize("moved", [False, True])
def test_a_session_whose_media_changed_is_credited_no_history(
    monkeypatch, moved, chain_kept, history, old_seed, seed, charged
):
    """Another image keeps the placeholder tokens but changes the cache seed,
    which every block hash covers: the old blocks cannot be reused, on the
    owner or on the rank the session moves to, whether or not the budget still
    keeps the old chain."""
    from atom.model_engine.dp_routing.policies import SessionPolicy

    if not chain_kept:
        monkeypatch.setattr(SessionPolicy, "CHAIN_BUDGET", 0)
    mgr = _make_mgr(4, session_affinity=True)
    mgr._prefix_credit = PrefixCredit(move=_moves())
    (owner,) = _route(mgr, [_hashed_seq("s-0", history, old_seed, session="s")])
    rank = owner
    if moved:
        rank = (owner + 1) % 4
        mgr._rank_reqs = [
            12 if r == owner else (0 if r == rank else 4) for r in range(4)
        ]
    queued = mgr._rank_tokens[rank]
    assert _route(mgr, [_hashed_seq("s-1", 1152, seed, session="s")]) == [rank]
    assert mgr._rank_tokens[rank] - queued == charged


def test_the_kept_media_history_is_bounded(monkeypatch):
    """Sessions with media that never return must not pile up. The oldest one
    past the bound loses its history, not its owner: returning as text it is
    not credited the media prompt."""
    from atom.model_engine.dp_routing.policies import SessionPolicy

    monkeypatch.setattr(SessionPolicy, "MAX_MEDIA_SESSIONS", 8)
    mgr = _make_mgr(4, session_affinity=True)
    owners = [
        _route(mgr, [_hashed_seq(f"{i}-0", 1024, 7, session=f"m-{i}")])[0]
        for i in range(50)
    ]
    policy = mgr._get_dp_policy()
    kept = [f"m-{i}" for i in range(42, 50)]
    assert list(policy.seeds) == list(policy.chains) == list(policy.prompts) == kept
    assert len(policy.owners) == 50

    def charged(i, cache_seed):
        queued = mgr._rank_tokens[owners[i]]
        turn = _hashed_seq(f"{i}-1", 1152, cache_seed, session=f"m-{i}")
        assert _route(mgr, [turn]) == [owners[i]]
        return mgr._rank_tokens[owners[i]] - queued

    assert charged(42, 7) == 1152 - 1024  # kept, and now the newest
    assert charged(0, -1) == 1152  # evicted, back as text
    assert charged(1, 7) == 1152  # evicted, the same media again
    # The least recently charged went for it: m-43, not m-42.
    assert list(policy.seeds) == kept[2:] + ["m-42", "m-1"]


def test_a_session_that_dropped_its_media_is_credited_again():
    """The first text turn after an image reuses nothing; the next one reuses
    that text turn."""
    mgr = _make_mgr(4, session_affinity=True)
    (owner,) = _route(mgr, [_hashed_seq("s-0", 1024, 7, session="s")])
    for i, charged in enumerate((1152, 128), start=1):
        queued = mgr._rank_tokens[owner]
        turn = _hashed_seq(f"s-{i}", 1024 + 128 * i, session="s")
        assert _route(mgr, [turn]) == [owner]
        assert mgr._rank_tokens[owner] - queued == charged


def test_chain_overlap_needs_chains_hashed_alike():
    from atom.model_engine.prefix_hash import chain_overlap_tokens

    a = _chain_seq(1, 1024).prompt_hash_chain
    assert chain_overlap_tokens(a, _chain_seq(2, 512).prompt_hash_chain) == 512
    assert chain_overlap_tokens(a, None) is None
    coarser = _chain_seq(3, 1024, hbs=64).prompt_hash_chain
    assert chain_overlap_tokens(a, coarser) is None


def test_a_session_stays_while_its_rank_is_within_the_margin():
    mgr = _make_mgr(4, session_affinity=True)
    mgr._prefix_credit = PrefixCredit(move=_moves())
    # Over the mean, but by less than the margin.
    owner = _session_on_rank(mgr, "s", lambda o: [6 if r == o else 5 for r in range(4)])
    assert _route(mgr, [_FakeSeq("s-1", dp_session_id="s")]) == [owner]
    assert mgr._dp_route_counters["affinity_spill_total"] == 0


def test_a_session_stays_when_no_rank_is_much_emptier():
    mgr = _make_mgr(4, session_affinity=True)
    mgr._prefix_credit = PrefixCredit(move=_moves())
    # The owner is past the margin, but no rank is that far below the mean.
    owner = _session_on_rank(
        mgr, "s", lambda o: [20 if r == o else 10 for r in range(4)]
    )
    assert _route(mgr, [_FakeSeq("s-1", dp_session_id="s")]) == [owner]


def test_without_a_shared_pool_a_crowded_session_stays():
    mgr = _make_mgr(4, session_affinity=True)
    owner = _session_on_rank(
        mgr, "s", lambda o: [40 if r == o else 0 for r in range(4)]
    )
    assert _route(mgr, [_FakeSeq("s-1", dp_session_id="s")]) == [owner]
    assert mgr._dp_route_counters["affinity_spill_total"] == 0
