# SPDX-License-Identifier: MIT
"""Decode-side DP rank balance for P/D (CPU): a P/D consumer places sessions by
its ranks' attention load (requests + context) and moves a session to the
lightest rank past a load margin; every other engine keeps strict affinity."""

from threading import Lock
from types import SimpleNamespace

import pytest

from atom.model_engine import dp_balance as db
from atom.model_engine import engine_core_mgr as mgr_mod
from atom.model_engine.dp_balance import DpRankBalance
from atom.model_engine.engine_core_mgr import CoreManager

CTX = db.CTX_TOKENS_PER_REQUEST


class _Seq:
    def __init__(self, seq_id, prompt_tokens, session=None):
        self.id = seq_id
        self.num_prompt_tokens = prompt_tokens
        self.dp_session_id = session
        self.dp_parent_session_id = None


def _mgr(n, balance=True):
    mgr = CoreManager.__new__(CoreManager)
    mgr.label = "test"
    mgr.local_engine_count = n
    mgr._dp_lb_strategy = "least_requests"
    mgr._dp_lb_req_equiv = 512
    mgr._dp_session_affinity_enabled = True
    mgr._dp_session_owners = {}
    mgr._dp_session_prompt_tokens = {}
    mgr._dp_route_counters = {
        "affinity_new_total": 0,
        "affinity_owner_hit_total": 0,
        "affinity_spill_total": 0,
        "affinity_moved_total": 0,
        "affinity_parent_ignored_total": 0,
        "explicit_total": 0,
        "load_balanced_total": 0,
    }
    mgr._rank_routed_total = [0] * n
    mgr._rank_rotation_cursor = 0
    mgr._rank_reqs = [0] * n
    mgr._rank_tokens = [0] * n
    mgr._seq_load = {}
    mgr._lb_lock = Lock()
    mgr._dp_balance = DpRankBalance(n) if balance else None
    return mgr


def _route(mgr, seq):
    with mgr._lb_lock:
        rank = mgr._select_dp_rank_for_seq_locked(seq, None).rank
        mgr._charge_seq_load_locked(seq, rank)
    return rank


@pytest.fixture
def clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(mgr_mod.time, "monotonic", lambda: now[0])
    return now


# --- the balance itself


def test_load_is_requests_plus_context_in_request_units():
    b = DpRankBalance(2)
    b.charge(1, 0, CTX)  # one request at the crossover context: 2 units
    b.charge(2, 1, CTX // 2)
    assert b.load([1, 1], 0) == 2.0 and b.load([1, 1], 1) == 1.5
    assert b.lightest([1, 1]) == 1


def test_charge_and_release_once():
    b = DpRankBalance(2)
    b.charge(7, 1, 1000)
    b.charge(7, 1, 1000)
    assert b.ctx == [0, 1000]
    b.release(7)
    b.release(7)
    assert b.ctx == [0, 0]


def test_move_needs_the_margin_and_respects_the_cooldown():
    b = DpRankBalance(2)
    m = int(db.MOVE_MARGIN)
    reqs = [2 + m + 1, 2]  # gap margin + 1: past it
    assert b.should_move(reqs, 0, 1, "s", now=10.0)
    assert not b.should_move([2 + m, 2], 0, 1, "s", now=10.0)  # gap = margin: stays
    assert not b.should_move(reqs, 0, 0, "s", now=10.0)  # already the lightest
    b.note_move("s", 10.0)
    assert not b.should_move(reqs, 0, 1, "s", now=10.0 + db.MOVE_COOLDOWN_S - 1)
    assert b.should_move(reqs, 0, 1, "s", now=10.0 + db.MOVE_COOLDOWN_S)


@pytest.mark.parametrize(
    "kv, n, expect",
    [
        ({"kv_connector": "moriio", "kv_role": "kv_consumer"}, 4, True),
        ({"kv_connector": "moriio", "kv_role": "kv_consumer"}, 1, False),
        ({"kv_connector": "moriio", "kv_role": "kv_producer"}, 4, False),
        # an offload tier's consumer role prefills locally: strict
        ({"kv_connector": "lmcache_offload", "kv_role": "kv_consumer"}, 4, False),
        (None, 4, False),
    ],
)
def test_only_a_pd_consumer_balances(kv, n, expect):
    got = db.for_engine(SimpleNamespace(kv_transfer_config=kv), n)
    assert (got is not None) is expect
    if expect:
        assert got.num_ranks == n


# --- CoreManager's placement on a P/D consumer


def test_new_session_goes_to_the_least_attention_load(clock):
    mgr = _mgr(2)
    _route(mgr, _Seq(1, 2 * CTX, "a"))  # rank 0 or 1: empty group
    first = mgr._dp_session_owners["a"]
    other = 1 - first
    _route(mgr, _Seq(2, 1_000, "b"))
    _route(mgr, _Seq(3, 1_000, "c"))
    # one long request (1 + 2 CTX / CTX = 3) outweighs two short ones (~2)
    assert mgr._dp_session_owners["b"] == other
    assert mgr._dp_session_owners["c"] == other


def test_a_session_stays_within_the_margin(clock):
    mgr = _mgr(2)
    _route(mgr, _Seq(1, 1_000, "a"))
    owner = mgr._dp_session_owners["a"]
    mgr._release_load(1)
    _route(mgr, _Seq(2, 1_000, "x"))  # lands on the other rank
    assert _route(mgr, _Seq(3, 1_000, "a")) == owner
    assert mgr._dp_route_counters["affinity_moved_total"] == 0
    assert mgr._dp_route_counters["affinity_owner_hit_total"] == 1


def test_a_session_moves_past_the_margin_and_is_charged_whole(clock):
    mgr = _mgr(2)
    _route(mgr, _Seq(1, 50_000, "a"))
    owner = mgr._dp_session_owners["a"]
    mgr._release_load(1)
    # three more sessions pile up on the owner (explicit placement)
    with mgr._lb_lock:
        for i, s in enumerate(("p", "q", "r")):
            seq = _Seq(10 + i, 1_000, s)
            rank = mgr._select_dp_rank_for_seq_locked(seq, owner).rank
            mgr._charge_seq_load_locked(seq, rank)
    # owner ~3 request units vs 0 -> past the margin
    rank = _route(mgr, _Seq(2, 60_000, "a"))
    assert rank == 1 - owner
    assert mgr._dp_session_owners["a"] == rank
    assert mgr._dp_route_counters["affinity_moved_total"] == 1
    assert mgr._dp_route_counters["affinity_spill_total"] == 0
    # the new rank holds none of the prefix: the whole prompt is prefill debt
    assert mgr._seq_load[2] == (rank, 1, 60_000)
    assert mgr._dp_balance.ctx[rank] == 60_000
    stats = mgr.get_dp_router_statistics()
    assert stats["inflight_context_tokens_per_rank"][rank] == 60_000


def test_a_moved_session_does_not_move_back_within_the_cooldown(clock):
    mgr = _mgr(2)
    _route(mgr, _Seq(1, 1_000, "a"))
    owner = mgr._dp_session_owners["a"]
    mgr._release_load(1)
    with mgr._lb_lock:
        for i in range(3):
            seq = _Seq(10 + i, 1_000, f"p{i}")
            mgr._charge_seq_load_locked(
                seq, mgr._select_dp_rank_for_seq_locked(seq, owner).rank
            )
    moved = _route(mgr, _Seq(2, 1_000, "a"))
    assert moved != owner
    mgr._release_load(2)
    for i in range(3):
        mgr._release_load(10 + i)
    with mgr._lb_lock:
        for i in range(3):
            seq = _Seq(20 + i, 1_000, f"q{i}")
            mgr._charge_seq_load_locked(
                seq, mgr._select_dp_rank_for_seq_locked(seq, moved).rank
            )
    clock[0] += db.MOVE_COOLDOWN_S - 1
    assert _route(mgr, _Seq(3, 1_000, "a")) == moved  # cooling down
    mgr._release_load(3)
    clock[0] += 1
    assert _route(mgr, _Seq(4, 1_000, "a")) == owner  # may move again
    assert mgr._dp_route_counters["affinity_moved_total"] == 2


def test_release_drops_the_context_charge(clock):
    mgr = _mgr(2)
    rank = _route(mgr, _Seq(1, 40_000, "a"))
    assert mgr._dp_balance.ctx[rank] == 40_000
    mgr._release_load(1)
    assert mgr._dp_balance.ctx == [0, 0] and mgr._rank_reqs == [0, 0]


def test_without_a_balance_sessions_stay_strict(clock):
    mgr = _mgr(2, balance=False)
    _route(mgr, _Seq(1, 1_000, "a"))
    owner = mgr._dp_session_owners["a"]
    with mgr._lb_lock:
        for i in range(5):
            seq = _Seq(10 + i, 1_000, f"p{i}")
            mgr._charge_seq_load_locked(
                seq, mgr._select_dp_rank_for_seq_locked(seq, owner).rank
            )
    assert _route(mgr, _Seq(2, 1_000, "a")) == owner
    assert "inflight_context_tokens_per_rank" not in mgr.get_dp_router_statistics()


def test_reset_clears_the_balance(clock):
    mgr = _mgr(2)
    mgr._bp_pending = None
    _route(mgr, _Seq(1, 5_000, "a"))
    mgr.reset_dp_router()
    assert mgr._dp_balance.ctx == [0, 0] and not mgr._dp_balance.charged


def test_the_exporter_publishes_moves_and_context():
    exporter_mod = pytest.importorskip("atom.metrics.exporter", exc_type=ImportError)
    snapshot = {
        "enabled": True,
        "dp_router": {
            "affinity_moved_total": 7,
            "inflight_context_tokens_per_rank": [100, 200],
        },
    }
    collector = exporter_mod._AtomMetricsCollector(
        SimpleNamespace(
            read=lambda: (snapshot, 0, 0.0),
            stream_silence=lambda: 0.0,
            other_processes_gc=lambda: None,
        )
    )
    families = {f.name: f for f in collector.collect()}
    moved = families["atom:dp_affinity_moved"]
    assert [s.value for s in moved.samples if s.name.endswith("_total")] == [7.0]
    ctx = families["atom:dp_inflight_context_tokens"]
    assert [(s.labels["rank"], s.value) for s in ctx.samples] == [
        ("0", 100.0),
        ("1", 200.0),
    ]


# --- ATOM_DP_HINT_LOAD_SLACK on a P/D consumer: the session's owner, bounded


def _slack_mgr(n, slack, global_n=None):
    """A P/D consumer with session affinity and the owner slack. With
    ``global_n`` it is a multi-node coordinator: its own engines are the first
    ``n`` ranks, and it routes over all ``global_n``."""
    mgr = _mgr(global_n or n)
    mgr.local_engine_count = n
    if global_n is not None:
        mgr.global_engine_count = global_n
    mgr._dp_hint_load_slack = slack
    return mgr


def _place(mgr, seq, hint=None):
    """One request through `_dispatch_to_dp_ranks`' selection and charge."""
    with mgr._lb_lock:
        route = mgr._select_dp_rank_for_seq_locked(seq, hint)
        mgr._charge_seq_load_locked(seq, route.rank, credit=route.credit)
    return route.rank


def _load(mgr, rank, count, first_id):
    """``count`` sessionless requests charged to ``rank`` by an explicit rank
    that binds (the slack is lifted while they land)."""
    slack, mgr._dp_hint_load_slack = mgr._dp_hint_load_slack, None
    for i in range(count):
        _place(mgr, _Seq(first_id + i, 1_000), rank)
    mgr._dp_hint_load_slack = slack


class _HintOnly:
    def __init__(self, rank):
        self.data_parallel_rank = rank


@pytest.mark.parametrize("slack, stays", [(0, False), (1, True), (2, True)])
def test_an_owner_keeps_its_session_only_within_the_slack(clock, slack, stays):
    mgr = _slack_mgr(4, slack)
    owner = _place(mgr, _Seq(1, 1_000, "a"))
    mgr._release_load(1)
    # The owner runs one request more than the least loaded ranks.
    _load(mgr, owner, 2, 100)
    for r in range(4):
        if r != owner:
            _load(mgr, r, 1, 200 + 10 * r)
    rank = _place(mgr, _Seq(2, 1_000, "a"))
    counters = mgr._dp_route_counters
    if stays:
        assert rank == owner
        assert counters["affinity_owner_hit_total"] == 1
        assert counters["affinity_moved_total"] == 0
    else:
        assert rank != owner and mgr._rank_reqs[rank] == 2  # was a least
        assert counters["affinity_moved_total"] == 1
    assert mgr._dp_session_owners["a"] == rank


def test_past_the_slack_a_turn_goes_to_the_least_in_flight_rank(clock):
    mgr = _slack_mgr(4, 1)
    owner = _place(mgr, _Seq(1, 1_000, "a"))
    others = [r for r in range(4) if r != owner]
    # The owner two above the least loaded rank, which is not the lightest by
    # `dp_balance` load: its one long request outweighs two short ones.
    _load(mgr, owner, 2, 100)
    _place(mgr, _Seq(200, 4 * CTX), others[0])
    _load(mgr, others[1], 2, 300)
    _load(mgr, others[2], 2, 400)
    assert mgr._rank_reqs[owner] == 3 and mgr._rank_reqs[others[0]] == 1
    assert _place(mgr, _Seq(2, 1_000, "a")) == others[0]


def test_the_owner_slack_has_no_cooldown(clock):
    # dp_balance waits MOVE_COOLDOWN_S before it moves a session again; the
    # slack bounds every turn.
    mgr = _slack_mgr(2, 0)
    owner = _place(mgr, _Seq(1, 1_000, "a"))
    mgr._release_load(1)
    _load(mgr, owner, 1, 100)
    moved = _place(mgr, _Seq(2, 1_000, "a"))
    assert moved == 1 - owner
    mgr._release_load(2)
    mgr._release_load(100)
    _load(mgr, moved, 1, 200)
    assert _place(mgr, _Seq(3, 1_000, "a")) == owner  # same clock: back again
    assert mgr._dp_route_counters["affinity_moved_total"] == 2


def test_the_routers_rank_is_not_used_for_a_session(clock):
    # Behind `atomesh --policy random --dp-aware` every request names a rank,
    # picked before the prefill. The owner holds the session's KV and decides.
    mgr = _slack_mgr(4, 1)
    owner = _place(mgr, _Seq(1, 1_000, "a"))
    mgr._release_load(1)
    hint = (owner + 1) % 4
    assert _place(mgr, _Seq(2, 1_000, "a"), hint) == owner
    counters = mgr._dp_route_counters
    assert counters["explicit_total"] == 0
    assert counters["affinity_owner_hit_total"] == 1
    assert counters["explicit_overridden_total"] == 1
    # A new session goes to a least loaded rank, not to the router's.
    _load(mgr, hint, 1, 100)
    rank = _place(mgr, _Seq(3, 1_000, "b"), hint)
    assert rank != hint and mgr._dp_session_owners["b"] == rank
    assert counters["explicit_overridden_total"] == 2


def test_a_new_session_goes_to_the_fewest_in_flight_requests(clock):
    # Without the slack a new session goes to the lightest `dp_balance` load
    # (requests + context); with it, to the fewest in-flight requests, the
    # measure its owner is then held to.
    for slack, expected in ((None, 1), (1, 0)):
        mgr = _slack_mgr(2, slack)
        _place(mgr, _Seq(1, 3 * CTX), 0)  # rank 0: 1 request, load 4
        _load(mgr, 1, 2, 10)  # rank 1: 2 requests, load ~2
        assert _place(mgr, _Seq(2, 1_000, "new")) == expected


def test_a_moved_turn_is_charged_its_whole_prompt(clock):
    mgr = _slack_mgr(2, 0)
    owner = _place(mgr, _Seq(1, 50_000, "a"))
    mgr._release_load(1)
    # Kept: only the growth over the last prompt is new prefill debt.
    assert _place(mgr, _Seq(2, 50_100, "a")) == owner
    assert mgr._seq_load[2] == (owner, 1, 100)
    mgr._release_load(2)
    _load(mgr, owner, 1, 100)
    # Moved: the new rank holds none of it; the producer pushes it whole.
    moved = _place(mgr, _Seq(3, 50_200, "a"))
    assert moved != owner
    assert mgr._seq_load[3] == (moved, 1, 50_200)


def test_without_a_session_the_explicit_rank_is_bounded(clock):
    mgr = _slack_mgr(4, 1)
    _load(mgr, 0, 1, 100)
    assert _place(mgr, _Seq(1, 1_000), 0) == 0  # one above the least: within
    rank = _place(mgr, _Seq(2, 1_000), 0)  # two above: past it
    assert rank != 0 and mgr._rank_reqs[rank] == 1
    assert mgr._dp_route_counters["explicit_overridden_total"] == 1


def test_unset_the_explicit_rank_binds_a_session_as_before(clock):
    mgr = _slack_mgr(2, None)
    owner = _place(mgr, _Seq(1, 1_000, "a"))
    mgr._release_load(1)
    _load(mgr, 1 - owner, 3, 100)
    assert _place(mgr, _Seq(2, 1_000, "a"), 1 - owner) == 1 - owner
    assert mgr._dp_route_counters["explicit_total"] == 4
    assert mgr._dp_route_counters.get("explicit_overridden_total", 0) == 0


def test_the_owner_slack_needs_a_pd_consumer(clock):
    # An engine that prefills locally would recompute a moved session's
    # prefix: its sessions stay strict, the slack bounds explicit ranks only.
    mgr = _slack_mgr(2, 0)
    mgr._dp_balance = None
    owner = _place(mgr, _Seq(1, 1_000, "a"))
    _load(mgr, owner, 3, 100)
    assert _place(mgr, _Seq(2, 1_000, "a")) == owner
    assert mgr._dp_route_counters["affinity_owner_hit_total"] == 1


def test_a_coordinator_bounds_the_owner_by_every_rank(clock):
    # DEP8 over two trays: this node's engines are global ranks 0-3, the worker
    # tray's 4-7, and the coordinator routes over all eight.
    mgr = _slack_mgr(4, 1, global_n=8)
    assert mgr._routable_engine_count == 8
    for r in range(8):
        _load(mgr, r, 1 if r == 6 else 3, 100 * (r + 1))
    mgr._dp_session_owners["a"] = 2
    # Owner rank 2 runs 3, remote rank 6 runs 1: past the slack of 1.
    assert _place(mgr, _Seq(1, 1_000, "a")) == 6
    assert mgr._dp_session_owners["a"] == 6
    # A remote rank is a valid explicit rank there, bounded like any other.
    assert mgr._resolve_and_validate_hints([_HintOnly(7)]) == [7]
    assert _place(mgr, _Seq(2, 1_000), 7) == 7  # 3 vs least 2: within 1
    assert mgr._rank_reqs == [3, 3, 3, 3, 3, 3, 2, 4]


def test_the_placement_is_least_in_flight_with_a_bounded_owner(clock):
    """The rule the pd1210 replay (`own k=K`) assumes, over a random arrival
    and finish sequence behind a random router: a returning session stays on
    its owner while the owner is within the slack of the least in-flight rank;
    otherwise it, like a new session, goes to a least in-flight rank."""
    import random

    rng = random.Random(1210)
    for slack in (0, 1, 2):
        mgr = _slack_mgr(8, slack)
        live, owners = [], {}
        for i in range(2_000):
            if live and rng.random() < 0.5:
                mgr._release_load(live.pop(rng.randrange(len(live))))
                continue
            session = f"s{rng.randrange(60)}"
            before = list(mgr._rank_reqs)
            prev = owners.get(session)
            seq = _Seq(i, rng.randrange(1, 200_000), session)
            rank = _place(mgr, seq, rng.randrange(8))
            if prev is not None and before[prev] <= min(before) + slack:
                assert rank == prev
            else:
                assert before[rank] == min(before)
            owners[session] = rank
            live.append(i)


# --- ATOM_DP_BALANCE_NEW_SESSIONS on a P/D consumer: balance, never move


def _new_mgr(n, slack=None, global_n=None):
    """A P/D consumer with session affinity and ATOM_DP_BALANCE_NEW_SESSIONS."""
    mgr = _slack_mgr(n, slack, global_n)
    mgr._dp_balance_new_sessions = True
    return mgr


def _loads(mgr):
    return [
        mgr._dp_balance.load(mgr._rank_reqs, r)
        for r in range(mgr._routable_engine_count)
    ]


def test_new_sessions_spread_by_the_decodes_load_not_the_routers_rank(clock):
    # The router names rank 0 for every request (its counts include requests
    # still prefilling); the decode spreads the new sessions by its own load.
    mgr = _new_mgr(8)
    for i in range(16):
        _place(mgr, _Seq(i, 1_000, f"s{i}"), 0)
    assert mgr._rank_reqs == [2] * 8
    counters = mgr._dp_route_counters
    assert counters["affinity_new_total"] == 16
    assert counters["explicit_total"] == 0
    assert counters["new_session_hint_differed_total"] == 14
    assert counters["explicit_overridden_total"] == 14
    assert counters.get("owner_hint_differed_total", 0) == 0


def test_a_new_session_goes_to_the_lightest_requests_plus_context(clock):
    mgr = _new_mgr(2)
    _place(mgr, _Seq(1, 3 * CTX), 0)  # rank 0: 1 request, load 4
    _load(mgr, 1, 2, 10)  # rank 1: 2 requests, load ~2
    assert _place(mgr, _Seq(2, 1_000, "new"), 0) == 1
    assert mgr._dp_session_owners["new"] == 1


@pytest.mark.parametrize("slack", [None, 0, 1])
def test_an_owned_session_never_moves(clock, slack):
    # However crowded its owner, whatever the router names, past the
    # `dp_balance` cooldown, and whatever ATOM_DP_HINT_LOAD_SLACK says.
    mgr = _new_mgr(4, slack)
    owner = _place(mgr, _Seq(1, 50_000, "a"), 0)
    mgr._release_load(1)
    _load(mgr, owner, 10, 100)
    light = (owner + 1) % 4
    clock[0] += db.MOVE_COOLDOWN_S + 1
    for i in range(3):
        rank = _place(mgr, _Seq(2 + i, 50_100 + i, "a"), light)
        assert rank == owner
    counters = mgr._dp_route_counters
    assert counters["affinity_owner_hit_total"] == 3
    assert counters["affinity_moved_total"] == 0
    assert counters["affinity_spill_total"] == 0
    assert counters["owner_hint_differed_total"] == 3
    # A kept turn has its prefix on the owner: only the growth is pushed.
    assert mgr._seq_load[2] == (owner, 1, 100)


def test_a_pool_sharing_margin_does_not_move_an_owned_session(clock):
    mgr = _new_mgr(2)
    mgr._session_migrate_margin = 0.1
    owner = _place(mgr, _Seq(1, 1_000, "a"))
    _load(mgr, owner, 6, 100)
    assert _place(mgr, _Seq(2, 1_000, "a")) == owner
    assert mgr._dp_route_counters["affinity_spill_total"] == 0


def test_an_owner_outside_the_ranks_is_placed_as_a_new_session(clock):
    mgr = _new_mgr(4)
    mgr._dp_session_owners["a"] = 9
    _load(mgr, 0, 1, 100)
    _load(mgr, 1, 1, 200)
    _load(mgr, 3, 1, 300)
    assert _place(mgr, _Seq(1, 1_000, "a"), 0) == 2
    assert mgr._dp_session_owners["a"] == 2
    assert mgr._dp_route_counters["affinity_new_total"] == 1


@pytest.mark.parametrize("slack, expected", [(None, 0), (0, 1)])
def test_a_sessionless_request_keeps_its_explicit_rank(clock, slack, expected):
    # No session, no owner to keep: the router's rank, bounded by the slack
    # where one is set.
    mgr = _new_mgr(2, slack)
    _load(mgr, 0, 2, 100)
    assert _place(mgr, _Seq(1, 1_000), 0) == expected
    counters = mgr._dp_route_counters
    assert counters["explicit_total"] == 2 + (expected == 0)
    assert counters.get("new_session_hint_differed_total", 0) == 0


def test_a_session_without_a_router_rank_is_placed_the_same(clock):
    mgr = _new_mgr(2)
    _load(mgr, 0, 1, 100)
    assert _place(mgr, _Seq(1, 1_000, "a")) == 1
    _load(mgr, 1, 3, 200)
    assert _place(mgr, _Seq(2, 1_000, "a")) == 1
    counters = mgr._dp_route_counters
    assert counters["affinity_new_total"] == 1
    assert counters["affinity_owner_hit_total"] == 1
    assert counters.get("explicit_overridden_total", 0) == 0


def test_default_off_the_routers_rank_binds_a_session(clock):
    mgr = _slack_mgr(4, None)
    assert not mgr._balances_new_sessions()
    _place(mgr, _Seq(1, 1_000, "a"), 0)
    _load(mgr, 0, 5, 100)
    # The router's rank binds a new session and moves an owned one.
    assert _place(mgr, _Seq(2, 1_000, "b"), 0) == 0
    assert _place(mgr, _Seq(3, 1_000, "a"), 3) == 3
    assert mgr._dp_session_owners == {"a": 3, "b": 0}
    counters = mgr._dp_route_counters
    assert counters["explicit_total"] == 8
    assert counters["affinity_new_total"] == 0
    assert counters.get("explicit_overridden_total", 0) == 0


@pytest.mark.parametrize("what", ["no_balance", "no_affinity", "prefix_router"])
def test_the_switch_needs_a_pd_decode_placing_sessions(clock, what):
    # Elsewhere the switch changes nothing: the router's rank binds.
    mgr = _new_mgr(2)
    if what == "no_balance":
        mgr._dp_balance = None
    elif what == "no_affinity":
        mgr._dp_session_affinity_enabled = False
    else:
        mgr._prefix_router = object()
    assert not mgr._balances_new_sessions()
    with mgr._lb_lock:
        assert mgr._bounded_hint_locked(_Seq(1, 1_000, "a"), 1) == 1
    if what != "prefix_router":
        _load(mgr, 1, 3, 100)
        assert _place(mgr, _Seq(1, 1_000, "a"), 1) == 1


def test_a_coordinator_places_new_sessions_over_every_rank(clock):
    # DEP8 over two trays: this node's engines are global ranks 0-3, the
    # worker tray's 4-7; the coordinator places over all eight.
    mgr = _new_mgr(4, global_n=8)
    for r in range(8):
        _load(mgr, r, 1 if r == 6 else 3, 100 * (r + 1))
    assert _place(mgr, _Seq(1, 1_000, "a"), 0) == 6
    mgr._dp_session_owners["b"] = 2
    assert _place(mgr, _Seq(2, 1_000, "b"), 6) == 2


def test_owners_hold_and_new_sessions_take_the_lightest(clock):
    """A random arrival and finish sequence behind a random router: every
    owned session lands on its owner, every new one on a lightest rank by the
    decode's load, every sessionless request on its explicit rank; nothing
    moves."""
    import random

    rng = random.Random(1214)
    mgr = _new_mgr(8)
    live, owners = [], {}
    for i in range(3_000):
        if live and rng.random() < 0.5:
            mgr._release_load(live.pop(rng.randrange(len(live))))
            continue
        hint = rng.randrange(8)
        before = _loads(mgr)
        if rng.random() < 0.1:
            assert _place(mgr, _Seq(i, rng.randrange(1, 200_000)), hint) == hint
        else:
            session = f"s{rng.randrange(400)}"
            prev = owners.get(session)
            rank = _place(mgr, _Seq(i, rng.randrange(1, 200_000), session), hint)
            if prev is not None:
                assert rank == prev
            else:
                assert before[rank] == min(before)
            owners[session] = rank
        live.append(i)
    counters = mgr._dp_route_counters
    assert counters["affinity_moved_total"] == counters["affinity_spill_total"] == 0
    assert counters["affinity_new_total"] == len(owners)
    assert mgr._dp_session_owners == owners


def test_the_switch_reads_its_env(monkeypatch):
    from atom.utils import envs

    monkeypatch.delenv("ATOM_DP_BALANCE_NEW_SESSIONS", raising=False)
    assert envs.ATOM_DP_BALANCE_NEW_SESSIONS is False
    monkeypatch.setenv("ATOM_DP_BALANCE_NEW_SESSIONS", "1")
    assert envs.ATOM_DP_BALANCE_NEW_SESSIONS is True


def test_the_exporter_publishes_the_hint_differed_counters():
    exporter_mod = pytest.importorskip("atom.metrics.exporter", exc_type=ImportError)
    snapshot = {
        "enabled": True,
        "dp_router": {
            "new_session_hint_differed_total": 5,
            "owner_hint_differed_total": 3,
        },
    }
    collector = exporter_mod._AtomMetricsCollector(
        SimpleNamespace(
            read=lambda: (snapshot, 0, 0.0),
            stream_silence=lambda: 0.0,
            other_processes_gc=lambda: None,
        )
    )
    families = {f.name: f for f in collector.collect()}
    for name, value in (
        ("atom:dp_new_session_hint_differed", 5.0),
        ("atom:dp_owner_hint_differed", 3.0),
    ):
        samples = families[name].samples
        assert [s.value for s in samples if s.name.endswith("_total")] == [value]
