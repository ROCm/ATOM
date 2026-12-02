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
        rank = mgr._select_dp_rank_for_seq_locked(seq, None)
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
    mgr._release_seq_load(1)
    _route(mgr, _Seq(2, 1_000, "x"))  # lands on the other rank
    assert _route(mgr, _Seq(3, 1_000, "a")) == owner
    assert mgr._dp_route_counters["affinity_moved_total"] == 0
    assert mgr._dp_route_counters["affinity_owner_hit_total"] == 1


def test_a_session_moves_past_the_margin_and_is_charged_whole(clock):
    mgr = _mgr(2)
    _route(mgr, _Seq(1, 50_000, "a"))
    owner = mgr._dp_session_owners["a"]
    mgr._release_seq_load(1)
    # three more sessions pile up on the owner (explicit placement)
    with mgr._lb_lock:
        for i, s in enumerate(("p", "q", "r")):
            seq = _Seq(10 + i, 1_000, s)
            rank = mgr._select_dp_rank_for_seq_locked(seq, owner)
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
    mgr._release_seq_load(1)
    with mgr._lb_lock:
        for i in range(3):
            seq = _Seq(10 + i, 1_000, f"p{i}")
            mgr._charge_seq_load_locked(
                seq, mgr._select_dp_rank_for_seq_locked(seq, owner)
            )
    moved = _route(mgr, _Seq(2, 1_000, "a"))
    assert moved != owner
    mgr._release_seq_load(2)
    for i in range(3):
        mgr._release_seq_load(10 + i)
    with mgr._lb_lock:
        for i in range(3):
            seq = _Seq(20 + i, 1_000, f"q{i}")
            mgr._charge_seq_load_locked(
                seq, mgr._select_dp_rank_for_seq_locked(seq, moved)
            )
    clock[0] += db.MOVE_COOLDOWN_S - 1
    assert _route(mgr, _Seq(3, 1_000, "a")) == moved  # cooling down
    mgr._release_seq_load(3)
    clock[0] += 1
    assert _route(mgr, _Seq(4, 1_000, "a")) == owner  # may move again
    assert mgr._dp_route_counters["affinity_moved_total"] == 2


def test_release_drops_the_context_charge(clock):
    mgr = _mgr(2)
    rank = _route(mgr, _Seq(1, 40_000, "a"))
    assert mgr._dp_balance.ctx[rank] == 40_000
    mgr._release_seq_load(1)
    assert mgr._dp_balance.ctx == [0, 0] and mgr._rank_reqs == [0, 0]


def test_without_a_balance_sessions_stay_strict(clock):
    mgr = _mgr(2, balance=False)
    _route(mgr, _Seq(1, 1_000, "a"))
    owner = mgr._dp_session_owners["a"]
    with mgr._lb_lock:
        for i in range(5):
            seq = _Seq(10 + i, 1_000, f"p{i}")
            mgr._charge_seq_load_locked(
                seq, mgr._select_dp_rank_for_seq_locked(seq, owner)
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
