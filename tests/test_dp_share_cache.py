# SPDX-License-Identifier: MIT
# Unit tests for `--dp-load-balance share_cache` (atom/model_engine/dp_routing/share_cache.py)
# and its CoreManager bookkeeping (rank-reported prefill backlog).

import math
import os
import random
from collections import deque
from threading import Lock
from types import SimpleNamespace

import pytest
from conftest import atom_config_double
from test_dp_load_balance import _note_charged

from atom.config import Config, ParallelConfig
from atom.kv_transfer.offload.tier import OffloadTierProfile
from atom.model_engine.dp_routing.backlog import BacklogLedger
from atom.model_engine.dp_routing.share_cache import (
    LOCKSTEP_TIERS,
    LockstepCostPlacement,
    ShareCacheRouter,
    SharedWorkPlacement,
    _smooth_max_rises,
)
from atom.model_engine.engine_core_mgr import DP_LB_STRATEGIES, CoreManager

HBS = 16


def _store_tier(min_load_tokens):
    """The Mooncake Store's profile (256-token chunks, floors an unaligned HBM
    hit) with the minimum load these small prompts need."""
    return OffloadTierProfile(True, min_load_tokens, 256, True)


def _seq(seq_id, tokens):
    hashes = [hash(tuple(tokens[: (k + 1) * HBS])) for k in range(len(tokens) // HBS)]
    return SimpleNamespace(
        id=seq_id,
        num_prompt_tokens=len(tokens),
        dp_session_id=None,
        prompt_hash_chain=SimpleNamespace(
            hash_block_size=HBS, hashes=hashes, cache_seed=None
        ),
    )


def _route(router, seq, backlog, reqs):
    r = router.select(seq, backlog, reqs, None, None)
    cost = seq.num_prompt_tokens - router.charge(seq.id, r.credit)
    backlog[r.rank] += cost
    reqs[r.rank] += 1
    return r, cost


PREFIX = list(range(40_000))


def test_strategy_is_registered():
    assert "share_cache" in DP_LB_STRATEGIES


def test_cold_prompt_goes_to_least_backlog():
    router = ShareCacheRouter(_store_tier(512))
    route, cost = _route(router, _seq(1, PREFIX), [9_000, 0], [0, 0])
    assert route.rank == 1 and route.decision == "share_cache_cold_total"
    assert cost == len(PREFIX)


def test_prefix_in_tier_is_credited_on_any_rank():
    router = ShareCacheRouter(_store_tier(512))
    backlog, reqs = [0, 0], [0, 0]
    first, _ = _route(router, _seq(1, PREFIX), backlog, reqs)
    router.prefill_complete(1)
    # The producer's rank is busy now: a deep backlog and a wide decode batch.
    backlog[first.rank] += 100_000
    reqs[first.rank] += 32
    route, cost = _route(
        router, _seq(2, PREFIX + list(range(10**6, 10**6 + 2_000))), backlog, reqs
    )
    assert route.rank != first.rank
    # The tier loads whole 256-token chunks of the 40000-token hit.
    assert cost == 42_000 - 39_936


def test_prefix_still_prefilling_is_credited_only_on_its_rank():
    router = ShareCacheRouter(_store_tier(512))
    backlog, reqs = [0, 0], [0, 0]
    first, _ = _route(router, _seq(1, PREFIX), backlog, reqs)
    other = 1 - first.rank
    seq = _seq(2, PREFIX + list(range(10**6, 10**6 + 2_000)))
    hit = 40_000
    seen = []
    inner = router.placement

    def spy(backlog, reqs, costs, owner, loads):
        seen.append((list(costs), list(loads), owner))
        return inner(backlog, reqs, costs, owner, loads)

    router.placement = spy
    # The other rank pays the whole prompt; the producer's rank only the rest.
    # Neither loads anything: the tier does not hold the prefix yet.
    router.select(seq, list(backlog), list(reqs), None, None)
    costs, loads, owner = seen[-1]
    assert costs[first.rank] == 42_000 - hit and costs[other] == 42_000
    assert loads == [0, 0] and owner == first.rank


def test_unprefilled_producer_drops_its_entries():
    router = ShareCacheRouter(_store_tier(512))
    backlog, reqs = [0, 0], [0, 0]
    _route(router, _seq(1, PREFIX), backlog, reqs)
    router.release(1)  # aborted before its prefill completed
    _, cost = _route(router, _seq(2, PREFIX + [1] * 1_000), [0, 0], [0, 0])
    assert cost == 41_000


def _bare_mgr(n=2):
    mgr = CoreManager.__new__(CoreManager)
    mgr.local_engine_count = n
    mgr._rank_tokens = [0] * n
    mgr._seq_load = {}
    mgr._lb_lock = Lock()
    mgr._backlog = BacklogLedger(n)
    return mgr


def test_backlog_is_report_plus_unreported_charges():
    mgr = _bare_mgr()
    mgr._rank_tokens = [7, 9]
    assert mgr._backlog_effective_tokens_locked() == [7, 9]  # no report yet
    mgr._seq_load = {"a": (0, 1, 1_000), "b": (0, 1, 2_000), "c": (0, 1, 4_000)}
    mgr._backlog.note_sent(
        0, [SimpleNamespace(id="a"), SimpleNamespace(id="b")], mgr._seq_load
    )
    mgr._backlog.on_report(0, 1, 300, ())  # rank 0 ingested "a" and has 300 left
    assert mgr._backlog_effective_tokens_locked()[0] == 300 + 2_000
    mgr._backlog.note_sent(0, [SimpleNamespace(id="c")], mgr._seq_load)
    mgr._backlog.on_report(0, 3, 50, ())
    assert mgr._backlog_effective_tokens_locked()[0] == 50


def test_report_ahead_of_note_sent_does_not_double_count():
    mgr = _bare_mgr()
    mgr._seq_load = {"a": (1, 1, 5_000)}
    mgr._backlog.on_report(1, 1, 5_000, ())  # the rank ingested "a" before we noted it
    mgr._backlog.note_sent(1, [SimpleNamespace(id="a")], mgr._seq_load)
    assert mgr._backlog_effective_tokens_locked()[1] == 5_000


def test_a_charged_seq_not_sent_yet_counts_for_the_next_one_of_its_batch():
    mgr = _bare_mgr()
    mgr._seq_load = {"a": (0, 1, 30_000), "b": (0, 1, 30_000)}
    for rank in (0, 1):
        mgr._backlog.on_report(rank, 0, 0, ())
    first, second = (
        SimpleNamespace(id="a", num_prompt_tokens=30000),
        SimpleNamespace(id="b", num_prompt_tokens=30000),
    )
    _note_charged(mgr, first, 0)
    assert mgr._backlog_effective_tokens_locked() == [30_000, 0]  # rank 1 is lighter
    _note_charged(mgr, second, 1)
    # Sending moves the charges to the unreported ones, none counted twice.
    mgr._backlog.note_sent(0, [first], mgr._seq_load)
    mgr._backlog.note_sent(1, [second], mgr._seq_load)
    assert mgr._backlog_effective_tokens_locked() == [30_000, 30_000]
    assert mgr._backlog.unsent == {} and mgr._backlog.unsent_tokens == [0, 0]


def test_a_released_unsent_seq_gives_its_charge_back():
    mgr = _bare_mgr()
    mgr._seq_load = {"a": (0, 1, 30_000)}
    for rank in (0, 1):
        mgr._backlog.on_report(rank, 0, 0, ())
    _note_charged(mgr, SimpleNamespace(id="a", num_prompt_tokens=30000), 0)
    assert mgr._backlog.drop_unsent("a") == 30_000
    assert mgr._backlog.drop_unsent("a") == 0  # idempotent
    assert mgr._backlog_effective_tokens_locked() == [0, 0]


def test_load_threshold_is_per_config_and_preserves_explicit_override(monkeypatch):
    from atom.config import Config

    monkeypatch.delenv("OFFLOAD_MIN_LOAD_TOKENS", raising=False)
    store = {"kv_connector": "mooncake_store", "kv_role": "offload"}
    pd = {"kv_connector": "mooncake", "kv_role": "kv_producer"}

    def snapshot(kv):
        config = object.__new__(Config)
        config.kv_transfer_config = kv
        config._resolve_offload_min_load_tokens()
        return config

    first = snapshot(store)
    assert first.offload_min_load_tokens == 512
    multi = snapshot({"kv_connector": "multi", "connectors": [pd, store]})
    assert multi.offload_min_load_tokens == 512
    assert snapshot({"kv_connector": "lmcache_mp"}).offload_min_load_tokens == 8192
    assert snapshot({}).offload_min_load_tokens == 8192
    assert "OFFLOAD_MIN_LOAD_TOKENS" not in os.environ
    monkeypatch.setenv("OFFLOAD_MIN_LOAD_TOKENS", "2048")
    assert snapshot(store).offload_min_load_tokens == 2048
    assert snapshot({"kv_connector": "lmcache_mp"}).offload_min_load_tokens == 2048
    assert (
        first.offload_min_load_tokens == 512
    )  # workers retain their parent's snapshot
    monkeypatch.setenv("OFFLOAD_MIN_LOAD_TOKENS", "0")
    assert snapshot(store).offload_min_load_tokens == 0


def test_a_newcomer_does_not_take_a_prefix_from_an_owner_still_prefilling_it():
    """A prefills a system prompt on rank 0; B, same prompt, is placed on rank 1.
    A finishes, so the prefix is in the tier. B aborts before its first token:
    that must not make the prefix cold."""
    router = ShareCacheRouter(_store_tier(512))
    backlog, reqs = [0, 0], [0, 0]
    first, _ = _route(router, _seq("A", PREFIX), backlog, reqs)
    backlog[first.rank] = 10_000_000  # B goes to the other rank for backlog
    second, _ = _route(router, _seq("B", PREFIX), backlog, reqs)
    assert second.rank != first.rank
    router.prefill_complete("A")
    router.release("B")  # B left before prefilling anything
    placed = router.select(_seq("C", PREFIX + [9] * 2_000), [0, 0], [0, 0], None, None)
    assert (
        router.charge("C", placed.credit) > 0
    )  # the prefix is still in the tier: credited


def test_the_newcomer_carries_the_entry_if_the_owner_leaves_unprefilled():
    router = ShareCacheRouter(_store_tier(512))
    backlog, reqs = [0, 0], [0, 0]
    first, _ = _route(router, _seq("A", PREFIX), backlog, reqs)
    backlog[first.rank] = 10_000_000
    second, _ = _route(router, _seq("B", PREFIX), backlog, reqs)
    router.release("A")  # aborted before its prefill completed
    router.prefill_complete("B")
    placed = router.select(_seq("C", PREFIX + [9] * 2_000), [0, 0], [0, 0], None, None)
    assert router.charge("C", placed.credit) > 0
    assert placed.rank == second.rank  # B holds the prefix now


def _scheduler_with(waiting, running=()):

    class Sched:
        def __init__(self):
            self.waiting = deque(waiting)
            self.running = list(running)

        def pending_prefill_tokens(self, seq, *, estimate=False):
            return seq.tokens

    return Sched()


def test_the_backlog_report_skips_aborted_requests_and_bounds_its_scan():
    from atom.model_engine.prefill_backlog import prefill_backlog
    from atom.model_engine.sequence import SequenceStatus

    live = SimpleNamespace(
        status=SequenceStatus.WAITING, tokens=100, num_completion_tokens=0
    )
    dead = SimpleNamespace(
        status=SequenceStatus.ABORTED, tokens=10_000, num_completion_tokens=0
    )
    assert prefill_backlog(_scheduler_with([live, dead, live])) == 200  # no abort
    # 10 scanned, 90 extrapolated.
    assert prefill_backlog(_scheduler_with([live] * 100), scan=10) == 10_000
    decoding = SimpleNamespace(
        status=SequenceStatus.RUNNING,
        tokens=500,
        num_completion_tokens=3,
        is_partial_prefill=False,
    )
    prefilling = SimpleNamespace(
        status=SequenceStatus.RUNNING,
        tokens=40,
        num_completion_tokens=0,
        is_partial_prefill=False,
    )
    assert prefill_backlog(_scheduler_with([], [decoding, prefilling])) == 40


def test_a_promoted_backup_that_also_aborts_takes_the_entry_with_it():
    """A owns a cold prefix and B is its backup. A aborts, B is promoted; B then
    aborts before completing: nothing may keep crediting a prefix neither
    computed."""
    router = ShareCacheRouter(_store_tier(512))
    backlog, reqs = [0, 0], [0, 0]
    first, _ = _route(router, _seq("A", PREFIX), backlog, reqs)
    backlog[first.rank] = 10_000_000
    _route(router, _seq("B", PREFIX), backlog, reqs)
    router.release("A")
    router.release("B")
    assert not router.index and not router.pending
    placed = router.select(_seq("C", PREFIX + [9] * 2_000), [0, 0], [0, 0], None, None)
    assert router.charge("C", placed.credit) == 0  # the prefix is cold again


def test_a_rank_that_did_not_find_the_prefix_drops_the_stale_entries():
    """The tier lost the prefix (failed save, eviction): the rank reports how
    much it reused, the entries past that are dropped, and the request that
    computes them becomes their producer."""
    router = ShareCacheRouter(_store_tier(512))
    backlog, reqs = [0, 0], [0, 0]
    _route(router, _seq(1, PREFIX), backlog, reqs)
    router.prefill_complete(1)
    second, cost = _route(router, _seq(2, PREFIX + [7] * 2_000), backlog, reqs)
    assert cost < 42_000  # placed on the prefix the index lists
    # Its rank found only 8192 tokens.
    assert router.note_reuse(2, 8192)
    path = router._path(_seq(3, PREFIX).prompt_hash_chain)
    assert router._tier_hit(path) <= 8192 + HBS
    assert 2 in router._produced  # seq 2 computes its missing suffix
    assert router.prefilling(2)
    # Once seq 2 completes, the whole prefix counts as loadable again.
    router.prefill_complete(2)
    reqs[1 - second.rank] += 32  # keep seq 3 on seq 2's rank
    third, cost3 = _route(router, _seq(3, PREFIX), backlog, reqs)
    assert third.rank == second.rank and cost3 == 0
    # A report at the estimate (one hash block of replay below it) drops nothing.
    assert not router.note_reuse(3, 40_000 - HBS)


def test_reuse_reports_leave_entries_of_a_producer_still_prefilling():
    router = ShareCacheRouter(_store_tier(512))
    backlog, reqs = [0, 0], [0, 0]
    first, _ = _route(router, _seq(1, PREFIX), backlog, reqs)
    backlog[1 - first.rank] = 10**9  # keep the second on the producer's rank
    _route_result, cost = _route(router, _seq(2, PREFIX + [7] * 2_000), backlog, reqs)
    assert _route_result.rank == first.rank and cost < 42_000
    assert not router.note_reuse(2, 0)  # seq 1 is still prefilling it
    assert 1 in router.pending.values()


def test_a_released_placement_forgets_its_reuse_report():
    router = ShareCacheRouter(_store_tier(512))
    backlog, reqs = [0, 0], [0, 0]
    _route(router, _seq(1, PREFIX), backlog, reqs)
    router.prefill_complete(1)
    _route(router, _seq(2, PREFIX), backlog, reqs)
    router.release(2)
    assert not router.note_reuse(2, 0)
    assert router._reuse_pending == {}


def test_the_manager_counts_stale_placements_from_rank_reports():
    mgr = _bare_mgr()
    mgr._prefix_router = ShareCacheRouter(_store_tier(512))
    mgr._dp_route_counters = dict.fromkeys(ShareCacheRouter.DECISIONS, 0)
    backlog, reqs = [0, 0], [0, 0]
    _route(mgr._prefix_router, _seq(1, PREFIX), backlog, reqs)
    mgr._prefix_router.prefill_complete(1)
    _route(mgr._prefix_router, _seq(2, PREFIX), backlog, reqs)
    mgr._note_dp_reuse_locked([(2, 0), ("unknown", 0)])
    assert mgr._dp_route_counters["share_cache_stale_total"] == 1


def test_share_cache_refuses_a_store_split_into_per_nic_pools():
    """Each worker uses its own NIC's pool: with two pools a prefix one DP rank
    saved is a hit another rank's load misses, so placing a request on any rank
    would fail its load and recompute."""
    import pytest

    one = {
        "mooncake_store.master": "127.0.0.1:1",
        "mooncake_store.metadata": "http://127.0.0.1:2/metadata",
    }
    two = {
        "mooncake_store.pools": {
            f"nic{i}": {
                "master": f"127.0.0.{i + 1}:1",
                "metadata": f"http://127.0.0.{i + 1}:2/metadata",
            }
            for i in range(2)
        }
    }

    def build(extra, ranks, role="offload", lockstep=True):
        mgr = _bare_mgr(ranks)
        mgr.global_engine_count = ranks
        mgr._dp_session_affinity_enabled = False
        mgr._dp_lb_strategy = "share_cache"
        mgr._dp_lb_req_equiv = 512
        config = SimpleNamespace(
            offload_min_load_tokens=512,
            dp_load_balance="share_cache",
            dp_share_cache_lockstep=lockstep,
            enable_prefix_caching=True,
            kv_transfer_config={
                "kv_connector": "mooncake_store",
                "kv_role": role,
                "kv_connector_extra_config": extra,
            },
        )
        return mgr._build_prefix_router(config)

    router = build(one, 2)
    assert isinstance(router, ShareCacheRouter)
    assert isinstance(router.placement, LockstepCostPlacement)
    # Without --dp-share-cache-lockstep the Store keeps the backlog rule.
    assert isinstance(build(one, 2, lockstep=False).placement, SharedWorkPlacement)
    assert build(two, 1) is None  # one rank: nothing to share
    # A producer-only Store does not load, so no rank could reuse the tier.
    with pytest.raises(ValueError, match="shares and loads from"):
        build(one, 2, "kv_producer")
    with pytest.raises(
        ValueError, match="Shared-prefix DP routing requires one shared"
    ):
        build(two, 2)


def test_a_same_rank_reuser_carries_the_prefix_if_its_producer_aborts():
    """B reuses, on A's rank, a prefix A is still prefilling. A aborts and B
    computes the prefix: it must stay in the index."""
    router = ShareCacheRouter(_store_tier(512))
    backlog, reqs = [0, 0], [0, 0]
    first, _ = _route(router, _seq("A", PREFIX), backlog, reqs)
    backlog[1 - first.rank] = 10_000_000  # B stays on A's rank
    second, cost = _route(router, _seq("B", PREFIX + [7] * 2_000), backlog, reqs)
    assert second.rank == first.rank and cost < 42_000  # reuses A's prefix
    router.release("A")
    router.prefill_complete("B")
    placed = router.select(_seq("C", PREFIX + [9] * 2_000), [0, 0], [0, 0], None, None)
    assert router.charge("C", placed.credit) > 0


def test_every_backup_of_a_prefix_is_kept():
    """A owns a prefix; B, then C, compute it beside A. B completes, then A and
    C abort: B computed it, so it stays credited."""
    router = ShareCacheRouter(_store_tier(512))
    backlog, reqs = [0, 0], [0, 0]
    first, _ = _route(router, _seq("A", PREFIX), backlog, reqs)
    backlog[first.rank] = 10_000_000
    _route(router, _seq("B", PREFIX), backlog, reqs)
    _route(router, _seq("C", PREFIX), backlog, reqs)
    router.prefill_complete("B")
    router.release("A")
    router.release("C")
    placed = router.select(_seq("D", PREFIX + [9] * 2_000), [0, 0], [0, 0], None, None)
    assert router.charge("D", placed.credit) > 0
    # And with A and B gone unprefilled, C (completing) still carries it.
    router = ShareCacheRouter(_store_tier(512))
    backlog, reqs = [0, 0], [0, 0]
    first, _ = _route(router, _seq("A", PREFIX), backlog, reqs)
    backlog[first.rank] = 10_000_000
    _route(router, _seq("B", PREFIX), backlog, reqs)
    _route(router, _seq("C", PREFIX), backlog, reqs)
    router.release("A")
    router.release("B")
    router.prefill_complete("C")
    placed = router.select(_seq("D", PREFIX + [9] * 2_000), [0, 0], [0, 0], None, None)
    assert router.charge("D", placed.credit) > 0
    assert set(router.seq_hashes) == {"D"}


def test_a_readmitted_partial_prefill_counts_in_the_backlog():
    from atom.model_engine.prefill_backlog import prefill_backlog
    from atom.model_engine.sequence import SequenceStatus

    readmitted = SimpleNamespace(
        status=SequenceStatus.RUNNING,
        tokens=700,
        num_completion_tokens=12,  # kept from before its preemption
        is_partial_prefill=True,
    )
    decoding = SimpleNamespace(
        status=SequenceStatus.RUNNING,
        tokens=500,
        num_completion_tokens=3,
        is_partial_prefill=False,
    )
    assert prefill_backlog(_scheduler_with([], [readmitted, decoding])) == 700


def test_reuse_reports_are_queued_ahead_of_the_step_outputs():
    """The engine flushes them first in `_postprocess`; a request's report then
    reaches the router before its first output completes its placement."""
    import queue

    from aiter_stub import stubbed_aiter

    with stubbed_aiter():
        from atom.model_engine.engine_core import flush_dp_reuse

    out = queue.Queue()
    sched = SimpleNamespace(dp_reuse_reports=[(1, 4096)])
    flush_dp_reuse(sched, out)
    out.put_nowait(("STREAM", [(1, "token")]))
    flush_dp_reuse(sched, out)  # nothing new: nothing queued
    assert out.get_nowait() == ("DP_REUSE", [(1, 4096)])
    assert out.get_nowait()[0] == "STREAM" and out.empty()
    assert sched.dp_reuse_reports == []


def test_a_reuse_report_before_the_first_output_reassigns_the_prefix():
    """Report first (the queue order), then the first output: the request that
    recomputed the prefix owns it and, once complete, it is credited again."""
    router = ShareCacheRouter(_store_tier(512))
    backlog, reqs = [0, 0], [0, 0]
    _route(router, _seq(1, PREFIX), backlog, reqs)
    router.prefill_complete(1)
    _route(router, _seq(2, PREFIX), backlog, reqs)
    assert router.note_reuse(2, 0)
    router.prefill_complete(2)
    placed = router.select(_seq(3, PREFIX), [0, 0], [0, 0], None, None)
    assert router.charge(3, placed.credit) > 0


def test_reuse_correction_cancel_does_not_credit_a_sibling_past_missing_trunk():
    router = ShareCacheRouter(_store_tier(16))
    trunk = list(range(512))
    left = trunk + [700] * 512
    right = trunk + [800] * 512
    for sid, tokens in ((1, left), (2, right)):
        route, _ = _route(router, _seq(sid, tokens), [0, 10**9], [0, 0])
        assert route.rank == 0
        router.prefill_complete(sid)
    route, _ = _route(router, _seq(3, left), [0, 10**9], [0, 0])
    assert route.rank == 0 and route.credit == 1024
    assert router.note_reuse(3, 0)
    router.release(3)
    path = router._path(_seq(4, right).prompt_hash_chain)
    # The sibling's deeper history can remain, but its missing common interval
    # cannot be fabricated by the deepest-claim lookup.
    hits, owner = router._rank_hits(2, path, all_pending=True)
    assert hits == {0: HBS} and owner == 0
    assert any(0 in router.index[edge] and end > HBS for edge, end in path)
    route, _ = _route(router, _seq(4, right), [0, 10**9], [0, 0])
    assert route.credit == HBS


def test_missing_trunk_clamp_preserves_other_rank_and_active_producer():
    router = ShareCacheRouter(_store_tier(16))
    trunk = list(range(512))
    left = trunk + [700] * 512
    right = trunk + [800] * 512
    # A deep backlog and a wide decode batch keep each request off a rank.
    for sid, tokens, away in ((1, left, 1), (2, right, 1), (3, right, 0)):
        backlog, reqs = [0, 0], [0, 0]
        backlog[away], reqs[away] = 10**9, 64
        route, _ = _route(router, _seq(sid, tokens), backlog, reqs)
        assert route.rank == 1 - away
        router.prefill_complete(sid)
    route, _ = _route(router, _seq(4, left), [0, 10**9], [0, 64])
    assert route.rank == 0
    assert router.note_reuse(4, 0)
    path = router._path(_seq(5, right).prompt_hash_chain)
    hits, _ = router._rank_hits(2, path, all_pending=True)
    assert hits[1] == 1024  # rank0's admission says nothing about rank1 HBM
    assert 4 in router.pending.values()  # recomputing producer still owns trunk
    router.release(4)
    hits, _ = router._rank_hits(2, router._path(_seq(5, right).prompt_hash_chain))
    assert hits[0] == HBS and hits[1] == 1024


def test_sibling_successor_debt_uses_contiguous_confirmed_prefix():
    router = ShareCacheRouter(_store_tier(16))
    trunk = list(range(512))
    left = trunk + [700] * 512
    right = trunk + [800] * 512
    for sid, tokens in ((1, left), (2, right)):
        _route(router, _seq(sid, tokens), [0, 10**9], [0, 0])
        router.prefill_complete(sid)
    _route(router, _seq(3, left), [0, 10**9], [0, 0])
    assert router.note_reuse(3, 0)
    route, _ = _route(router, _seq(4, right), [0, 10**9], [0, 0])
    assert route.credit == 1024  # depends on the active trunk producer
    assert router._independent_credit[4] == HBS
    charges = router.release(3)
    assert charges == {4: (1024 - HBS, HBS)}
    assert router._in_flight[4] == HBS
    router.prefill_complete(4)
    path = router._path(_seq(5, right).prompt_hash_chain)
    assert router._rank_hits(2, path)[0][0] == 1024


# The placement rule: the lockstep step time a request adds to the DP group.


def _rise(values, rank, add, temp):
    adds = [0] * len(values)
    adds[rank] = add
    return _smooth_max_rises(values, adds, temp)[rank]


def _reference_smooth_max(values, temp):
    top = max(values)
    return top + temp * math.log(sum(math.exp((v - top) / temp) for v in values))


def _reference_rise(values, rank, add, temp):
    """The rise as the difference of two full smooth maxima (the O(n) per
    rank form the one-pass version replaces)."""
    if add <= 0:
        return 0.0
    grown = list(values)
    grown[rank] += add
    return _reference_smooth_max(grown, temp) - _reference_smooth_max(values, temp)


def _reference_scores(backlog, reqs, costs, loads):
    p = LockstepCostPlacement
    sharing = max(1, sum(reqs))
    return [
        p.PF_MS_PER_TOKEN * _reference_rise(backlog, r, costs[r], p.TOKEN_TEMP)
        + p.DECODE_MS_PER_LANE
        * p.DECODE_STEPS
        * _reference_rise(reqs, r, 1, p.LANE_TEMP)
        + (p.LOAD_MS_PER_TOKEN * loads[r] + p.PF_MS_PER_TOKEN * backlog[r]) / sharing
        + min(
            p.QUEUE_GUARD_CAP_MS,
            p.QUEUE_GUARD_MS_PER_TOKEN * max(0, backlog[r] - p.QUEUE_GUARD_TOKENS),
        )
        for r in range(len(backlog))
    ]


def test_smooth_max_rise_tracks_the_max():
    import pytest

    v = [10.0, 10.0, 30.0, 10.0]
    # The busiest rank: the max rises by the whole increment.
    assert _rise(v, 2, 1, 2.0) == pytest.approx(1.0, abs=1e-3)
    # Far below the max: almost nothing.
    assert _rise(v, 0, 1, 2.0) < 1e-3
    # Monotone in the rank's own value, never above the increment, zero for zero.
    rises = [_rise([w, 20.0, 20.0], 0, 1, 2.0) for w in range(10, 25)]
    assert rises == sorted(rises) and all(0 < x <= 1 for x in rises)
    assert _rise(v, 1, 0, 2.0) == 0.0
    # Large token increments and values stay finite.
    assert _rise([0, 3_000_000], 0, 2_000_000, 4096.0) == pytest.approx(0.0, abs=1e-6)
    assert _rise([0, 0], 0, 2_000_000, 4096.0) == pytest.approx(
        2_000_000 - 4096.0 * 0.6931, rel=1e-3
    )


def test_one_pass_rises_match_the_full_smooth_max_difference():
    import pytest

    rng = random.Random(7)
    for _ in range(2000):
        n = rng.choice((1, 2, 3, 8, 16, 64))
        temp = rng.choice((2.0, 4096.0))
        scale = rng.choice((1, 10, 1_000, 100_000, 5_000_000))
        values = [rng.randint(0, scale) for _ in range(n)]
        adds = [rng.choice((0, rng.randint(1, scale))) for _ in range(n)]
        got = _smooth_max_rises(values, adds, temp)
        for r in range(n):
            want = _reference_rise(values, r, adds[r], temp)
            # The reference subtracts two values near max(values), so it is
            # itself only good to a few ulps of the max.
            tol = 1e-9 * max(1.0, abs(max(values)) + adds[r])
            assert got[r] == pytest.approx(want, abs=tol), (values, adds, r)
            assert 0.0 <= got[r] <= adds[r] + 1e-9


def test_one_pass_rises_stay_finite_and_ordered_at_extremes():
    import pytest

    # Backlogs and increments far past exp() range, and ranks whose weight
    # underflows to zero next to the busiest.
    big = [0, 1e9, 1e9 - 5e6, 3e9]
    rises = _smooth_max_rises(big, [4e9] * 4, 4096.0)
    assert all(math.isfinite(x) for x in rises)
    # Growing the busiest rank raises the max by the whole increment; the
    # others only by how far they climb past it.
    assert rises[3] == pytest.approx(4e9, rel=1e-12)
    assert rises[0] == pytest.approx(4e9 - 3e9, rel=1e-9)
    assert rises[1] == pytest.approx(5e9 - 3e9, rel=1e-9)
    assert rises[0] < rises[2] < rises[1] < rises[3]
    # A rank far below that grows by a lot but stays below: no rise.
    assert _smooth_max_rises([0, 1e12], [1e9, 0], 4096.0)[0] == 0.0
    # A single rank: the rise is the increment.
    assert _smooth_max_rises([7e8], [2e9], 4096.0) == [2e9]


def test_one_pass_placement_chooses_as_the_full_smooth_max_did():
    """Same choice as the two-smooth-max form, except where that form could
    not tell the ranks apart: it subtracts two numbers near the max, so ranks
    far below the busiest all score its rounding error (~1e-12 ms) and the
    tie-break picked among them. The one-pass form still ranks those."""
    rng = random.Random(11)
    differ = 0
    for trial in range(3000):
        n = rng.choice((2, 4, 8, 16, 64))
        backlog = [rng.choice((0, rng.randint(0, 400_000))) for _ in range(n)]
        reqs = [rng.randint(0, 64) for _ in range(n)]
        cost = rng.randint(1, 200_000)
        hit = rng.randrange(n)
        costs = [cost] * n
        costs[hit] = rng.randint(0, cost)
        loads = [rng.choice((0, rng.randint(0, cost))) for _ in range(n)]
        owner = rng.choice((None, hit))
        placement = LockstepCostPlacement()
        placement.cursor = trial
        got = placement(backlog, reqs, costs, owner, loads)
        ref = _reference_scores(backlog, reqs, costs, loads)
        want = min(range(n), key=lambda r: (ref[r], r != owner, (r - trial) % n))
        if got != want:
            differ += 1
            assert abs(ref[got] - ref[want]) < 1e-9, (backlog, reqs, costs, loads)
    assert differ < 3000 // 20


def _place(backlog, reqs, costs, owner=None, loads=None):
    return LockstepCostPlacement()(
        backlog, reqs, costs, owner, loads or [0] * len(backlog)
    )


def test_a_burst_spreads_over_decode_width_not_prefill_tokens():
    """Every rank has a deep backlog except the one that took no cold prompt
    this round. Balancing backlog plus a small per-request charge sends the
    whole round there; charging the lockstep cost spreads it by decode width."""
    n = 8
    backlog = [60_000] * n
    backlog[3] = 0  # nothing cold landed here this round
    reqs = [15] * n

    def by_backlog(backlog, reqs, costs, owner, loads):
        return min(range(n), key=lambda r: backlog[r] + costs[r] + 512 * reqs[r])

    picks = {}
    for name, choose in (
        ("backlog", by_backlog),
        ("lockstep", LockstepCostPlacement()),
    ):
        b, r, count = list(backlog), list(reqs), [0] * n
        for _ in range(16):  # one prefill cycle's arrivals, 2k uncached tokens each
            rank = choose(b, r, [2_000] * n, None, [0] * n)
            b[rank] += 2_000
            r[rank] += 1
            count[rank] += 1
        picks[name] = count
    assert picks["backlog"][3] == 16
    assert max(picks["lockstep"]) <= 3


def test_prefill_term_avoids_a_rank_with_a_huge_backlog():
    backlog = [300_000, 10_000, 10_000, 10_000]
    reqs = [10, 11, 11, 11]
    assert _place(backlog, reqs, [8_000] * 4) != 0


def test_decode_term_avoids_the_widest_rank():
    backlog = [20_000] * 4
    reqs = [30, 20, 20, 20]
    assert _place(backlog, reqs, [2_000] * 4) != 0


def test_affinity_keeps_the_owner_unless_it_is_near_the_widest():
    n = 8
    backlog = [40_000] * n
    backlog[2] = 40_200  # without the load term the owner would lose a little
    reqs = [26, 30, 26, 26, 26, 26, 26, 26]
    loads = [90_000] * n
    assert _place(backlog, reqs, [3_000] * n, owner=2, loads=loads) != 2
    loads[2] = 0  # rank 2 holds the conversation in HBM: stay
    assert _place(backlog, reqs, [3_000] * n, owner=2, loads=loads) == 2
    # Owner is the widest by a margin: leave it anyway.
    reqs = [20, 20, 30, 20, 20, 20, 20, 20]
    assert _place(backlog, reqs, [3_000] * n, owner=2, loads=loads) != 2


def test_a_cheap_request_leaves_its_owners_queue_below_the_busiest():
    """The owner holds the prefix in HBM but sits below the busiest rank with
    a queue of its own. The balance terms do not see ranks below the busiest,
    so only the own-wait term tells waiting behind that queue (two to three
    prefill passes) from loading the prefix on an idle rank; a short queue
    keeps the request home."""
    n = 8
    backlog = [39_000, 0, 0, 0, 147_000, 0, 0, 0]
    reqs = [9] * n
    costs = [700] * n
    loads = [118_000] * n
    loads[0] = 0
    rank = _place(backlog, reqs, costs, owner=0, loads=loads)
    assert rank not in (0, 4) and backlog[rank] == 0
    backlog[0] = 2_000  # less than a pass queued at home: stay
    assert _place(backlog, reqs, costs, owner=0, loads=loads) == 0


def test_ties_go_to_the_owner_then_round_robin():
    p = LockstepCostPlacement()
    z = [0] * 4
    assert p(z, z, z, 2, z) == 2
    assert {p(z, z, z, None, z) for _ in range(4)} == {0, 1, 2, 3}


def test_router_passes_tier_loads_to_the_placement():
    """End to end through the prefix index: the rank that produced a prefix
    loads nothing, every other rank loads it from the tier, and the request
    stays on the producer while that rank is not the widest."""
    router = ShareCacheRouter(_store_tier(512))
    seen = []
    inner = router.placement

    def spy(backlog, reqs, costs, owner, loads):
        seen.append(list(loads))
        return inner(backlog, reqs, costs, owner, loads)

    router.placement = spy
    first, _ = _route(router, _seq(1, PREFIX), [0, 0], [0, 0])
    router.prefill_complete(1)
    route, _ = _route(
        router,
        _seq(2, PREFIX + list(range(10**6, 10**6 + 2_000))),
        [50_000, 50_000],
        [10, 10],
    )
    assert seen[-1][first.rank] == 0 and seen[-1][1 - first.rank] > 0
    assert route.rank == first.rank
    # The producer is now much wider: the request moves and loads from the tier.
    reqs = [10, 10]
    reqs[first.rank] = 25
    route, _ = _route(
        router,
        _seq(3, PREFIX + list(range(2 * 10**6, 2 * 10**6 + 2_000))),
        [50_000, 50_000],
        reqs,
    )
    assert route.rank != first.rank


def _backlog_rule(req_equiv, cursor):
    """The share_cache score before the lockstep rule, written out."""

    def choose(backlog, requests, costs, owner):
        width = len(backlog)
        return min(
            range(width),
            key=lambda rank: (
                backlog[rank] + costs[rank] + req_equiv * requests[rank],
                rank != owner,
                (rank - cursor) % width,
            ),
        )

    return choose


def test_pd_placement_matches_the_backlog_rule_bit_for_bit():
    """On a P/D engine the placement is the backlog rule, whatever the loads."""
    import random

    rng = random.Random(1125)
    for req_equiv in (0, 64, 512):
        placement = SharedWorkPlacement(req_equiv)
        for cursor in range(400):
            n = rng.choice((2, 4, 8))
            backlog = [rng.choice((0, rng.randrange(0, 200_000))) for _ in range(n)]
            reqs = [rng.randrange(0, 64) for _ in range(n)]
            costs = [rng.choice((0, rng.randrange(0, 50_000))) for _ in range(n)]
            loads = [rng.randrange(0, 90_000) for _ in range(n)]
            owner = rng.choice([None] + list(range(n)))
            expected = _backlog_rule(req_equiv, cursor)(backlog, reqs, costs, owner)
            assert placement(backlog, reqs, costs, owner, loads) == expected


def test_pd_router_places_like_the_backlog_rule():
    """The same request stream through a P/D router and through the written-out
    backlog rule: every placement and credit is the same."""
    import random

    rng = random.Random(7)
    router = ShareCacheRouter(_store_tier(512), backlog_req_equiv=512)
    assert isinstance(router.placement, SharedWorkPlacement)
    seen = []
    inner = router.placement

    def spy(backlog, reqs, costs, owner, loads):
        seen.append((list(backlog), list(reqs), list(costs), owner))
        return inner(backlog, reqs, costs, owner, loads)

    router.placement = spy
    backlog, reqs = [0, 0, 0, 0], [0, 0, 0, 0]
    for i in range(40):
        head = rng.randrange(3)
        tokens = PREFIX[: 4_096 * (head + 1)] + list(
            range(10**6 * (i + 1), 10**6 * (i + 1) + rng.randrange(16, 3_000))
        )
        route, _ = _route(router, _seq(i, tokens), backlog, reqs)
        b, r, c, owner = seen[-1]
        assert route.rank == _backlog_rule(512, i)(b, r, c, owner)
        if rng.random() < 0.7:
            router.prefill_complete(i)


def test_share_cache_keeps_the_backlog_rule_on_pd_engines_only():
    """kv_producer / kv_consumer of a P/D connector, directly or inside multi,
    keep the backlog rule; an offload tier's own kv_role does not."""
    store = {
        "kv_connector": "mooncake_store",
        "kv_role": "offload",
        "kv_connector_extra_config": {
            "mooncake_store.master": "127.0.0.1:1",
            "mooncake_store.metadata": "http://127.0.0.1:2/metadata",
        },
    }

    def build(kv_transfer_config, lockstep=True):
        mgr = _bare_mgr(2)
        mgr.global_engine_count = 2
        mgr._dp_session_affinity_enabled = False
        mgr._dp_lb_strategy = "share_cache"
        mgr._dp_lb_req_equiv = 384
        config = SimpleNamespace(
            offload_min_load_tokens=512,
            dp_load_balance="share_cache",
            dp_share_cache_lockstep=lockstep,
            enable_prefix_caching=True,
            kv_transfer_config=kv_transfer_config,
        )
        return mgr._build_prefix_router(config).placement

    assert isinstance(build(store), LockstepCostPlacement)
    assert isinstance(build(dict(store, kv_role="kv_both")), LockstepCostPlacement)
    for connector in ("moriio", "mooncake"):
        for role in ("kv_producer", "kv_consumer"):
            placement = build(
                {
                    "kv_connector": "multi",
                    "connectors": [
                        {"kv_connector": connector, "kv_role": role},
                        store,
                    ],
                }
            )
            assert isinstance(placement, SharedWorkPlacement)
            assert placement.req_equiv == 384


_STORE = {
    "kv_connector": "mooncake_store",
    "kv_role": "offload",
    "kv_connector_extra_config": {
        "mooncake_store.master": "127.0.0.1:1",
        "mooncake_store.metadata": "http://127.0.0.1:2/metadata",
    },
}
_UMBP_SERVER = {
    "kv_connector": "umbp_pool",
    "kv_role": "offload",
    "kv_connector_extra_config": {"share_ratio": 0, "address": "unix:///u.sock"},
}


def _ranks(n):
    return {"parallel_config": ParallelConfig(data_parallel_size=n)}


@pytest.mark.parametrize(
    "strategy, connector, topology, unused",
    [
        ("share_cache", _UMBP_SERVER, _ranks(2), False),
        # The loose DP size lands after `Config` is built.
        ("share_cache", _STORE, {"data_parallel_size": 2}, False),
        ("share_cache", _UMBP_SERVER, _ranks(1), True),
        ("least_requests", _UMBP_SERVER, _ranks(2), True),
        ("share_cache", {"kv_connector": "lmcache_mp"}, _ranks(2), True),
    ],
)
def test_startup_reports_an_unused_lockstep_flag(
    monkeypatch, caplog, strategy, connector, topology, unused
):
    from atom.model_engine import llm_engine

    class _Config(Config):
        def __new__(cls, model, **kwargs):
            return atom_config_double(
                **{"parallel_config": ParallelConfig(), "stop_token_ids": [], **kwargs}
            )

    monkeypatch.setattr(llm_engine, "Config", _Config)
    llm_engine.prepare_config(
        "m",
        SimpleNamespace(bos_token_id=1, eos_token_id=2),
        dp_load_balance=strategy,
        dp_share_cache_lockstep=True,
        kv_transfer_config={"kv_role": "offload", **connector},
        **topology,
    )
    assert ("has no effect" in caplog.text) is unused


def test_share_cache_uses_the_lockstep_rule_on_the_lockstep_tiers_only():
    """A Mooncake Store and a UMBP server take the lockstep rule; another offload
    tier keeps the backlog rule."""

    def build(kv_transfer_config, lockstep=True):
        mgr = _bare_mgr(2)
        mgr.global_engine_count = 2
        mgr._dp_session_affinity_enabled = False
        mgr._dp_lb_strategy = "share_cache"
        mgr._dp_lb_req_equiv = 384
        config = SimpleNamespace(
            offload_min_load_tokens=512,
            dp_load_balance="share_cache",
            dp_share_cache_lockstep=lockstep,
            enable_prefix_caching=True,
            kv_transfer_config=kv_transfer_config,
            parallel_config=SimpleNamespace(is_multinode_dp=False),
        )
        return mgr._build_prefix_router(config).placement

    assert isinstance(build(_UMBP_SERVER), LockstepCostPlacement)
    for role in ("offload", "kv_both"):
        assert isinstance(build(dict(_STORE, kv_role=role)), LockstepCostPlacement)
        # Off by default: the Store keeps the backlog rule.
        placement = build(dict(_STORE, kv_role=role), lockstep=False)
        assert isinstance(placement, SharedWorkPlacement)
        assert placement.req_equiv == 384
        assert isinstance(
            build(
                {"kv_connector": "multi", "connectors": [dict(_STORE, kv_role=role)]}
            ),
            LockstepCostPlacement,
        )
        placement = build({"kv_connector": "lmcache_mp", "kv_role": role})
        assert isinstance(placement, SharedWorkPlacement)
        assert placement.req_equiv == 384
    # A Store that only saves, beside the tier the ranks load from, is not the
    # tier the constants describe.
    placement = build(
        {
            "kv_connector": "multi",
            "connectors": [
                dict(_STORE, kv_role="kv_producer"),
                {"kv_connector": "lmcache_mp", "kv_role": "offload"},
            ],
        }
    )
    assert isinstance(placement, SharedWorkPlacement)


def test_offload_tier_records_the_loading_tiers():
    """`OffloadTierProfile.loading_tiers` names the offload backends the ranks
    load from (kv_role offload or kv_both, multi expanded); the lockstep gate
    reads it instead of walking the connectors again."""
    from atom.kv_transfer.disaggregation.factory import KVConnectorFactory

    def loading(kv_transfer_config):
        config = SimpleNamespace(
            offload_min_load_tokens=0, kv_transfer_config=kv_transfer_config
        )
        return KVConnectorFactory.offload_tier(config).loading_tiers

    def leaf(name, role=None):
        cfg = {"kv_connector": name}
        if role is not None:
            cfg["kv_role"] = role
        return cfg

    def multi(*subs):
        return {"kv_connector": "multi", "connectors": list(subs)}

    assert loading(leaf("mooncake_store")) == {"mooncake_store"}
    assert loading(leaf("mooncake_store", "kv_both")) == {"mooncake_store"}
    assert loading(multi(leaf("mooncake", "kv_producer"), leaf("mooncake_store"))) == {
        "mooncake_store"
    }
    assert not loading(leaf("mooncake_store", "kv_producer"))
    assert not loading(leaf("mooncake_store", "kv_consumer"))
    assert loading(leaf("lmcache_mp", "offload")) == {"lmcache_mp"}
    assert not loading(leaf("lmcache_mp", "offload")) & LOCKSTEP_TIERS
    assert not loading({})


def test_queue_guard_diverts_small_arrivals_from_deep_backlog_rank():
    """A rank draining a very deep uncached prompt with few in-flight requests
    should not attract short arrivals away from lightly-queued peers below the
    widest decode rank."""
    # Rank 0 is draining a 300k prompt with 1 in-flight request; rank 1 is the
    # widest decode rank (24); ranks 2..7 sit below it (20) with empty queues.
    backlog = [300_000, 0, 0, 0, 0, 0, 0, 0]
    reqs = [1, 24, 20, 20, 20, 20, 20, 20]
    costs = [500] * 8
    loads = [0] * 8
    rank = _place(backlog, reqs, costs, owner=None, loads=loads)
    assert rank not in (0, 1)


def test_queue_guard_inactive_within_threshold_and_capped_below_decode_lane():
    """Backlogs up to QUEUE_GUARD_TOKENS add zero guard penalty, and the cap
    stays below a full decode-lane rise so the guard never widens the busiest
    rank when every peer is already at the widest decode width."""
    import pytest

    p = LockstepCostPlacement()
    assert p.QUEUE_GUARD_CAP_MS < p.DECODE_MS_PER_LANE * p.DECODE_STEPS

    # Within QUEUE_GUARD_TOKENS: score equals the unguarded formula exactly.
    backlog = [p.QUEUE_GUARD_TOKENS, 0, 0, 0]
    reqs = [10, 10, 10, 10]
    costs = [1_000] * 4
    loads = [0] * 4
    got = p.scores(backlog, reqs, costs, loads)
    sharing = sum(reqs)
    prefill = _smooth_max_rises(backlog, costs, p.TOKEN_TEMP)
    decode = _smooth_max_rises(reqs, [1] * 4, p.LANE_TEMP)
    decode_ms = p.DECODE_MS_PER_LANE * p.DECODE_STEPS
    expected = [
        p.PF_MS_PER_TOKEN * pf
        + decode_ms * dc
        + (p.LOAD_MS_PER_TOKEN * ld + p.PF_MS_PER_TOKEN * q) / sharing
        for pf, dc, ld, q in zip(prefill, decode, loads, backlog)
    ]
    assert got == pytest.approx(expected, abs=1e-12)

    # Past saturation, the guard term stays capped at QUEUE_GUARD_CAP_MS rather
    # than growing unboundedly with backlog, so it stays below a full
    # decode-lane rise when the only peer is already the sole widest rank.
    backlog = [400_000, 0, 0, 0, 0, 0, 0, 0]
    reqs = [1, 30, 30, 30, 30, 30, 30, 30]
    costs = [500] * 8
    loads = [0] * 8
    # Subtract the unguarded score at rank 0 to isolate the guard contribution.
    s0 = p.scores(backlog, reqs, costs, loads)[0]
    prefill0 = _smooth_max_rises(backlog, costs, p.TOKEN_TEMP)[0]
    decode0 = _smooth_max_rises(reqs, [1] * 8, p.LANE_TEMP)[0]
    unguarded0 = (
        p.PF_MS_PER_TOKEN * prefill0
        + decode_ms * decode0
        + (p.PF_MS_PER_TOKEN * backlog[0]) / sum(reqs)
    )
    assert s0 - unguarded0 == pytest.approx(p.QUEUE_GUARD_CAP_MS, abs=1e-12)
