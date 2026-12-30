"""Waiting requests behind long prefills: shortest-first admission and the
partial-prefill reserve (both off by default), the `ShortestFirstAdmission`
prefill order.

ATOM_SCHED_SHORTEST_FIRST_AGE_S: the head of `waiting` is ordered by the
prefill tokens each request would compute; requests that own blocks,
preemption victims and requests older than the age cap keep arrival order
ahead of the rest.

ATOM_SCHED_PARTIAL_RESERVE_TOKENS: Phase 1 sizes a running chunked prefill's
chunk on the budget minus a reserve, so Phase 2 admits waiting requests beside
the long prefill instead of queueing them until its last chunk. The reserve is
what the waiting heads would compute, capped.
"""

import itertools
import random
import time
import types
from unittest import mock

import pytest
from aiter_stub import atom_without_aiter
from conftest import MockConfig
from test_multi_connector import FakeSchedSub

from atom.kv_transfer.disaggregation.blocked_head_walk import BlockedHeadWalk
from atom.model_engine.prefill_order import (
    ARRIVAL_ORDER,
    ShortestFirstAdmission,
    choose_prefill_order,
)
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler

with atom_without_aiter() as load:
    moriio = load("atom.kv_transfer.disaggregation.moriio.moriio_connector")

# The real `Config` always has `parallel_config`; the test stand-in carries it.
_ONE_RANK = types.SimpleNamespace(data_parallel_size=1)


def _sched(budget, *, age_s=0.0, reserve=0, blocks=2000, max_len=4096, **config):
    with mock.patch.multiple(
        "atom.model_engine.prefill_order.envs",
        ATOM_SCHED_SHORTEST_FIRST_AGE_S=age_s,
        ATOM_SCHED_PARTIAL_RESERVE_TOKENS=reserve,
    ):
        return Scheduler(
            MockConfig(
                max_num_batched_tokens=budget,
                num_kvcache_blocks=blocks,
                kv_cache_block_size=4,
                max_model_len=max_len,
                enable_chunked_prefill=True,
                **{"enable_rapidserve": False, "parallel_config": _ONE_RANK, **config},
            )
        )


def _arrange(sched):
    sched.prefill_order.arrange_waiting(sched)


def _reserve(sched, budget):
    return sched.prefill_order.reserve(sched, budget)


def _three(seq_factory):
    long_seq = seq_factory(list(range(600)))
    mid = seq_factory(list(range(1000, 1200)))
    short = seq_factory(list(range(2000, 2040)))
    now = time.time()
    for s in (long_seq, mid, short):
        s.arrive_time = now  # LLMEngine stamps it at submit
    return long_seq, mid, short


def _add(sched, seqs):
    for s in seqs:
        sched.add(s)


class TestShortestFirst:
    def test_off_keeps_fifo(self, seq_factory):
        sched = _sched(4096)
        seqs = _three(seq_factory)
        _add(sched, seqs)
        _arrange(sched)
        assert list(sched.waiting) == list(seqs)

    def test_on_orders_by_new_tokens(self, seq_factory):
        sched = _sched(4096, age_s=60.0)
        long_seq, mid, short = _three(seq_factory)
        _add(sched, (long_seq, mid, short))
        _arrange(sched)
        assert list(sched.waiting) == [short, mid, long_seq]

    def test_aged_requests_keep_their_place_first(self, seq_factory):
        sched = _sched(4096, age_s=5.0)
        long_seq, mid, short = _three(seq_factory)
        _add(sched, (long_seq, mid, short))
        long_seq.arrive_time -= 10.0  # waited past the cap
        _arrange(sched)
        assert list(sched.waiting) == [long_seq, short, mid]

    def test_an_aged_request_moves_ahead_of_a_single_young_one(self, seq_factory):
        sched = _sched(4096, age_s=5.0)
        long_seq, _, short = _three(seq_factory)
        _add(sched, (short, long_seq))  # a previous tick put the short one first
        long_seq.arrive_time -= 10.0
        _arrange(sched)
        assert list(sched.waiting) == [long_seq, short]

    def test_unstamped_requests_are_never_passed(self, seq_factory):
        sched = _sched(4096, age_s=5.0)
        long_seq, mid, short = _three(seq_factory)
        long_seq.arrive_time = 0.0
        _add(sched, (long_seq, mid, short))
        _arrange(sched)
        assert list(sched.waiting) == [long_seq, short, mid]

    def test_requests_owning_blocks_stay_first(self, seq_factory):
        sched = _sched(4096, age_s=60.0)
        long_seq, mid, short = _three(seq_factory)
        _add(sched, (long_seq, mid, short))
        long_seq.block_table = [0]  # e.g. a tier resume
        _arrange(sched)
        assert list(sched.waiting) == [long_seq, short, mid]

    def test_a_preemption_victim_stays_first(self, seq_factory):
        """`Scheduler.preempt` frees the victim's blocks and puts it back at
        the head; sorted behind fresh short requests it would be preempted
        again by the KV they take."""
        sched = _sched(4096, age_s=60.0)
        victim, mid, short = _three(seq_factory)
        sched.add(victim)
        sched.schedule()
        assert victim in sched.running
        assert sched.preempt(victim)
        assert not victim.block_table
        _add(sched, (mid, short))
        _arrange(sched)
        assert list(sched.waiting) == [victim, short, mid]

    def test_requests_parked_for_a_load_stay_behind(self, seq_factory):
        from atom.model_engine.sequence import SequenceStatus

        sched = _sched(4096, age_s=60.0)
        long_seq, mid, short = _three(seq_factory)
        _add(sched, (long_seq, mid, short))
        short.status = SequenceStatus.WAITING_FOR_REMOTE_KVS  # shortest, yet last
        _arrange(sched)
        assert list(sched.waiting) == [mid, long_seq, short]

    def test_a_parked_request_that_owns_blocks_still_stays_behind(self, seq_factory):
        """A request parked for its load holds its blocks: it stays behind, not
        with the tier resumes in front."""
        from atom.model_engine.sequence import SequenceStatus

        sched = _sched(4096, age_s=60.0)
        long_seq, mid, short = _three(seq_factory)
        _add(sched, (long_seq, mid, short))
        short.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
        short.block_table = [0]
        _arrange(sched)
        assert list(sched.waiting) == [mid, long_seq, short]

    def test_aborted_requests_sort_first_to_be_reclaimed(self, seq_factory):
        from atom.model_engine.sequence import SequenceStatus

        sched = _sched(4096, age_s=60.0)
        long_seq, mid, short = _three(seq_factory)
        _add(sched, (long_seq, mid, short))
        long_seq.status = SequenceStatus.ABORTED
        _arrange(sched)
        assert list(sched.waiting) == [long_seq, short, mid]

    def test_cached_prefix_counts_as_short(self, seq_factory):
        sched = _sched(4096, age_s=60.0)
        sched.block_manager.can_allocate_memoized = lambda seq: (
            150 if len(seq.token_ids) == 600 else 0
        )
        long_seq, mid, short = _three(seq_factory)
        _add(sched, (long_seq, mid, short))
        _arrange(sched)
        # 600 tokens with 150 cached 4-token blocks compute 0.
        assert list(sched.waiting) == [long_seq, short, mid]

    def test_a_replayed_hit_sorts_by_the_tokens_the_reserve_counts(
        self, seq_factory, monkeypatch
    ):
        """A model with per-request state starts a hit's forward below the hit
        (`BlockManager.replay_start`); the sort ranks a head by the tokens it
        would compute from there, as the reserve counts them."""
        sched = _sched(4096, age_s=60.0, reserve=4096, enable_prefix_caching=True)
        bm = sched.block_manager
        prefix = list(range(100, 136))  # 9 blocks of 4
        first = seq_factory(prefix)
        bm.allocate(first, 0)
        bm.hash_blocks(first, len(prefix))
        bm.deallocate(first)
        hot = seq_factory(prefix + [500, 501, 502, 503])  # 4 past the hit
        fresh = seq_factory(list(range(2000, 2006)))  # 6
        hot.arrive_time = fresh.arrive_time = time.time()
        _add(sched, (fresh, hot))
        # Pure attention: the forward starts at the hit.
        _arrange(sched)
        assert list(sched.waiting) == [hot, fresh]
        assert _reserve(sched, 4096) == 4 + 6
        # The hit replays two blocks: 12 tokens from 28.
        monkeypatch.setattr(
            bm, "replay_start", lambda seq, start, *, hit: max(start - 8 * hit, 0)
        )
        assert _reserve(sched, 4096) == 12 + 6
        _arrange(sched)
        assert list(sched.waiting) == [fresh, hot]

    def test_only_the_head_is_ordered(self, seq_factory):
        sched = _sched(4096, age_s=60.0)
        sched.prefill_order.depth = 2
        long_seq, mid, short = _three(seq_factory)
        _add(sched, (long_seq, mid, short))
        _arrange(sched)
        assert list(sched.waiting) == [mid, long_seq, short]

    def test_admission_takes_the_short_one_when_budget_is_tight(self, seq_factory):
        sched = _sched(256, age_s=60.0)
        long_seq, mid, short = _three(seq_factory)
        _add(sched, (long_seq, mid, short))
        batch, _ = sched.schedule()
        # 40 + 200 fit whole; FIFO would give the whole budget to the long
        # prompt's first chunk.
        assert list(batch.req_ids)[:2] == [short.id, mid.id]
        assert list(batch.num_scheduled_tokens)[:2] == [40, 200]


BUDGET = 256  # partial chunks are floored onto a 64-token grid


def _empty_output():
    return ScheduledBatchOutput(
        req_ids=[],
        token_ids=[],
        num_rejected=None,
        num_bonus=None,
        draft_token_ids=None,
    )


def _long_then_short(sched, seq_factory, short_len=64):
    """A 900-token prompt takes the first step alone; a short one arrives."""
    long_seq = seq_factory(list(range(900)))
    sched.add(long_seq)
    batch1, _ = sched.schedule()
    assert list(batch1.num_scheduled_tokens) == [BUDGET]
    sched.postprocess(list(sched.running), _empty_output(), batch=batch1)
    assert long_seq.is_partial_prefill
    short = seq_factory(list(range(5000, 5000 + short_len)))
    sched.add(short)
    batch2, _ = sched.schedule()
    return long_seq, short, batch2


def _reserve_sched(reserve):
    return _sched(BUDGET, reserve=reserve, blocks=800, max_len=2048)


class TestPartialReserve:
    def test_off_short_request_waits_for_the_long_prefill(self, seq_factory):
        sched = _reserve_sched(0)
        long_seq, short, batch2 = _long_then_short(sched, seq_factory)
        assert list(batch2.req_ids) == [long_seq.id]
        assert list(batch2.num_scheduled_tokens) == [BUDGET]
        assert short in sched.waiting

    def test_on_short_request_rides_beside_the_long_prefill(self, seq_factory):
        sched = _reserve_sched(128)
        long_seq, short, batch2 = _long_then_short(sched, seq_factory)
        # The head needs 64: the partial leaves them, the short prompt is
        # admitted whole in the same step.
        assert list(batch2.req_ids) == [long_seq.id, short.id]
        assert list(batch2.num_scheduled_tokens) == [192, 64]
        assert short not in sched.waiting

    def test_a_head_that_would_not_finish_in_the_reserve_gets_none(self, seq_factory):
        sched = _reserve_sched(128)
        long_seq, short, batch2 = _long_then_short(sched, seq_factory, short_len=150)
        # 150 new tokens do not fit the 128 reserve: admitting it would only
        # start another partial, so the running prefill keeps the budget.
        assert list(batch2.req_ids) == [long_seq.id]
        assert list(batch2.num_scheduled_tokens) == [BUDGET]
        assert short in sched.waiting

    def test_no_reserve_without_waiting_requests(self, seq_factory):
        sched = _reserve_sched(128)
        long_seq = seq_factory(list(range(900)))
        sched.add(long_seq)
        batch1, _ = sched.schedule()
        sched.postprocess(list(sched.running), _empty_output(), batch=batch1)
        batch2, _ = sched.schedule()
        assert list(batch2.num_scheduled_tokens) == [BUDGET]

    def test_no_reserve_when_no_slot_is_free(self, seq_factory):
        sched = _reserve_sched(128)
        sched.max_num_seqs = 1
        long_seq, short, batch2 = _long_then_short(sched, seq_factory)
        assert list(batch2.req_ids) == [long_seq.id]
        assert list(batch2.num_scheduled_tokens) == [BUDGET]
        assert short in sched.waiting

    def test_no_reserve_when_the_head_cannot_be_allocated(self, seq_factory):
        sched = _reserve_sched(128)
        sched.block_manager.can_allocate_memoized = lambda seq, probe=None: -1
        *_, batch2 = _long_then_short(sched, seq_factory)
        assert list(batch2.num_scheduled_tokens) == [BUDGET]

    def test_partials_keep_one_aligned_unit(self, seq_factory):
        sched = _reserve_sched(BUDGET)
        long_seq, short, batch2 = _long_then_short(sched, seq_factory, short_len=250)
        # A reserve that would leave the partial less than one 64-token unit
        # is not taken: the long prefill must not starve.
        assert list(batch2.req_ids) == [long_seq.id]
        assert list(batch2.num_scheduled_tokens) == [BUDGET]
        assert short in sched.waiting


def _partial_running(sched, seq_factory, *lens):
    """A 900-token prefill mid-way, then waiting prompts of `lens` tokens."""
    long_seq = seq_factory(list(range(900)))
    sched.add(long_seq)
    batch1, _ = sched.schedule()
    sched.postprocess(list(sched.running), _empty_output(), batch=batch1)
    heads = [
        seq_factory(list(range(5000 + 1000 * i, 5000 + 1000 * i + n)))
        for i, n in enumerate(lens)
    ]
    _add(sched, heads)
    return heads


class TestPartialReserveCount:
    """`ShortestFirstAdmission.reserve` counts the requests admission would take
    now (`Scheduler._admission_walk`), whole, in order."""

    def test_whole_heads_in_order_until_one_does_not_fit(self, seq_factory):
        sched = _reserve_sched(200)
        _partial_running(sched, seq_factory, 64, 64, 100, 8)
        # 64 + 64 fit; 100 more would not, and the 8 behind it wait their turn.
        assert _reserve(sched, BUDGET) == 128

    def test_heads_parked_this_step_are_not_counted(self, seq_factory):
        sched = _reserve_sched(200)
        a, _ = _partial_running(sched, seq_factory, 64, 40)
        sched._head_waits_on_tier_lookup = lambda seq: seq is a
        assert _reserve(sched, BUDGET) == 40

    def test_heads_that_exactly_fill_the_reserve_are_counted(self, seq_factory):
        sched = _reserve_sched(128)
        _partial_running(sched, seq_factory, 64, 64)
        assert _reserve(sched, BUDGET) == 128

    def test_parked_heads_skipped_only_as_far_as_phase_2_walks(self, seq_factory):
        sched = _reserve_sched(200)
        *_, c = _partial_running(sched, seq_factory, 64, 64, 40)
        sched._head_waits_on_tier_lookup = lambda seq: seq is not c
        sched._prefix_bypass_limit = lambda: 1
        assert _reserve(sched, BUDGET) == 0

    def test_the_whole_prefill_counts_not_a_capped_chunk(self, seq_factory):
        sched = _reserve_sched(48)
        sched.long_prefill_token_threshold = 32
        _partial_running(sched, seq_factory, 64)
        # Its first chunk would be 32, but it would not finish in 48.
        assert _reserve(sched, BUDGET) == 0

    def test_a_head_the_long_prefill_cap_would_cut_ends_the_count(self, seq_factory):
        sched = _reserve_sched(200)
        sched.long_prefill_token_threshold = 32
        _partial_running(sched, seq_factory, 16, 64, 8)
        # 64 fits the reserve, but admission would prefill only 32 of it: one
        # more partial. The count stops there; the 8 behind it waits its turn.
        assert _reserve(sched, BUDGET) == 16

    def test_the_long_prefill_cap_does_not_cut_a_tier_resume(self, seq_factory):
        sched = _reserve_sched(200)
        sched.long_prefill_token_threshold = 32
        a, _ = _partial_running(sched, seq_factory, 64, 8)
        sched._tier_waiter_resume = lambda seq: (0, 0) if seq is a else None
        # Phase 2 prefills a tier resume whole, so all 64 count.
        assert _reserve(sched, BUDGET) == 72

    @pytest.mark.parametrize("num_tokens", [64, 2 * BUDGET])
    def test_a_head_with_a_tier_load_coming_is_not_counted(
        self, monkeypatch, seq_factory, num_tokens
    ):
        """Phase 2 parks it for the load, which takes no token of the step,
        however much of it HBM does not hold, and admits the one behind."""
        monkeypatch.setenv("OFFLOAD_MIN_LOAD_TOKENS", "48")
        sched = _reserve_sched(200)
        a, b = _partial_running(sched, seq_factory, num_tokens, 64)
        a.offload_joint.kv_prefix_tokens = 48  # the tier holds more than HBM
        assert _reserve(sched, BUDGET) == 64
        tier = sched.kv_connector = FakeSchedSub(is_offload=True, offload_methods=True)
        tier.admission_ready = lambda seq: True
        tier.get_num_new_matched_tokens = lambda seq: (48, True) if seq is a else (0, 0)
        tier.should_park_for_load_after_alloc = lambda seq: seq is a
        assert _reserve(sched, BUDGET) == 64
        batch, _ = sched.schedule()
        assert dict(zip(batch.req_ids, batch.num_scheduled_tokens))[b.id] == 64
        assert a.id not in batch.req_ids

    def test_a_head_whose_tier_load_is_too_short_is_counted(
        self, monkeypatch, seq_factory
    ):
        """The tier refuses a load under OFFLOAD_MIN_LOAD_TOKENS, and Phase 2
        prefills the request at once."""
        monkeypatch.setenv("OFFLOAD_MIN_LOAD_TOKENS", "49")
        sched = _reserve_sched(200)
        a, b = _partial_running(sched, seq_factory, 64, 64)
        a.offload_joint.kv_prefix_tokens = 48
        tier = sched.kv_connector = FakeSchedSub(is_offload=True, offload_methods=True)
        tier.admission_ready = lambda seq: True
        assert _reserve(sched, BUDGET) == 128
        got = _step(sched)
        assert (got[a.id], got[b.id]) == (64, 64)

    def test_a_head_that_loads_the_kv_of_its_replay_is_not_counted(self, seq_factory):
        """A bounded replay whose KV reaches further in the tier than in HBM loads
        that first (`Sequence.replay_kv_load`, set by the probe)."""
        sched = _reserve_sched(200)
        a, _ = _partial_running(sched, seq_factory, 2 * BUDGET, 64)
        assert _reserve(sched, BUDGET) == 0
        a.replay_kv_load = True
        assert _reserve(sched, BUDGET) == 64

    @pytest.mark.parametrize("is_loaded", [True, False])
    def test_a_request_whose_load_has_settled_is_counted(self, seq_factory, is_loaded):
        """It owns its blocks and prefills from where the load left it, or from
        its HBM hit after a failed one. The hit its lookup found in the tier
        stays above that and is no load to wait for."""
        sched = _reserve_sched(200)
        a, b = _partial_running(sched, seq_factory, 112 if is_loaded else 64, 64)
        tier = sched.kv_connector = FakeSchedSub(is_offload=True, offload_methods=True)
        tier.admission_ready = lambda seq: True
        bm = sched.block_manager
        assert bm.allocate(a, bm.can_allocate(a))
        a.num_cached_tokens = 48 if is_loaded else 0
        a.offload_loaded, a.offload_load_failed = is_loaded, not is_loaded
        a.offload_joint.kv_prefix_tokens = 56
        assert _reserve(sched, BUDGET) == 128
        got = _step(sched)
        assert (got[a.id], got[b.id]) == (64, 64)

    def test_a_head_that_waits_for_an_in_flight_prefix_is_not_counted(
        self, seq_factory
    ):
        """Phase 2 parks it and admits the one behind."""
        sched = _reserve_sched(200)
        a, _ = _partial_running(sched, seq_factory, 64, 40)
        sched._local_prefill_coalescing = True
        sched._waits_for_inflight_prefix = lambda seq, cached, admitted=(): seq is a
        assert _reserve(sched, BUDGET) == 40

    def test_stops_at_the_remote_kv_slots(self, seq_factory):
        """With an offload tier each request may need a slot for its load."""
        sched = _reserve_sched(200)
        _partial_running(sched, seq_factory, 64)
        sched.kv_connector = FakeSchedSub(is_offload=True, offload_methods=True)
        sched.kv_connector.admission_ready = lambda seq: True
        assert _reserve(sched, BUDGET) == 64
        sched._num_parked_remote_kv = sched.max_num_seqs - len(sched.running)
        assert _reserve(sched, BUDGET) == 0

    def test_a_small_mixed_budget_keeps_its_aligned_unit(self, seq_factory):
        sched = _reserve_sched(200)
        _partial_running(sched, seq_factory, 64)
        assert _reserve(sched, BUDGET) == 64
        # Decode-first reservation left 100: 100 - 64 is under one 64-token unit.
        assert _reserve(sched, 100) == 0


SWITCHES = pytest.mark.parametrize("age_s,reserve", [(3.0, 0), (0.0, 128)])


@SWITCHES
def test_not_with_short_first_rows(age_s, reserve):
    """ATOM_PREFILL_SHORT_FIRST_ROWS (#3644) orders `waiting` and the partials
    by its own rules: startup refuses the mix."""
    with (
        mock.patch.multiple(
            "atom.model_engine.prefill_order.envs",
            ATOM_PREFILL_SHORT_FIRST_ROWS=100,
            ATOM_PREFILL_SHORT_FIRST_LONG_ROWS=64,
        ),
        pytest.raises(ValueError, match="ATOM_PREFILL_SHORT_FIRST_ROWS"),
    ):
        _sched(4096, age_s=age_s, reserve=reserve)


@SWITCHES
@pytest.mark.parametrize(
    ("config", "what"),
    [
        ({"enable_rapidserve": True}, "--enable-rapidserve"),
        ({"scheduler_delay_factor": 0.5}, "--scheduler-delay-factor"),
        ({"enable_mixed_prefill_decode": True}, "--enable-mixed-prefill-decode"),
    ],
)
def test_refuses_a_server_the_order_is_not_for(age_s, reserve, config, what):
    """RapidServe's schedulers ask no order, with a delay factor Phase 2 may
    admit nobody of those the reserve was left for, and mixed prefill-decode
    was never run with it: the server does not start with either switch set,
    and the message names the switches set. Off, none is looked at."""
    name = (
        "ATOM_SCHED_SHORTEST_FIRST_AGE_S"
        if age_s
        else "ATOM_SCHED_PARTIAL_RESERVE_TOKENS"
    )
    with pytest.raises(ValueError, match=f"^{name} does not apply with {what};"):
        _sched(4096, age_s=age_s, reserve=reserve, **config)
    with pytest.raises(
        ValueError,
        match="^ATOM_SCHED_SHORTEST_FIRST_AGE_S and ATOM_SCHED_PARTIAL_RESERVE_TOKENS "
        f"do not apply with {what}; unset them$",
    ):
        _sched(4096, age_s=3.0, reserve=128, **config)
    assert _sched(4096, **config).prefill_order is ARRIVAL_ORDER


def _choose(age_s, reserve, **config):
    with mock.patch.multiple(
        "atom.model_engine.prefill_order.envs",
        ATOM_SCHED_SHORTEST_FIRST_AGE_S=age_s,
        ATOM_SCHED_PARTIAL_RESERVE_TOKENS=reserve,
    ):
        return choose_prefill_order(
            types.SimpleNamespace(kv_connector=object()),
            MockConfig(
                enable_rapidserve=False, **{"parallel_config": _ONE_RANK, **config}
            ),
        )


@SWITCHES
def test_runs_with_an_offload_connector(age_s, reserve):
    """The order runs beside a KV offload tier, whatever the tier's role."""
    for kv in (
        {},
        {"kv_connector": "lmcache_mp", "kv_role": "offload"},
        {"kv_connector": "lmcache_mp", "kv_role": "kv_consumer"},  # load-only tier
        {"kv_connector": "lmcache_mp", "kv_role": "kv_producer"},  # save-only tier
        {"kv_connector": "LMCache_MP", "kv_role": "offload"},
        {"kv_connector": "lmcache_offload", "kv_role": "kv_both"},
        {
            "kv_connector": "MULTI",
            "connectors": [{"kv_connector": "lmcache_mp", "kv_role": "offload"}],
        },
    ):
        order = _choose(age_s, reserve, kv_transfer_config=kv)
        assert isinstance(order, ShortestFirstAdmission)
        assert (order.age_s, order.reserve_tokens) == (age_s, reserve)


def _multi(*connectors):
    return {"kv_connector": "Multi", "connectors": list(connectors)}


@SWITCHES
@pytest.mark.parametrize(
    "kv",
    [
        {"kv_connector": "mooncake"},  # the default role is kv_producer
        {"kv_role": "kv_producer"},  # no name: the default backend, moriio
        {"kv_connector": " MoRIIO ", "kv_role": "kv_producer"},
        _multi(
            {"kv_connector": "moriio", "kv_role": "kv_producer"},
            {"kv_connector": "lmcache_offload", "kv_role": "offload"},
        ),
    ],
)
def test_runs_on_a_pd_prefill_server(age_s, reserve, kv):
    order = _choose(age_s, reserve, kv_transfer_config=kv)
    assert isinstance(order, ShortestFirstAdmission)
    assert (order.age_s, order.reserve_tokens) == (age_s, reserve)


@SWITCHES
@pytest.mark.parametrize(
    "kv",
    [
        {"kv_connector": "moriio", "kv_role": "kv_consumer"},
        # Mooncake and MoRIIO build a consumer for any role but kv_producer.
        {"kv_connector": "mooncake", "kv_role": "kv_both"},
        _multi(
            {"kv_connector": " MoRIIO ", "kv_role": "kv_both"},
            {"kv_connector": "lmcache_mp", "kv_role": "offload"},
        ),
        # A nested `Multi`: the factory walks it as deep.
        _multi(_multi({"kv_connector": "mooncake", "kv_role": "kv_consumer"})),
        _multi(
            {"kv_connector": "mooncake", "kv_role": "kv_producer"},
            {"kv_connector": "moriio", "kv_role": "kv_consumer"},
        ),
    ],
)
def test_refuses_a_pd_decode_instance(age_s, reserve, kv):
    """Its queue holds receives, which compute nothing there."""
    with pytest.raises(ValueError, match="does not apply with a P/D decode instance"):
        _choose(age_s, reserve, kv_transfer_config=kv)


@SWITCHES
def test_refuses_data_parallelism(age_s, reserve):
    """The sort runs before the delayer reads the queue."""
    ranks = types.SimpleNamespace(data_parallel_size=2)
    with pytest.raises(ValueError, match="DP > 1"):
        _choose(age_s, reserve, parallel_config=ranks)


class _Clock:
    """The time the order and the blocked-head walk read, advanced by hand."""

    def __init__(self, monkeypatch):
        self.now = 1000.0
        clock = types.SimpleNamespace(time=self.read, monotonic=self.read)
        monkeypatch.setattr("atom.model_engine.prefill_order.time", clock)
        monkeypatch.setattr("atom.model_engine.scheduler.time.monotonic", self.read)

    def read(self):
        return self.now


@pytest.fixture
def clock(monkeypatch):
    return _Clock(monkeypatch)


@pytest.fixture
def prefill_server(monkeypatch):
    """Builds the scheduler of a P/D prefill server, over MoRIIO's connector."""
    monkeypatch.setattr(
        "atom.utils.forward_context.get_kvconnector",
        lambda role, config: moriio.MoRIIOConnectorScheduler(config),
    )

    def build(**options):
        config = {
            "kv_transfer_config": {"kv_connector": "moriio", "kv_role": "kv_producer"},
            "tensor_parallel_size": 1,
            "parallel_config": types.SimpleNamespace(
                data_parallel_size=1, data_parallel_rank=0
            ),
            "enable_prefix_caching": True,
            "max_num_seqs": 16,
        }
        return _sched(BUDGET, **{**config, **options})

    return build


def _prompt(seq_factory, first_token, num_tokens, arrive_time):
    """A prompt that shares no prefix with one of another `first_token`."""
    seq = seq_factory([first_token, *range(100, 100 + num_tokens - 1)])
    seq.arrive_time = arrive_time
    return seq


def _step(sched):
    """One prefill step: the tokens each request got, by id."""
    batch, _ = sched.schedule()
    sched.postprocess(list(sched.running), _empty_output(), batch=batch)
    return dict(zip(batch.req_ids, map(int, batch.num_scheduled_tokens)))


class TestPrefillServer:
    """The order on a P/D prefill server, whose Phase 2 also walks past a head
    held at the connector's admission gate and one short of the pool."""

    def test_short_requests_ride_beside_a_long_prefill(
        self, prefill_server, seq_factory, clock
    ):
        sched = prefill_server(age_s=60.0, reserve=128)
        long_seq = _prompt(seq_factory, 1, 900, clock.now)
        sched.add(long_seq)
        assert _step(sched) == {long_seq.id: BUDGET}
        mid = _prompt(seq_factory, 2, 150, clock.now)
        short = _prompt(seq_factory, 3, 64, clock.now)
        _add(sched, (mid, short))
        # The short one passes the 150, which does not fit the reserve.
        assert _step(sched) == {long_seq.id: 192, short.id: 64}

    @pytest.mark.parametrize("age_s,starts", [(5.0, True), (1e6, False)])
    def test_a_stream_of_short_requests_starves_no_long_prompt(
        self, prefill_server, seq_factory, clock, age_s, starts
    ):
        """Every step brings a request that fills it. The age cap alone lets
        the long prompt start; from then on the reserve is all the stream
        takes from it."""
        sched = prefill_server(age_s=age_s, reserve=128, blocks=20000)
        long_seq = _prompt(seq_factory, 1, 900, clock.now)
        sched.add(long_seq)
        got = []
        for i in range(20):
            sched.add(_prompt(seq_factory, 10 + 2 * i, BUDGET, clock.now))
            sched.add(_prompt(seq_factory, 11 + 2 * i, 60, clock.now))
            got.append(_step(sched).get(long_seq.id, 0))
            sched.running = type(sched.running)(
                seq for seq in sched.running if seq.is_partial_prefill
            )
            clock.now += 1.0
        first = next((i for i, tokens in enumerate(got) if tokens), None)
        assert first == (5 if starts else None)
        if starts:
            assert sum(got) == 900
            assert got.index(0, first) - first <= 900 // (BUDGET - 128) + 1

    def test_a_head_held_at_the_admission_gate_is_not_counted(
        self, prefill_server, seq_factory
    ):
        """And the heads behind it pay for none of the ones held."""
        sched = prefill_server(reserve=200)
        *held, ready = _partial_running(sched, seq_factory, 64, 64, 64, 40)
        sched.kv_connector.admission_ready = lambda seq: seq not in held
        sched._prefix_bypass_limit = lambda: 1
        assert _reserve(sched, BUDGET) == 40
        assert ready.id in _step(sched)

    def test_a_head_short_of_the_pool_is_passed_for_as_long_as_phase_2_does(
        self, prefill_server, seq_factory, clock
    ):
        """900 tokens hold 225 of the 270 blocks: the 200-token head waits for
        them, and the 40 behind it fit."""
        sched = prefill_server(reserve=200, blocks=270)
        big, small = _partial_running(sched, seq_factory, 200, 40)
        assert _reserve(sched, BUDGET) == 40
        assert small.id in _step(sched)  # Phase 2 starts the head's window
        late = _prompt(seq_factory, 9, 24, clock.now)
        sched.add(late)
        clock.now += 4.9
        assert _reserve(sched, BUDGET) == 24
        clock.now += 0.2
        assert _reserve(sched, BUDGET) == 0
        got = _step(sched)
        assert late.id not in got and big.id not in got

    def test_behind_a_passed_head_the_gate_held_requests_spend_the_bound(
        self, prefill_server, seq_factory, clock
    ):
        """Three entries behind the head that is short of the pool: the last
        is reached with a bound of three."""
        sched = prefill_server(reserve=200, blocks=270)
        _, *held, _ = _partial_running(sched, seq_factory, 200, 64, 64, 40)
        sched.kv_connector.admission_ready = lambda seq: seq not in held
        sched._prefix_bypass_limit = lambda: 2
        assert _reserve(sched, BUDGET) == 0
        sched._prefix_bypass_limit = lambda: 3
        assert _reserve(sched, BUDGET) == 40

    def test_heads_short_of_the_pool_are_passed_as_far_as_phase_2_walks(
        self, prefill_server, seq_factory, clock
    ):
        sched = prefill_server(reserve=200, blocks=270)
        _partial_running(sched, seq_factory, 200, 200, 40)
        sched._prefix_bypass_limit = lambda: 1
        assert _reserve(sched, BUDGET) == 0
        sched._prefix_bypass_limit = lambda: 2
        assert _reserve(sched, BUDGET) == 40


@pytest.mark.parametrize("trial", range(300))
def test_the_reserve_is_what_phase_2_then_admits(monkeypatch, seq_factory, trial):
    """Generated queues behind a long prefill in progress: requests that fit,
    held at the admission gate, short of the pool, with a pending tier lookup
    or a shared prefix on its way; on a P/D prefill server, which walks past a
    blocked head, or not; under bypass bounds of 0, 1 and 16.

    Phase 2 is asked twice. Left the whole reserve, it admits the requests the
    count should hold: those that finish, up to the first that does not. Left
    the count, it admits these and no other, and leaves none of it."""
    monkeypatch.setattr(
        "atom.kv_transfer.disaggregation.blocked_head_walk.WALK_PAST_MAX_S", 1e9
    )
    budget, cap = 1024, 512
    chunked = 8000  # tokens of the prefill in progress

    def step(reserve):
        rng = random.Random(trial)
        kinds = rng.choices(
            "sgblp", [6, rng.choice([1, 9]), 2, 1, 1], k=rng.randint(1, 40)
        )
        sched = _sched(
            budget,
            reserve=cap,
            max_len=8192,
            blocks=chunked // 4 + rng.choice([60, 150, 5000]),
            max_num_seqs=rng.choice([3, 6, 64]),
        )
        if rng.random() < 0.7:
            sched.blocked_head_walk = BlockedHeadWalk()
        bypass = rng.choice([0, 1, 16])
        sched._prefix_bypass_limit = lambda: bypass
        sched.add(seq_factory(list(range(chunked))))
        _step(sched)
        # Sizes on the chunk grid: the partial then takes exactly the rest.
        queue = [
            seq_factory([10000 + i, *range(64 * rng.choice([1, 1, 2, 3, 6]) - 1)])
            for i in range(len(kinds))
        ]
        _add(sched, queue)
        of = {seq.id: kind for seq, kind in zip(queue, kinds)}
        bm = sched.block_manager
        evaluate = bm._evaluate
        bm._evaluate = lambda seq, *args, **kwargs: (
            -1 if of.get(seq.id) == "b" else evaluate(seq, *args, **kwargs)
        )
        bm.shared_prefix_pending = lambda seq: of.get(seq.id) == "p"
        conn = sched.kv_connector = FakeSchedSub()
        conn.admission_ready = lambda seq: of.get(seq.id) != "g"
        conn.lookup_pending = conn.lookup_would_defer = lambda seq: (
            of.get(seq.id) == "l"
        )
        counted = _reserve(sched, budget)
        if reserve is not None:
            sched.prefill_order.reserve = lambda *_: reserve
        got = _step(sched)
        # In the order of the queue: whole prefills, and what a last one got.
        took = [(queue.index(s), got[s.id], s.num_tokens) for s in queue if s.id in got]
        return counted, took

    counted, left_the_cap = step(cap)
    whole = list(itertools.takewhile(lambda row: row[1] == row[2], left_the_cap))
    assert counted == sum(tokens for _, tokens, _ in whole)
    _, left_the_count = step(None)
    assert left_the_count == whole
