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

import time
import types
from unittest import mock

import pytest
from conftest import MockConfig

from atom.model_engine.prefill_order import (
    ARRIVAL_ORDER,
    ShortestFirstAdmission,
    choose_prefill_order,
)
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler

# The real `Config` always has `parallel_config`; the test stand-in carries it.
_ONE_RANK = types.SimpleNamespace(data_parallel_size=1)


def _sched(
    budget,
    *,
    age_s=0.0,
    reserve=0,
    tier_hit=False,
    blocks=2000,
    max_len=4096,
    **config,
):
    with mock.patch.multiple(
        "atom.model_engine.prefill_order.envs",
        ATOM_SCHED_SHORTEST_FIRST_AGE_S=age_s,
        ATOM_SCHED_PARTIAL_RESERVE_TOKENS=reserve,
        ATOM_SCHED_SHORTEST_FIRST_TIER_HIT=tier_hit,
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

    @pytest.mark.parametrize("on", [False, True])
    def test_a_prefix_the_tier_holds_is_not_counted(self, seq_factory, on):
        """ATOM_SCHED_SHORTEST_FIRST_TIER_HIT: 600 tokens of which the tier has
        answered for 580 compute 20, fewer than the 40-token prompt."""
        sched = _sched(4096, age_s=60.0, tier_hit=on)
        long_seq, mid, short = _three(seq_factory)
        _add(sched, (long_seq, mid, short))
        sched.kv_connector = types.SimpleNamespace(
            loadable_tier_hit=lambda seq, hbm: 580 if seq is long_seq else 0
        )
        _arrange(sched)
        first = [long_seq, short, mid] if on else [short, mid, long_seq]
        assert list(sched.waiting) == first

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


def _reserve_sched(reserve, **switches):
    return _sched(BUDGET, reserve=reserve, blocks=800, max_len=2048, **switches)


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
        sched.block_manager.can_allocate_memoized = lambda seq: -1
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


@pytest.mark.parametrize("cap", [0, 700])
def test_context_cap_leaves_the_request_that_does_not_fit(
    monkeypatch, seq_factory, cap
):
    """ATOM_SCHED_PREFILL_CONTEXT_CAP_TOKENS: 300 + 300 tokens fit 700, 300 more do
    not, 40 behind them do; what was left out heads the queue and, first in the
    next step, is taken however long it is."""
    monkeypatch.setenv("ATOM_SCHED_PREFILL_CONTEXT_CAP_TOKENS", str(cap))
    sched = _sched(4096)
    a, b, c, small = (
        seq_factory(list(range(1000 * i, 1000 * i + n)))
        for i, n in enumerate((300, 300, 300, 40))
    )
    _add(sched, (a, b, c, small))
    _, scheduled = sched.schedule()
    taken = [a, b, small] if cap else [a, b, c, small]
    assert list(scheduled.values()) == taken
    assert list(sched.waiting) == ([c] if cap else [])
    if cap:
        sched._prefill_context_cap = 100
        assert list(sched.schedule()[1].values()) == [c]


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
    """`ShortestFirstAdmission.reserve` counts only the heads admission will prefill
    now, whole, in order."""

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

    def test_a_head_with_a_tier_load_coming_is_not_counted(self, seq_factory):
        sched = _reserve_sched(200)
        a, _ = _partial_running(sched, seq_factory, 64, 40)
        a.offload_joint.kv_prefix_tokens = 48  # the tier holds more than HBM
        assert _reserve(sched, BUDGET) == 40

    @pytest.mark.parametrize("on, tokens", [(False, 0), (True, 40)])
    def test_a_head_whose_prefix_the_tier_answered_for(self, seq_factory, on, tokens):
        """ATOM_SCHED_SHORTEST_FIRST_TIER_HIT: Phase 2 starts its load and goes on,
        so the count does too; without the switch its whole prompt ends it."""
        sched = _reserve_sched(200, tier_hit=on)
        a, _ = _partial_running(sched, seq_factory, 640, 40)
        sched.kv_connector = types.SimpleNamespace(
            loadable_tier_hit=lambda seq, hbm: 576 if seq is a else 0,
            lookup_would_defer=lambda seq: False,
        )
        assert _reserve(sched, BUDGET) == tokens

    def test_stops_at_an_in_flight_prefix_wait(self, seq_factory):
        sched = _reserve_sched(200)
        a, _ = _partial_running(sched, seq_factory, 64, 40)
        sched._local_prefill_coalescing = True
        sched._waits_for_inflight_prefix = lambda seq, cached: seq is a
        # The 40 behind the waiting head is not counted either.
        assert _reserve(sched, BUDGET) == 0

    def test_stops_at_the_remote_kv_slots(self, seq_factory):
        sched = _reserve_sched(200)
        _partial_running(sched, seq_factory, 64)
        sched._num_parked_remote_kv = sched.max_num_seqs - len(sched.running)
        assert _reserve(sched, BUDGET) == 0

    @pytest.mark.parametrize(
        "switch, told, parked, line, tokens",
        [
            ("0", True, 2, "cold cold", 0),
            ("64", False, 2, "cold cold", 0),  # either may have to load
            ("64", True, 2, "cold cold", 80),  # neither has to: any free seat will do
            ("64", True, 2, "load cold", 0),  # Phase 2 ends at it
            ("64", True, 1, "load load cold", 0),  # the first takes the last such seat
            ("64", True, 1, "loaded load cold", 80),  # it runs in the seat it has
        ],
    )
    def test_only_a_head_that_has_to_load_needs_a_seat_of_its_own(
        self, seq_factory, monkeypatch, switch, told, parked, line, tokens
    ):
        """Two seats are free, and `parked` loads were promised one. With one of the
        three switches on and the tier's answers known the count is Phase 2's."""
        monkeypatch.setenv("ATOM_SCHED_PARTIAL_FIRST_TOKENS", switch)
        sched = _reserve_sched(200, tier_hit=told)
        line = line.split()
        heads = _partial_running(sched, seq_factory, *(40 for _ in line))
        kind = dict(zip(heads, line, strict=True))
        sched.kv_connector = types.SimpleNamespace(
            loadable_tier_hit=lambda seq, hbm: 32 * (kind[seq] == "load"),
            lookup_would_defer=lambda seq: False,
        )
        sched._tier_waiter_resume = lambda seq: (
            (0, 0) if kind[seq] == "loaded" else None
        )
        for seq in heads:
            seq._counted_as_inflight_load = kind[seq] == "loaded"
        sched.max_num_seqs = len(sched.running) + 2
        sched._num_parked_remote_kv = parked
        assert _reserve(sched, BUDGET) == tokens

    def test_a_small_mixed_budget_keeps_its_aligned_unit(self, seq_factory):
        sched = _reserve_sched(200)
        _partial_running(sched, seq_factory, 64)
        assert _reserve(sched, BUDGET) == 64
        # Decode-first reservation left 100: 100 - 64 is under one 64-token unit.
        assert _reserve(sched, 100) == 0


class TestSkipLong:
    """ATOM_SCHED_PARTIAL_RESERVE_SKIP_LONG: beside a chunked prefill that goes on,
    a waiting request that would not finish in the reserve waits; the shorter ones
    behind it run."""

    @staticmethod
    def _two(sched, seq_factory):
        """A 900-token prefill mid-way; 150 then 64 tokens waiting. Two steps."""
        heads = _partial_running(sched, seq_factory, 150, 64)
        batch, _ = sched.schedule()
        return heads, batch

    def test_the_short_one_behind_a_long_head_runs(self, seq_factory, monkeypatch):
        monkeypatch.setenv("ATOM_SCHED_PARTIAL_RESERVE_SKIP_LONG", "1")
        sched = _reserve_sched(128)
        (mid, short), batch = self._two(sched, seq_factory)
        assert list(batch.req_ids)[1:] == [short.id]
        assert list(batch.num_scheduled_tokens) == [192, 64]
        assert list(sched.waiting) == [mid]  # keeps its place

    def test_off_the_long_head_blocks_it(self, seq_factory):
        sched = _reserve_sched(128)
        (mid, short), batch = self._two(sched, seq_factory)
        assert list(batch.num_scheduled_tokens) == [BUDGET]
        assert list(sched.waiting) == [mid, short]

    def test_the_long_head_runs_once_no_chunked_prefill_goes_on(
        self, seq_factory, monkeypatch
    ):
        monkeypatch.setenv("ATOM_SCHED_PARTIAL_RESERVE_SKIP_LONG", "1")
        sched = _reserve_sched(128)
        (mid, _short), batch = self._two(sched, seq_factory)
        seen = []
        for _ in range(6):
            sched.postprocess(list(sched.running), _empty_output(), batch=batch)
            out = sched.schedule()
            if out is None:
                break
            batch = out[0]
            seen.append(
                dict(zip(list(batch.req_ids), list(batch.num_scheduled_tokens)))
            )
            if mid.id in seen[-1]:
                break
        # 900 = 256 + 192 + 256 + 196; the last chunk leaves less than one chunk
        # unit, so the 150 run whole in the step after it.
        assert [sum(d.values()) for d in seen] == [256, 196, 150]
        assert list(seen[-1]) == [mid.id]

    def test_a_request_that_fits_is_never_passed_over(self, seq_factory, monkeypatch):
        monkeypatch.setenv("ATOM_SCHED_PARTIAL_RESERVE_SKIP_LONG", "1")
        sched = _reserve_sched(128)
        a, b, c = _partial_running(sched, seq_factory, 64, 64, 64)
        batch, _ = sched.schedule()
        assert list(batch.req_ids)[1:] == [a.id, b.id]
        assert list(batch.num_scheduled_tokens) == [128, 64, 64]
        assert list(sched.waiting) == [c]


class TestFirstTokens:
    """ATOM_SCHED_PARTIAL_FIRST_TOKENS: a prompt that the step would cut starts with
    that many tokens at least, or in a step that holds nothing before it."""

    @pytest.mark.parametrize("first, second", [(0, 64), (64, 64), (128, 0)])
    def test_a_sliver_waits_for_the_next_step(
        self, seq_factory, monkeypatch, first, second
    ):
        monkeypatch.setenv("ATOM_SCHED_PARTIAL_FIRST_TOKENS", str(first))
        sched = _reserve_sched(128)
        whole, cut = seq_factory(list(range(180))), seq_factory(list(range(900)))
        cut.token_ids[0] = 7_000  # no shared prefix
        _add(sched, (whole, cut))
        batch, _ = sched.schedule()
        got = dict(zip(list(batch.req_ids), list(batch.num_scheduled_tokens)))
        assert got == ({whole.id: 180, cut.id: 64} if second else {whole.id: 180})
        assert (cut in sched.waiting) is not bool(second)

    def test_it_starts_in_a_step_of_its_own_whatever_the_budget(
        self, seq_factory, monkeypatch
    ):
        monkeypatch.setenv("ATOM_SCHED_PARTIAL_FIRST_TOKENS", "4096")
        sched = _reserve_sched(128)
        cut = seq_factory(list(range(900)))
        sched.add(cut)
        batch, _ = sched.schedule()
        assert list(batch.num_scheduled_tokens) == [BUDGET]

    def test_the_shorter_one_behind_it_runs(self, seq_factory, monkeypatch):
        monkeypatch.setenv("ATOM_SCHED_PARTIAL_FIRST_TOKENS", "128")
        sched = _reserve_sched(128)
        whole = seq_factory(list(range(180)))
        cut, short = (
            seq_factory(list(range(at, at + n))) for at, n in ((5000, 900), (7000, 40))
        )
        _add(sched, (whole, cut, short))
        batch, _ = sched.schedule()
        assert list(batch.req_ids) == [whole.id, short.id]
        assert list(sched.waiting) == [cut]

    def test_one_the_context_cap_leaves_out_takes_nothing_of_the_step(
        self, seq_factory, monkeypatch
    ):
        """600 tokens of the first long one are cached: with them it does not fit the cap.
        The cold one behind it starts in its place, and a short one still runs."""
        monkeypatch.setenv("ATOM_SCHED_PARTIAL_FIRST_TOKENS", "64")
        monkeypatch.setenv("ATOM_SCHED_PREFILL_CONTEXT_CAP_TOKENS", "300")
        sched = _reserve_sched(128, enable_prefix_caching=True)
        said = seq_factory(list(range(5000, 5600)))
        bm = sched.block_manager
        bm.allocate(said, 0)
        bm.hash_blocks(said, 600)
        bm.deallocate(said)
        whole, cached, cold, short = (
            seq_factory(list(range(at, at + n)))
            for at, n in ((0, 180), (5000, 900), (7000, 900), (9000, 8))
        )
        _add(sched, (whole, cached, cold, short))
        batch, _ = sched.schedule()
        assert list(batch.req_ids) == [whole.id, cold.id, short.id]
        assert list(batch.num_scheduled_tokens) == [180, 64, 8]
        assert list(sched.waiting) == [cached]


class TestReserveForShortOnes:
    """ATOM_SCHED_PARTIAL_RESERVE_LONG_TOKENS: a waiting prompt with more new tokens
    leaves the shorter ones behind it what they need of the step."""

    @staticmethod
    def _step(sched, seq_factory, *lens):
        seqs = [
            seq_factory(list(range(5000 + 1000 * i, 5000 + 1000 * i + n)))
            for i, n in enumerate(lens)
        ]
        _add(sched, seqs)
        batch, _ = sched.schedule()
        got = dict(zip(list(batch.req_ids), list(batch.num_scheduled_tokens)))
        return [got.get(s.id, 0) for s in seqs]

    def test_off_the_long_one_takes_the_step(self, seq_factory):
        assert self._step(_reserve_sched(128), seq_factory, 900, 64, 40) == [
            BUDGET,
            0,
            0,
        ]

    def test_on_the_short_ones_run_beside_its_first_chunk(
        self, seq_factory, monkeypatch
    ):
        monkeypatch.setenv("ATOM_SCHED_PARTIAL_RESERVE_LONG_TOKENS", "100")
        # 256 - 104 floored to 64-token units; what the floor leaves is nobody's.
        assert self._step(_reserve_sched(128), seq_factory, 900, 64, 40) == [
            128,
            64,
            40,
        ]

    def test_one_that_does_not_fit_the_reserve_is_not_waited_for(
        self, seq_factory, monkeypatch
    ):
        monkeypatch.setenv("ATOM_SCHED_PARTIAL_RESERVE_LONG_TOKENS", "100")
        assert self._step(_reserve_sched(80), seq_factory, 900, 64, 40) == [192, 64, 0]

    def test_one_as_long_is_not_counted_and_not_cut_too(self, seq_factory, monkeypatch):
        monkeypatch.setenv("ATOM_SCHED_PARTIAL_RESERVE_LONG_TOKENS", "100")
        assert self._step(_reserve_sched(128), seq_factory, 900, 101, 40) == [
            192,
            0,
            40,
        ]

    def test_once_one_is_cut_no_second_one_is(self, seq_factory, monkeypatch):
        """90 tokens do not fit the 64 that the first one leaves for the 40."""
        monkeypatch.setenv("ATOM_SCHED_PARTIAL_RESERVE_LONG_TOKENS", "100")
        monkeypatch.setenv("ATOM_SCHED_PARTIAL_RESERVE_SKIP_LONG", "1")
        assert self._step(_reserve_sched(80), seq_factory, 900, 90, 40) == [192, 0, 40]

    def test_one_that_must_run_whole_takes_what_it_needs(
        self, seq_factory, monkeypatch
    ):
        """An image prompt that may not be split would not start in what the short ones
        leave, and Phase 2 would end at it on every step."""
        monkeypatch.setenv("ATOM_SCHED_PARTIAL_RESERVE_LONG_TOKENS", "100")
        sched = _reserve_sched(128)
        whole, *short = (
            seq_factory(list(range(at, at + n)))
            for at, n in ((0, 200), (5000, 40), (7000, 40))
        )
        whole.multimodal_data = {"pixel_values": None}
        _add(sched, (whole, *short))
        batch, _ = sched.schedule()
        assert list(batch.req_ids) == [whole.id, short[0].id]

    def test_a_long_one_that_leaves_enough_runs_whole(self, seq_factory, monkeypatch):
        monkeypatch.setenv("ATOM_SCHED_PARTIAL_RESERVE_LONG_TOKENS", "100")
        assert self._step(_reserve_sched(128), seq_factory, 150, 64, 40) == [
            150,
            64,
            40,
        ]

    def test_beside_a_chunked_prefill_that_goes_on_it_waits(
        self, seq_factory, monkeypatch
    ):
        monkeypatch.setenv("ATOM_SCHED_PARTIAL_RESERVE_LONG_TOKENS", "100")
        monkeypatch.setenv("ATOM_SCHED_PARTIAL_RESERVE_SKIP_LONG", "1")
        sched = _reserve_sched(128)
        mid, short = _partial_running(sched, seq_factory, 600, 64)
        batch, _ = sched.schedule()
        assert list(batch.req_ids)[1:] == [short.id]
        assert list(batch.num_scheduled_tokens) == [192, 64]
        assert list(sched.waiting) == [mid]


@pytest.mark.parametrize(
    "switch, age_s",
    [
        ("ATOM_SCHED_PARTIAL_RESERVE_LONG_TOKENS", 60.0),
        ("ATOM_SCHED_PARTIAL_RESERVE_LONG_TOKENS", 0.0),
        ("ATOM_SCHED_PARTIAL_FIRST_TOKENS", 0.0),
    ],
)
def test_a_switch_of_a_rule_that_is_off_is_refused(monkeypatch, switch, age_s):
    monkeypatch.setenv(switch, "64")
    with pytest.raises(ValueError, match=switch):
        _sched(256, age_s=age_s, reserve=0)


def test_the_new_rules_are_off_by_default():
    order = _sched(4096, age_s=3.0, reserve=128).prefill_order
    assert not (order.first_tokens or order.long_tokens or order.exact)
    assert not ARRIVAL_ORDER.exact


def test_skip_long_is_off_by_default():
    assert not _sched(4096, age_s=3.0, reserve=128).prefill_order.skip_long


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
    """The order is for servers with a KV offload tier, where it was measured."""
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


@SWITCHES
@pytest.mark.parametrize(
    ("setting", "what"),
    [
        (
            {"parallel_config": types.SimpleNamespace(data_parallel_size=2)},
            "DP > 1",
        ),
        (
            {"kv_transfer_config": {"kv_connector": "mooncake"}},
            "prefill/decode disaggregation",
        ),
        (
            {"kv_transfer_config": {"kv_connector": "moriio"}},
            "prefill/decode disaggregation",
        ),
        (  # no name: the default backend, moriio
            {"kv_transfer_config": {"kv_role": "kv_producer"}},
            "prefill/decode disaggregation",
        ),
        (  # kv_both: Mooncake builds a consumer for any role but kv_producer
            {"kv_transfer_config": {"kv_connector": "mooncake", "kv_role": "kv_both"}},
            "prefill/decode disaggregation",
        ),
        (
            {
                "kv_transfer_config": {
                    "kv_connector": "Multi",
                    "connectors": [
                        {"kv_connector": " MoRIIO ", "kv_role": "kv_both"},
                        {"kv_connector": "lmcache_mp", "kv_role": "offload"},
                    ],
                }
            },
            "prefill/decode disaggregation",
        ),
        (
            {
                "kv_transfer_config": {
                    "kv_connector": "Multi",
                    "connectors": [
                        {"kv_connector": "mooncake", "kv_role": "kv_producer"},
                        {"kv_connector": "lmcache_offload", "kv_role": "offload"},
                    ],
                }
            },
            "prefill/decode disaggregation",
        ),
        (
            {
                "kv_transfer_config": {
                    "kv_connector": "moriio",
                    "kv_role": "kv_consumer",
                }
            },
            "prefill/decode disaggregation",
        ),
        (
            {
                "kv_transfer_config": {
                    "kv_connector": "multi",
                    "connectors": [
                        {"kv_connector": "mooncake", "kv_role": "kv_producer"},
                        {"kv_connector": "lmcache_offload", "kv_role": "offload"},
                    ],
                }
            },
            "prefill/decode disaggregation",
        ),
        (  # a nested `Multi`: the factory builds it, so it is walked as deep
            {
                "kv_transfer_config": {
                    "kv_connector": "multi",
                    "connectors": [
                        {
                            "kv_connector": "Multi",
                            "connectors": [
                                {"kv_connector": "mooncake", "kv_role": "kv_consumer"}
                            ],
                        }
                    ],
                }
            },
            "prefill/decode disaggregation",
        ),
    ],
)
def test_refuses_what_was_not_measured(age_s, reserve, setting, what):
    """DP (the sort runs before the delayer reads the queue) and P/D
    disaggregation (classified by connector name) were never run with the
    order."""
    with pytest.raises(ValueError, match=what):
        _choose(age_s, reserve, **setting)
