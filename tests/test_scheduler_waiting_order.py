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

ATOM_SCHED_SHORTEST_FIRST_TIER_HIT and ATOM_SCHED_PARTIAL_RESERVE_SKIP_LONG: the
order past what a tier load brings, and admission past a long request.
"""

import time
import types
from unittest import mock

import pytest
from conftest import MockConfig
from test_scheduler_early_load import _Connector

from atom.model_engine.prefill_order import (
    ARRIVAL_ORDER,
    ShortestFirstAdmission,
    choose_prefill_order,
)
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler

# The real `Config` always has `parallel_config`; the test stand-in carries it.
_ONE_RANK = types.SimpleNamespace(data_parallel_size=1)


def _sched(budget, *, age_s=0.0, reserve=0, blocks=2000, max_len=4096, **config):
    with mock.patch.multiple(
        "atom.model_engine.prefill_order.envs",
        ATOM_SCHED_SHORTEST_FIRST_AGE_S=age_s,
        ATOM_SCHED_PARTIAL_RESERVE_TOKENS=reserve,
        ATOM_SCHED_SHORTEST_FIRST_TIER_HIT=config.pop("tier_hit", False),
        ATOM_SCHED_PARTIAL_RESERVE_SKIP_LONG=config.pop("skip_long", False),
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


def _tier(loads):
    """A tier that has answered which tokens it would bring a request, by id."""
    tier = _Connector()
    tier.supports_early_load = tier._do_load = False  # nobody else parks for a load
    tier.loadable_tier_span = lambda seq, hbm_tokens: loads.get(seq.id)
    tier.get_num_new_matched_tokens = lambda seq: (
        loads[seq.id].stop if seq.id in loads else 0,
        seq.id in loads,
    )
    tier.should_park_for_load_after_alloc = lambda seq: seq.id in loads
    return tier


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
        sched = _sched(4096, age_s=60.0, tier_hit=on)
        long_seq, mid, short = _three(seq_factory)
        _add(sched, (long_seq, mid, short))
        # 16 to compute before the load and 20 after it.
        sched.kv_connector = _tier({long_seq.id: range(16, 580)})
        # HBM holds 172 of the 200, the tier nothing: 28.
        sched.block_manager.can_allocate_memoized = lambda seq: 43 * (seq is mid)
        _arrange(sched)
        order = [mid, long_seq, short] if on else [mid, short, long_seq]
        assert list(sched.waiting) == order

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


def _partial_running(sched, seq_factory, *lens, running=900):
    """A `running`-token prefill mid-way, then waiting prompts of `lens` tokens."""
    long_seq = seq_factory(list(range(running)))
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

    @pytest.mark.parametrize(
        ("on", "start", "given", "tokens"),
        [
            (False, 0, {}, 0),  # its whole prompt ends the count
            (True, 0, {}, 64),  # computes nothing, but asks for a chunk unit
            (True, 64, {"hbm": 64, "replay": 64}, 128),  # or for two, to pass its hit
            (True, 100, {"asked": 192}, 140),  # asks for two and computes 100
            (True, 100, {"cap": 64}, 0),  # the cap would cost it the load
            (True, 100, {"cut": 64}, 0),  # and so would a checkpoint at 64
            (True, 0, {"image": {}}, 0),  # it prefills whole, load or not
            (True, 192, {"hbm": 64, "asked": 192}, 176),  # no load: computes 176
        ],
    )
    def test_a_head_the_tier_answered_for(self, seq_factory, on, start, given, tokens):
        """ATOM_SCHED_SHORTEST_FIRST_TIER_HIT: it counts with what takes it to where its
        load starts, and the 40 behind it count as well."""
        sched = _reserve_sched(200, tier_hit=on)
        a, _ = _partial_running(sched, seq_factory, 240, 40)
        sched.kv_connector = _tier({a.id: range(start, 192)})
        sched.long_prefill_token_threshold = given.get("cap", 0)
        a.multimodal_data = given.get("image")
        a.offload_joint.kv_prefix_tokens = given.get("asked", 0)
        bm, back = sched.block_manager, given.get("replay", 0)
        bm.can_allocate_memoized = lambda seq: given.get("hbm", 0) // 4 * (seq is a)
        bm.replay_start = lambda seq, start, *, hit: max(start - back, 0)
        bm.checkpoint_cut = lambda *_, **__: given.get("cut", 0)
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

    def test_a_small_mixed_budget_keeps_its_aligned_unit(self, seq_factory):
        sched = _reserve_sched(200)
        _partial_running(sched, seq_factory, 64)
        assert _reserve(sched, BUDGET) == 64
        # Decode-first reservation left 100: 100 - 64 is under one 64-token unit.
        assert _reserve(sched, 100) == 0


ALONE = {"skip_long": False, "tier_hit": True}


class TestSkipLong:
    """ATOM_SCHED_PARTIAL_RESERVE_SKIP_LONG, in the second step of a 900-token prompt."""

    def _step(self, seq_factory, *lens, running=900, waited=0.0, start=0, **settings):
        """Prompts of `lens` tokens wait, and the tier has answered for that of 700.
        Returns the scheduler and what the step gives each prompt, by its length."""
        cap, waits, loaded = (settings.pop(k, 0) for k in ("cap", "waits", "loaded"))
        settings = {"age_s": 60.0, "skip_long": True, "reserve": 128} | settings
        sched = _sched(settings.pop("budget", BUDGET), **{"blocks": 800} | settings)
        sched.prefill_order.depth = 1  # as behind more requests than the sort orders
        heads = _partial_running(sched, seq_factory, *lens, running=running)
        for seq in heads:
            seq.arrive_time = time.time() - waited
            # Asked about before: the tier holds too little of it to load.
            seq.offload_joint.kv_prefix_tokens = 16 * (seq.num_tokens == 150)
        sched.long_prefill_token_threshold = cap
        sched._local_prefill_coalescing = bool(waits)
        sched._waits_for_inflight_prefix = lambda seq, cached: (
            seq.num_tokens == waits and cached < 680
        )
        sched._is_offload_prefill_resume = lambda seq: seq.num_tokens == loaded
        loads = {s.id: range(start, 680) for s in heads if s.num_tokens == 700}
        sched.kv_connector = _tier(loads)
        batch, seqs = sched.schedule()
        sched.postprocess(list(seqs.values()), _empty_output(), batch=batch)
        given = {s.num_tokens: "load" for s in heads if s.block_table}
        tokens = zip(seqs.values(), batch.num_scheduled_tokens)
        return sched, given | {s.num_tokens: int(n) for s, n in tokens}

    @pytest.mark.parametrize(
        ("lens", "case", "given"),
        [
            # However many there are, and whatever else admission would hold them for.
            ((*[150] * 20, 64), {"waits": 150}, {900: 192, 64: 64}),
            ((10, 150, 40), {"skip_long": False}, {900: 192, 10: 10}),
            ((10, 150, 100), {"loaded": 150}, {900: 192, 10: 10}),
            # The prompt in progress leaves room: one more starts, as without the switch.
            ((150, 64), {"cap": 64}, {900: 64, 150: 64, 64: 64}),
            ((150, 64), {"cap": 64, "waited": 60.0}, {900: 64, 150: 64, 64: 64}),
            # HBM has no room for the 400: those behind would take what it waits for.
            ((10, 400, 40), {"blocks": 300}, {900: 192, 10: 10}),
            # Past the age nobody goes before it, not even in the 54 tokens left.
            ((10, 150, 40), {"waited": 60.0}, {900: 192, 10: 10}),
            # Without an age or a reserve nobody is passed over.
            ((700, 150), {"age_s": 0.0}, {900: 256}),
            ((150, 40), {"reserve": 0, "budget": 300}, {900: 256}),
            # The prompt in progress keeps a chunk unit: 240 would not leave it one.
            ((240, 40), {"reserve": 256}, {900: 192, 40: 40}),
            # A load starts in one chunk unit, which a cold prompt does not take, and
            # leaves it to those behind. It takes a seat: the fourth has none.
            ((800, 10, 700), {}, {900: 128, 10: 10, 700: "load"}),
            ((700, 150), {"waited": 60.0}, {900: 192, 700: "load"}),
            ((700, 41, 42), {"reserve": 96}, {900: 128, 41: 41, 42: 42, 700: "load"}),
            ((*[700] * 4, 70), {}, {900: 192, 700: "load"}),
            ((*[700] * 3, 100), ALONE, {900: 192, 700: "load"}),
            # It waits for a prompt in progress only past what the tier brings.
            ((700,), {"waits": 700}, {900: 192, 700: "load"}),
            # It does not cost the short prompt its room.
            ((192, 700), {"reserve": 192}, {900: 64, 192: 192}),
            # Its 150 tokens before the load do not fit: none of them, not some.
            ((700, 64), {"start": 150}, {900: 192, 64: 64}),
        ],
    )
    def test_who_runs_beside_a_chunked_prefill(self, seq_factory, lens, case, given):
        assert self._step(seq_factory, *lens, **case)[1] == given

    def test_a_probe_passes_over_nobody(self, seq_factory):
        """It runs ahead of the step: after one that the last chunk of a prompt filled,
        the delayer would find nobody to prefill and hold for good."""
        sched, _ = self._step(seq_factory, 800, running=512)
        assert sched.prefill_order.passes_over and not sched._partial_prefill_count
        assert sched._can_admit_head_prefill(sched._unreserved_prefill_limits)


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
