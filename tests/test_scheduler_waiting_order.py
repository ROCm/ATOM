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
from test_scheduler_early_load import _Connector

from atom.model_engine.prefill_order import (
    ARRIVAL_ORDER,
    ShortestFirstAdmission,
    choose_prefill_order,
    choose_step_limit,
)
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import Replay, SequenceStatus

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


CAP = "ATOM_SCHED_PREFILL_CONTEXT_CAP_TOKENS"


def _prompts(sched, seq_factory, *lens):
    seqs = [
        seq_factory(list(range(10_000 * i, 10_000 * i + n)))
        for i, n in enumerate(lens, start=1)
    ]
    _add(sched, seqs)
    return seqs


def _capped_step(sched):
    """The requests of the next prefill step, with its bookkeeping."""
    out = sched.schedule()
    if out is None:
        return []
    batch, scheduled = out
    sched.postprocess(list(sched.running), _empty_output(), batch=batch)
    return list(scheduled.values())


@pytest.mark.parametrize(
    "cap, taken",
    [
        (0, [0, 1, 2, 3]),
        (700, [0, 1]),  # 301 + 301 and no third: nor the one behind it
        (639, [0]),  # each takes 320, whole hash blocks of 32
        (640, [0, 1]),
        (100, [0]),  # a step's first is taken however long it is
    ],
)
def test_context_cap_ends_admission_at_what_does_not_fit(
    monkeypatch, seq_factory, cap, taken
):
    monkeypatch.setenv(CAP, str(cap))
    sched = _sched(4096)
    sched.block_manager.hash_block_size = 32
    seqs = _prompts(sched, seq_factory, 301, 301, 301, 40)
    assert _capped_step(sched) == [seqs[i] for i in taken]
    assert list(sched.waiting) == seqs[len(taken) :]
    if cap:
        assert _capped_step(sched)[0] is seqs[len(taken)]


def test_context_cap_counts_cached_prefixes(monkeypatch, seq_factory):
    """A request of 320 tokens, 316 of them cached, beside one of 100."""
    monkeypatch.setenv(CAP, "400")
    sched = _sched(4096, enable_prefix_caching=True)
    bm = sched.block_manager
    before = seq_factory(list(range(20_000, 20_316)))
    bm.can_allocate(before)
    bm.allocate(before)
    bm.hash_blocks(before, 316)
    first, cached = _prompts(sched, seq_factory, 100, 320)
    probe = sched._probe_local_prefill_work(sched._prefill_limits())
    assert probe == (True, 104, 1, False)
    assert _capped_step(sched) == [first]
    assert _capped_step(sched) == [cached] and cached.prefix_cache_hit_tokens == 316


@pytest.mark.parametrize("short_first", [False, True])
def test_context_cap_counts_the_prompts_in_progress(
    monkeypatch, seq_factory, short_first
):
    """Also where the prefill order resumes them after admission. Nothing behind the
    request left out starts, so its turn comes when they are done."""
    monkeypatch.setenv(CAP, "300")
    if short_first:
        monkeypatch.setenv("ATOM_PREFILL_SHORT_FIRST_ROWS", "200")
        monkeypatch.setenv("ATOM_PREFILL_SHORT_FIRST_LONG_ROWS", "128")
    sched = _sched(256, long_prefill_token_threshold=128)
    (long,) = _prompts(sched, seq_factory, 1000)
    assert _capped_step(sched) == [long]
    head = seq_factory(list(range(50_000, 50_120)))
    sched.add(head)
    steps = []
    while head not in (steps or [[]])[-1] and len(steps) < 12:
        i = len(steps)
        sched.add(seq_factory(list(range(60_000 + 1000 * i, 60_040 + 1000 * i))))
        steps.append(_capped_step(sched))
    assert steps[:-1] == [[long]] * 7 and steps[-1][0] is head


@pytest.mark.parametrize(
    "length, cap, short_first",
    [(1000, 376, False), (1000, 376, True), (250, 372, True)],  # 256 or 252, and 120
)
def test_context_cap_counts_a_prompt_in_progress_once(
    monkeypatch, seq_factory, length, cap, short_first
):
    """Up to its next chunk's end, never past its own."""
    monkeypatch.setenv(CAP, str(cap))
    if short_first:
        monkeypatch.setenv("ATOM_PREFILL_SHORT_FIRST_ROWS", "120")
        monkeypatch.setenv("ATOM_PREFILL_SHORT_FIRST_LONG_ROWS", "128")
    sched = _sched(256, long_prefill_token_threshold=128)
    (long,) = _prompts(sched, seq_factory, length)
    assert _capped_step(sched) == [long]
    head = seq_factory(list(range(50_000, 50_120)))
    sched.add(head)
    assert set(_capped_step(sched)) == {long, head}


def test_context_cap_looks_at_nothing_while_it_is_off():
    off = choose_step_limit(MockConfig())
    assert off.count_fitting(None, None, [1, 2]) == 2
    assert off.fits(None, None, None, 1) and off.admits(None, None, None, 1)


def test_context_cap_counts_a_replays_rows_too(monkeypatch, seq_factory):
    """They come on top of the long-prefill cap: a chunk from 64 ends at 256."""
    monkeypatch.setenv(CAP, "300")
    sched = _sched(256, long_prefill_token_threshold=128)
    (long,) = _prompts(sched, seq_factory, 1000)
    assert _capped_step(sched) == [long]
    long.num_cached_tokens, long.replay = 64, Replay(128, False, (), 64)
    fits = [sched.step_limit.admits(sched, {}, [], tokens) for tokens in (44, 48)]
    assert fits == [True, False]


def test_context_cap_ignores_a_prompt_that_cannot_run_yet(monkeypatch, seq_factory):
    """Under PP one waits for its checkpoint while later passes are built."""
    monkeypatch.setenv(CAP, "600")
    sched = _sched(256, pipeline_parallel_size=2, enable_prefix_caching=True)
    blocks = sched.block_manager
    monkeypatch.setattr(
        blocks, "checkpoint_cut", lambda seq, *_: 256 * (seq.num_prompt_tokens == 1000)
    )
    monkeypatch.setattr(blocks, "checkpoint_when_scheduled", lambda seq, end: False)
    (long,) = _prompts(sched, seq_factory, 1000)
    assert list(sched.schedule()[1].values()) == [long]
    assert sched._checkpoint_holds == {long.id: 256}
    head = seq_factory(list(range(50_000, 50_190)))
    sched.add(head)
    assert list(sched.schedule()[1].values()) == [head]


def test_context_cap_holds_back_prompts_in_progress(monkeypatch, seq_factory):
    """Prompts whose first chunks fit all grow: one that does not fit any more waits
    for those in front of it, and nothing behind it, new or not, takes its room."""
    sched = _sched(384, long_prefill_token_threshold=128)
    both = _prompts(sched, seq_factory, 500, 500)
    assert [_capped_step(sched) for _ in range(3)] == [both] * 3  # no cap
    monkeypatch.setenv(CAP, "700")
    sched = _sched(384, long_prefill_token_threshold=128)
    a, b, c = _prompts(sched, seq_factory, 500, 500, 300)
    steps = [_capped_step(sched), _capped_step(sched)]
    new = seq_factory(list(range(50_000, 50_040)))
    sched.add(new)
    steps += [_capped_step(sched) for _ in range(5)]
    assert steps == [[a, b, c], [a, b], [a], [a], [b, c, new], [b], [c]]


def test_no_tokens_are_kept_for_a_head_the_context_cap_leaves_out(
    monkeypatch, seq_factory
):
    """Two heads of 60 tokens, 40 of them cached: one fits beside the 512."""
    monkeypatch.setenv(CAP, "600")
    sched = _sched(256, reserve=128)
    (long,) = _prompts(sched, seq_factory, 2000)
    assert _capped_step(sched) == [long]
    _prompts(sched, seq_factory, 60, 60)
    sched.block_manager.can_allocate_memoized = lambda seq: 10
    assert _reserve(sched, 256) == 20
    # Nor behind a tier hit that it leaves out, where Phase 2 ends.
    (hit,) = _prompts(sched, seq_factory, 120)
    hit.offload_joint.kv_prefix_tokens = 100
    sched.waiting.rotate(1)
    assert _reserve(sched, 256) == 0
    # Chunks of 40: the hit's ends at 80 and the long prompt's at 296, so all fit.
    sched.long_prefill_token_threshold = 40
    assert _reserve(sched, 256) == 40
    # Without that, a long hit's first chunk is a step at most, from where it starts:
    # 512 + 296 for the hit, which is not counted for the head behind it. Behind another
    # head both count: 512 + 60 + 80.
    for cap, lengths, kept in (
        (868, (1000, 60), 20),
        (800, (1000, 60), 0),
        (640, (60, 80, 60), 20),
    ):
        monkeypatch.setenv(CAP, str(cap))
        sched = _sched(256, reserve=128)
        (long,) = _prompts(sched, seq_factory, 2000)
        assert _capped_step(sched) == [long]
        hit = _prompts(sched, seq_factory, *lengths)[-2]
        sched.block_manager.can_allocate_memoized = lambda seq: 10
        hit.offload_joint.kv_prefix_tokens = hit.num_tokens - 10
        assert _reserve(sched, 256) == kept


@pytest.mark.parametrize("receives", [True, False])
def test_context_cap_lets_receives_start(monkeypatch, seq_factory, receives):
    """A P/D receive computes nothing here. A tier load is left out like the prefill
    it becomes if the tier refuses it, before it takes blocks or a lookup's answer."""
    monkeypatch.setenv(CAP, "300")
    sched = _sched(4096)
    first, loads = _prompts(sched, seq_factory, 300, 300)
    conn = sched.kv_connector = _Connector()
    conn.supports_early_load = False
    conn.get_num_new_matched_tokens = lambda seq: (200 * (seq is loads), seq is loads)
    conn.should_park_partial_prefill_for_load = lambda seq: False
    conn.runs_no_prefill = lambda seq: receives and seq is loads
    assert _capped_step(sched) == [first]
    assert (loads.id in conn.allocs, conn.cancelled) == (receives, [])
    _capped_step(sched)
    assert loads.status == SequenceStatus.WAITING_FOR_REMOTE_KVS


def test_context_cap_weighs_a_waiting_prompt_by_its_first_chunk(
    monkeypatch, seq_factory
):
    monkeypatch.setenv(CAP, "300")
    sched = _sched(256)
    seqs = _prompts(sched, seq_factory, 128, 1000)
    assert _capped_step(sched) == seqs  # 128 + 128


def test_no_early_load_starts_behind_a_request_that_waits_for_the_context_cap(
    monkeypatch, seq_factory
):
    """Its own may: it computes nothing yet. Once it runs, any may again."""
    monkeypatch.setenv(CAP, "300")
    monkeypatch.setenv("OFFLOAD_MIN_LOAD_TOKENS", "0")
    sched = _sched(4096)
    conn = sched.kv_connector = _Connector()
    conn.match, conn.ready = (0, False), False  # no lookup has answered yet
    conn.should_park_partial_prefill_for_load = lambda seq: False
    first, held = _prompts(sched, seq_factory, 300, 300)
    assert _capped_step(sched) == [first]
    behind = seq_factory(list(range(50_000, 50_300)))
    sched.add(behind)
    conn.match, conn.ready = (200, True), True
    assert sched._early_load_tier_prefixes() == 1
    assert held.block_table and not behind.block_table
    sched.abort_request(behind.id)
    sched.finished_recving_kv_req_ids.append(held.id)
    assert _capped_step(sched) == [held]
    later = seq_factory(list(range(60_000, 60_300)))
    sched.add(later)
    assert sched._early_load_tier_prefixes() == 1 and later.block_table


def test_requests_the_context_cap_leaves_out_do_not_keep_the_ramp_going(
    monkeypatch, seq_factory
):
    monkeypatch.setenv(CAP, "450")
    sched = _sched(4096)
    _prompts(sched, seq_factory, 200, 200, 200)
    limits = sched._prefill_limits()
    assert sched._probe_local_prefill_work(limits) == (True, 600, 2, False)
    # A prompt in progress counts up to its next chunk's end, as for admission, also
    # where both fill the step.
    for cap, new, work in (
        (376, 120, (True, 248, 1, False)),
        (375, 120, (True, 248, 0, False)),
        (384, 128, (True, 256, 1, False)),
        (383, 128, (True, 256, 0, False)),
    ):
        monkeypatch.setenv(CAP, str(cap))
        sched = _sched(256, long_prefill_token_threshold=128)
        (long,) = _prompts(sched, seq_factory, 1000)
        assert _capped_step(sched) == [long]
        sched.add(seq_factory(list(range(50_000, 50_000 + new))))
        assert sched._probe_local_prefill_work(sched._prefill_limits()) == work


def test_context_cap_is_refused_with_rapidserve(monkeypatch):
    monkeypatch.setenv("ATOM_SCHED_PREFILL_CONTEXT_CAP_TOKENS", "700")
    with pytest.raises(ValueError, match="rapidserve"):
        _sched(4096, enable_rapidserve=True)
