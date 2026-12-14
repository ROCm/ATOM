# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Short requests first (ATOM_PREFILL_SHORT_FIRST_ROWS, `prefill_order.py`).

In arrival order a rank's prefill step goes first to the chunks of the long
prompts in progress, and a short request behind them waits a step per round.
With the switch on the order is a two-tier key: a preemption victim and a
request that ATOM_PREFILL_SHORT_FIRST_MAX_SKIPS steps have overtaken stay in
arrival order at the front; the rest goes by the prefill work left, the
requests with at most ATOM_PREFILL_SHORT_FIRST_ROWS new tokens left ahead of
the longer prompts. The long prompts in progress keep
ATOM_PREFILL_SHORT_FIRST_LONG_ROWS tokens of every step.

The schedulers below take 16 tokens a step, a long prompt 8 of them.
"""

from types import SimpleNamespace

import pytest
from conftest import MockConfig

from atom.model_engine import prefill_order
from atom.model_engine.prefill_delayer import PrefillDecision
from atom.model_engine.prefill_order import ARRIVAL_ORDER, ShortFirstOrder
from atom.model_engine.scheduler import DecodeScheduler, Scheduler
from atom.model_engine.sequence import SequenceStatus
from atom.utils import envs

SWITCHES = {
    "ATOM_PREFILL_SHORT_FIRST_ROWS": 0,
    "ATOM_PREFILL_SHORT_FIRST_LONG_ROWS": 4096,
    "ATOM_PREFILL_SHORT_FIRST_MAX_SKIPS": 32,
}


def _sched(monkeypatch, rows=None, long_rows=8, max_skips=None, **overrides):
    for name, value in zip(SWITCHES, (rows, long_rows, max_skips)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, str(value))
    config = {
        "max_num_seqs": 64,
        "num_kvcache_blocks": 400,
        "kv_cache_block_size": 4,
        "max_model_len": 256,
        "max_num_batched_tokens": 16,
        "long_prefill_token_threshold": 8,
        "enable_rapidserve": False,
    }
    config.update(overrides)
    return Scheduler(MockConfig(**config))


def _step(sched):
    """One prefill step: what was scheduled, as (request, tokens) in batch
    order, with the forward's bookkeeping applied as postprocess leaves it."""
    batch, seqs = sched.schedule()
    taken = []
    for seq, tokens in zip(seqs.values(), batch.num_scheduled_tokens):
        taken.append((seq, int(tokens)))
        seq.num_cached_tokens += int(tokens)
        partial = seq.num_cached_tokens < seq.num_prompt_tokens
        if not partial:
            seq.append_token(99)
        if partial != seq.is_partial_prefill:
            sched._partial_prefill_count += 1 if partial else -1
            seq.is_partial_prefill = partial
    return taken


def _prompt(seq_factory, first, length):
    return seq_factory(list(range(first, first + length)))


def _shorts(seq_factory, tick, n=4):
    first = 10_000 + 100 * tick
    return [_prompt(seq_factory, first + 10 * i, 4) for i in range(n)]


def _tokens(taken):
    return [tokens for _, tokens in taken]


def _ahead(sched, left=None):
    """What the order counts for the requests ahead of the long prompts, with
    `left` tokens of the step for them (the whole step by default): its walk
    of `waiting`, then its count."""
    order = sched.prefill_order
    left = sched.max_num_batched_tokens if left is None else left
    return order._ahead(sched, order._order_waiting(sched), left)


def _two_long_two_short(sched, seq_factory):
    a = _prompt(seq_factory, 1000, 40)
    b = _prompt(seq_factory, 2000, 40)
    c = _prompt(seq_factory, 3000, 4)
    d = _prompt(seq_factory, 4000, 4)
    sched.extend([a, b, c, d])
    return a, b, c, d


def test_the_switches_default_to_arrival_order(monkeypatch):
    for name, value in SWITCHES.items():
        monkeypatch.delenv(name, raising=False)
        assert getattr(envs, name) == value
    assert Scheduler(MockConfig()).prefill_order is ARRIVAL_ORDER
    # Nor is the value of a switch that is off checked.
    assert _sched(monkeypatch, rows=0, long_rows=4096).prefill_order is ARRIVAL_ORDER


@pytest.mark.parametrize("rows", [None, 0])
def test_off_is_arrival_order(monkeypatch, seq_factory, rows):
    """Unset or 0: the long prompts' chunks fill every step until they are
    done, and the short-first order is never built."""
    monkeypatch.setattr(
        prefill_order,
        "ShortFirstOrder",
        lambda *args: pytest.fail("the switch is off"),
    )
    sched = _sched(monkeypatch, rows=rows, long_rows=None)
    a, b, c, d = _two_long_two_short(sched, seq_factory)
    for _ in range(5):
        assert _step(sched) == [(a, 8), (b, 8)]
    assert _step(sched) == [(c, 4), (d, 4)]


def test_short_requests_go_ahead_of_long_prompts(monkeypatch, seq_factory):
    sched = _sched(monkeypatch, rows=4)
    a, b, c, d = _two_long_two_short(sched, seq_factory)
    assert _step(sched) == [(c, 4), (d, 4), (a, 8)]
    for _ in range(4):
        assert _step(sched) == [(a, 8), (b, 8)]
    assert _step(sched) == [(b, 8)]


def test_long_prompts_in_progress_go_before_waiting_long_ones(monkeypatch, seq_factory):
    """What the short requests leave of a step goes to the long prompts in
    progress first, then to a long one still waiting."""
    sched = _sched(monkeypatch, rows=4, max_num_batched_tokens=32)
    p1 = _prompt(seq_factory, 1000, 40)
    p2 = _prompt(seq_factory, 2000, 40)
    sched.extend([p1, p2])
    assert _step(sched) == [(p1, 8), (p2, 8)]
    waiting_long = _prompt(seq_factory, 3000, 40)
    s1 = _prompt(seq_factory, 4000, 4)
    s2 = _prompt(seq_factory, 5000, 4)
    sched.extend([waiting_long, s1, s2])
    assert _step(sched) == [(p1, 8), (p2, 8), (s1, 4), (s2, 4), (waiting_long, 8)]


def test_long_prompt_in_progress_keeps_its_tokens_of_every_step(
    monkeypatch, seq_factory
):
    """Short requests arrive faster than a step can take them. The long prompt
    in progress keeps its 8 tokens of every step, so it advances as in arrival
    order and no step overtakes it."""
    sched = _sched(monkeypatch, rows=4)
    a = _prompt(seq_factory, 1000, 40)
    sched.add(a)
    assert _step(sched) == [(a, 8)]
    for tick in range(4):
        sched.extend(_shorts(seq_factory, tick))
        taken = _step(sched)
        assert taken[0] == (a, 8)
        assert _tokens(taken) == [8, 4, 4]
    assert sched.prefill_order.skips(a) == 0
    assert _tokens(_step(sched)) == [4, 4, 4, 4]


def test_a_queue_of_short_requests_alone_overtakes_nobody(monkeypatch, seq_factory):
    """Twenty short requests and no long one: they are taken in arrival order,
    so no step gives a later arrival what an earlier one waits for, and none
    of them ages towards the front tier."""
    sched = _sched(monkeypatch, rows=4, max_skips=3)
    shorts = _shorts(seq_factory, 0, n=20)
    sched.extend(shorts)
    for step in range(5):
        assert _step(sched) == [(seq, 4) for seq in shorts[4 * step : 4 * step + 4]]
        assert [sched.prefill_order.skips(seq) for seq in shorts] == [0] * 20


def test_a_long_prompt_is_admitted_after_exactly_max_skips_overtakes(
    monkeypatch, seq_factory
):
    """The bound on starving a long prompt. A standing backlog of short
    requests overtakes it once a step; after ATOM_PREFILL_SHORT_FIRST_MAX_SKIPS
    of those it is ahead of them, in arrival order, until its prefill is
    done."""
    sched = _sched(monkeypatch, rows=4, max_skips=3)
    a = _prompt(seq_factory, 1000, 40)
    b = _prompt(seq_factory, 2000, 40)
    sched.extend([a, b])
    order = sched.prefill_order
    for tick in range(3):
        sched.extend(_shorts(seq_factory, tick))
        assert _tokens(_step(sched)) == [4, 4, 4, 4]
        assert (order.skips(a), order.skips(b)) == (tick + 1, tick + 1)
    for tick in range(3, 8):
        sched.extend(_shorts(seq_factory, tick))
        assert _step(sched) == [(a, 8), (b, 8)]
    assert (order.skips(a), order.skips(b)) == (3, 3)
    assert _tokens(_step(sched)) == [4, 4, 4, 4]


def test_arrival_is_the_request_clock_not_its_id(monkeypatch, seq_factory):
    """Every frontend worker numbers its own requests, so a later arrival can
    carry the smaller id: who overtakes whom goes by `arrive_time`."""
    sched = _sched(monkeypatch, rows=4, max_skips=1)
    shorts = _shorts(seq_factory, 0, n=8)  # created first: the smaller ids
    long = _prompt(seq_factory, 1000, 40)
    long.arrive_time = 1.0
    for at, seq in enumerate(shorts):
        seq.arrive_time = 2.0 + at
    assert long.id > max(seq.id for seq in shorts)
    sched.add(long)
    sched.extend(shorts)
    assert _step(sched) == [(seq, 4) for seq in shorts[:4]]
    assert sched.prefill_order.skips(long) == 1
    assert _step(sched)[0] == (long, 8)


@pytest.mark.parametrize("where", ["running", "waiting"])
def test_repeated_short_arrivals_do_not_starve_a_long_prompt(
    monkeypatch, seq_factory, where
):
    sched = _sched(monkeypatch, rows=4, max_skips=2)
    long = _prompt(seq_factory, 1000, 64)
    sched.add(long)
    if where == "running":
        assert _step(sched) == [(long, 8)]
    history = []
    for tick in range(12):
        if not long.is_partial_prefill and long not in sched.waiting:
            break
        sched.extend(_shorts(seq_factory, tick))
        history.append(dict(_step(sched)).get(long, 0))
    assert long.num_cached_tokens == 64
    if where == "running":
        assert all(tokens == 8 for tokens in history)
        assert sched.prefill_order.skips(long) == 0
    else:
        assert history[:2] == [0, 0]
        assert all(tokens == 8 for tokens in history[2:])
        assert sched.prefill_order.skips(long) == 2


def test_a_long_prompt_in_progress_that_gets_nothing_ages_too(monkeypatch, seq_factory):
    """Two long prompts in progress and a standing backlog of short requests:
    the tokens held for long prompts go to the older one, the short requests
    overtake the other every step, and after the bound it resumes ahead of
    them."""
    sched = _sched(monkeypatch, rows=4, max_skips=2)
    p1 = _prompt(seq_factory, 1000, 64)
    p2 = _prompt(seq_factory, 2000, 64)
    sched.extend([p1, p2])
    assert _step(sched) == [(p1, 8), (p2, 8)]
    order = sched.prefill_order
    for tick in range(2):
        sched.extend(_shorts(seq_factory, tick))
        taken = _step(sched)
        assert taken[0] == (p1, 8)
        assert p2 not in dict(taken)
        assert (order.skips(p1), order.skips(p2)) == (0, tick + 1)
    sched.extend(_shorts(seq_factory, 2))
    assert _step(sched) == [(p2, 8), (p1, 8)]


def test_a_prompt_in_progress_with_little_left_is_a_short_request(
    monkeypatch, seq_factory
):
    """The key is the work left: a prompt in progress down to its last
    ATOM_PREFILL_SHORT_FIRST_ROWS tokens resumes with the short requests,
    ahead of the other long prompt, which gets the tokens held for it."""
    sched = _sched(monkeypatch, rows=8)
    p1 = _prompt(seq_factory, 1000, 40)
    p2 = _prompt(seq_factory, 2000, 24)
    sched.extend([p1, p2])
    for _ in range(2):
        assert _step(sched) == [(p1, 8), (p2, 8)]
    sched.extend(_shorts(seq_factory, 0, n=2))
    assert _step(sched) == [(p2, 8), (p1, 8)]


def test_a_prompt_held_at_a_checkpoint_is_neither_resumed_nor_overtaken(
    monkeypatch, seq_factory
):
    """Phase 1 skips a prompt whose next chunk waits for a checkpoint to be
    filed (`Scheduler._checkpoint_holds`, pipeline parallelism). The order
    leaves it out too, and a step it could not be in does not count against
    it."""
    sched = _sched(monkeypatch, rows=4, max_skips=1)
    held = _prompt(seq_factory, 1000, 40)
    other = _prompt(seq_factory, 2000, 40)
    sched.extend([held, other])
    assert _step(sched) == [(held, 8), (other, 8)]
    sched._checkpoint_holds[held.id] = held.num_cached_tokens
    for tick in range(3):
        sched.extend(_shorts(seq_factory, tick, n=2))
        taken = _step(sched)
        assert taken[0] == (other, 8)
        assert held not in dict(taken)
    assert sched.prefill_order.skips(held) == 0
    del sched._checkpoint_holds[held.id]
    sched.extend(_shorts(seq_factory, 3, n=2))
    assert _step(sched)[0] == (held, 8)


def test_long_prompt_takes_its_chunk_when_no_seat_is_free(monkeypatch, seq_factory):
    """Phase 2 admits a waiting request only into a free seat of `running`.
    Short requests that find none are not this step's, so nothing is held for
    them: the long prompt in progress takes its whole chunk, as in arrival
    order, not just the tokens held for it. With one seat free, one short
    request's tokens are left. Here a step is 24 tokens, a long prompt's chunk
    16 and 8 are held for it."""
    sched = _sched(
        monkeypatch,
        rows=4,
        max_num_seqs=5,
        max_num_batched_tokens=24,
        long_prefill_token_threshold=16,
    )
    decoding = _shorts(seq_factory, 0)
    sched.extend(decoding)
    assert _tokens(_step(sched)) == [4, 4, 4, 4]
    long = _prompt(seq_factory, 1000, 96)
    sched.add(long)
    assert _step(sched) == [(long, 16)]
    assert len(sched.running) == sched.max_num_seqs
    shorts = _shorts(seq_factory, 1)
    sched.extend(shorts)
    assert _step(sched) == [(long, 16)]
    assert list(sched.waiting) == shorts
    sched.running.remove(decoding[0])  # a decode ends
    assert _step(sched) == [(long, 16), (shorts[0], 4)]
    assert _step(sched) == [(long, 16)]
    # Three more end: the three short requests get in, and the long prompt
    # leaves them their 12 tokens.
    for seq in decoding[1:]:
        sched.running.remove(seq)
    assert _step(sched) == [(long, 12), *((seq, 4) for seq in shorts[1:])]


def test_a_free_seat_is_the_front_tier_s_first(monkeypatch, seq_factory):
    """One seat, a short request and behind it a long prompt that has reached
    the bound: Phase 2 admits the long prompt, so its chunk is what the long
    prompt in progress leaves of the step, not the short request's 4 tokens."""
    sched = _sched(
        monkeypatch,
        rows=4,
        max_skips=1,
        max_num_seqs=6,
        max_num_batched_tokens=24,
        long_prefill_token_threshold=16,
    )
    in_progress = _prompt(seq_factory, 1000, 96)
    sched.add(in_progress)
    assert _step(sched) == [(in_progress, 16)]
    aged = _prompt(seq_factory, 2000, 40)
    shorts = _shorts(seq_factory, 0, n=5)
    sched.extend([aged, *shorts])
    # Five seats: the short requests ask 20 of the 24 tokens, four get in.
    assert _step(sched) == [(in_progress, 8), *((seq, 4) for seq in shorts[:4])]
    assert list(sched.waiting) == [shorts[4], aged]
    assert sched.prefill_order.skips(aged) == 1
    assert _step(sched) == [(in_progress, 8), (aged, 16)]


def test_long_prompt_leaves_only_what_the_kv_pool_can_take(monkeypatch, seq_factory):
    """Phase 2 allocates as it admits and stops at the first request the pool
    no longer takes. Each short request fits the one free block on its own;
    together only the first does, so only its 4 tokens are left for it and the
    long prompt in progress takes its whole chunk."""
    sched = _sched(
        monkeypatch,
        rows=4,
        max_num_batched_tokens=24,
        long_prefill_token_threshold=16,
        num_kvcache_blocks=25,
    )
    long = _prompt(seq_factory, 1000, 96)  # 24 of the 25 blocks
    sched.add(long)
    assert _step(sched) == [(long, 16)]
    shorts = _shorts(seq_factory, 0)
    sched.extend(shorts)
    assert _step(sched) == [(long, 16), (shorts[0], 4)]
    assert list(sched.waiting) == shorts[1:]


def test_a_request_that_prefills_in_one_piece_is_left_all_or_nothing(
    monkeypatch, seq_factory
):
    """Phase 2 puts a request that cannot be chunked back, and stops
    admitting, when the step has less left than all of it. One at the front
    that does not fit beside the tokens held for the long prompt is left
    nothing, so the long prompt in progress takes its whole chunk, as in
    arrival order. Here a step is 256 tokens, a long prompt's chunk 128 and
    64 are held for it."""
    sched = _sched(
        monkeypatch,
        rows=8,
        long_rows=64,
        max_skips=1,
        max_num_batched_tokens=256,
        long_prefill_token_threshold=128,
        max_model_len=512,
    )
    long = _prompt(seq_factory, 1000, 400)
    sched.add(long)
    assert _step(sched) == [(long, 128)]
    whole = seq_factory(
        list(range(2000, 2200)), multimodal_data={"pixel_values": object()}
    )
    shorts = _shorts(seq_factory, 0, n=2)
    sched.extend([whole, *shorts])
    assert _step(sched) == [(long, 128), (shorts[0], 4), (shorts[1], 4)]
    assert sched.prefill_order.skips(whole) == 1
    # In the front tier now: 200 tokens in one piece, 192 beside the held 64.
    assert _step(sched) == [(long, 128)]
    assert list(sched.waiting) == [whole]


def test_a_request_cut_short_is_left_what_lands_on_the_chunk_grid(
    monkeypatch, seq_factory
):
    """Phase 2 floors a chunk it cuts short onto the 64-token chunk grid, and
    admits none under one grid step into a batch that has tokens already."""
    sched = _sched(
        monkeypatch,
        rows=200,
        max_num_batched_tokens=256,
        long_prefill_token_threshold=0,
        max_model_len=512,
    )
    sched.add(_prompt(seq_factory, 1000, 200))
    assert _ahead(sched, left=200) == (200, sched._chunk_cost(0, 200))
    assert _ahead(sched, left=150) == (128, sched._chunk_cost(0, 128))
    assert _ahead(sched, left=40) == (0, 0.0)


def test_a_chunk_that_would_not_pass_the_hit_is_left_nothing(monkeypatch, seq_factory):
    """A replayed hit starts its forward below the hit. A chunk cut so short
    that it ends at or below the hit only recomputes rows the cache holds:
    Phase 2 puts the request back for a step with more room."""
    sched = _sched(
        monkeypatch,
        rows=200,
        max_num_batched_tokens=256,
        long_prefill_token_threshold=0,
        max_model_len=512,
        enable_prefix_caching=True,
    )
    bm = sched.block_manager
    prefix = list(range(100, 228))
    first = seq_factory(prefix)
    bm.allocate(first, 0)
    bm.hash_blocks(first, len(prefix))
    bm.deallocate(first)
    hot = seq_factory(prefix + list(range(500, 572)))
    sched.add(hot)
    assert _ahead(sched) == (72, sched._chunk_cost(128, 72))
    # The whole hit is replayed: 200 rows from 0, of which 100 fit; 64 on the
    # grid, which ends below the hit at 128.
    monkeypatch.setattr(bm, "replay_start", lambda seq, start, *, hit: 0)
    assert _ahead(sched, left=200) == (200, sched._chunk_cost(0, 200))
    assert _ahead(sched, left=100) == (0, 0.0)
    assert _ahead(sched, left=192) == (192, sched._chunk_cost(0, 192))


def test_a_request_the_coalescer_makes_wait_is_left_nothing(monkeypatch, seq_factory):
    """Under the local coalescer Phase 2 defers a request whose prefix another
    request is still prefilling. Nothing is held for it or for those behind
    it, as the scheduler's own probe counts them."""
    sched = _sched(
        monkeypatch,
        rows=4,
        max_num_batched_tokens=24,
        long_prefill_token_threshold=16,
    )
    long = _prompt(seq_factory, 1000, 96)
    sched.add(long)
    assert _step(sched) == [(long, 16)]
    shorts = _shorts(seq_factory, 0)
    sched.extend(shorts)
    monkeypatch.setattr(sched, "_local_prefill_coalescing", True)
    monkeypatch.setattr(
        sched, "_waits_for_inflight_prefix", lambda seq, cached: seq is shorts[0]
    )
    assert _ahead(sched) == (0, 0.0)
    monkeypatch.setattr(sched, "_waits_for_inflight_prefix", lambda seq, cached: False)
    assert _ahead(sched) == (16, 4 * sched._chunk_cost(0, 4))


def test_a_drain_holds_the_waiting_requests_where_they_are(monkeypatch, seq_factory):
    """`admission_closed`: Phase 2 passes over every request that has produced
    no token until the drain ends. They are not reordered, nothing is held for
    them and no step counts against them."""
    sched = _sched(
        monkeypatch,
        rows=4,
        max_num_batched_tokens=24,
        long_prefill_token_threshold=16,
    )
    long = _prompt(seq_factory, 1000, 96)
    sched.add(long)
    assert _step(sched) == [(long, 16)]
    waiting_long = _prompt(seq_factory, 2000, 40)
    shorts = _shorts(seq_factory, 0)
    sched.extend([waiting_long, *shorts])
    sched.admission_closed = True
    assert _step(sched) == [(long, 16)]
    assert list(sched.waiting) == [waiting_long, *shorts]
    assert sched.prefill_order.skips(waiting_long) == 0
    sched.admission_closed = False
    assert _step(sched) == [(long, 8), *((seq, 4) for seq in shorts)]


def test_a_request_keeps_its_count_wherever_it_waits(monkeypatch, seq_factory):
    """The counts of requests that have left are dropped in a sweep, once
    they outnumber the requests the scheduler still holds. A request that
    waits keeps its count through it, behind a head without KV room too,
    where a step's walk does not reach: it is still ahead of the short
    requests afterwards."""
    sched = _sched(monkeypatch, rows=4, max_skips=1, max_num_seqs=512)
    order = sched.prefill_order
    gone = [_prompt(seq_factory, 100_000 + 100 * i, 40) for i in range(398)]
    blocked = _prompt(seq_factory, 1000, 40)
    aged = _prompt(seq_factory, 2000, 40)
    sched.extend([*gone, blocked, aged, *_shorts(seq_factory, 0)])
    assert _tokens(_step(sched)) == [4, 4, 4, 4]
    for seq in gone:
        seq.status = SequenceStatus.ABORTED
    bm = sched.block_manager
    with monkeypatch.context() as no_room:
        probe, exact = bm.can_allocate_memoized, bm.can_allocate
        no_room.setattr(
            bm,
            "can_allocate_memoized",
            lambda seq, *out: -1 if seq is blocked else probe(seq, *out),
        )
        no_room.setattr(
            bm,
            "can_allocate",
            lambda seq, *args, **kw: -1 if seq is blocked else exact(seq, *args, **kw),
        )
        assert [order.skips(seq) for seq in (gone[0], blocked, aged)] == [1, 1, 1]
        # The aborted requests leave: 400 counts for 6 requests, the sweep.
        sched.schedule()
        assert list(sched.waiting) == [blocked, aged]
        assert [order.skips(seq) for seq in (gone[0], blocked, aged)] == [0, 1, 1]
    sched.extend(_shorts(seq_factory, 1))
    assert _step(sched) == [(blocked, 8), (aged, 8)]


class _Delayer:
    """Answers the DP cost exchange with this rank's cost followed by
    `others`, and releases prefill unless told to hold."""

    max_queue_ms = None
    is_local = False

    def __init__(self, others=()):
        self.others = list(others)
        self.rank_prefill_costs = []
        self.allow = True

    def protects_decode(self, running_decode_batch: int) -> bool:
        return False

    def should_allow_prefill(
        self, prefillable, pending_tokens, prefill_cost=0.0, **kwargs
    ):
        self.rank_prefill_costs = [prefill_cost, *self.others]
        return PrefillDecision(
            allow=self.allow, prefillable_ranks=self.allow * (1 + len(self.others))
        )


def test_a_step_the_delayer_holds_overtakes_nobody(monkeypatch, seq_factory):
    sched = _sched(monkeypatch, rows=4)
    delayer = _Delayer()
    sched.set_prefill_delayer(delayer)
    long_one = _prompt(seq_factory, 1000, 40)
    sched.add(long_one)
    sched.extend(_shorts(seq_factory, 0))
    delayer.allow = False
    sched.schedule()
    assert sched.prefill_order.skips(long_one) == 0
    delayer.allow = True
    assert _tokens(_step(sched)) == [4, 4, 4, 4]
    assert sched.prefill_order.skips(long_one) == 1


def test_a_step_without_kv_room_overtakes_nobody(monkeypatch, seq_factory):
    sched = _sched(monkeypatch, rows=4, max_skips=2)
    long = _prompt(seq_factory, 1000, 40)
    sched.add(long)
    bm = sched.block_manager
    with monkeypatch.context() as no_room:
        no_room.setattr(bm, "can_allocate_memoized", lambda seq, *out: -1)
        no_room.setattr(bm, "can_allocate", lambda *args, **kwargs: -1)
        for _ in range(4):
            _batch, selected = sched.schedule()
            assert not selected
    assert sched.prefill_order.skips(long) == 0
    assert long in sched.waiting
    for tick in range(2):
        sched.extend(_shorts(seq_factory, tick))
        assert long not in dict(_step(sched))
    assert sched.prefill_order.skips(long) == 2
    assert _step(sched)[0] == (long, 8)


def test_preemption_victim_stays_ahead_of_short_requests(monkeypatch, seq_factory):
    """`Scheduler.preempt` puts its victim back in `waiting`; without the
    front tier every short request would go ahead of it."""
    sched = _sched(monkeypatch, rows=4)
    victim = _prompt(seq_factory, 1000, 40)
    sched.add(victim)
    assert _step(sched) == [(victim, 8)]
    sched.preempt(victim)
    assert victim.status == SequenceStatus.WAITING
    shorts = _shorts(seq_factory, 0)
    sched.extend(shorts)
    assert _step(sched) == [(victim, 8), (shorts[0], 4), (shorts[1], 4)]
    # Admitted again, it is a long prompt in progress like any other: the
    # short requests take the step but the tokens held for it.
    assert _step(sched) == [(victim, 8), (shorts[2], 4), (shorts[3], 4)]


def test_request_that_cannot_be_admitted_is_not_overtaken(monkeypatch, seq_factory):
    """Arrival order protects a request waiting for KV room: the reordering
    stops in front of it."""
    sched = _sched(monkeypatch, rows=4)
    long_one = _prompt(seq_factory, 1000, 40)
    s1 = _prompt(seq_factory, 2000, 4)
    blocked = _prompt(seq_factory, 3000, 40)
    s2 = _prompt(seq_factory, 4000, 4)
    sched.extend([long_one, s1, blocked, s2])
    bm = sched.block_manager
    probe, exact = bm.can_allocate_memoized, bm.can_allocate
    monkeypatch.setattr(
        bm,
        "can_allocate_memoized",
        lambda seq, *out: -1 if seq is blocked else probe(seq, *out),
    )
    monkeypatch.setattr(
        bm,
        "can_allocate",
        lambda seq, *args, **kw: -1 if seq is blocked else exact(seq, *args, **kw),
    )
    assert _step(sched) == [(s1, 4), (long_one, 8)]
    assert list(sched.waiting) == [blocked, s2]
    assert sched.prefill_order.skips(blocked) == 0


@pytest.mark.parametrize(
    "kind", ["aborted", "remote", "unschedulable", "kv", "prefix copy"]
)
def test_the_reordering_stops_at_a_request_that_is_not_admissible(
    monkeypatch, seq_factory, kind
):
    sched = _sched(monkeypatch, rows=4)
    a, short, barrier, tail = [
        _prompt(seq_factory, 1000 + i * 1000, n) for i, n in enumerate((40, 4, 40, 4))
    ]
    sched.extend([a, short, barrier, tail])
    probe = sched.block_manager.can_allocate_memoized
    seen = []

    def checked(seq, *out):
        seen.append(seq)
        return -1 if kind == "kv" and seq is barrier else probe(seq, *out)

    monkeypatch.setattr(sched.block_manager, "can_allocate_memoized", checked)
    if kind == "aborted":
        barrier.status = SequenceStatus.ABORTED
    elif kind == "remote":
        barrier.status = SequenceStatus.WAITING_FOR_REMOTE_KVS
    elif kind == "unschedulable":
        reason = sched._unschedulable_reason
        monkeypatch.setattr(
            sched,
            "_unschedulable_reason",
            lambda seq: "blocked for test" if seq is barrier else reason(seq),
        )
    elif kind == "prefix copy":
        monkeypatch.setattr(
            sched.block_manager, "shared_prefix_pending", lambda seq: seq is barrier
        )
    ahead = _ahead(sched)
    assert list(sched.waiting) == [short, a, barrier, tail]
    assert tail not in seen
    # What the request ahead of the long prompts will ask for: 4 tokens.
    assert ahead == (4, sched._chunk_cost(0, 4))
    assert sched._partial_prefill_count == 0


def test_key_is_the_work_left_after_the_prefix_hit(monkeypatch, seq_factory):
    """A long prompt whose prefix is cached has little left to prefill: it is
    a short request, whatever its length."""
    sched = _sched(monkeypatch, rows=4, enable_prefix_caching=True)
    bm = sched.block_manager
    prefix = list(range(100, 136))
    first = seq_factory(prefix)
    bm.allocate(first, 0)
    bm.hash_blocks(first, len(prefix))
    bm.deallocate(first)
    cold = _prompt(seq_factory, 1000, 40)
    hot = seq_factory(prefix + [500, 501, 502, 503])
    sched.extend([cold, hot])
    assert _step(sched) == [(hot, 4), (cold, 8)]


def _over_cost_target(monkeypatch, seq_factory, rows, others):
    """A rank of eight under DP cost balancing whose own prefill costs more
    than the group's target: a long prompt 16 tokens in and two short requests
    of 8 tokens waiting. 64 tokens a step, a long prompt at most 16 of them, 4
    held for it; a chunk costs new tokens * (context + new / 2). `others`:
    the cost each of the seven other ranks reports. Returns the scheduler and
    what the step takes."""
    monkeypatch.setenv("ATOM_DP_PREFILL_BALANCE_TOKEN_WEIGHT", "0")
    monkeypatch.setenv("ATOM_DP_PREFILL_BALANCE_SLACK", "0.1")
    monkeypatch.setenv("ATOM_DP_PREFILL_BALANCE_MIN_TOKENS", "1")
    sched = _sched(
        monkeypatch,
        rows=rows,
        long_rows=4,
        max_num_batched_tokens=64,
        long_prefill_token_threshold=16,
        enable_dp_attention=True,
        parallel_config=SimpleNamespace(data_parallel_size=8),
    )
    delayer = _Delayer(others=[1e9] * 7)
    sched.set_prefill_delayer(delayer)
    long_one = _prompt(seq_factory, 1000, 64)
    sched.add(long_one)
    assert _step(sched) == [(long_one, 16)]
    sched.extend([_prompt(seq_factory, 2000, 8), _prompt(seq_factory, 3000, 8)])
    delayer.others = [others] * 7
    return sched, _tokens(_step(sched))


def test_the_held_tokens_come_out_of_the_cost_target(monkeypatch, seq_factory):
    """The target has room for the tokens held for the long prompt, not for
    them and all the short requests ask. The long prompt takes its held
    tokens, a short request the rest, and the step stays inside the target."""
    sched, taken = _over_cost_target(monkeypatch, seq_factory, rows=8, others=71.0)
    # Own cost 16 * (16 + 8) + 2 * 8 * 4 = 448 against seven ranks at 71: the
    # target is 1.1 * 945 / 8 = 129.9. Less the 64 the short requests ask,
    # 65.9 is 3 tokens of the long prompt; the 4 held for it are sized one
    # token up, for the rounding, at 5 * (16 + 2.5) = 92.5. That leaves 37.4:
    # one short request (32), not the other.
    assert taken == [5, 8]
    assert sched._tick_cost == pytest.approx(124.5)
    assert sched._tick_cost_limit == pytest.approx(129.9, abs=0.05)


def test_the_work_left_counts_the_rows_a_replayed_hit_recomputes(
    monkeypatch, seq_factory
):
    """A hit whose state has to be rebuilt starts its forward below the hit
    (`BlockManager.replay_start`). Those rows are prefill too: the request is
    keyed and its ask sized from where the forward starts, as Phase 2 sizes
    it."""
    sched = _sched(monkeypatch, rows=4, enable_prefix_caching=True)
    bm = sched.block_manager
    prefix = list(range(100, 136))
    first = seq_factory(prefix)
    bm.allocate(first, 0)
    bm.hash_blocks(first, len(prefix))
    bm.deallocate(first)
    hot = seq_factory(prefix + [500, 501, 502, 503])
    sched.add(hot)
    assert _ahead(sched) == (4, sched._chunk_cost(36, 4))
    # The hit replays its last block: 8 rows from 32, no longer a short request.
    monkeypatch.setattr(bm, "replay_start", lambda seq, start, *, hit: start - 4 * hit)
    assert _ahead(sched) == (0, 0.0)
    sched.prefill_order.rows = 8
    assert _ahead(sched) == (8, sched._chunk_cost(32, 8))


@pytest.mark.parametrize("rows", [0, 8])
def test_a_cost_target_below_the_held_tokens_is_kept(monkeypatch, seq_factory, rows):
    """The target is less than the tokens held for the long prompt cost. The
    long prompt in progress takes what the target allows, as in arrival order,
    and nothing rides on top of it."""
    sched, taken = _over_cost_target(monkeypatch, seq_factory, rows=rows, others=8.0)
    # Against seven ranks at 8 the target is 1.1 * 504 / 8 = 69.3: 3 tokens of
    # the long prompt (3 * (16 + 1.5) = 52.5), and no short request fits in
    # the 16.8 left.
    assert taken == [3]
    assert sched._tick_cost == pytest.approx(52.5)
    assert sched._tick_cost_limit == pytest.approx(69.3)


def test_long_prompts_leave_the_cost_of_the_short_requests_ahead(
    monkeypatch, seq_factory
):
    """Under the target the long prompt in progress takes what the short
    request ahead of it does not ask for, not the whole target."""
    monkeypatch.setenv("ATOM_DP_PREFILL_BALANCE_TOKEN_WEIGHT", "0")
    monkeypatch.setenv("ATOM_DP_PREFILL_BALANCE_SLACK", "0.1")
    monkeypatch.setenv("ATOM_DP_PREFILL_BALANCE_MIN_TOKENS", "1")
    sched = _sched(
        monkeypatch,
        rows=8,
        long_rows=4,
        max_num_batched_tokens=64,
        long_prefill_token_threshold=16,
        enable_dp_attention=True,
        parallel_config=SimpleNamespace(data_parallel_size=2),
    )
    delayer = _Delayer(others=[1e9])
    sched.set_prefill_delayer(delayer)
    long_one = _prompt(seq_factory, 1000, 64)
    sched.add(long_one)
    assert _step(sched) == [(long_one, 16)]
    short = _prompt(seq_factory, 2000, 8)
    sched.add(short)
    # Own cost 416 against one rank at 204: the target is 1.1 * 620 / 2 = 341.
    # The short request asks 32 of it; 309 is 13 tokens of the long prompt
    # (13 * (16 + 6.5) = 292.5), where the whole target would be 14.
    delayer.others = [204.0]
    assert _step(sched) == [(long_one, 13), (short, 8)]
    assert sched._tick_cost_limit == pytest.approx(341.0)


@pytest.mark.parametrize("budget", [0, 4])
def test_partial_resume_honors_the_step_budget(monkeypatch, seq_factory, budget):
    sched = _sched(monkeypatch)
    seq = _prompt(seq_factory, 1000, 64)
    sched.add(seq)
    assert _step(sched) == [(seq, 8)]
    scheduled, tokens = {}, []
    counts = sched._resume_partial_prefills([seq], scheduled, tokens, 0, 0, budget)
    assert counts == (int(budget > 0), budget)
    assert tokens == ([budget] if budget else [])
    assert len(scheduled) == int(budget > 0)


@pytest.mark.parametrize("long_rows", [0, 16, 4096])
def test_refuses_held_tokens_that_cannot_work(monkeypatch, long_rows):
    """The held tokens have to leave the short requests part of the 16-token
    step."""
    with pytest.raises(ValueError, match="ATOM_PREFILL_SHORT_FIRST_LONG_ROWS"):
        _sched(monkeypatch, rows=4, long_rows=long_rows)


@pytest.mark.parametrize(
    ("config", "what"),
    [
        ({"enable_rapidserve": True}, "--enable-rapidserve"),
        ({"scheduler_delay_factor": 0.5}, "--scheduler-delay-factor"),
        ({"enable_mixed_prefill_decode": True}, "--enable-mixed-prefill-decode"),
    ],
)
def test_refuses_a_server_the_order_is_not_for(monkeypatch, config, what):
    """RapidServe's engines run schedulers that ask no order, with a delay
    factor Phase 2 may admit nobody of those a step was held for, and the
    order has not been written for a step that also decodes: the server does
    not start with the switch set, instead of ignoring it. Off, none of them
    is looked at."""
    with pytest.raises(ValueError, match=f"does not apply with {what}"):
        _sched(monkeypatch, rows=4, **config)
    assert _sched(monkeypatch, rows=0, **config).prefill_order is ARRIVAL_ORDER


def test_rapidserve_decode_scheduler_refuses_it_too(monkeypatch):
    """The decode engine builds its own scheduler, through the same check."""
    monkeypatch.setenv("ATOM_PREFILL_SHORT_FIRST_ROWS", "4")
    monkeypatch.setenv("ATOM_PREFILL_SHORT_FIRST_LONG_ROWS", "8")
    with pytest.raises(ValueError, match="does not apply with --enable-rapidserve"):
        DecodeScheduler(MockConfig(enable_rapidserve=True), disagg_cu_shm_name="")


def test_refuses_a_kv_connector(monkeypatch):
    """Not written for a connector's parked and promoted requests: a scheduler
    that has one does not start with the switch set, instead of ignoring it."""
    from atom.utils import forward_context

    monkeypatch.setattr(forward_context, "get_kvconnector", lambda *args: object())
    with pytest.raises(ValueError, match="does not apply with a KV connector"):
        _sched(monkeypatch, rows=4)


def test_the_order_is_bound_once(monkeypatch):
    sched = _sched(monkeypatch, rows=4, long_rows=8, max_skips=5)
    order = sched.prefill_order
    assert isinstance(order, ShortFirstOrder)
    assert (order.rows, order.long_rows, order.max_skips) == (4, 8, 5)
    # A later change of the environment does not reach a running scheduler.
    monkeypatch.setenv("ATOM_PREFILL_SHORT_FIRST_ROWS", "0")
    assert sched.prefill_order is order
