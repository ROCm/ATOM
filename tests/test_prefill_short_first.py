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
the longer prompts. With one of those waiting, admission takes them and no
other request, inside the step less ATOM_PREFILL_SHORT_FIRST_LONG_ROWS tokens
(no more than the next chunks of the long prompts in progress can take), and
those prompts take what is left.

The schedulers below take 16 tokens a step, a long prompt 8 of them.
"""

from types import SimpleNamespace

import pytest
from conftest import MockConfig

from atom.model_engine import prefill_order
from atom.model_engine.prefill_delayer import PrefillDecision
from atom.model_engine.prefill_order import ARRIVAL_ORDER, ShortFirstOrder
from atom.model_engine.scheduler import ChunkKind, DecodeScheduler, Scheduler
from atom.model_engine.sequence import SequenceStatus
from atom.utils import envs

SWITCHES = {
    "ATOM_PREFILL_SHORT_FIRST_ROWS": 0,
    "ATOM_PREFILL_SHORT_FIRST_LONG_ROWS": 4096,
    "ATOM_PREFILL_SHORT_FIRST_MAX_SKIPS": 32,
}


def _sched(monkeypatch, rows=None, long_rows=8, max_skips=None, **overrides):
    # The other order's switches: startup refuses them beside these.
    monkeypatch.delenv("ATOM_SCHED_SHORTEST_FIRST_AGE_S", raising=False)
    monkeypatch.delenv("ATOM_SCHED_PARTIAL_RESERVE_TOKENS", raising=False)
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


def _skips(sched, seq):
    """Steps that have overtaken `seq`, the last one included: the order
    charges a step when the next one starts."""
    order = sched.prefill_order
    latest, unserved = order._last_step()
    last = prefill_order._arrival(seq) < latest and any(seq is u for u in unserved)
    return order._overtaken.get(seq.id, 0) + last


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


def test_long_prompts_alone_go_as_in_arrival_order(monkeypatch, seq_factory):
    """With no request to go ahead of them the long prompts in progress are
    resumed before Phase 2 admits, and nothing is held back: step for step
    what arrival order gives."""
    steps = []
    for rows in (0, 4):
        sched = _sched(monkeypatch, rows=rows, max_num_batched_tokens=24)
        prompts = [_prompt(seq_factory, 1000 * i, 40) for i in range(1, 6)]
        taken = []
        for tick in range(12):
            if tick < len(prompts):
                sched.add(prompts[tick])
            taken.append([(prompts.index(seq), n) for seq, n in _step(sched)])
        steps.append(taken)
    assert steps[0] == steps[1]
    assert steps[1][1] == [(0, 8), (1, 8)] and steps[1][2] == [(0, 8), (1, 8), (2, 8)]


def test_a_long_prompt_still_waiting_goes_after_the_ones_in_progress(
    monkeypatch, seq_factory
):
    """With a short request waiting, Phase 2 admits the short requests and
    stops at the first long prompt: the one in progress takes the rest of the
    step, and the long prompt still waiting gets its first chunk once it is
    done, as in arrival order. Here a step is 512 tokens, 64 are held for the
    long prompt in progress and no chunk is capped."""
    sched = _sched(
        monkeypatch,
        rows=64,
        long_rows=64,
        max_num_batched_tokens=512,
        long_prefill_token_threshold=0,
        max_model_len=2048,
        num_kvcache_blocks=1000,
    )
    in_progress = _prompt(seq_factory, 10_000, 1408)
    sched.add(in_progress)
    assert _step(sched) == [(in_progress, 512)]
    waiting_long = _prompt(seq_factory, 20_000, 1408)
    shorts = [_prompt(seq_factory, 30_000 + 100 * i, 64) for i in range(3)]
    sched.extend([waiting_long, shorts[0]])
    assert _step(sched) == [(shorts[0], 64), (in_progress, 448)]
    assert list(sched.waiting) == [waiting_long]
    sched.add(shorts[1])
    assert _step(sched) == [(shorts[1], 64), (in_progress, 448)]
    # Both steps gave a later arrival prefill and the waiting prompt none.
    assert _skips(sched, waiting_long) == 2
    # No long prompt is in progress any more: nothing is held back.
    sched.add(shorts[2])
    assert _step(sched) == [(shorts[2], 64), (waiting_long, 448)]


def test_long_prompts_in_progress_take_what_admission_leaves(monkeypatch, seq_factory):
    """With a short request waiting, Phase 2 admits inside the step less the
    tokens held for the long prompts in progress, and only the requests that
    go ahead of them. The long prompts in progress take the rest: here a
    chunk of 8 each, their cap, of the 24 tokens left, and the long prompt
    still waiting none of them."""
    sched = _sched(monkeypatch, rows=4, max_num_batched_tokens=32)
    p1 = _prompt(seq_factory, 1000, 40)
    p2 = _prompt(seq_factory, 2000, 40)
    sched.extend([p1, p2])
    assert _step(sched) == [(p1, 8), (p2, 8)]
    waiting_long = _prompt(seq_factory, 3000, 40)
    s1 = _prompt(seq_factory, 4000, 4)
    s2 = _prompt(seq_factory, 5000, 4)
    sched.extend([waiting_long, s1, s2])
    assert _step(sched) == [(s1, 4), (s2, 4), (p1, 8), (p2, 8)]
    assert list(sched.waiting) == [waiting_long]
    # Nobody waits to go ahead now: the two in progress, then admission.
    assert _step(sched) == [(p1, 8), (p2, 8), (waiting_long, 8)]


def test_a_waiting_request_of_the_front_tier_goes_ahead_of_long_prompts_in_progress(
    monkeypatch, seq_factory
):
    """A preemption victim waiting, and no short request: the long prompt in
    progress is left for after admission all the same."""
    sched = _sched(monkeypatch, rows=4)
    in_progress = _prompt(seq_factory, 1000, 96)
    sched.add(in_progress)
    assert _step(sched) == [(in_progress, 8)]
    victim = _prompt(seq_factory, 2000, 40)
    sched.add(victim)
    # A long prompt like the other, and nobody to go ahead: arrival order.
    assert _step(sched) == [(in_progress, 8), (victim, 8)]
    sched.preempt(victim)
    assert _step(sched) == [(victim, 8), (in_progress, 8)]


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
        assert taken[-1] == (a, 8)
        assert _tokens(taken) == [4, 4, 8]
    assert _skips(sched, a) == 0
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
        assert [_skips(sched, seq) for seq in shorts] == [0] * 20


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
    for tick in range(3):
        sched.extend(_shorts(seq_factory, tick))
        assert _tokens(_step(sched)) == [4, 4, 4, 4]
        assert (_skips(sched, a), _skips(sched, b)) == (tick + 1, tick + 1)
    for tick in range(3, 8):
        sched.extend(_shorts(seq_factory, tick))
        assert _step(sched) == [(a, 8), (b, 8)]
    assert (_skips(sched, a), _skips(sched, b)) == (3, 3)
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
    assert _skips(sched, long) == 1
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
        assert _skips(sched, long) == 0
    else:
        assert history[:2] == [0, 0]
        assert all(tokens == 8 for tokens in history[2:])
        assert _skips(sched, long) == 2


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
    for tick in range(2):
        sched.extend(_shorts(seq_factory, tick))
        taken = _step(sched)
        assert taken[-1] == (p1, 8)
        assert p2 not in dict(taken)
        assert (_skips(sched, p1), _skips(sched, p2)) == (0, tick + 1)
    sched.extend(_shorts(seq_factory, 2))
    assert _step(sched) == [(p2, 8), (p1, 8)]


def test_prompts_resumed_before_admission_overtake_too(monkeypatch, seq_factory):
    """A step charges an overtake for prefill given to a later arrival, to one
    already in progress as much as to one it admits. `late` queues last,
    behind two long prompts that arrived before it and a short one that
    arrived after it; the three fill the step."""
    sched = _sched(monkeypatch, rows=8, max_num_batched_tokens=24)
    short = _prompt(seq_factory, 1000, 12)
    longs = [_prompt(seq_factory, 2000 + 1000 * i, 64) for i in range(2)]
    late = _prompt(seq_factory, 9000, 64)
    for at, seq in enumerate([*longs, late, short]):
        seq.arrive_time = 1.0 + at
    sched.extend([short, *longs, late])
    assert _step(sched) == [(short, 8), (longs[0], 8), (longs[1], 8)]
    assert _skips(sched, late) == 1
    # All three are in progress now, the short one with 4 tokens left; nobody
    # is admitted, and the short one overtakes `late` again.
    assert _step(sched) == [(short, 4), (longs[0], 8), (longs[1], 8)]
    assert _skips(sched, late) == 2


def test_long_prompts_resumed_before_admission_overtake_too(monkeypatch, seq_factory):
    """The same with long prompts alone, which fill the 16-token step before
    admission: `late`, the earliest arrival, is overtaken every step."""
    sched = _sched(monkeypatch, rows=4)
    longs = [_prompt(seq_factory, 2000 + 1000 * i, 64) for i in range(2)]
    late = _prompt(seq_factory, 9000, 64)
    for at, seq in enumerate([late, *longs]):
        seq.arrive_time = 1.0 + at
    sched.extend([*longs, late])
    for step in range(3):
        assert _step(sched) == [(longs[0], 8), (longs[1], 8)]
        assert _skips(sched, late) == step + 1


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
        assert taken[-1] == (other, 8)
        assert held not in dict(taken)
    assert _skips(sched, held) == 0
    del sched._checkpoint_holds[held.id]
    sched.extend(_shorts(seq_factory, 3, n=2))
    assert _step(sched)[-1] == (held, 8)


def test_long_prompt_takes_its_chunk_when_no_seat_is_free(monkeypatch, seq_factory):
    """Phase 2 admits a waiting request only into a free seat of `running`.
    Short requests that find none take nothing of the step, and the long
    prompt in progress takes its whole chunk, as in arrival order, not just
    the tokens held for it. Here a step is 24 tokens, a long prompt's chunk 16
    and 8 are held for it."""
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
    assert _step(sched) == [(shorts[0], 4), (long, 16)]
    assert _step(sched) == [(long, 16)]
    # Two more end: two short requests get in, and 16 tokens are left.
    for seq in decoding[1:3]:
        sched.running.remove(seq)
    assert _step(sched) == [(shorts[1], 4), (shorts[2], 4), (long, 16)]


def test_a_free_seat_is_the_front_tier_s_first(monkeypatch, seq_factory):
    """One seat, a short request and behind it a long prompt that has reached
    the bound: Phase 2 admits the long prompt, and the long prompt in progress
    takes what that leaves of the step."""
    sched = _sched(monkeypatch, rows=4, max_skips=1, max_num_seqs=6)
    in_progress = _prompt(seq_factory, 1000, 96)
    sched.add(in_progress)
    assert _step(sched) == [(in_progress, 8)]
    aged = _prompt(seq_factory, 2000, 40)
    shorts = _shorts(seq_factory, 0, n=3)
    sched.extend([aged, *shorts])
    # Two of the three short requests fit beside the 8 tokens held.
    assert _step(sched) == [(shorts[0], 4), (shorts[1], 4), (in_progress, 8)]
    assert list(sched.waiting) == [shorts[2], aged]
    assert _skips(sched, aged) == 1
    sched.max_num_seqs = 4  # one seat left
    assert _step(sched) == [(aged, 8), (in_progress, 8)]
    assert list(sched.waiting) == [shorts[2]]


def test_long_prompt_leaves_only_what_the_kv_pool_can_take(monkeypatch, seq_factory):
    """Phase 2 allocates as it admits and stops at the first request the pool
    no longer takes. Each short request fits the one free block on its own;
    together only the first does, and the long prompt in progress takes its
    whole chunk of what is left."""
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
    assert _step(sched) == [(shorts[0], 4), (long, 16)]
    assert list(sched.waiting) == shorts[1:]


def test_a_request_that_prefills_in_one_piece_is_left_all_or_nothing(
    monkeypatch, seq_factory
):
    """Phase 2 puts a request that cannot be chunked back, and stops
    admitting, when the step has less left than all of it. One at the front
    that does not fit beside the tokens held for the long prompt takes
    nothing, and the long prompt in progress takes its whole chunk, as in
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
    assert _step(sched) == [(shorts[0], 4), (shorts[1], 4), (long, 128)]
    assert _skips(sched, whole) == 1
    # In the front tier now: 200 tokens in one piece, 192 beside the held 64.
    assert _step(sched) == [(long, 128)]
    assert list(sched.waiting) == [whole]


def _one_long_and_shorts(monkeypatch, seq_factory, n, **config):
    """A long prompt 16 tokens in and `n` short requests of 4 tokens waiting.
    A step is 24 tokens, a long prompt's chunk 16, and 8 are held for it."""
    sched = _sched(
        monkeypatch,
        rows=4,
        max_num_batched_tokens=24,
        long_prefill_token_threshold=16,
        **config,
    )
    long = _prompt(seq_factory, 1000, 96)
    sched.add(long)
    assert _step(sched) == [(long, 16)]
    shorts = _shorts(seq_factory, 0, n=n)
    sched.extend(shorts)
    return sched, long, shorts


def test_the_long_prompt_takes_what_a_deferred_request_leaves(monkeypatch, seq_factory):
    """Under the local coalescer Phase 2 defers a request whose prefix another
    request is still prefilling. Nothing is foreseen of it: the long prompt in
    progress takes what admission left, the deferred request's tokens too."""
    sched, long, shorts = _one_long_and_shorts(monkeypatch, seq_factory, n=3)
    monkeypatch.setattr(sched, "_local_prefill_coalescing", True)
    monkeypatch.setattr(
        sched, "_wait_for_inflight_prefix", lambda seq, cached: seq is shorts[0]
    )
    assert _step(sched) == [(shorts[1], 4), (shorts[2], 4), (long, 16)]
    assert list(sched.waiting) == [shorts[0]]


@pytest.mark.parametrize("limit", [None, 64])
def test_the_long_prompt_takes_what_a_dynamic_chunk_leaves(
    monkeypatch, seq_factory, limit
):
    """Phase 2 sizes a first chunk by its own rules, the dynamic chunk limit
    of pipeline parallelism among them. Whatever it gives a short request, the
    long prompt in progress takes the rest of the step. Here a step is 256
    tokens, a chunk at most 192 and 64 are held for the long prompt."""
    sched = _sched(
        monkeypatch,
        rows=200,
        long_rows=64,
        max_num_batched_tokens=256,
        long_prefill_token_threshold=192,
        max_model_len=1024,
    )
    long = _prompt(seq_factory, 1000, 800)
    sched.add(long)
    assert _step(sched) == [(long, 192)]
    short = _prompt(seq_factory, 5000, 200)
    sched.add(short)
    if limit is None:
        assert _step(sched) == [(short, 192), (long, 64)]
        return
    monkeypatch.setattr(
        sched,
        "_dynamic_chunk_limit",
        lambda history, kind: limit if kind is ChunkKind.FIRST else None,
    )
    assert _step(sched) == [(short, 64), (long, 192)]


def test_a_drain_holds_the_waiting_requests_where_they_are(monkeypatch, seq_factory):
    """`admission_closed`: Phase 2 passes over every request that has produced
    no token until the drain ends. They are not reordered, the long prompt in
    progress is resumed as in arrival order and no step counts against them."""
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
    shorts = _shorts(seq_factory, 0, n=2)
    sched.extend([waiting_long, *shorts])
    sched.admission_closed = True
    assert _step(sched) == [(long, 16)]
    assert list(sched.waiting) == [waiting_long, *shorts]
    assert _skips(sched, waiting_long) == 0
    sched.admission_closed = False
    assert _step(sched) == [(shorts[0], 4), (shorts[1], 4), (long, 16)]
    assert list(sched.waiting) == [waiting_long]


def test_a_request_keeps_its_count_wherever_it_waits(monkeypatch, seq_factory):
    """The counts of requests that have left are dropped in a sweep, once
    they outnumber the requests the scheduler still holds. A request that
    waits keeps its count through it, behind a head without KV room too,
    where a step's walk does not reach: it is still ahead of the short
    requests afterwards."""
    sched = _sched(monkeypatch, rows=4, max_skips=1, max_num_seqs=512)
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
            lambda seq, **kw: -1 if seq is blocked else probe(seq, **kw),
        )
        no_room.setattr(
            bm,
            "can_allocate",
            lambda seq, *args, **kw: -1 if seq is blocked else exact(seq, *args, **kw),
        )
        assert [_skips(sched, seq) for seq in (gone[0], blocked, aged)] == [1, 1, 1]
        # The aborted requests leave: 400 counts for 6 requests, the sweep.
        sched.schedule()
        assert list(sched.waiting) == [blocked, aged]
        assert [_skips(sched, seq) for seq in (gone[0], blocked, aged)] == [0, 1, 1]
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
    assert _skips(sched, long_one) == 0
    delayer.allow = True
    assert _tokens(_step(sched)) == [4, 4, 4, 4]
    assert _skips(sched, long_one) == 1


def test_a_step_without_kv_room_overtakes_nobody(monkeypatch, seq_factory):
    sched = _sched(monkeypatch, rows=4, max_skips=2)
    long = _prompt(seq_factory, 1000, 40)
    sched.add(long)
    bm = sched.block_manager
    with monkeypatch.context() as no_room:
        no_room.setattr(bm, "can_allocate_memoized", lambda seq, **kw: -1)
        no_room.setattr(bm, "can_allocate", lambda *args, **kwargs: -1)
        for _ in range(4):
            _batch, selected = sched.schedule()
            assert not selected
    assert _skips(sched, long) == 0
    assert long in sched.waiting
    for tick in range(2):
        sched.extend(_shorts(seq_factory, tick))
        assert long not in dict(_step(sched))
    assert _skips(sched, long) == 2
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
    assert _step(sched) == [(shorts[2], 4), (shorts[3], 4), (victim, 8)]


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
        lambda seq, **kw: -1 if seq is blocked else probe(seq, **kw),
    )
    monkeypatch.setattr(
        bm,
        "can_allocate",
        lambda seq, *args, **kw: -1 if seq is blocked else exact(seq, *args, **kw),
    )
    assert _step(sched) == [(s1, 4), (long_one, 8)]
    assert list(sched.waiting) == [blocked, s2]
    assert _skips(sched, blocked) == 0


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

    def checked(seq):
        seen.append(seq)
        return -1 if kind == "kv" and seq is barrier else probe(seq)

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
    assert sched.prefill_order._order_waiting(sched) == 1
    assert list(sched.waiting) == [short, a, barrier, tail]
    assert tail not in seen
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


def _under_cost_target(
    monkeypatch, seq_factory, rows, others, long_prompts=1, shorts=2, min_tokens=1
):
    """A rank under DP cost balancing whose own prefill costs more than the
    group's target: a long prompt 256 tokens in and two short requests of 64
    tokens waiting. A step is 1024 tokens, a long prompt's chunk at most 256
    of them, and 64 are held for it. A chunk costs new tokens * (context +
    new / 2): a short request 2,048, the long prompt's whole chunk 98,304, and
    the 64 held for it, sized one token up for the rounding, 18,752.5.
    `others`: the cost each other rank reports. `long_prompts`: that many in
    progress, each 256 tokens further in than the next. `min_tokens`: the
    balancing floor. Returns the scheduler and the tokens the step takes."""
    monkeypatch.setenv("ATOM_DP_PREFILL_BALANCE_TOKEN_WEIGHT", "0")
    monkeypatch.setenv("ATOM_DP_PREFILL_BALANCE_SLACK", "0.1")
    monkeypatch.setenv("ATOM_DP_PREFILL_BALANCE_MIN_TOKENS", str(min_tokens))
    sched = _sched(
        monkeypatch,
        rows=rows,
        long_rows=64,
        max_num_batched_tokens=1024,
        long_prefill_token_threshold=256,
        max_model_len=2048,
        num_kvcache_blocks=1000,
        enable_dp_attention=True,
        parallel_config=SimpleNamespace(data_parallel_size=1 + len(others)),
    )
    delayer = _Delayer(others=[1e12] * len(others))
    sched.set_prefill_delayer(delayer)
    in_progress = []
    for i in range(long_prompts):
        in_progress.append(_prompt(seq_factory, 10_000 * (i + 1), 1024))
        sched.add(in_progress[-1])
        assert _step(sched) == [(seq, 256) for seq in in_progress]
    sched.extend([_prompt(seq_factory, 50_000 + 1000 * i, 64) for i in range(shorts)])
    delayer.others = list(others)
    return sched, _tokens(_step(sched))


def test_the_held_tokens_come_out_of_the_cost_target(monkeypatch, seq_factory):
    """Phase 2 runs under the group's target less the cost of the tokens held
    for the long prompt, which takes what is left of the target after it. The
    step stays inside the target."""
    sched, taken = _under_cost_target(
        monkeypatch, seq_factory, rows=64, others=[16540.0] * 7
    )
    # Own cost 98,304 + 2 * 2,048 = 102,400 against seven ranks at 16,540: the
    # target is 1.1 * 218,180 / 8 = 29,999.75. Phase 2 has 11,247.25 of it and
    # admits both short requests (4,096). The 25,903.75 left are 86 tokens of
    # the long prompt, 64 on the chunk grid (64 * (256 + 32) = 18,432).
    assert taken == [64, 64, 64]
    assert sched._tick_cost == pytest.approx(22528.0)
    assert sched._tick_cost_limit == pytest.approx(29999.75)


def test_the_held_tokens_keep_their_cost_under_a_narrow_target(
    monkeypatch, seq_factory
):
    """A target with room for little more than the tokens held for the long
    prompt: Phase 2 has the little, the long prompt its held tokens."""
    sched, taken = _under_cost_target(
        monkeypatch, seq_factory, rows=64, others=[6150.0] * 7
    )
    # The target is 1.1 * 145,450 / 8 = 19,999.375, of which Phase 2 has
    # 1,246.875: 49 tokens of the first short request (49 * 24.5 = 1,200.5).
    # The 18,798.875 left are 65 tokens of the long prompt, 64 on the grid.
    assert taken == [49, 64]
    assert sched._tick_cost == pytest.approx(19632.5)


def test_the_held_tokens_cost_what_the_first_long_prompt_would_pay(
    monkeypatch, seq_factory
):
    """Two long prompts in progress, 512 and 256 tokens in, and four short
    requests. The prompt further in goes first after admission and its tokens
    cost more: Phase 2 runs under the target less the cost of the held tokens
    at 512, not at 256."""
    sched, taken = _under_cost_target(
        monkeypatch,
        seq_factory,
        rows=64,
        others=[3347.0] * 7,
        long_prompts=2,
        shorts=4,
    )
    # Own cost 163,840 + 98,304 + 4 * 2,048 = 270,336 against seven ranks at
    # 3,347: the target is 1.1 * 293,765 / 8 = 40,392.6875. The 65 tokens held
    # cost 35,392.5 at 512 (18,752.5 at 256), so Phase 2 has 5,000.1875 of the
    # target: two of the four short requests (at 256, all four). The
    # 36,296.6875 left are 66 tokens of the first long prompt, 64 on the chunk
    # grid (64 * (512 + 32) = 34,816), and too little for the second.
    assert taken == [64, 64, 64]
    assert sched._tick_cost == pytest.approx(38912.0)
    assert sched._tick_cost_limit == pytest.approx(40392.6875)


def test_the_held_tokens_are_costed_from_where_the_forward_starts(
    monkeypatch, seq_factory
):
    """A prompt in progress whose next forward replays rows below its progress
    (`BlockManager.replay_start`) pays for its tokens from there, and so do
    the tokens held for it."""
    sched = _sched(
        monkeypatch,
        rows=4,
        long_rows=64,
        max_num_batched_tokens=1024,
        long_prefill_token_threshold=256,
    )
    long_one = _prompt(seq_factory, 1000, 96)
    long_one.num_cached_tokens = 32
    monkeypatch.setattr(
        sched.block_manager, "replay_start", lambda seq, start, *, hit: start - 8
    )
    sched._tick_cost_limit = 10_000.0
    sched.prefill_order._hold(sched, [long_one], 1)
    assert sched._tick_cost_limit == 10_000.0 - sched._chunk_cost(24, 65)


def test_replayed_rows_are_held_on_top_of_the_chunk_cap(monkeypatch, seq_factory):
    """The next chunk of a prompt still replaying a hit takes the rows below the
    hit on top of the long-prefill cap, and so much is held for it."""
    sched = _sched(monkeypatch, rows=4, long_rows=64, max_num_batched_tokens=1024)
    assert sched.long_prefill_token_threshold == 8
    long_one = _prompt(seq_factory, 1000, 96)
    long_one.num_cached_tokens = 32
    sched.prefill_order._hold(sched, [long_one], 1)
    assert sched.prefill_order.held == 8
    long_one.replay = SimpleNamespace(until=48)
    sched.prefill_order._hold(sched, [long_one], 1)
    assert sched.prefill_order.held == 48 - 32 + 8


@pytest.mark.parametrize("rows", [0, 64])
def test_a_cost_target_below_the_held_tokens_is_kept(monkeypatch, seq_factory, rows):
    """The target is less than the tokens held for the long prompt cost. Phase
    2 admits nobody, the long prompt in progress takes what the target allows,
    as in arrival order, and nothing rides on top of it."""
    sched, taken = _under_cost_target(
        monkeypatch, seq_factory, rows=rows, others=[1.0] * 7
    )
    # Against seven ranks at 1 the target is 1.1 * 102,407 / 8 = 14,080.96:
    # 50 tokens of the long prompt (50 * (256 + 25) = 14,050).
    assert taken == [50]
    assert sched._tick_cost == pytest.approx(14050.0)
    assert sched._tick_cost_limit == pytest.approx(14080.96, abs=0.01)


@pytest.mark.parametrize("rows", [0, 64])
def test_a_wide_cost_target_goes_to_short_requests_first(
    monkeypatch, seq_factory, rows
):
    """A target with room for the short requests and more than the held
    tokens: the same tokens as in arrival order, the short requests first."""
    sched, taken = _under_cost_target(
        monkeypatch, seq_factory, rows=rows, others=[6691.0]
    )
    # Against one rank at 6,691 the target is 1.1 * 109,091 / 2 = 60,000.05.
    # The short requests take 4,096 of it; 55,904 are 165 tokens of the long
    # prompt, 128 on the chunk grid.
    assert taken == ([64, 64, 128] if rows else [128, 64, 64])
    assert sched._tick_cost_limit == pytest.approx(60000.05)


def test_the_work_left_counts_the_rows_a_replayed_hit_recomputes(
    monkeypatch, seq_factory
):
    """A hit whose state has to be rebuilt starts its forward below the hit
    (`BlockManager.replay_start`). Those rows are prefill too: the request is
    keyed by the work from where its forward starts, as Phase 2 sizes it."""
    sched = _sched(monkeypatch, rows=4, enable_prefix_caching=True)
    bm = sched.block_manager
    prefix = list(range(100, 136))
    first = seq_factory(prefix)
    bm.allocate(first, 0)
    bm.hash_blocks(first, len(prefix))
    bm.deallocate(first)
    hot = seq_factory(prefix + [500, 501, 502, 503])
    short = _prompt(seq_factory, 2000, 4)
    sched.extend([hot, short])
    order = sched.prefill_order
    order._order_waiting(sched)
    assert list(sched.waiting) == [hot, short]
    # The hit replays its last block: 8 rows from 32, no longer a short request.
    monkeypatch.setattr(
        bm, "replay_start", lambda seq, start, *, hit: max(start - 4 * hit, 0)
    )
    order._order_waiting(sched)
    assert list(sched.waiting) == [short, hot]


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


@pytest.mark.parametrize(
    "min_tokens,expected",
    [
        (64, [64]),  # the held tokens fill the floor: nobody is admitted
        (96, [32, 64]),  # half of the first short request fits beside them
        (128, [64, 64]),
        (192, [64, 64, 64]),
        # Both short requests leave the long prompt more than its held tokens.
        (256, [64, 64, 128]),
    ],
)
def test_admission_up_to_the_balancing_floor_leaves_the_held_tokens(
    monkeypatch, seq_factory, min_tokens, expected
):
    """The target is below the cost of the held tokens. Past it, admission fills
    the floor less the held tokens, and the long prompt takes the rest."""
    _, taken = _under_cost_target(
        monkeypatch, seq_factory, rows=64, others=[1.0] * 7, min_tokens=min_tokens
    )
    assert taken == expected
    assert sum(taken) == min_tokens


@pytest.mark.parametrize(
    "threshold,expected",
    [(0, [1000, 1000, 576, 1500]), (512, [512] * 8)],
)
def test_a_long_prompt_holds_no_more_than_its_chunk_can_take(
    monkeypatch, seq_factory, threshold, expected
):
    """The defaults hold 4096 tokens, as many as the floor. A long prompt with
    1,500 left, or with a chunk cap below that, holds those only, and waiting
    requests fill the floor beside it, but for what the chunk grid leaves."""
    monkeypatch.setenv("ATOM_DP_PREFILL_BALANCE_MIN_TOKENS", "4096")
    sched = _sched(
        monkeypatch,
        rows=1024,
        long_rows=4096,
        max_num_batched_tokens=16384,
        long_prefill_token_threshold=threshold,
        max_model_len=16384,
        num_kvcache_blocks=10_000,
        enable_dp_attention=True,
        parallel_config=SimpleNamespace(data_parallel_size=8),
    )
    delayer = _Delayer(others=[1.0] * 7)
    sched.set_prefill_delayer(delayer)
    long_one = _prompt(seq_factory, 10_000, 5596)
    sched.add(long_one)
    while long_one.num_tokens - long_one.num_cached_tokens > 1500:
        assert [seq for seq, _ in _step(sched)] == [long_one]
    sched.extend([_prompt(seq_factory, 50_000 + 1000 * i, 1000) for i in range(9)])
    step = _step(sched)
    assert step[-1][0] is long_one
    assert _tokens(step) == expected
