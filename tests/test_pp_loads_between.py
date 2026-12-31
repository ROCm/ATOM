# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`ATOM_PP_HEAD_LOADS_BETWEEN` (`atom/model_engine/pp_loads_between.py`), on CPU.

`Pipeline` runs the head's real loop, step, scheduler and prefill order by a clock of
its own, in front of simulated GPUs and a tier that answers lookups and ends loads by
the same clock. The last tests run the switch over the real Mooncake Store scheduler
and, with states, over the eight stages of `test_mooncake_store_state_removal`."""

from __future__ import annotations

import copy
import functools
import json
import logging
import math
import queue
import random
import statistics
import time
from collections import deque
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import test_mooncake_store_offload as store_tests
import test_mooncake_store_state_removal as stage_tests
from aiter_stub import stubbed_aiter
from conftest import MockConfig
from test_prefill_shortest_first import (
    AHEAD,
    MAX_WAIT,
    SWITCH,
    _add,
    _land,
    _sched,
    _step,
    _Tier,
)
from test_state_checkpoint import paged_copy_config
from wait_helpers import wait_until

from atom.config import Config
from atom.kv_transfer import progress_doorbell
from atom.kv_transfer.disaggregation.types import KVConnectorOutput
from atom.kv_transfer.offload.mooncake_store import async_lookup
from atom.model_engine.pp_loads_between import (
    TURN_EVERY_S,
    LoadsBetween,
    start_due_loads,
)
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import Sequence, SequenceStatus
from atom.sampling_params import SamplingParams
from atom.utils import envs

with stubbed_aiter():
    from atom.model_engine.engine_core import EngineCore, StreamOutputs
    from atom.model_engine.pp_engine_core import PPEngineCoreProc, pipeline_has_room

# Fixtures of those modules, under names pytest finds them by here.
aiter_arch = store_tests.aiter_arch
unleased_cluster = store_tests.cluster
clock, cluster = stage_tests.clock, stage_tests.cluster

BETWEEN = "ATOM_PP_HEAD_LOADS_BETWEEN"
LOADING = SequenceStatus.WAITING_FOR_REMOTE_KVS


@pytest.fixture(autouse=True)
def _own_hooks(monkeypatch):
    """The hooks a head takes for its whole process, given back after each test."""
    monkeypatch.setattr(async_lookup, "on_answer", None)
    yield
    progress_doorbell.install(None)


# --- a full pipeline, by the clock --------------------------------------------------

STAGES, BLOCK = 8, 64


class PlanningTier(_Tier):
    """`_Tier`, which says where a load will end once its request parks, as the
    offload connector does."""

    def should_park_for_load_after_alloc(self, seq):
        seq.offload_loaded_tokens = self.hits.get(seq.id, 0)
        return seq.offload_loaded_tokens > 0


# Seconds: what a launch takes on the host, a call of `schedule()`, a turn, a call of
# the runner and a lookup of the tier. A pass takes 36 ms and 14 us a token.
LAUNCH_S, SCHEDULE_S, TURN_S, CALL_S, LOOKUP_S = 0.046, 0.020, 0.004, 0.0002, 0.010


class ClockTier(PlanningTier):
    """Answers a lookup `LOOKUP_S` after the request came, and ends a load `load_s`
    after its metadata reached the workers."""

    def __init__(self, clock, load_s):
        super().__init__()
        self.clock, self.load_s = clock, load_s
        self.queued, self.running, self.started, self.sends = [], [], {}, []

    def lookup_ready(self, seq):
        return self.clock.now >= seq.arrive_time + LOOKUP_S

    def lookup_pending(self, seq):
        return not self.lookup_ready(seq)

    lookup_would_defer = lookup_pending

    def update_state_after_alloc(self, seq):
        if self.hits.get(seq.id):
            self.queued.append(seq)

    def request_finished(self, seq):
        self.sends.append(seq.id)  # as a P/D producer: its KV may be sent now

    def build_connector_meta(self):
        loads, self.queued = self.queued, []
        sends, self.sends = self.sends, []
        return SimpleNamespace(requests=[s.id for s in loads], reqs_to_send=sends)

    def has_pending_work(self):
        return bool(self.queued or self.sends)


class Pipeline:
    """The head, and what it talks to. `slow`: how much longer the last stage computes
    than the others; then the tokens in flight hold the head, else the launch lead."""

    def __init__(self, monkeypatch, between, *, load_s=0.4, slow=1.0, ahead="98304"):
        clock = self.clock = SimpleNamespace(now=1000.0)
        for name in ("monotonic", "time"):
            monkeypatch.setattr(time, name, lambda: clock.now)
        for name, value in (
            (SWITCH, "1000"),
            (AHEAD, ahead),
            ("OFFLOAD_MIN_LOAD_TOKENS", "0"),
        ):
            monkeypatch.setenv(name, value)
        sched = self.scheduler = Scheduler(
            MockConfig(
                max_num_seqs=136,
                num_kvcache_blocks=60_000,
                kv_cache_block_size=BLOCK,
                max_model_len=1 << 20,
                max_num_batched_tokens=16384,
                enable_rapidserve=False,
                pipeline_parallel_size=STAGES,
            )
        )
        self.tier = sched.kv_connector = ClockTier(clock, load_s)
        self._takes(sched, "schedule", SCHEDULE_S)
        self._takes(sched.prefill_order, "loads_due", TURN_S)
        self.slow, self.begins = slow, [[] for _ in range(STAGES)]
        self.free, self.idle_s = [0.0] * STAGES, 0.0
        self.done, self.asked = deque(), []
        self.calls, self.batches = [], []
        # By request: when its first pass was put together and began on the first GPU,
        # when its last one left the last GPU and was collected, when its KV was let go.
        self.first, self.on_gpu, self.ended, self.collected, self.sent = (
            {} for _ in range(5)
        )
        self.arrivals, self._base = [], 1
        head = self.head = object.__new__(PPEngineCoreProc)
        vars(head).update(
            label="head",
            pp_size=STAGES,
            pp_max_inflight=24,
            pp_inflight_tokens=200_000,
            scheduler=sched,
            kv_transfer_enabled=True,
            _in_flight=deque(),
            _stages_push_load_terminals=True,
            _defer_prefix_hash=False,
            _pp_kv_aggregator=None,
            _pending_prefix_hash=deque(),
            _next_idle_kv_drain=0.0,
            _dynamic_chunking_enabled=False,
            _weight_sync_fenced=False,
            _generation_paused=False,
            _ingested_seqs=0,
            input_queue=queue.Queue(),
            output_queue=queue.Queue(),
            utility_queue=queue.Queue(),
            utility_handler=MagicMock(),
            pull_and_process_input_queue=self._pull,
            _wait_for_input=lambda: self._spend(0.01),
            runner_mgr=SimpleNamespace(
                call_func=self._call, call_func_with_aggregation=lambda _: None
            ),
            pp_transport=SimpleNamespace(
                send_metadata=lambda batch: None,
                recv_completion=self._completion,
                recv_kv_status=self._reports,
            ),
        )
        head.stream_output_queue = StreamOutputs(head.output_queue)
        if between:
            head._pp_head_step = LoadsBetween(head, pipeline_has_room).step

    def _takes(self, owner, name, seconds):
        real = getattr(owner, name)

        def timed(*args):
            self._spend(seconds)
            return real(*args)

        setattr(owner, name, timed)

    def _spend(self, seconds):
        self.clock.now += seconds
        while self.asked and self.asked[0] <= self.clock.now:
            self.asked.pop(0)
            if async_lookup.on_answer is not None:
                async_lookup.on_answer()  # as the thread that asks the Store does

    # -- the head's process and its runner
    def _pull(self):
        while self.arrivals and self.arrivals[0].arrive_time <= self.clock.now:
            self.head.input_queue.put([self.arrivals.pop(0)])
        EngineCore.pull_and_process_input_queue(self.head)
        return self.clock.now >= self.end or not (
            self.arrivals or self.head._in_flight or self.scheduler.waiting
        )

    def _call(self, name, *args, wait_out=False):
        self._spend(CALL_S)
        self.calls.append(name)
        if name == "forward":
            self._forward(args[0])
        elif name == "forward_would_wait":
            return bool(self.begins[0]) and self.begins[0][-1] > self.clock.now
        elif name == "process_kvconnector_output":
            for i in args[0].requests:
                self.tier.started[i] = self.clock.now
                self.tier.running.append((self.clock.now + self.tier.load_s, i))
            self.sent.update(dict.fromkeys(args[0].reqs_to_send, self.clock.now))
        return True

    def _forward(self, batch):
        tokens, ids = batch.total_tokens_num, list(batch.req_ids)
        self.batches.append(
            [(i, int(n)) for i, n in zip(ids, batch.num_scheduled_tokens)]
        )
        for i in ids:
            self.first.setdefault(i, self.clock.now)
        if self.begins[0]:  # ATOM_PP_LAUNCH_LEAD=1: one launched pass has not begun
            self._spend(max(0.0, self.begins[0][-1] - self.clock.now))
        launch, arrives = self.clock.now, 0.0
        self._spend(LAUNCH_S)
        for k in range(STAGES):
            if k:  # after the stage before, and by its own lead
                launch = max([launch + LAUNCH_S, *self.begins[k][-1:]])
            begin = max(launch + 0.008, self.free[k], arrives)
            if k == 0 and self.free[0]:
                self.idle_s += begin - self.free[0]
            took = 0.036 + 14e-6 * tokens
            self.begins[k].append(begin)
            self.free[k] = arrives = begin + took * (
                self.slow if k == STAGES - 1 else 1.0
            )
        for i in ids:
            self.on_gpu.setdefault(i, self.begins[0][-1])
        output = None
        if batch.produces_output():
            output = ScheduledBatchOutput(ids, [(7,)] * len(ids), None, None, None)
        self.done.append((arrives, ids, output))

    def _completion(self, timeout_ms):
        end = self.done[0][0] if self.done else math.inf
        if end > self.clock.now + timeout_ms / 1000:
            return self._spend(timeout_ms / 1000)
        self._spend(max(0.0, end - self.clock.now))
        _, ids, output = self.done.popleft()
        self.ended.update(dict.fromkeys(ids, end))
        self.collected.update(dict.fromkeys(ids, self.clock.now))
        return ids, output

    def _reports(self, timeout_ms):
        running, self.tier.running = self.tier.running, []
        ended = [i for end, i in running if end <= self.clock.now]
        self.tier.running = [load for load in running if load[0] > self.clock.now]
        return [
            (rank, KVConnectorOutput(finished_loading={i}))
            for i in ended
            for rank in range(STAGES)
        ]

    # -- the requests
    def add(self, at, new, hit=0):
        self._base += 1
        start = self._base << 17  # no two prompts share a token
        seq = Sequence(
            list(range(start, start + hit + new)),
            BLOCK,
            sampling_params=SamplingParams(max_tokens=1),
        )
        seq.arrive_time = at
        if hit:
            self.tier.hits[seq.id] = hit
        self.arrivals.append(seq)
        return seq

    def run(self, seconds):
        self.end = self.clock.now + seconds
        self.arrivals.sort(key=lambda seq: seq.arrive_time)
        self.asked = [seq.arrive_time + LOOKUP_S for seq in self.arrivals]
        self.head._head_busy_loop()


def _full(monkeypatch, between, slow, seconds=40.0):
    """A pipeline kept full by long cold prompts, and what short requests with a
    prefix in the tier wait for in it: means in seconds."""
    rng = random.Random(0)
    pipe = Pipeline(monkeypatch, between, slow=slow)
    at, probes = pipe.clock.now, []
    while at < pipe.clock.now + seconds:
        at += rng.expovariate(1.6)
        pipe.add(at, rng.randrange(20_000, 60_000))
    at = pipe.clock.now + 5.0
    while at < pipe.clock.now + seconds - 5.0:
        at += rng.expovariate(6.0)
        hit = rng.randrange(10_000, 100_000) // BLOCK * BLOCK
        probes.append(pipe.add(at, rng.randrange(512, 4096), hit))
    pipe.run(seconds)
    probes = [seq for seq in probes if seq.id in pipe.sent]
    assert len(probes) > 120

    def mean(what, since=None):
        return statistics.mean(
            what[seq.id] - (since[seq.id] if since else seq.arrive_time)
            for seq in probes
        )

    return SimpleNamespace(
        load=mean(pipe.tier.started),
        put_together=mean(pipe.first),
        on_gpu=mean(pipe.on_gpu),
        uncollected=mean(pipe.collected, since=pipe.ended),
        idle=pipe.idle_s / seconds,
        tokens=sum(n for batch in pipe.batches for _, n in batch),
        calls=pipe.calls,
    )


@pytest.mark.parametrize(
    "slow, held_by", [(1.0, "the launch lead"), (1.1, "the tokens in flight")]
)
def test_what_a_request_waits_for_in_a_full_pipeline(monkeypatch, slow, held_by):
    old, new = (_full(monkeypatch, between, slow) for between in (False, True))
    print(f"\nhead held by {held_by}: seconds from a request's arrival, old and new")
    for name, a, b in (
        ("its load starts", old.load, new.load),
        ("its first pass is put together", old.put_together, new.put_together),
        ("its first pass begins on the GPU", old.on_gpu, new.on_gpu),
    ):
        print(f"  {name:<34}{a:6.3f} {b:6.3f}")
    print(
        f"  {'(its output lies uncollected)':<34}{old.uncollected:6.3f} {new.uncollected:6.3f}"
    )
    print(f"  {'(first GPU without a pass)':<34}{old.idle:6.1%} {new.idle:6.1%}")
    # The lookup takes 10 ms, a turn 4, and one is always near.
    assert new.load < 0.04
    assert old.load > 0.15
    assert new.put_together < old.put_together - 0.1
    assert new.on_gpu < old.on_gpu - 0.12
    assert new.uncollected < old.uncollected
    # The GPU does not run dry for it, and computes as much.
    assert new.idle < old.idle + 0.01
    assert new.tokens > 0.99 * old.tokens
    # Without the switch the runner is not even asked.
    assert "forward_would_wait" not in old.calls
    assert new.calls.count("forward_would_wait") > 100


def test_a_batch_is_put_together_when_its_launch_would_not_wait(monkeypatch):
    """In every step of a full pipeline, not only in the mean."""
    waited = []
    for between in (False, True):
        pipe = Pipeline(monkeypatch, between)
        for i in range(40):
            pipe.add(pipe.clock.now + 0.01 * i, 16384)
        pipe.run(60.0)
        assert len(pipe.batches) == 40
        put, gpu = list(pipe.first.values()), list(pipe.begins[0])
        # From the head's call of the runner to the start of the pass before.
        waited.append([begun - at for at, begun in zip(put[1:], gpu)])
    assert max(waited[0]) > 0.15  # most of a pass, inside the RPC
    assert max(waited[1]) <= 0.0


def test_a_step_that_may_launch_nothing_does_not_flush_the_last_send(monkeypatch):
    """Over NCCL the runner then waits until the next stage takes the output of the last
    pass. An idle head flushes, as before."""
    pipe = Pipeline(monkeypatch, True)
    PPEngineCoreProc._pp_head_step(pipe.head, max_launches=0)
    assert not pipe.calls
    PPEngineCoreProc._pp_head_step(pipe.head)
    assert pipe.calls == ["flush_pp_send"]


@pytest.mark.parametrize("slow", [1.0, 1.1])
def test_with_instant_loads_the_passes_are_the_same(monkeypatch, slow):
    """All requests are there from the start: then nothing gets ready earlier for the
    turns, and every pass takes what it took."""
    monkeypatch.setenv("ATOM_PREFILL_LOOKUP_STALE_S", "1000")
    monkeypatch.setattr("test_pp_loads_between.LOOKUP_S", 0.0)
    rng, played = random.Random(3), []
    sizes = [
        (rng.choice([700, 3000, 9000, 40_000]) + rng.randrange(500), hit)
        for _ in range(60)
        for hit in [rng.choice([0, 6400, 64_000])]
    ]
    for between in (False, True):
        pipe = Pipeline(monkeypatch, between, load_s=0.0, slow=slow)
        seqs = [pipe.add(pipe.clock.now, *size) for size in sizes]
        pipe.run(1000.0)
        name = {seq.id: i for i, seq in enumerate(seqs)}
        played.append([[(name[i], n) for i, n in batch] for batch in pipe.batches])
        assert sum(n for batch in played[-1] for _, n in batch) == sum(
            new for new, _ in sizes
        )
    assert played[0] == played[1]


def test_the_kv_of_a_finished_request_leaves_between_the_passes(monkeypatch):
    """A P/D send is connector metadata: it does not wait for the next batch, which is
    put together later than it was."""
    pipe = Pipeline(monkeypatch, True)
    for i in range(30):
        pipe.add(pipe.clock.now + 0.01 * i, 16384)
    pipe.run(60.0)
    late = [pipe.sent[i] - end for i, end in pipe.ended.items()]
    assert len(late) == 30
    # At worst a batch is being put together and launched just then.
    assert max(late) < SCHEDULE_S + LAUNCH_S + 0.02


# --- a turn of the scheduler --------------------------------------------------------


def _pipeline_sched(monkeypatch, credit="0", **overrides):
    sched = _sched(monkeypatch, credit, pipeline_parallel_size=STAGES, **overrides)
    sched.kv_connector = PlanningTier()
    return sched


def _launch(sched):
    """`schedule()` as the head calls it: the scheduler moves the prompts on itself, and
    a finished one leaves."""
    result = sched.schedule()
    batch, seqs = result if result is not None else (None, {})
    taken = (
        [(seq, int(n)) for seq, n in zip(seqs.values(), batch.num_scheduled_tokens)]
        if seqs
        else []
    )
    for seq, _ in taken:
        if not seq.is_partial_prefill:
            sched.running.remove(seq)
            sched.block_manager.deallocate(seq)
    return taken


def test_a_turn_reads_the_answer_starts_the_load_and_makes_it_ready(
    monkeypatch, seq_factory
):
    sched = _pipeline_sched(monkeypatch)
    a = _add(sched, seq_factory, 1000, 1600)
    assert _launch(sched) == [(a, 256)]
    b = _add(sched, seq_factory, 20_000, 1064, hit=1000)
    sched.kv_connector.silent.add(b.id)
    assert start_due_loads(sched) == 0 and b.status == SequenceStatus.WAITING
    sched.kv_connector.silent.clear()
    assert start_due_loads(sched) == 1 and b.status == LOADING and b.block_table
    assert start_due_loads(sched) == 0  # it is on its way
    _land(sched, b)
    assert start_due_loads(sched) == 0
    assert b.status == SequenceStatus.WAITING and b.num_cached_tokens == 1000
    # No prompt was given a token meanwhile, and the next pass takes `b` first.
    assert a.num_cached_tokens == 256 and list(sched.running) == [a]
    assert _launch(sched) == [(b, 64), (a, 192)]


@pytest.mark.parametrize("seats", [4, 32])
def test_a_turn_starts_the_loads_that_a_pass_would(monkeypatch, seq_factory, seats):
    """From the same state, as many and in as many blocks: by the step's own room."""
    held = []
    for start in (_launch, start_due_loads):
        sched = _pipeline_sched(monkeypatch, max_num_seqs=seats)
        seqs = [_add(sched, seq_factory, 10_000 * i, 64, hit=60) for i in range(1, 21)]
        start(sched)
        loading = sum(seq.status == LOADING for seq in seqs)
        held.append((loading, sched.block_manager.kv.num_used))
    assert held == [(min(seats, 20), min(seats, 20) * 16)] * 2


def test_a_turn_sends_lookups_and_heeds_the_gate_of_a_transfer(
    monkeypatch, seq_factory
):
    sched = _pipeline_sched(monkeypatch)
    tier, sent = sched.kv_connector, []
    monkeypatch.setattr(tier, "prefetch_lookups", sent.extend)
    monkeypatch.setattr(tier, "admission_ready", lambda seq: False)
    b = _add(sched, seq_factory, 20_000, 1064, hit=1000)
    assert start_due_loads(sched) == 0 and not b.block_table
    assert sent == [b]
    monkeypatch.setattr(tier, "admission_ready", lambda seq: True)
    assert start_due_loads(sched) == 1


def test_a_hit_that_ends_inside_a_chunk_is_left_to_the_passes(monkeypatch, seq_factory):
    """A pass computes the rest of the chunk first, and the load follows."""
    sched = _pipeline_sched(monkeypatch, enable_prefix_caching=True)
    a = _add(sched, seq_factory, 1000, 13)
    batch, seqs = sched.schedule()
    assert list(seqs.values()) == [a]
    sched.register_prefill_hashes(batch, seqs.values())
    b = _add(sched, seq_factory, 1000, 100, hit=40)
    sched.kv_connector.chunk_size = 8
    assert sched.block_manager.can_allocate(b, record=False) == 3
    assert start_due_loads(sched) == 0 and not b.block_table
    sched.kv_connector.chunk_size = 4
    assert start_due_loads(sched) == 1


def test_what_counts_passes_does_not_count_a_turn(monkeypatch, seq_factory):
    monkeypatch.setenv("ATOM_PP_ADAPTIVE_BUDGET", "64,8")
    sched = _pipeline_sched(monkeypatch)
    a = _add(sched, seq_factory, 1000, 1600)
    _launch(sched)
    done = _add(sched, seq_factory, 5000, 8)
    # A request of an earlier pass that could decode: a turn schedules no decode.
    sched.waiting.remove(done)
    assert sched.block_manager.allocate(done)
    done.num_cached_tokens, done.status = 8, SequenceStatus.RUNNING
    sched.running.append(done)
    _add(sched, seq_factory, 20_000, 1064, hit=1000)
    pool = sched.block_manager.state
    monkeypatch.setattr(pool, "release_pins", lambda: pytest.fail("a pass's clock"))

    def counted():
        return (
            sched._pp_adapt_ema,
            sched._pp_adapt_ns,
            sched._pp_adapt_t,
            dict(sched._pp_adapt_hist),
            sched._schedule_tick,
            list(sched.running),
            a.num_cached_tokens,
            sched._partial_prefill_count,
        )

    before = counted()
    assert start_due_loads(sched) == 1
    assert start_due_loads(sched) == 0
    assert counted() == before


def test_turns_start_no_load_farther_ahead_than_the_order_says(
    monkeypatch, seq_factory
):
    """300 tokens before a load's turn: 64 are left of each request behind its load, so
    five may load at a time, however often the head asks."""
    monkeypatch.setenv(AHEAD, "300")
    sched = _pipeline_sched(monkeypatch, "1000")
    seqs = [
        _add(sched, seq_factory, 10_000 * i, 1064, hit=1000, age=20.0 - i)
        for i in range(1, 13)
    ]
    assert start_due_loads(sched) == 5
    assert sum(start_due_loads(sched) for _ in range(20)) == 0
    assert [seq for seq in seqs if seq.status == LOADING] == seqs[:5]
    _land(sched, seqs[0])
    assert start_due_loads(sched) == 0  # done, but still in front of the others
    # A pass does not count those that are loading, today and with the switch: only the
    # one it computes goes before the next four.
    assert _launch(sched) == [(seqs[0], 64)]
    assert sum(seq.status == LOADING for seq in seqs) == 4 + 4
    assert sum(start_due_loads(sched) for _ in range(20)) == 0


def test_old_answers_are_asked_for_anew_as_often_as_in_a_pass(monkeypatch, seq_factory):
    monkeypatch.setenv(AHEAD, "100000")
    monkeypatch.setenv("ATOM_PREFILL_LOOKUP_STALE_S", "0")
    sched = _pipeline_sched(monkeypatch, max_num_seqs=1)
    order, tier = sched.prefill_order, sched.kv_connector
    monkeypatch.setattr(order, "WORTH", 64)
    a = _add(sched, seq_factory, 1, 4000)
    assert _launch(sched) == [(a, 256)]
    for i in range(1, 30):  # they find no seat, and their answers grow old at once
        _add(sched, seq_factory, 10_000 * i, 1064)
    start_due_loads(sched)  # reads the answers
    now = time.time() + 1.0
    monkeypatch.setattr(time, "time", lambda: now)
    for _ in range(5):
        start_due_loads(sched)
    assert len(tier.asked_again) == order.AGAIN
    _launch(sched)
    assert len(tier.asked_again) == 2 * order.AGAIN


@pytest.mark.parametrize("seats", [32, 2])
@pytest.mark.parametrize(
    "credit, max_wait, age, gap", [("0", None, 2.0, 1.0), ("250", "600", 700.0, 0.001)]
)
def test_two_of_equal_key_keep_their_order_across_a_turn(
    monkeypatch, seq_factory, credit, max_wait, age, gap, seats
):
    """Without a credit two prompts of one length have one key, and past the bound of
    the wait two that came within a tenth of a second. A turn that has the tier's
    answer for the later one alone does not put it first for good, nor does it get the
    last seat."""
    if max_wait is not None:
        monkeypatch.setenv(MAX_WAIT, max_wait)
    monkeypatch.setattr(time, "time", lambda: 1e9)
    passes = []
    for turn in (False, True):
        sched = _sched(
            monkeypatch, credit=credit, max_num_batched_tokens=256, max_num_seqs=seats
        )
        name = {_add(sched, seq_factory, 900_000, 2000).id: "long"}
        _step(sched)
        first = _add(sched, seq_factory, 10_000, 96, age=age)
        second = _add(sched, seq_factory, 20_000, 96, age=age - gap)
        name.update({first.id: "first", second.id: "second"})
        sched.kv_connector.silent.add(first.id)
        if turn:
            start_due_loads(sched)
        sched.kv_connector.silent.clear()
        passes.append([name[seq.id] for seq, _ in _step(sched)])
    assert (
        passes == [["first", "second", "long"] if seats > 2 else ["first", "long"]] * 2
    )


def test_a_load_the_connector_refuses_is_left_to_the_passes(monkeypatch, seq_factory):
    """Refused only once the blocks are there: they go back, no later turn tries it
    again, and the next pass computes it."""
    sched = _pipeline_sched(monkeypatch)
    tier = sched.kv_connector
    a = _add(sched, seq_factory, 1000, 1600)
    assert _launch(sched) == [(a, 256)]
    used, undone = sched.block_manager.kv.num_used, []
    b = _add(sched, seq_factory, 20_000, 100, hit=40)
    monkeypatch.setattr(tier, "should_park_for_load_after_alloc", lambda seq: False)
    monkeypatch.setattr(tier, "cancel_preadmission", undone.append)
    for _ in range(3):
        assert start_due_loads(sched) == 0
    assert undone == [b] and not b.block_table and b in sched.waiting
    assert sched.block_manager.kv.num_used == used
    assert _launch(sched)[0] == (b, 100)
    start_due_loads(sched)
    assert not sched._early_load.settled, "a request that is gone is forgotten"


@pytest.mark.parametrize("seats, blocks", [(32, 1500), (4, 1500), (3, 1200), (6, 900)])
@pytest.mark.parametrize("seed", range(2))
def test_a_turn_right_before_a_pass_changes_no_pass(
    monkeypatch, seq_factory, seed, seats, blocks
):
    """From the same state, a pass takes the same requests with a turn before it: what
    the turn starts takes no tokens. The turn also starts what the pass has no tokens
    left to size (a load is sized before it is known to be one); such a load ended the
    pass, and what stood behind it now joins."""
    rnd, now = random.Random(seed), [1e9]
    monkeypatch.setattr(time, "time", lambda: now[0])
    sched = _pipeline_sched(
        monkeypatch, "50", max_num_seqs=seats, num_kvcache_blocks=blocks
    )
    tier, seqs, due, compared, turned = sched.kv_connector, [], {}, 0, 0

    def loading(among):
        return {seq.id for seq in among if seq.status == LOADING}

    for tick in range(400):
        now[0] += 0.1
        if len(seqs) < 60 and rnd.random() < 0.5:
            length = rnd.choice([5, 90, 200, 600, 2000]) + rnd.randrange(4)
            hit = 4 * rnd.randrange(0, length // 4) if rnd.random() < 0.6 else 0
            seq = _add(sched, seq_factory, 10_000 * (len(seqs) + 1), length, hit=hit)
            seqs.append(seq)
            if rnd.random() < 0.3:
                tier.silent.add(seq.id)
        for i, seq in enumerate(seqs):
            if (tick + i) % 5 == 0:
                tier.silent.discard(seq.id)
            if seq.status == LOADING and tick == due.setdefault(i, tick + 1 + i % 4):
                _land(sched, seq)
        fork = None
        if any(seq.id in tier.hits and not seq.block_table for seq in sched.waiting):
            shared = {id(part): part for part in (sched.metrics, sched.engine_stats)}
            fork, twins = copy.deepcopy((sched, seqs), shared)
        before = loading(seqs)
        taken = [(seq.id, n) for seq, n in _launch(sched)]
        if fork is None:
            continue
        compared += 1
        turned += start_due_loads(fork)
        by_turn = loading(twins) - before
        taken_too = [(seq.id, n) for seq, n in _launch(fork)]
        started, started_too = loading(seqs) - before, loading(twins) - before
        assert started <= started_too
        assert taken_too[: len(taken)] == taken
        if taken_too != taken:
            assert by_turn - started
    assert len(seqs) == 60 and not sched.waiting and not sched.running
    assert compared > 30 and turned > 20


@pytest.mark.parametrize("seats, blocks", [(32, 4000), (4, 4000), (3, 1200), (2, 700)])
@pytest.mark.parametrize("ahead", ["0", "300"])
@pytest.mark.parametrize("seed", range(3))
def test_every_request_is_computed_once(
    monkeypatch, seq_factory, seed, ahead, seats, blocks
):
    """Any number of turns between the passes, few seats and a small pool: nobody is
    lost, nobody is computed twice and nothing stays allocated."""
    monkeypatch.setenv(AHEAD, ahead)
    rnd = random.Random(seed)
    sched = _pipeline_sched(
        monkeypatch, "100", max_num_seqs=seats, num_kvcache_blocks=blocks
    )
    tier, todo, got, loading, late = sched.kv_connector, {}, {}, [], []
    turned = 0
    for _ in range(6000):
        if len(todo) < 60 and rnd.random() < 0.3:
            length = rnd.choice([5, 90, 200, 600, 2000])
            hit = 4 * rnd.randrange(0, length // 4) if rnd.random() < 0.6 else 0
            seq = _add(sched, seq_factory, 10_000 * (len(todo) + 1), length, hit=hit)
            todo[seq.id] = (seq, length - hit)
            if rnd.random() < 0.3:
                tier.silent.add(seq.id)
                late.append(seq.id)
        if late and rnd.random() < 0.3:
            tier.silent.discard(late.pop(0))
        for seq, _ in todo.values():
            if seq.status == LOADING and seq not in loading:
                loading.append(seq)
        for seq in loading[:]:
            if rnd.random() < 0.3:
                loading.remove(seq)
                _land(sched, seq)
        if rnd.random() < 0.7:
            turned += start_due_loads(sched)
        else:
            for seq, tokens in _launch(sched):
                got[seq.id] = got.get(seq.id, 0) + tokens
        names = [seq.id for seq in sched.waiting]
        assert len(names) == len(set(names))
        if len(todo) == 60 and not sched.waiting and not sched.running:
            break
    assert len(todo) == 60 and not sched.waiting and not sched.running
    assert got == {i: left for i, (_, left) in todo.items()}
    assert turned > 5 and not sched._num_parked_remote_kv
    assert sched.block_manager.kv.num_used == 0


# --- when the head takes a turn -----------------------------------------------------


@pytest.fixture
def head(monkeypatch):
    """`LoadsBetween` over an engine that only notes what it is asked for."""
    now = SimpleNamespace(now=100.0)
    monkeypatch.setattr(time, "monotonic", lambda: now.now)
    took, turns, during = [0.001], [], []

    def turn(sched):
        turns.append(now.now)
        now.now += took[0]
        for event in during:
            event()
        return 0

    monkeypatch.setattr("atom.model_engine.pp_loads_between.start_due_loads", turn)
    scheduler = SimpleNamespace(
        _schedule_tick=0,
        _rejected=[],
        deferred_free_blocks={},
        finished_recving_kv_req_ids=[],
        failed_recving_kv_req_ids=[],
        take_rejected=lambda: (
            [scheduler._rejected.pop()] if scheduler._rejected else []
        ),
    )
    steps = []
    engine = SimpleNamespace(
        scheduler=scheduler,
        _ingested_seqs=0,
        _in_flight=[],
        output_queue=queue.Queue(),
        would_wait=True,
        room=True,
        _pp_head_step=lambda max_launches: steps.append(max_launches),
        _dispatch_idle_offload_work=lambda: None,
    )
    engine.runner_mgr = SimpleNamespace(
        call_func=lambda name, wait_out: name == "forward_would_wait"
        and engine.would_wait
    )
    between = LoadsBetween(engine, lambda engine: engine.room)
    return SimpleNamespace(
        between=between,
        engine=engine,
        sched=scheduler,
        clock=now,
        turns=turns,
        steps=steps,
        took=took,
        during=during,
    )


def test_a_launch_only_where_it_would_not_wait(head):
    head.between.step()
    head.engine.would_wait = False
    head.between.step()
    head.engine.room = False
    head.between.step()
    assert head.steps == [0, 1, 0]


@pytest.mark.parametrize(
    "news",
    [
        lambda h: setattr(h.engine, "_ingested_seqs", 1),
        lambda h: setattr(h.sched, "_schedule_tick", 1),
        lambda h: h.engine._in_flight.append("a batch"),
        lambda h: h.sched.finished_recving_kv_req_ids.append(1),
        lambda h: h.sched.failed_recving_kv_req_ids.append(1),
        lambda h: h.sched.deferred_free_blocks.update({1: "a request"}),
        lambda h: h.sched._rejected.append("a request"),
        lambda h: async_lookup.on_answer(),
        lambda h: progress_doorbell.ring(),
    ],
    ids=[
        "arrival",
        "pass",
        "batch",
        "landed",
        "failed",
        "freed",
        "rejected",
        "answer",
        "renewal",
    ],
)
def test_a_turn_when_there_is_something_to_do(head, news):
    head.between.step()
    assert len(head.turns) == 1  # the first one: nothing is known yet
    for _ in range(5):
        head.clock.now += 1.0
        head.between.step()
    assert len(head.turns) == 1
    news(head)
    head.between.step()
    assert len(head.turns) == 2
    head.clock.now += 1.0
    head.between.step()
    assert len(head.turns) == 2


def test_turns_leave_the_process_time_for_the_rest(head):
    """5 ms between two of them, and as long as the last one took."""
    for took, rest in ((0.001, TURN_EVERY_S), (0.030, 0.030)):
        head.took[0] = took
        head.clock.now += 1.0
        head.turns.clear()
        for i in range(400):
            head.engine._ingested_seqs += 1
            head.between.step()
            head.clock.now += 0.001
        gaps = [b - a for a, b in zip(head.turns, head.turns[1:])]
        assert len(gaps) > 5
        assert all(took + rest - 1e-9 <= gap < took + rest + 0.002 for gap in gaps)


def test_what_the_tier_says_during_a_turn_is_for_the_next(head):
    head.between.step()
    for event, turns in ((lambda: async_lookup.on_answer(), 3), (None, 3)):
        head.during[:] = [event] if event else []
        for _ in range(3):
            head.clock.now += 1.0
            if event and len(head.turns) == 1:
                async_lookup.on_answer()
            head.between.step()
            head.during.clear()
        assert len(head.turns) == turns


def test_an_aborted_request_is_answered_between_two_passes(head):
    head.between.step()
    head.clock.now += 1.0
    head.sched._rejected.append("aborted")
    head.between.step()
    assert head.engine.output_queue.get_nowait() == ["aborted"]


def test_the_turns_are_counted_with_the_tier_s_own_profile(head, monkeypatch, caplog):
    monkeypatch.setenv("OFFLOAD_PROFILE", "1")
    with caplog.at_level(logging.INFO, logger="atom"):
        for _ in range(70):
            head.clock.now += 1.0
            head.engine._ingested_seqs += 1
            head.between.step()
    [line] = [r.getMessage() for r in caplog.records if "PP-LOADS-BETWEEN" in r.message]
    assert "turns=60 loads=0 turn_ms=1.0 max_turn_ms=1.0" in line


# --- the servers it is for ----------------------------------------------------------

STORE = {"kv_connector": "mooncake_store", "kv_role": "offload"}
PRODUCER = {"kv_connector": "mooncake", "kv_role": "kv_producer"}
MULTI = {"kv_connector": "multi", "connectors": [PRODUCER, STORE]}


@pytest.mark.parametrize(
    "stages, lead, credit, connector, reason",
    [
        (8, "1", "1000", MULTI, None),
        (4, "2", "0", MULTI, None),
        (1, "1", "1000", MULTI, "pipeline_parallel_size is 1"),
        (8, "0", "1000", MULTI, "ATOM_PP_LAUNCH_LEAD"),
        (8, "1", None, MULTI, SWITCH),
        (8, "1", "1000", PRODUCER, "Mooncake Store"),
        (8, "1", "1000", {}, "Mooncake Store"),
        (8, "1", "1000", STORE, "P/D prefill server"),
    ],
)
def test_refused_at_start_where_it_cannot_work(
    monkeypatch, stages, lead, credit, connector, reason
):
    monkeypatch.setenv("ATOM_PP_LAUNCH_LEAD", lead)
    if credit is not None:
        monkeypatch.setenv(SWITCH, credit)
    config = SimpleNamespace(
        pipeline_parallel_size=stages, kv_transfer_config=dict(connector)
    )
    Config._check_pp_head_loads_between(config)  # off, nothing is asked
    monkeypatch.setenv(BETWEEN, "1")
    assert envs.ATOM_PP_HEAD_LOADS_BETWEEN
    if reason is None:
        Config._check_pp_head_loads_between(config)
        return
    with pytest.raises(ValueError, match=f"{BETWEEN}: .*{reason}"):
        Config._check_pp_head_loads_between(config)


def test_the_config_of_a_server_refuses_by_itself(monkeypatch, tmp_path):
    """While it is built, so before a worker starts and a weight is read."""
    monkeypatch.setattr(  # AITER's quantization types are not here
        "atom.config.QuantizationConfig",
        lambda *_, **__: SimpleNamespace(exclude_layers=[], compute_hash=lambda: ""),
    )
    model = {
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_hidden_layers": 8,
        "vocab_size": 100,
    }
    (tmp_path / "config.json").write_text(json.dumps(model))
    fields = {"model": str(tmp_path), "enforce_eager": True}
    Config(**fields)
    monkeypatch.setenv(BETWEEN, "1")
    with pytest.raises(ValueError, match=f"{BETWEEN}: pipeline_parallel_size is 1"):
        Config(**fields)


@pytest.mark.parametrize("rank, on", [(0, True), (0, False), (1, True)])
def test_only_the_head_takes_the_step_and_only_with_the_switch(monkeypatch, rank, on):
    monkeypatch.setenv(BETWEEN, "1" if on else "0")
    monkeypatch.setenv("ATOM_PP_IPC", "0")

    def engine_core_init(self, config, input_address, output_address):
        self.label = "stage"
        self.scheduler = SimpleNamespace(
            block_manager=SimpleNamespace(enable_prefix_caching=False)
        )

    # The class's own module and base: modules imported under the stub are dropped.
    monkeypatch.setitem(
        PPEngineCoreProc.__init__.__globals__, "PPStageTransport", MagicMock()
    )
    monkeypatch.setattr(PPEngineCoreProc.__bases__[0], "__init__", engine_core_init)
    config = SimpleNamespace(
        pipeline_parallel_size=2,
        tensor_parallel_size=1,
        prefill_context_parallel_size=1,
        kv_transfer_config=dict(STORE),
        parallel_config=SimpleNamespace(
            pipeline_parallel_rank=rank, pp_meta_addrs=[], pp_token_addr=""
        ),
    )
    stage = PPEngineCoreProc(config, "in", "out")
    taken = isinstance(stage._pp_head_step.__self__, LoadsBetween)
    assert taken is (on and rank == 0)
    assert (async_lookup.on_answer is not None) is taken


# --- over the real Store scheduler --------------------------------------------------


@pytest.fixture
def store_head(unleased_cluster, monkeypatch, request):
    """A head with the switch on that never has room, over the Store's scheduler. `fill`
    puts the first 40 tokens of `range(41)` into the Store; `sent`: the loads that went
    to the stages. The parameter: OFFLOAD_MIN_LOAD_TOKENS."""
    monkeypatch.setenv("ATOM_STORE_ASYNC_RENEW", "1")
    monkeypatch.setenv("OFFLOAD_MIN_LOAD_TOKENS", str(getattr(request, "param", 0)))
    monkeypatch.setenv(SWITCH, "0")
    sched = Scheduler(
        MockConfig(
            num_kvcache_blocks=40,
            max_model_len=128,
            max_num_batched_tokens=128,
            enable_prefix_caching=True,
            enable_rapidserve=False,
            pipeline_parallel_size=STAGES,
        )
    )
    offload = store_tests.MooncakeStoreOffloadScheduler(store_tests._config("offload"))
    request.addfinalizer(offload.close)
    offload.bind_block_manager(sched.block_manager)
    sched.kv_connector = offload
    sent = []
    engine = object.__new__(PPEngineCoreProc)
    vars(engine).update(
        scheduler=sched,
        kv_transfer_enabled=True,
        _in_flight=[],
        _ingested_seqs=0,
        output_queue=queue.Queue(),
        _pp_head_step=lambda max_launches: None,
        runner_mgr=SimpleNamespace(call_func=lambda *_, **__: True),
        pp_transport=SimpleNamespace(
            send_metadata=lambda batch: sent.extend(
                r for r in batch.connector_meta_output.requests if r.load_spec
            )
        ),
    )
    between = LoadsBetween(engine, lambda engine: False)

    def arrive(tokens):
        seq = Sequence(
            list(range(tokens)), store_tests.BLOCK, sampling_params=SamplingParams()
        )
        sched.add(seq)
        store_tests._await_store_lookup(offload, seq)
        return seq

    return SimpleNamespace(
        sched=sched,
        offload=offload,
        sent=sent,
        step=between.step,
        arrive=arrive,
        fill=lambda: store_tests._store_chunks(
            unleased_cluster, store_tests._hashes(40), range(5)
        ),
    )


@pytest.mark.parametrize("ends", [True, False], ids=["answered", "hangs"])
def test_a_load_that_waits_for_its_lease_goes_with_the_next_turn(
    store_head, monkeypatch, ends
):
    """ATOM_STORE_ASYNC_RENEW: an answer older than a second has its leases renewed
    before the load, and the load waits for that at most a second (here 50 ms), however
    many turns pass."""
    monkeypatch.setattr(async_lookup, "RENEW_TIMEOUT_S", 30.0 if ends else 0.05)
    client, sent = store_head.offload._lookup_client, store_head.sent
    store_head.fill()
    seq = store_head.arrive(41)
    # Asked long ago, as for a request that waited for its turn.
    client.asked_at[str(seq.id)] -= 5.0

    def step_until_sent():
        store_head.step()
        return sent

    with client.backend_slot.take():  # the renewal waits behind this call
        store_head.step()
        assert seq.status == LOADING and not sent
        assert str(seq.id) in client._renewals
        if ends:
            for _ in range(3):
                time.sleep(2 * TURN_EVERY_S)
                store_head.step()
            assert not sent
        else:
            wait_until(step_until_sent, "the load goes without its lease")
    wait_until(step_until_sent, "the load goes")
    assert [r.req_id for r in sent] == [seq.id]
    counters = store_head.offload._perf_counters
    assert bool(counters["renew_fallback_timeout"]) == (not ends)


def test_a_load_starts_at_the_chunk_an_hbm_hit_ends_in(store_head):
    """12 tokens are cached and the Store moves chunks of 8: as in a pass, the load
    writes the second chunk whole instead of waiting for a prefill to its end."""
    first = store_head.arrive(13)
    batch, seqs = store_head.sched.schedule()
    assert list(seqs.values()) == [first]
    store_head.sched.register_prefill_hashes(batch, seqs.values())
    store_head.fill()
    second = store_head.arrive(41)
    assert store_head.sched.block_manager.can_allocate(second) == 3
    store_head.step()
    assert second.status == LOADING
    [load] = store_head.sent
    spec = load.load_spec
    assert (spec.hbm_cached_tokens, spec.lmcache_cached_tokens) == (8, 40)


@pytest.mark.parametrize("store_head", [16], indirect=True)
@pytest.mark.parametrize("turn", [False, True])
def test_a_load_too_small_to_start_costs_its_request_no_pass(store_head, turn):
    """32 tokens are cached and the Store has 40: eight are not worth a load. The
    connector says so only once the blocks are there, and a request taken back then
    has no answer left; the next pass would leave it out while the Store is asked."""
    sched = store_head.sched
    store_head.arrive(33)
    batch, seqs = sched.schedule()
    sched.register_prefill_hashes(batch, seqs.values())
    store_head.fill()
    second = store_head.arrive(80)
    if turn:
        store_head.step()
    assert not second.block_table and not store_head.sent
    client = store_head.offload._lookup_client
    with client.backend_slot.take():  # no lookup ends meanwhile
        batch, seqs = sched.schedule()
    assert dict(zip(seqs, batch.num_scheduled_tokens)) == {second.id: 80 - 32}


class StagesBetween(stage_tests.Pipeline):
    """The Store's eight stages with states, the head with the switch on. Its GPU has
    not begun the last pass in most of its steps."""

    def __init__(self, monkeypatch, cluster, seed, **kwargs):
        monkeypatch.setenv(SWITCH, "1000")
        monkeypatch.setattr(
            stage_tests,
            "paged_copy_config",
            functools.partial(paged_copy_config, enable_rapidserve=False),
        )
        super().__init__(monkeypatch, cluster, seed, **kwargs)
        self.would_wait = lambda: self.rng.random() < 0.8
        self.head._ingested_seqs = 0
        self.head._pp_head_step = LoadsBetween(self.head, pipeline_has_room).step

    def _call_first_stage(self, name, *args, **_):
        if name == "forward_would_wait":
            return self.would_wait()
        return super()._call_first_stage(name, *args)


@pytest.mark.parametrize("seed", range(2))
# `least` is a floor, not a typical count: the play is chaotic, and any change in
# when a save leaves sends it elsewhere. Over seeds 0-29 the counts were 23-35,
# 8-28 and 1-17 (means 29, 19, 7), the same with and without the rule that holds
# a save while a load of its request is out.
@pytest.mark.parametrize(
    "blocks, stall, least", [(160, 0.0, 12), (160, 0.001, 6), (400, 0.001, 1)]
)
def test_loads_of_kv_and_state_start_between_the_passes(
    monkeypatch, cluster, seed, blocks, stall, least
):
    """Random conversations over eight stages. Every load of a turn is whole on all of
    them, no request is lost, and in the end only images and cached blocks are left."""
    stage_tests._switch(monkeypatch)
    pipe = StagesBetween(monkeypatch, cluster, seed, blocks=blocks, stall=stall)
    sched, bm, turned = pipe.scheduler, pipe.bm, []
    admit = sched._early_load_admit

    def on_admit(seq, probe, needs_load):
        admitted = admit(seq, probe, needs_load)
        if seq.status == LOADING:
            joint = seq.offload_joint
            turned.append((bool(joint.boundary_tokens), joint.load_hash != -1))
        return admitted

    sched._early_load_admit = on_admit
    stage_tests._converse(
        pipe, seed, turns=60, think_s=14.0, branches=0.1, repeats=0.05
    )
    pipe.settle(60.0)
    # Each to a boundary where a state is held, some with the state out of the Store.
    assert len(turned) >= least and all(joint for joint, _ in turned)
    assert any(state for _, state in turned)
    assert not pipe.index.loads_failed and not sched._early_load.settled
    assert not sched._num_parked_remote_kv and not sched.deferred_free_blocks
    assert bm.state.num_free() == bm.state.num_slots
    images = bm.paged_state_checkpoints.store
    assert bm.kv.num_used == len(images.records) * images.units_per_checkpoint


def test_a_state_store_leaves_behind_the_pass_that_copied_it(monkeypatch, cluster):
    """The second pass copies the state the first one left into the pool. The copy may
    go to the Store once that pass is launched, before a third one is there."""
    stage_tests._switch(monkeypatch)
    pipe = StagesBetween(monkeypatch, cluster, 0, blocks=160, stall=0.0)
    pipe.would_wait = lambda: False
    seq = pipe.add(range(1, 200))
    while len(pipe.head._in_flight) < 2:
        for thread in pipe.threads:
            if thread.tasks:
                thread.step()
        pipe.head._pp_head_step()
    assert seq.num_cached_tokens == 64
    sent, passes = pipe.sent[1], len(pipe.sent[1])
    assert sent[-1].state_maintenance_ops.checkpoint_stores
    pipe.would_wait = lambda: True
    pipe.clock.now += 1.0
    pipe.head._pp_head_step()
    [turn] = list(sent)[passes:]
    assert not turn.req_ids and turn.connector_meta_output.state_stores


def test_kv_without_a_state_to_resume_from_is_no_load(monkeypatch, cluster):
    """The Store holds the KV of a prompt's beginning and no image of its state: a turn
    takes no blocks for it, and a pass computes it."""
    stage_tests._switch(monkeypatch)
    pipe = StagesBetween(monkeypatch, cluster, 0, blocks=160, stall=0.0)
    first = pipe.add(range(1, 200))
    pipe.settle(5.0)
    assert first.status == SequenceStatus.FINISHED
    for h in list(pipe.index.hashes):
        pipe.index.forget(h)
    pipe.offload._lookup_client.backend.image_probe = None
    pipe.bm.clear_cache()
    again = pipe.add(range(1, 260))
    while not pipe.offload.lookup_ready(again):
        for thread in pipe.threads:
            if thread.tasks:
                thread.step()
    allocated = []
    allocate = pipe.bm.allocate
    pipe.bm.allocate = lambda seq, *a: allocated.append(seq) or allocate(seq, *a)
    assert start_due_loads(pipe.scheduler) == 0
    assert again.tier_asked and again.offload_joint.kv_prefix_tokens > 0
    assert not allocated and again.status == SequenceStatus.WAITING
    pipe.settle(5.0)
    assert again.status == SequenceStatus.FINISHED and allocated == [again]
