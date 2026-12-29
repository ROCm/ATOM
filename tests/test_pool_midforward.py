# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_POOL_MIDFORWARD: the pool's bookkeeping runs while a forward does.

The engine thread takes requests in, frees what was sent, asks other pools,
indexes landed copies and tells the service while it waits for a forward's
reply (`atom.kv_transfer.pool.midforward`), instead of between two forwards.
"""

import queue
import random
import threading
import time
from types import SimpleNamespace

import pytest
from aiter_stub import stubbed_aiter
from test_umbp_ask_async import consistent
from test_umbp_l1_pool import FakeL1, cache, make_pool, settle, toks

from atom.kv_transfer.pool.midforward import PoolMidForward, pool_midforward_hook
from atom.model_engine.sequence import SequenceStatus

with stubbed_aiter():
    from atom.model_engine import engine_core as engine_core_module
    from atom.model_engine.async_proc import AsyncIOProcManager


def _config(role="kv_producer", dp=2):
    return SimpleNamespace(
        kv_transfer_config={"kv_role": role},
        parallel_config=SimpleNamespace(data_parallel_size=dp),
    )


PRODUCER = _config()


def _wants(owner, hashes, status=SequenceStatus.WAITING):
    return SimpleNamespace(id=owner, hashes=hashes, status=status)


class _Scheduler:
    """The scheduler's face the pass uses, over a real pool."""

    max_num_batched_tokens = 128

    def __init__(self, pool, wanted=()):
        self.waiting = list(wanted)
        self.block_manager = SimpleNamespace(
            kv=pool,
            hash_block_size=128,
            has_admit_headroom=lambda: True,
            rearm_shared_prefix=lambda seq: self.rearmed.append(seq.id),
        )
        self.rearmed = []
        self.asked = []

    def _early_copy_shared_prefixes(self, stop=None):
        for seq in self.waiting:
            if stop is not None and stop():
                break
            if seq.id not in self.asked:
                self.asked.append(seq.id)
                self.block_manager.kv.fetch_async(seq.id, seq.hashes, toks)


def _manager(worker):
    """A manager whose forward `worker(reply)` answers from its own thread."""
    mgr = AsyncIOProcManager.__new__(AsyncIOProcManager)
    mgr.label = "test"
    mgr.outputs_queue = queue.Queue()
    mgr._block_table_encoder = SimpleNamespace(encode_rpc=lambda _, args: args)
    mgr.sent = []

    def enqueue(msg):
        mgr.sent.append(msg[0])
        threading.Thread(target=worker, args=(mgr.outputs_queue.put,)).start()

    mgr.rpc_broadcast_mq = SimpleNamespace(enqueue=enqueue)
    # The workers' completion answer requested before the test's first forward.
    mgr._pending_kv_aggregation = object()
    # Under test nothing tears a manager down.
    mgr.still_running = False
    mgr.exit = lambda: None
    return mgr


def _engine(mgr, scheduler, answers=()):
    answers = list(answers)
    engine = SimpleNamespace(
        label="test",
        runner_mgr=mgr,
        scheduler=scheduler,
        input_queue=queue.Queue(),
        wake_forward=None,
        _kv_polled_midforward=False,
        arrivals=[],
    )
    engine._collect_kv_transfer_progress = lambda: (answers.pop(0) if answers else None)

    def pull():
        while engine.arrivals:
            scheduler.waiting.append(engine.arrivals.pop(0))
        return False

    engine.pull_and_process_input_queue = pull
    return engine


@pytest.mark.parametrize("ask_async", ["0", "1"])
def test_an_ask_and_its_copy_are_over_within_one_forward(monkeypatch, ask_async):
    monkeypatch.setenv("ATOM_POOL_ASK_ASYNC", ask_async)
    l1 = FakeL1()
    a = make_pool(l1, "a", 8)
    cache(a, [1, 2])
    settle(a)
    b = make_pool(l1, "b", 256)
    landed = threading.Event()

    def worker(reply):
        landed.wait(10)
        reply("fwd")

    mgr = _manager(worker)
    sched = _Scheduler(b, [_wants("s", [1, 2])])
    engine = _engine(mgr, sched)
    hook = PoolMidForward(engine)
    run_pass = mgr.while_forward

    def watched():
        run_pass()
        if b.lookup(1) != -1 and b.lookup(2) != -1:
            landed.set()

    mgr.while_forward = watched
    assert mgr.call_func("forward", object(), wait_out=True) == "fwd"
    assert landed.is_set()
    assert not b.fetch_pending("s") and b.num_used == 0
    # The service has heard of all of it: the next pass has nothing to send.
    assert not b._op_kinds
    assert hook.forwards == 1 and hook.passes >= 2
    consistent(b)
    b.close()
    a.close()


def test_a_request_arriving_during_the_forward_asks_during_it(monkeypatch):
    monkeypatch.setenv("ATOM_POOL_ASK_ASYNC", "0")
    l1 = FakeL1()
    a = make_pool(l1, "a", 8)
    cache(a, [1])
    settle(a)
    b = make_pool(l1, "b", 8)
    sched = _Scheduler(b)
    engine = None

    def worker(reply):
        time.sleep(0.02)
        engine.arrivals.append(_wants("s", [1]))
        engine.wake_forward()
        deadline = time.monotonic() + 10
        while "s" not in sched.asked and time.monotonic() < deadline:
            time.sleep(0.001)
        reply("fwd")

    mgr = _manager(worker)
    engine = _engine(mgr, sched)
    PoolMidForward(engine)
    assert mgr.call_func("dummy_execution", wait_out=True) == "fwd"
    assert sched.asked == ["s"]
    b.close()
    a.close()


def test_only_a_waited_forward_runs_a_pass():
    mgr = _manager(lambda reply: reply("out"))
    calls = []
    mgr.forward_sent = lambda: calls.append(list(mgr.sent))
    mgr.while_forward = lambda: calls.append("wake")
    assert mgr.call_func("record_kv_pool_progress", 1, wait_out=True) == "out"
    assert calls == []
    assert mgr.call_func("forward", object(), wait_out=True) == "out"
    # After the forward went out, never ahead of it.
    assert calls == [["record_kv_pool_progress", "forward"]]


def test_no_ask_starts_once_the_reply_is_in(monkeypatch):
    monkeypatch.setenv("ATOM_POOL_ASK_ASYNC", "0")
    b = make_pool(FakeL1(), "b", 8)
    mgr = _manager(lambda reply: None)
    sched = _Scheduler(b, [_wants("s", [1])])
    hook = PoolMidForward(_engine(mgr, sched))
    mgr.outputs_queue.put("fwd")
    mgr.while_forward()
    assert sched.asked == [] and not b._stash and hook.late == 1
    b.close()


def test_an_exit_taken_in_under_a_forward_is_left_to_the_engine_loop():
    b = make_pool(FakeL1(), "b", 8)
    mgr = _manager(lambda reply: None)
    engine = _engine(mgr, _Scheduler(b))
    engine.pull_and_process_input_queue = lambda: True
    PoolMidForward(engine)
    mgr.while_forward()
    [seq] = engine.input_queue.get_nowait()
    assert seq.status == SequenceStatus.EXIT_ENGINE
    b.close()


def test_no_block_is_granted_ahead_once_the_pool_is_down_to_its_headroom():
    b = make_pool(FakeL1(), "b", 256)
    mgr = _manager(lambda reply: None)
    sched = _Scheduler(b, [_wants("s", [])])
    sched._early_copy_shared_prefixes = lambda stop=None: 0
    sched.block_manager.has_admit_headroom = lambda: False
    PoolMidForward(_engine(mgr, sched))
    mgr.while_forward()
    assert not b._stash
    b.close()


def test_the_next_admissions_find_their_blocks_granted():
    l1 = FakeL1()
    b = make_pool(l1, "b", 256)
    mgr = _manager(lambda reply: None)
    sched = _Scheduler(b, [_wants("s", [])])
    sched._early_copy_shared_prefixes = lambda stop=None: 0
    PoolMidForward(_engine(mgr, sched))
    mgr.while_forward()
    assert len(b._stash) == 1 + PoolMidForward.SPARE_BLOCKS
    # Granted, they still count as free.
    assert b.num_free == b.num_usable_blocks
    calls = []
    b._client = SimpleNamespace(
        allocate=lambda *a: calls.append("allocate"),
        apply=lambda *a: calls.append("apply"),
    )
    b.prepare(8)
    assert calls == []


@pytest.mark.parametrize("ask_async", ["0", "1"])
@pytest.mark.parametrize("seed", range(6))
def test_random_passes_leave_the_view_and_the_service_in_step(
    monkeypatch, ask_async, seed
):
    """Requests hit, compute, publish and finish between passes that ask, land
    and grant ahead; the pools are small, so everything evicts. Off the thread
    only the probe of an ask: a grant there races the claims made here."""
    monkeypatch.setenv("ATOM_POOL_ASK_ASYNC", ask_async)
    monkeypatch.setenv("ATOM_POOL_ASK_PROBE_ONLY", ask_async)
    rng = random.Random(seed)
    l1 = FakeL1()
    a = make_pool(l1, "a", 24)
    cache(a, list(range(1, 25)))
    settle(a)
    b = make_pool(l1, "b", 40)
    mgr = _manager(lambda reply: None)
    sched = _Scheduler(b)
    PoolMidForward(_engine(mgr, sched))._spare = 4
    held, fresh = [], 1000
    hit = 0
    for step in range(120):
        first = rng.randrange(1, 20)
        sched.waiting = [
            _wants(f"r{step}", list(range(first, first + rng.randrange(1, 5))))
        ]
        mgr.while_forward()
        if rng.random() < 0.5:
            time.sleep(0.0005)
        # The pass between two forwards: hits claimed, blocks computed.
        b.poll_fetches()
        hits = [i for h in range(first, first + 3) if (i := b.lookup(h)) != -1]
        hit += len(hits)
        for block_id in hits:
            b.claim(block_id)
        mine = list(hits)
        if b.num_free > 6:
            b.prepare(2)
            for _ in range(2):
                block_id = b.pop()
                b.allocate(block_id)
                b.publish(block_id, fresh, toks(fresh % 100))
                fresh += 1
                mine.append(block_id)
        held.append(mine)
        b.flush()
        l1.commit("b", time.monotonic_ns())
        while len(held) > 3:
            for block_id in reversed(held.pop(0)):
                b.free(block_id)
    for mine in held:
        for block_id in mine:
            b.free(block_id)
    deadline = time.monotonic() + 10
    while (b._asks or b._fetches) and time.monotonic() < deadline:
        time.sleep(0.001)
        b.poll_fetches()
    assert not b._asks and not b._fetches and hit and b.blocks_evicted
    consistent(b)
    b.close()
    a.close()


def _step_engine(polled):
    """`EngineCore._process_engine_step_inner` over a one-request batch whose
    forward leaves `_kv_polled_midforward` as `polled`."""
    core = engine_core_module.EngineCore
    engine = core.__new__(core)
    order = []
    batch = SimpleNamespace(
        req_ids=[1],
        connector_meta_output=None,
        total_seqs_num_prefill=0,
        total_seqs_num_decode=1,
    )
    engine.kv_transfer_enabled = True
    engine._wake_event = threading.Event()
    engine.scheduler = SimpleNamespace(
        schedule=lambda: (batch, {}),
        take_rejected=lambda: None,
        compute_detailed_aggregates=lambda *a: None,
        metrics=SimpleNamespace(record_forward=lambda *a: None),
        prefill_delayer=None,
    )

    def call_func(name, *args, **kwargs):
        order.append(name)
        engine._kv_polled_midforward = polled

    engine.runner_mgr = SimpleNamespace(call_func=call_func)
    engine._poll_kv_transfer_progress = lambda: order.append("poll")
    engine._postprocess = lambda *a: order.append("postprocess")
    return engine, order


@pytest.mark.parametrize("polled", [False, True])
def test_an_answer_taken_mid_forward_is_not_polled_again_before_postprocess(
    monkeypatch, polled
):
    monkeypatch.setattr(
        engine_core_module, "connector_metadata_has_work", lambda meta: False
    )
    monkeypatch.setattr(engine_core_module.tracing, "record_forward", lambda *a: None)
    engine, order = _step_engine(polled)
    assert engine._process_engine_step_inner()
    assert order == ["forward", *([] if polled else ["poll"]), "postprocess"]
    assert engine._kv_polled_midforward is False


def test_the_answer_marks_the_forward_only_when_it_was_in():
    b = make_pool(FakeL1(), "b", 8)
    mgr = _manager(lambda reply: reply("fwd"))
    engine = _engine(mgr, _Scheduler(b), answers=[None, "answer"])
    PoolMidForward(engine)
    for taken in (False, True, False):
        mgr.call_func("forward", object(), wait_out=True)
        assert engine._kv_polled_midforward is taken
    b.close()


def test_the_first_answer_requested_behind_a_forward_waits_for_its_postprocess():
    """The first completion query of an engine goes out behind its first forward,
    so its answer may name a prompt of that batch as sent. Polled right after the
    forward it would find nothing to free, and the blocks deferred by the batch's
    postprocess would stay held for good."""
    b = make_pool(FakeL1(), "b", 8)
    mgr = _manager(lambda reply: reply("fwd"))
    mgr._pending_kv_aggregation = None
    engine = _engine(mgr, _Scheduler(b))

    def collect():
        mgr._pending_kv_aggregation = object()

    engine._collect_kv_transfer_progress = collect
    PoolMidForward(engine)
    mgr.call_func("forward", object(), wait_out=True)
    assert engine._kv_polled_midforward is True
    mgr.call_func("forward", object(), wait_out=True)
    assert engine._kv_polled_midforward is False  # asked for ahead of this one
    b.close()


def test_the_hook_stays_off_where_it_cannot_serve(monkeypatch):
    pool = SimpleNamespace(async_fetch=True, on_async_done=lambda cb: None)
    mgr = SimpleNamespace(while_forward=None, wake=lambda: None)
    engine = SimpleNamespace(
        label="test", runner_mgr=mgr, scheduler=_Scheduler(pool), wake_forward=None
    )
    assert pool_midforward_hook(engine, PRODUCER) is None  # off by default
    monkeypatch.setenv("ATOM_POOL_MIDFORWARD", "1")
    assert pool_midforward_hook(engine, _config("kv_consumer")) is None
    assert mgr.while_forward is None
    pool.async_fetch = False
    assert pool_midforward_hook(engine, PRODUCER) is None
    pool.async_fetch = True
    assert isinstance(pool_midforward_hook(engine, PRODUCER), PoolMidForward)
    assert mgr.while_forward is not None and engine.wake_forward is mgr.wake
    # A pass leaves its asks' answers to the forward only where one follows.
    assert engine.scheduler.asks_midforward
    mgr.while_forward = None
    assert isinstance(pool_midforward_hook(engine, _config(dp=1)), PoolMidForward)
    assert not engine.scheduler.asks_midforward
    monkeypatch.setenv("ATOM_POOL_MIDFORWARD_HOLD_ASKS", "1")
    mgr.while_forward = None
    assert isinstance(pool_midforward_hook(engine, _config(dp=1)), PoolMidForward)
    assert engine.scheduler.asks_midforward


def test_only_the_next_admissions_are_asked_for_again():
    b = make_pool(FakeL1(), "b", 8)
    mgr = _manager(lambda reply: None)
    head = PoolMidForward.REASK_HEAD
    waiting = [_wants(f"r{i}", []) for i in range(head + 2)]
    waiting[1].status = SequenceStatus.ABORTED
    sched = _Scheduler(b, waiting)
    sched._early_copy_shared_prefixes = lambda stop=None: 0
    PoolMidForward(_engine(mgr, sched))
    mgr.while_forward()
    assert sched.rearmed == [f"r{i}" for i in range(head) if i != 1]
    b.close()


def test_a_wait_before_the_next_schedule_is_not_a_gap_between_two_forwards():
    hook = PoolMidForward.__new__(PoolMidForward)
    hook._replied_at = 0.0
    hook.on_schedule_resumed()
    assert hook._replied_at == 0.0
    hook._replied_at = 5.0
    hook.on_schedule_resumed()
    assert hook._replied_at > 5.0
