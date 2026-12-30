# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors
"""The engine loop offers the GIL to its process's other threads (`yield_gil`).

`EngineCore.busy_loop` blocks nowhere while it has nothing to schedule, and
nothing blocks between queuing a step's outputs and the loop's next blocking
call. A thread ready to run meanwhile -- the output sender with a finished
request's last chunk -- otherwise waits out CPython's switch interval (5 ms).
"""

import queue
import threading
import time
from types import SimpleNamespace

import pytest
from aiter_stub import stubbed_aiter
from conftest import MockConfig
from test_dwdp import _engine_core, ec

from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import Sequence
from atom.sampling_params import SamplingParams

with stubbed_aiter():
    from atom.model_engine import engine_core
    from atom.model_engine.engine_core import (
        DecodeEngineCore,
        EngineCore,
        StreamSender,
    )


def _idle_engine(passes):
    return SimpleNamespace(
        label="test",
        utility_queue=None,
        utility_handler=SimpleNamespace(
            process_queue=lambda *args: None, push_metrics=lambda **kw: None
        ),
        pull_and_process_input_queue=lambda: next(passes),
        _is_engine_held=lambda: False,
        has_pending_kv_work=lambda: False,
        _wait_for_input=lambda: None,
        _drain_kv_work_at_exit=lambda: None,
        _report_backlog=False,
        scheduler=SimpleNamespace(
            heartbeat_throughput=lambda _: None,
            is_finished=lambda: True,  # nothing to schedule: every pass is idle
            engine_stats=SimpleNamespace(note_idle=lambda _: None),
            publish_kv_events=lambda: None,
            shutdown_kv_events=lambda: None,
            close_kv_connector=lambda: None,
        ),
    )


def test_every_idle_pass_yields_the_gil(monkeypatch):
    yields = []
    monkeypatch.setattr(engine_core, "yield_gil", lambda: yields.append(True))

    EngineCore.busy_loop(_idle_engine(iter([False, False, True])))

    assert yields == [True, True], "one yield per idle pass, none at shutdown"


def test_postprocess_yields_after_queuing_its_outputs(monkeypatch):
    events = []
    monkeypatch.setattr(engine_core, "yield_gil", lambda: events.append("yield"))

    def postprocess(seqs, fwd_out, stream_output_queue, batch):
        stream_output_queue.put([("seq", "chunk")])
        return ["finished seq"]

    engine = SimpleNamespace(
        _report_backlog=False,
        stream_output_queue=queue.Queue(),
        output_queue=SimpleNamespace(
            put_nowait=lambda item: events.append(
                item[0] if isinstance(item, tuple) else "finished"
            )
        ),
        _release_request_resources=lambda seqs: None,
        scheduler=SimpleNamespace(postprocess=postprocess),
    )

    EngineCore._postprocess(engine, [], None, None)

    # The last chunk and the finished list are queued before the sender is
    # handed the GIL.
    assert events == ["STREAM", "finished", "yield"]


def _output(finished):
    return SimpleNamespace(finished=finished)


def test_stream_sink_follows_the_switch(monkeypatch):
    out = queue.Queue()
    monkeypatch.delenv("ATOM_STREAM_BEFORE_FREE", raising=False)
    assert isinstance(
        engine_core.stream_output_sink(out), StreamSender
    ), "on by default"
    monkeypatch.setenv("ATOM_STREAM_BEFORE_FREE", "0")
    assert type(engine_core.stream_output_sink(out)) is queue.Queue
    monkeypatch.setenv("ATOM_STREAM_BEFORE_FREE", "1")
    assert isinstance(engine_core.stream_output_sink(out), StreamSender)


def test_stream_sender_does_not_yield_on_a_step_that_finished_nothing(
    monkeypatch,
):
    # Such a step has no finished output to hand over (an aborted request's
    # blocks may still be freed): a handoff would be a GIL round trip for nothing.
    yields = []
    monkeypatch.setattr(engine_core, "yield_gil", lambda: yields.append(True))
    out = queue.Queue()

    StreamSender(out).put_nowait([(1, _output(False)), (2, _output(False))])

    assert yields == []
    assert out.get_nowait()[0] == "STREAM"


def test_stream_sender_gives_up_on_a_sender_that_never_takes(monkeypatch):
    # Nothing reads this queue: the free still goes ahead after a bounded wait.
    monkeypatch.setattr(engine_core, "STREAM_HANDOFF_TIMEOUT_S", 0.05)
    out = queue.Queue()
    put = threading.Thread(
        target=StreamSender(out).put_nowait,
        args=([(1, _output(True))],),
        daemon=True,
    )
    put.start()
    put.join(timeout=5)

    assert not put.is_alive()
    assert out.qsize() == 1


def _pool_state(kv):
    return (
        sorted(kv._free),
        sorted(kv._used),
        [(block.ref_count, block.hash) for block in kv.blocks],
    )


def _scheduler():
    return Scheduler(
        MockConfig(
            kv_cache_block_size=4,
            num_kvcache_blocks=64,
            enable_prefix_caching=True,
            max_num_batched_tokens=64,
            max_model_len=64,
        )
    )


def _run_turn(sched, finish):
    """Prefill a 22-token prompt, decode two tokens, then sample EOS (2) in a
    step handed to `finish(seqs, fwd_out, batch)`. Returns the seq."""
    seq = Sequence(
        list(range(10, 32)), 4, sampling_params=SamplingParams(max_tokens=16)
    )
    sched.add(seq)
    for token in (40, 41):
        batch, seqs = sched.schedule()
        out = ScheduledBatchOutput([seq.id], [(token,)], None, None, None)
        sched.postprocess(list(seqs.values()), out, batch=batch)
    batch, seqs = sched.schedule()
    finish(seqs, ScheduledBatchOutput([seq.id], [(2,)], None, None, None), batch)
    return seq


class _TakenQueue(queue.Queue):
    """Records each item inside the locked dequeue, so a reader paused right
    after `get()` cannot hide that it already took an item."""

    def _init(self, maxsize):
        super()._init(maxsize)
        self.taken = []

    def _get(self):
        item = super()._get()
        self.taken.append(item)
        return item


def test_finished_step_is_sent_before_its_blocks_are_freed(monkeypatch):
    monkeypatch.setattr(engine_core, "STREAM_HANDOFF_TIMEOUT_S", 5.0)
    sched = _scheduler()
    output_queue = _TakenQueue()
    core = EngineCore.__new__(EngineCore)
    core._report_backlog = False
    core.scheduler = sched
    core.output_queue = output_queue
    core.stream_output_queue = StreamSender(output_queue)
    core.runner_mgr = None
    core._release_request_resources = lambda seqs: None

    def sender():
        while output_queue.get() is not None:
            time.sleep(0.01)  # a slow sender, paused right after each removal

    reader = threading.Thread(target=sender, daemon=True)
    reader.start()

    seen_at_free = []
    deallocate = sched.block_manager.deallocate

    def recording_deallocate(seq):
        seen_at_free.append(list(output_queue.taken))
        deallocate(seq)

    monkeypatch.setattr(sched.block_manager, "deallocate", recording_deallocate)
    seq = _run_turn(
        sched, lambda seqs, out, batch: core._postprocess(seqs.values(), out, batch)
    )
    output_queue.put(None)
    reader.join(timeout=5)

    # The sender already holds the terminal chunk when the free starts.
    (before_free,) = seen_at_free
    assert [item[0] for item in before_free] == ["STREAM"]
    ((seq_id, output),) = before_free[0][1]
    assert seq_id == seq.id and output.finished
    # The finished seq itself still follows the free, which mutates it.
    # This pins that `postprocess` mutates the finished seqs; if that
    # premise goes, delete this line rather than reorder STREAM.
    assert output_queue.taken[-2:] == [[seq], None]

    # Same tokens and the same pool as with ATOM_STREAM_BEFORE_FREE=0.
    reference = _scheduler()
    parked = queue.Queue()
    _run_turn(
        reference,
        lambda seqs, out, batch: reference.postprocess(
            list(seqs.values()), out, stream_output_queue=parked, batch=batch
        ),
    )
    ((_, ref_output),) = parked.get_nowait()
    assert (output.output_tokens, output.finish_reason) == (
        ref_output.output_tokens,
        ref_output.finish_reason,
    )
    assert _pool_state(sched.block_manager.kv) == _pool_state(
        reference.block_manager.kv
    )


def test_postprocess_tells_the_sender_which_steps_finished_without_a_rescan(
    monkeypatch,
):
    # `postprocess` already knows whether it built a finished output; the sender
    # must not scan every streamed output again on each decode step.
    class _Sender(StreamSender):
        __slots__ = ("steps",)

        def put_nowait(self, stream_outputs):
            raise AssertionError("postprocess must pass `finished` (put_step)")

        def put_step(self, stream_outputs, finished):
            self.steps.append(finished)
            super().put_step(stream_outputs, finished)

    monkeypatch.setattr(engine_core, "yield_gil", lambda: None)
    monkeypatch.setattr(engine_core, "STREAM_HANDOFF_TIMEOUT_S", 0.0)
    sched = _scheduler()
    sender = _Sender(queue.Queue())
    sender.steps = []
    seq = Sequence(
        list(range(10, 32)), 4, sampling_params=SamplingParams(max_tokens=16)
    )
    sched.add(seq)
    for token in (40, 41, 2):  # 2 is EOS
        batch, seqs = sched.schedule()
        out = ScheduledBatchOutput([seq.id], [(token,)], None, None, None)
        sched.postprocess(
            list(seqs.values()), out, stream_output_queue=sender, batch=batch
        )

    assert sender.steps == [False, False, True]


@pytest.mark.parametrize("error", ["structured_output", "logprob"])
def test_an_error_finish_tells_the_sender_its_step_finished(monkeypatch, error):
    # The two error finishes build their own finished output, apart from the
    # normal one: each must flag the step too.
    steps = []

    class _Sender(StreamSender):
        __slots__ = ()

        def put_step(self, stream_outputs, finished):
            steps.append((finished, [o.finish_reason for _, o in stream_outputs]))

    sched = _scheduler()
    seq = Sequence(
        list(range(10, 32)),
        4,
        sampling_params=SamplingParams(
            max_tokens=16, logprobs=1 if error == "logprob" else None
        ),
    )
    sched.add(seq)
    batch, seqs = sched.schedule()
    out = ScheduledBatchOutput([seq.id], [(40,)], None, None, None)
    if error == "structured_output":
        out.constraint_errors = {seq.id: "grammar rejected the token"}
    sched.postprocess(
        list(seqs.values()), out, stream_output_queue=_Sender(None), batch=batch
    )

    assert steps == [(True, [f"{error}_error"])]


def test_engine_core_init_wires_the_switch(monkeypatch):
    monkeypatch.setenv("ATOM_STREAM_BEFORE_FREE", "1")
    core, _ = _engine_core(monkeypatch)
    assert isinstance(core.stream_output_queue, ec.StreamSender)
    assert core.stream_output_queue.output_queue is core.output_queue

    monkeypatch.setenv("ATOM_STREAM_BEFORE_FREE", "0")
    core, _ = _engine_core(monkeypatch)
    assert type(core.stream_output_queue) is queue.Queue


def test_a_decode_instance_step_sends_each_stream_output_once():
    """`DecodeEngineCore` drains `stream_output_queue` after `postprocess`, as
    the base step does; with `StreamSender` it finds nothing parked, so each
    STREAM message reaches `output_queue` once, ahead of the finished list."""
    output_queue = queue.Queue()
    seq = object()
    stream = [("r", SimpleNamespace(finished=True))]

    def postprocess(seqs, fwd_out, stream_output_queue):
        stream_output_queue.put_nowait(stream)
        return [seq]

    core = DecodeEngineCore.__new__(DecodeEngineCore)
    core.output_queue = output_queue
    core.stream_output_queue = StreamSender(output_queue)
    core.scheduler = SimpleNamespace(
        has_requests=lambda: True,
        schedule=lambda: (SimpleNamespace(), {}),
        metrics=SimpleNamespace(record_forward=lambda *args: None),
        postprocess=postprocess,
    )
    core.runner_mgr = SimpleNamespace(call_func=lambda *args, **kw: None)
    assert core._process_engine_step_inner()
    assert list(output_queue.queue) == [("STREAM", stream), [seq]]
