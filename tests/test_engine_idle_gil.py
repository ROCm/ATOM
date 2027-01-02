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
from types import SimpleNamespace
from unittest import mock

import pytest
from aiter_stub import stubbed_aiter
from conftest import MockConfig
from test_dwdp import _engine_core

from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import Sequence
from atom.sampling_params import SamplingParams

with stubbed_aiter():
    from atom.model_engine import engine_core
    from atom.model_engine.engine_core import EngineCore, StreamHandoff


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

    def postprocess(seqs, fwd_out, stream_sink, batch):
        stream_sink.put_step([("seq", "chunk")], True)
        return ["finished seq"]

    engine = SimpleNamespace(
        _report_backlog=False,
        stream_sink=SimpleNamespace(put_step=lambda *a: events.append("STREAM")),
        output_queue=SimpleNamespace(put_nowait=lambda item: events.append("finished")),
        _release_request_resources=lambda seqs: None,
        scheduler=SimpleNamespace(postprocess=postprocess),
    )

    EngineCore._postprocess(engine, [], None, None)

    # The last chunk and the finished list are queued before the sender is
    # handed the GIL.
    assert events == ["STREAM", "finished", "yield"]


def test_engine_core_init_wires_the_handoff(monkeypatch):
    core, _ = _engine_core(monkeypatch)
    assert core.stream_sink.output_queue is core.output_queue


def _fake_sender(monkeypatch, output_queue, take_on):
    # `yield_gil` as the sender: its `take_on`-th call takes one item; each call
    # is 1 s on a fake clock, the deadline 4 s.
    now, taken = [0], []

    def yield_gil():
        now[0] += 1
        if now[0] == take_on:
            taken.append(output_queue.get_nowait())

    monkeypatch.setattr(engine_core, "yield_gil", yield_gil)
    monkeypatch.setattr(engine_core, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(engine_core, "STREAM_HANDOFF_TIMEOUT_S", 4)
    return taken, now


@pytest.mark.parametrize(
    "finished, take_on, yields",
    [(True, 3, 3), (False, 1, 0), (True, None, 4)],
    ids=["until-taken", "nothing-finished", "deadline"],
)
def test_handoff_yields_until_taken_or_deadline(monkeypatch, finished, take_on, yields):
    out = queue.Queue()
    _, now = _fake_sender(monkeypatch, out, take_on)
    StreamHandoff(out).put_step([(1, "chunk")], finished)
    assert now[0] == yields


def _step(token, sched=None, seq=None, **kw):
    if sched is None:
        sched, params = Scheduler(MockConfig()), SamplingParams(max_tokens=16, **kw)
        seq = Sequence(list(range(10, 18)), 4, sampling_params=params)
        sched.add(seq)
    batch, seqs = sched.schedule()
    out = ScheduledBatchOutput([seq.id], [(token,)], None, None, None)
    return sched, seq, (list(seqs.values()), out, batch)


def test_finished_step_is_sent_before_its_blocks_are_freed(monkeypatch):
    # Fails when the stream output is parked until `postprocess` returns.
    sched, seq, (seqs, out, batch) = _step(40)
    sched.postprocess(seqs, out, batch=batch)
    q = queue.Queue()
    core = SimpleNamespace(_report_backlog=False, scheduler=sched, output_queue=q)
    core.stream_sink = StreamHandoff(q)
    core._release_request_resources = lambda seqs: None
    taken, _ = _fake_sender(monkeypatch, q, take_on=1)
    seen_at_free, free = [], sched.block_manager.deallocate
    monkeypatch.setattr(
        sched.block_manager,
        "deallocate",
        lambda s: seen_at_free.append(taken[:]) or free(s),
    )
    EngineCore._postprocess(core, *_step(2, sched, seq)[2])  # 2 is EOS

    # The sender already holds the terminal chunk when the free starts.
    (((kind, ((seq_id, output),)),),) = seen_at_free
    assert (kind, seq_id, output.finished) == ("STREAM", seq.id, True)
    # The finished seq itself still follows the free, which mutates it.
    assert list(q.queue) == [[seq]]


@pytest.mark.parametrize(
    "finish", [None, "eos", "structured_output_error", "logprob_error"]
)
def test_postprocess_flags_the_steps_that_finished(finish):
    # Each of the three finished-output build sites must set the flag.
    logprobs = 1 if finish == "logprob_error" else None
    sched, seq, (seqs, out, batch) = _step(
        2 if finish == "eos" else 40, logprobs=logprobs
    )
    if finish == "structured_output_error":
        out.constraint_errors = {seq.id: "grammar rejected the token"}
    sink = mock.Mock(spec=["put_step"])
    sched.postprocess(seqs, out, stream_sink=sink, batch=batch)
    ((stream_outputs, flag),) = [c.args for c in sink.put_step.call_args_list]
    assert [o.finish_reason for _, o in stream_outputs] == [finish]
    assert flag is (finish is not None)
