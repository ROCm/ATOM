# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`atom:pp_stage_seconds` / `atom:pp_stage_steps` on a fake clock and fake
device events: host parts split a stage's forward, device parts are read only
once complete, loop parts split a downstream engine loop's wall time."""

import functools
import inspect
import logging
import math
from collections import deque
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter
from prometheus_client import CollectorRegistry

from atom.metrics.pp_stage import (
    DEVICE_PARTS,
    HOST_PARTS,
    LOOP_PARTS,
    RUNNER_PARTS,
    PPLoopMetrics,
    PPStageMetrics,
    UntimedLoop,
    worker_engine_role,
)

runner_module = None  # bound by `_engine_modules` for the whole file
pp_core_module = None

REAL = SimpleNamespace(is_dummy_run=False, req_ids=[3])


@pytest.fixture(scope="module", autouse=True)
def _engine_modules():
    """The real runner and PP engine core; AITER stood in for on a CPU job."""
    global runner_module, pp_core_module
    with atom_without_aiter() as load:
        runner_module = load("atom.model_engine.model_runner")
        pp_core_module = load("atom.model_engine.pp_engine_core")
        yield


@pytest.fixture(autouse=True)
def _write_at_once(monkeypatch):
    monkeypatch.setattr("atom.metrics.summed_counters.WRITE_INTERVAL_S", 0.0)


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.reads = 0

    def __call__(self):
        self.reads += 1
        return self.now

    def advance(self, seconds):
        self.now += seconds


class FakeGpu:
    """Hands each recorded event the next device time; `reached` is how far
    the device has run."""

    def __init__(self, *stamps):
        self.stamps = list(stamps)
        self.reached = -math.inf
        self.created = 0

    def event(self):
        self.created += 1
        return FakeEvent(self)


class FakeEvent:
    def __init__(self, gpu):
        self.gpu = gpu
        self.at = None

    def record(self):
        self.at = self.gpu.stamps.pop(0)

    def query(self):
        return self.at <= self.gpu.reached

    def elapsed_time(self, end):
        assert self.query() and end.query(), "read before completion"
        return (end.at - self.at) * 1000.0

    def synchronize(self):
        raise AssertionError("PP stage metrics must never wait on the device")


def stage_metrics(pp_rank=1, gpu=None, **kw):
    """Without `gpu`, on a device that never reaches an event."""
    registry, clock = CollectorRegistry(), FakeClock()
    gpu = gpu or FakeGpu(*[0.0] * 64)
    metrics = PPStageMetrics(
        pp_rank,
        gpu.event,
        clock=clock,
        registry=registry,
        **kw,
    )
    return metrics, clock, registry


def values(registry):
    """{part: seconds}, plus "steps" when the step counter is registered."""
    out = {}
    for family in registry.collect():
        for sample in family.samples:
            if sample.name == "atom:pp_stage_seconds_total":
                out[sample.labels["part"]] = sample.value
            elif sample.name == "atom:pp_stage_steps_total":
                out["steps"] = sample.value
    return out


def run_step(metrics, clock, durations, *, recv=True, send=True, batch=REAL):
    """One forward: `durations` are the seconds spent before each mark after
    `step_begin` (recv_begin, forward_begin, forward_end, send_end, step_end)."""
    marks = [metrics.recv_begin] if recv else []
    marks += [metrics.forward_begin, metrics.forward_end]
    marks += [metrics.send_end] if send else []
    marks.append(metrics.step_end)
    assert len(marks) == len(durations)
    metrics.step_begin(batch)
    for mark, seconds in zip(marks, durations):
        clock.advance(seconds)
        mark()


def test_every_series_starts_at_zero_with_its_labels():
    registry = stage_metrics(
        pp_rank=2, gpu=FakeGpu(), dp_rank=1, engine_role="prefill"
    )[2]
    assert values(registry) == {
        **dict.fromkeys(HOST_PARTS + RUNNER_PARTS + DEVICE_PARTS, 0.0),
        "steps": 0.0,
    }
    labels = {
        s.labels["pp_rank"] + s.labels["dp_rank"] + s.labels["engine_role"]
        for family in registry.collect()
        for s in family.samples
    }
    assert labels == {"21prefill"}
    loop_registry = CollectorRegistry()
    PPLoopMetrics(2, registry=loop_registry)
    assert values(loop_registry) == dict.fromkeys(LOOP_PARTS, 0.0)


@pytest.mark.parametrize(
    ("rapidserve", "decode", "role"),
    [(False, True, "default"), (True, False, "prefill"), (True, True, "decode")],
)
def test_worker_engine_role(rapidserve, decode, role):
    config = SimpleNamespace(enable_rapidserve=rapidserve, disagg_is_decode=decode)
    assert worker_engine_role(config) == role


def _config(pp_size, pp_rank=1):
    return SimpleNamespace(
        pipeline_parallel_size=pp_size,
        tensor_parallel_size=1,
        enable_rapidserve=False,
        kv_transfer_config={},
        parallel_config=SimpleNamespace(
            pipeline_parallel_rank=pp_rank,
            data_parallel_rank=3,
            pp_meta_addrs=[],
            pp_token_addr="",
        ),
    )


def test_a_timed_pp_stages_tp_rank_0_alone_builds_runner_metrics():
    registry, event = CollectorRegistry(), FakeGpu().event
    build = PPStageMetrics.for_runner
    assert build(_config(2), 0, None, registry=registry) is None
    assert build(_config(1), 0, event, registry=registry) is None
    assert build(_config(2), 1, event, registry=registry) is None
    assert values(registry) == {}
    assert build(_config(2), 0, event, registry=registry) is not None
    labels = [s.labels for f in registry.collect() for s in f.samples]
    assert {(x["pp_rank"], x["dp_rank"], x["engine_role"]) for x in labels} == {
        ("1", "3", "default")
    }


def test_the_runners_poll_reads_the_last_forwards_device_parts():
    gpu = FakeGpu(0.0, 1.0, 3.0)
    metrics, clock, registry = stage_metrics(gpu=gpu)
    run_step(metrics, clock, [0.0] * 5)
    assert values(registry)["gpu_forward"] == 0.0
    gpu.reached = 3.0
    runner = SimpleNamespace(gpu_forward_metrics=None, pp_stage_metrics=metrics)
    runner_module.ModelRunner.poll_forward_metrics(runner)
    assert values(registry)["gpu_forward"] == 2.0


def test_the_runner_installs_its_forward_metrics_after_the_warmup():
    source = inspect.getsource(runner_module.ModelRunner.__init__)
    warmup = source.index("self._maybe_warmup()")
    assert source.index("self._init_forward_metrics(config)") > warmup


@pytest.mark.parametrize("pp_size, timer", [(1, 1), (2, 0), (2, 1)])
def test_a_runner_installs_its_stages_metrics(monkeypatch, pp_size, timer):
    monkeypatch.setenv("ATOM_ENABLE_METRICS_DEVICE_TIMER", str(timer))
    monkeypatch.setattr(runner_module, "GPUForwardMetrics", mock.Mock())
    built = functools.partial(PPStageMetrics.for_runner, registry=CollectorRegistry())
    monkeypatch.setattr(
        runner_module, "PPStageMetrics", SimpleNamespace(for_runner=built)
    )
    runner = SimpleNamespace(rank=0)
    runner_module.ModelRunner._init_forward_metrics(runner, _config(pp_size))
    assert (runner.pp_stage_metrics is not None) == (pp_size > 1 and timer == 1)


@pytest.mark.parametrize("pp_rank, timer", [(0, 1), (1, 0), (1, 1)])
def test_a_timed_downstream_stages_engine_core_builds_loop_metrics(
    monkeypatch, pp_rank, timer
):
    def engine_core_init(self, config, input_address, output_address):
        self.label = "pp"
        self.scheduler = SimpleNamespace(
            block_manager=SimpleNamespace(enable_prefix_caching=False)
        )

    built = []
    core = pp_core_module.PPEngineCoreProc
    monkeypatch.setenv("ATOM_PP_IPC", "0")
    monkeypatch.setenv("ATOM_ENABLE_METRICS_DEVICE_TIMER", str(timer))
    monkeypatch.setattr(core.__bases__[0], "__init__", engine_core_init)
    monkeypatch.setattr(pp_core_module, "PPStageTransport", lambda *a, **k: None)
    monkeypatch.setattr(
        pp_core_module, "PPLoopMetrics", lambda *a, **k: built.append((a, k)) or "loop"
    )
    stage = core(_config(2, pp_rank), "in", "out")
    timed = pp_rank == 1 and timer == 1
    assert built == [((1,), {"dp_rank": 3, "engine_role": "default"})] * timed
    if not timed:
        assert isinstance(stage.pp_loop_metrics, UntimedLoop)
        stage.pp_loop_metrics.start()
        stage.pp_loop_metrics.lap("loop_util")


def test_a_middle_stage_splits_its_forward_into_host_parts():
    metrics, clock, registry = stage_metrics()
    run_step(metrics, clock, (1.0, 3.0, 0.5, 1.5, 0.25))
    assert values(registry) == {
        "prepare": 1.0,
        "recv_wait": 3.0,
        "launch": 0.5,
        "send": 1.5,
        "post": 0.25,
        **dict.fromkeys(RUNNER_PARTS + DEVICE_PARTS, 0.0),
        "steps": 1.0,
    }
    assert clock.reads == 6


def test_steps_are_written_at_most_once_a_second_and_the_rest_by_an_idle_poll(
    monkeypatch,
):
    monkeypatch.setattr("atom.metrics.summed_counters.WRITE_INTERVAL_S", 1.0)
    metrics, clock, registry = stage_metrics()
    for _ in range(3):  # 0.5 s each: written at 0.5 and at 1.5 s, not at 1.0 s
        run_step(metrics, clock, (0.1,) * 5)
        written = values(registry)["steps"]
        assert written == (1 if clock.now < 1.4 else 3)
    run_step(metrics, clock, (0.1,) * 5)
    assert values(registry)["steps"] == 3
    clock.advance(1.0)
    metrics.poll()
    assert values(registry)["steps"] == 4
    assert values(registry)["launch"] == pytest.approx(0.4)


def test_the_first_stage_prepares_until_the_model_call():
    metrics, clock, registry = stage_metrics(pp_rank=0)
    run_step(metrics, clock, (2.0, 1.0, 0.5, 0.5), recv=False)
    got = values(registry)
    assert (got["prepare"], got["recv_wait"], got["launch"]) == (2.0, 0.0, 1.0)
    assert (got["send"], got["post"], got["steps"]) == (0.5, 0.5, 1.0)


def test_the_last_stage_posts_from_the_forward_end():
    metrics, clock, registry = stage_metrics(pp_rank=3)
    run_step(metrics, clock, (1.0, 2.0, 0.5, 4.0), send=False)
    got = values(registry)
    assert (got["recv_wait"], got["launch"], got["send"]) == (2.0, 0.5, 0.0)
    assert (got["post"], got["steps"]) == (4.0, 1.0)


@pytest.mark.parametrize(
    "batch",
    [
        None,
        SimpleNamespace(is_dummy_run=True, req_ids=[1]),
        SimpleNamespace(is_dummy_run=False, req_ids=[]),
    ],
)
def test_dummy_and_empty_steps_count_nothing(batch):
    gpu = FakeGpu()
    metrics, clock, registry = stage_metrics(gpu=gpu)
    run_step(metrics, clock, (1.0, 1.0, 1.0, 1.0, 1.0), batch=batch)
    assert set(values(registry).values()) == {0.0}
    assert gpu.created == 0


def test_device_parts_are_read_once_complete_and_never_waited_on():
    gpu = FakeGpu(5.0, 5.5, 7.5)
    metrics, clock, registry = stage_metrics(gpu=gpu)
    run_step(metrics, clock, (1.0, 1.0, 1.0, 1.0, 1.0))
    metrics.poll()
    assert (values(registry)["gpu_recv_wait"], values(registry)["gpu_forward"]) == (
        0.0,
        0.0,
    )
    gpu.reached = 7.5
    metrics.poll()
    got = values(registry)
    assert (got["gpu_recv_wait"], got["gpu_forward"]) == (0.5, 2.0)


def test_stage_zero_has_no_device_recv_wait():
    gpu = FakeGpu(1.0, 4.0)
    metrics, clock, registry = stage_metrics(pp_rank=0, gpu=gpu)
    run_step(metrics, clock, (1.0, 1.0, 1.0, 1.0), recv=False)
    gpu.reached = math.inf
    # The next step's begin polls the completed one.
    metrics.step_begin(None)
    got = values(registry)
    assert (got["gpu_recv_wait"], got["gpu_forward"], gpu.created) == (0.0, 3.0, 2)


def test_events_are_reused_and_the_pending_bound_drops_device_samples():
    gpu = FakeGpu(0.0, 1.0, 3.0, 10.0, 11.0, 12.0)
    metrics, clock, registry = stage_metrics(gpu=gpu, max_pending=1)
    run_step(metrics, clock, (1.0,) * 5)
    # The first step is still pending: the second records no events.
    run_step(metrics, clock, (1.0,) * 5)
    assert (gpu.created, values(registry)["steps"]) == (3, 2.0)
    gpu.reached = 3.0
    run_step(metrics, clock, (1.0,) * 5)
    assert gpu.created == 3
    gpu.reached = 12.0
    metrics.poll()
    got = values(registry)
    assert (got["gpu_recv_wait"], got["gpu_forward"]) == (2.0, 3.0)


def test_a_forward_that_raises_counts_no_step_and_frees_its_events():
    gpu = FakeGpu(0.0, 1.0, 5.0, 6.0, 8.0)
    metrics, clock, registry = stage_metrics(gpu=gpu)
    metrics.step_begin(REAL)
    clock.advance(1.0)
    metrics.recv_begin()
    clock.advance(1.0)
    metrics.forward_begin()  # the model call raises after this mark
    run_step(metrics, clock, (1.0,) * 5)
    got = values(registry)
    assert (got["steps"], got["prepare"], got["recv_wait"]) == (1.0, 2.0, 2.0)
    assert gpu.created == 3
    gpu.reached = 8.0
    metrics.poll()
    got = values(registry)
    assert (got["gpu_recv_wait"], got["gpu_forward"]) == (1.0, 2.0)


def test_invalid_device_timing_is_logged_and_not_counted(caplog):
    gpu = FakeGpu(0.0, 4.0, 2.0)
    metrics, clock, registry = stage_metrics(gpu=gpu)
    run_step(metrics, clock, (1.0,) * 5)
    gpu.reached = math.inf
    with caplog.at_level(logging.WARNING, logger="atom"):
        metrics.poll()
    assert "Invalid PP stage device timing" in caplog.text
    got = values(registry)
    assert (got["gpu_recv_wait"], got["gpu_forward"]) == (0.0, 0.0)


def test_runner_parts_are_timed_even_when_the_block_raises():
    metrics, clock, registry = stage_metrics()
    with metrics.timed("connector"):
        clock.advance(0.75)
    with pytest.raises(RuntimeError), metrics.timed("out_wait"):
        clock.advance(0.5)
        raise RuntimeError
    got = values(registry)
    assert (got["connector"], got["out_wait"], got["steps"]) == (0.75, 0.5, 0.0)


def test_loop_laps_sum_to_the_loop_wall_time():
    registry, clock = CollectorRegistry(), FakeClock()
    clock.advance(100.0)
    laps = PPLoopMetrics(1, clock=clock, registry=registry)
    clock.advance(5.0)
    laps.start()
    for part, seconds in (("loop_util", 1.0), ("loop_rpc", 4.0), ("loop_util", 2.0)):
        clock.advance(seconds)
        laps.lap(part)
    got = values(registry)
    assert (got["loop_util"], got["loop_rpc"]) == (3.0, 4.0)
    assert sum(got.values()) == clock.now - 105.0


# -- Runner wiring ------------------------------------------------------------


class Marks:
    """Records `PPStageMetrics` marks into `seen` (a stand-in for the class)."""

    def __init__(self, seen):
        for name in ("recv_begin", "forward_begin", "forward_end", "send_end"):
            setattr(self, name, lambda name=name: seen.append(name))


def _run_model(monkeypatch, *, first, last, ipc):
    """`ModelRunner.run_model` on one eager PP prefill step; the marks and the
    stage I/O it ran, in order."""
    seen = []
    mode = SimpleNamespace(
        assert_shape_contract=lambda *args: None,
        sync=SimpleNamespace(prefill_across_dp=[True]),
        use_cudagraph=False,
        running_tokens=4,
        scheduled_tokens=4,
        pcp_groups=None,
    )
    context = SimpleNamespace(
        scheduled_bs=1, running_bs=1, is_prefill=True, positions=None, forward_mode=mode
    )
    forward = SimpleNamespace(context=context, attn_metadata=None, ubatch_slices=None)
    monkeypatch.setattr(runner_module, "get_forward_context", lambda: forward)
    monkeypatch.setattr(runner_module, "build_run_label", lambda **kwargs: "prefill")
    group = SimpleNamespace(world_size=4, is_first_rank=first, is_last_rank=last)
    monkeypatch.setattr(runner_module, "get_pp_group", lambda: group)
    monkeypatch.setattr(
        runner_module,
        "recv_intermediate_tensors",
        lambda: seen.append("recv") or SimpleNamespace(tensors={}),
    )
    monkeypatch.setattr(
        runner_module, "commit_pp_send_work", lambda work: seen.append("commit")
    )
    monkeypatch.setattr(
        runner_module,
        "async_send_intermediate_tensors",
        lambda out, owned: seen.append("send") or "work",
    )

    def model(*args, **kw):
        seen.append("model")
        return torch.zeros(4, 8)

    rx = SimpleNamespace(recv=lambda: seen.append("recv") or ("received", None))
    tx = SimpleNamespace(send=lambda *sent: seen.append("send"))
    runner = SimpleNamespace(
        config=SimpleNamespace(prefill_context_parallel_size=1),
        sp_mega_moe=None,
        _step_override=None,
        _detailed_label_suffix=lambda batch: "",
        _setup_pp_shared_indexer=lambda: None,
        _dynamic_chunking=mock.Mock(),
        model=model,
        _pp_ipc=ipc,
        _pp_ipc_receiver=lambda: rx,
        _pp_ipc_sender=lambda: tx,
        _pp_recv_needs_sparse=False,
        _pp_send_needs_sparse=False,
        _pp_pending_send="previous step",
        _is_pure_middle_chunk=runner_module.ModelRunner._is_pure_middle_chunk,
        pp_aux_relay=None,
        pp_stage_metrics=Marks(seen),
    )
    runner_module.ModelRunner.run_model(runner, torch.zeros(4))
    return seen


@pytest.mark.parametrize("ipc", [False, True])
def test_run_model_marks_a_middle_stage_around_its_receive_forward_and_send(
    monkeypatch, ipc
):
    seen = _run_model(monkeypatch, first=False, last=False, ipc=ipc)
    # Over NCCL the send part also commits the previous step's send.
    send = ["send"] if ipc else ["commit", "send"]
    assert seen == [
        "recv_begin",
        "recv",
        "forward_begin",
        "model",
        "forward_end",
        *send,
        "send_end",
    ]


def test_run_model_marks_the_first_and_last_stage(monkeypatch):
    first = _run_model(monkeypatch, first=True, last=False, ipc=False)
    assert first == [
        "forward_begin",
        "model",
        "forward_end",
        "commit",
        "send",
        "send_end",
    ]
    last = _run_model(monkeypatch, first=False, last=True, ipc=False)
    assert last == ["recv_begin", "recv", "forward_begin", "model", "forward_end"]


def test_forward_brackets_each_step_and_unwraps_to_its_body():
    seen = []
    stage = SimpleNamespace(
        step_begin=lambda batch: seen.append(("begin", batch)),
        step_end=lambda: seen.append("end"),
    )

    class Stop(Exception):
        pass

    def advance():
        seen.append("body")
        raise Stop

    runner = SimpleNamespace(pp_stage_metrics=stage, _advance_forward_vars=advance)
    with pytest.raises(Stop):
        runner_module.ModelRunner.forward(runner, REAL)
    # A forward that raises never reaches `step_end`.
    assert seen == [("begin", REAL), "body"]

    seen.clear()
    step = runner_module._pp_stage_step(lambda self, batch: seen.append("body") or 7)
    assert step(runner, REAL) == 7
    assert seen == [("begin", REAL), "body", "end"]
    runner.pp_stage_metrics = None
    assert step(runner, REAL) == 7

    # Profilers resolve a method by `inspect.unwrap(...).__code__`.
    cls = runner_module.ModelRunner
    for name in (
        "forward",
        "process_kvconnector_output",
        "_process_kvconnector_output_relocating",
    ):
        assert inspect.unwrap(getattr(cls, name)).__code__.co_name == name


def test_connector_dispatch_is_a_runner_part(monkeypatch):
    metrics, clock, registry = stage_metrics(pp_rank=2)
    connector = SimpleNamespace(start_load_kv=lambda meta: clock.advance(0.25))
    monkeypatch.setattr(runner_module, "get_kvconnector", lambda: connector)
    runner = SimpleNamespace(pp_stage_metrics=metrics)
    runner_module.ModelRunner.process_kvconnector_output(runner, object())
    runner.pp_stage_metrics = None
    runner_module.ModelRunner.process_kvconnector_output(runner, object())
    assert values(registry)["connector"] == 0.25


def test_out_wait_is_the_wait_for_a_deferred_outputs_ids():
    metrics, clock, registry = stage_metrics(pp_rank=3)

    def receive(_queue):
        clock.advance(0.5)
        return np.array([9, 8])

    runner = SimpleNamespace(
        _pp_pending_out=[([4, 5], None)],
        pp_stage_metrics=metrics,
        tokenID_processor=SimpleNamespace(
            token_ids_cpu=None, recv_async_output=receive
        ),
    )
    out = runner_module.ModelRunner.pp_collect_output(runner)
    assert out.token_ids == [(9,), (8,)]
    assert values(registry)["out_wait"] == 0.5


# -- Downstream engine loop ---------------------------------------------------


def _downstream_loop(monkeypatch, script, *, kv=True, async_last=False):
    """Run `_downstream_busy_loop` over `script`, one (held, batch) per
    iteration, on a fake clock where every operation takes a fixed time; the
    loop parts it charged."""
    registry, clock = CollectorRegistry(), FakeClock()
    proc = pp_core_module.PPEngineCoreProc.__new__(pp_core_module.PPEngineCoreProc)
    proc.pp_loop_metrics = PPLoopMetrics(3, clock=clock, registry=registry)
    proc.is_last = True
    proc.pp_last_async_out = async_last
    proc.kv_transfer_enabled = kv
    proc._is_rl_weights_offloaded = False
    proc.scheduler = mock.MagicMock()
    proc.scheduler.kv_connector = None
    proc.utility_handler, proc.utility_queue = mock.MagicMock(), mock.MagicMock()
    proc.utility_handler.process_queue.side_effect = lambda *a: clock.advance(1)
    steps, batch_now = deque(script), []
    proc.pull_and_process_input_queue = lambda: not steps

    def is_held():
        held, batch = steps.popleft()
        batch_now[:] = [batch]
        return held

    def recv_metadata(timeout_ms):
        # A time-out waits out its poll; a batch takes 10.
        clock.advance(10 if batch_now[0] is not None else timeout_ms)
        return batch_now[0]

    proc._is_engine_held = is_held
    proc._poll_and_send_kv_status = lambda: clock.advance(50)
    monkeypatch.setattr(pp_core_module.time, "sleep", lambda s: clock.advance(7))
    proc.pp_transport = mock.MagicMock()
    proc.pp_transport.recv_metadata.side_effect = recv_metadata
    proc.pp_transport.send_completion.side_effect = lambda *a: clock.advance(4)
    costs = {
        "flush_pp_send": 3,
        "process_kvconnector_output": 20,
        "forward": 300,
        "pp_collect_output": 40,
    }

    def call_func(name, *args, wait_out=False):
        clock.advance(costs.get(name, 0))
        if name == "forward" and async_last:
            return "PP_OUTPUT_PENDING"
        return "out"

    proc.runner_mgr = mock.MagicMock()
    proc.runner_mgr.call_func.side_effect = call_func
    proc._downstream_busy_loop()
    return values(registry)


def _batch(req_ids=(1,), meta=True):
    return SimpleNamespace(
        req_ids=list(req_ids),
        connector_meta_output=object() if meta else None,
        produces_output=lambda: True,
        pp_completion_ack=False,
    )


def test_the_loop_charges_each_branch_to_its_part(monkeypatch):
    got = _downstream_loop(
        monkeypatch,
        [
            (True, None),  # held: KV poll + sleep
            (False, None),  # metadata time-out: KV poll + send flush
            (False, _batch()),  # connector, forward, KV poll, completion
            (False, _batch(req_ids=())),  # connector-only batch
        ],
    )
    assert got == {
        "loop_util": 4,
        "loop_held": 57,
        "loop_meta": 20,
        "loop_idle": 153,
        "loop_connector": 40,
        "loop_rpc": 300,
        "loop_kv": 100,
        "loop_report": 4,
    }


def test_the_ipc_last_stage_reports_after_the_next_launch(monkeypatch):
    got = _downstream_loop(
        monkeypatch,
        [
            (False, _batch(meta=False)),  # launched; its ids are collected later
            (True, None),  # held with one unreported batch
            (False, _batch(meta=False)),
            (False, None),  # nothing new: report the one left
        ],
        kv=False,
        async_last=True,
    )
    collect_and_send = 40 + 4
    assert got == {
        "loop_util": 4,
        # Held with an unreported batch: its report, then the sleep.
        "loop_held": collect_and_send + 7,
        "loop_meta": 20,
        "loop_idle": 0,
        "loop_connector": 0,
        "loop_rpc": 600,
        "loop_kv": 0,
        # A 0 ms poll that found nothing, then the last report.
        "loop_report": collect_and_send,
    }
