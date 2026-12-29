# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`atom:pp_stage_seconds` / `atom:pp_stage_steps` on a fake clock and fake
device events: host parts split a stage's forward, device parts are read only
once complete, loop parts split a downstream engine loop's wall time."""

import functools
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
    """Of four stages. Without `gpu`, on a device that never reaches an event."""
    registry, clock = CollectorRegistry(), FakeClock()
    gpu = gpu or FakeGpu(*[0.0] * 64)
    metrics = PPStageMetrics(
        pp_rank,
        4,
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
    registry = stage_metrics(pp_rank=2, gpu=FakeGpu(), dp_rank=1)[2]
    assert values(registry) == {
        **dict.fromkeys(HOST_PARTS + RUNNER_PARTS + DEVICE_PARTS, 0.0),
        "steps": 0.0,
    }
    labels = {
        s.labels["pp_rank"] + s.labels["dp_rank"]
        for family in registry.collect()
        for s in family.samples
    }
    assert labels == {"21"}
    loop_registry = CollectorRegistry()
    PPLoopMetrics(2, registry=loop_registry)
    assert values(loop_registry) == dict.fromkeys(LOOP_PARTS, 0.0)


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


def test_loop_laps_sum_to_the_loop_wall_time():
    registry, clock = CollectorRegistry(), FakeClock()
    clock.advance(100.0)
    laps = PPLoopMetrics(1, clock=clock, registry=registry)
    for part, seconds in (("loop_util", 1.0), ("loop_rpc", 4.0), ("loop_util", 2.0)):
        clock.advance(seconds)
        laps.lap(part)
    got = values(registry)
    assert (got["loop_util"], got["loop_rpc"]) == (3.0, 4.0)
    assert sum(got.values()) == clock.now - 100.0


# -- On a real runner ----------------------------------------------------------


class _Model(torch.nn.Module):
    def __init__(self, clock):
        super().__init__()
        self.clock = clock

    def forward(self, *args, **kwargs):
        self.clock.advance(32)
        return torch.zeros(4, 8)


def _stage_runner(monkeypatch, pp_rank, *, ipc=False, gpu=None, state_slots=0):
    """A `ModelRunner` of stage `pp_rank` of 4, timed: its own `forward` and
    `run_model` over fakes that each take their own time."""
    clock, registry = FakeClock(), CollectorRegistry()

    def takes(seconds, value=None):
        return lambda *args, **kwargs: clock.advance(seconds) or value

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
    group = SimpleNamespace(
        world_size=4, is_first_rank=pp_rank == 0, is_last_rank=pp_rank == 3
    )
    for name, value in {
        "get_forward_context": lambda: SimpleNamespace(
            context=context,
            attn_metadata=None,
            ubatch_slices=None,
            spec_decode_metadata=None,
        ),
        "reset_forward_context": lambda: None,
        "build_run_label": lambda **kwargs: "prefill",
        "get_pp_group": lambda: group,
        "recv_intermediate_tensors": takes(16, SimpleNamespace(tensors={})),
        "commit_pp_send_work": takes(64),
        "async_send_intermediate_tensors": takes(128, "work"),
        "_step_sampling": lambda *args: None,
    }.items():
        monkeypatch.setattr(runner_module, name, value)
    runner = runner_module.ModelRunner.__new__(runner_module.ModelRunner)
    runner.config = SimpleNamespace(
        pipeline_parallel_size=4,
        prefill_context_parallel_size=1,
        parallel_config=SimpleNamespace(
            pipeline_parallel_rank=pp_rank, data_parallel_rank=3, data_parallel_size=1
        ),
    )
    runner.model = _Model(clock)
    runner.gpu_forward_metrics = runner.sp_mega_moe = runner._step_override = None
    runner.pp_aux_relay = None
    runner._pp_share_indexer_ready = True
    runner._pp_recv_needs_sparse = runner._pp_send_needs_sparse = False
    runner._pp_ipc, runner._pp_pending_send = ipc, "previous step"
    runner._pp_ipc_receiver = lambda: SimpleNamespace(recv=takes(16, (None, None)))
    runner._pp_ipc_sender = lambda: SimpleNamespace(send=takes(128))
    runner._dynamic_chunking = mock.Mock()
    runner._detailed_label_suffix = lambda batch: ""
    runner.prepare_model = takes(8, (torch.zeros(4), *[None] * 5))
    runner.run_lm_head = takes(256)
    runner.postprocess = takes(512, "sampled")
    for name in (
        "_advance_forward_vars",
        "_gate_staging_reuse",
        "_mark_staging_h2d_enqueued",
        "_finish_pp_aux",
        "_run_post_forward_state_stores",
        "_kv_after_forward",
        "_record_forward_vars_event",
        "_record_kv_cache_ready",
    ):
        setattr(runner, name, lambda *args: None)
    gpu = gpu or FakeGpu(*[0.0] * 64)
    monkeypatch.setattr(runner_module, "is_deferred_pd_producer", lambda *a: False)
    runner._bind_state_transfer_slots(SimpleNamespace(state_transfer_slots=state_slots))
    monkeypatch.setattr(torch.cuda, "Event", lambda enable_timing: gpu.event())
    attach = functools.partial(PPStageMetrics.attach, clock=clock, registry=registry)
    monkeypatch.setattr(PPStageMetrics, "attach", attach)
    runner.rank = 0
    runner.time_pp_stage()
    return runner, clock, registry


def _prefill(**fields):
    return SimpleNamespace(
        is_dummy_run=False,
        req_ids=[3],
        structured_requests=None,
        total_seqs_num=1,
        flush_prev=False,
        produces_output=lambda: True,
        **fields,
    )


@pytest.mark.parametrize("ipc", [False, True])
@pytest.mark.parametrize("pp_rank", [0, 1, 3])
def test_a_timed_runner_charges_each_operation_of_its_forward(
    monkeypatch, pp_rank, ipc
):
    gpu = FakeGpu(*((1.0, 4.0) if pp_rank == 0 else (0.0, 1.0, 4.0)))
    runner, _, registry = _stage_runner(monkeypatch, pp_rank, ipc=ipc, gpu=gpu)
    runner.forward(_prefill())
    gpu.reached = 4.0
    runner.poll_forward_metrics()
    # Over NCCL a send also commits the previous step's.
    send = 128 if ipc else 64 + 128
    assert values(registry) == {
        "prepare": 8,
        "recv_wait": 0 if pp_rank == 0 else 16,
        "launch": 32,
        "send": 0 if pp_rank == 3 else send,
        "post": 256 + 512 if pp_rank == 3 else 0,
        "connector": 0,
        "out_wait": 0,
        "gpu_recv_wait": 0 if pp_rank == 0 else 1,
        "gpu_forward": 3,
        "steps": 1,
    }


def test_only_tp_rank_0s_own_runner_is_timed(monkeypatch):
    cls = runner_module.ModelRunner
    untouched = dict(vars(cls))
    runner, _, registry = _stage_runner(monkeypatch, 1)
    assert "forward" in vars(runner) and dict(vars(cls)) == untouched
    labels = [s.labels for f in registry.collect() for s in f.samples]
    assert {(x["pp_rank"], x["dp_rank"]) for x in labels} == {("1", "3")}
    peer = cls.__new__(cls)
    peer.rank = 1
    peer.time_pp_stage()
    assert vars(peer) == {"rank": 1}


@pytest.mark.parametrize("state_slots, seconds", [(0, 0.25), (2, 0.75)])
def test_connector_dispatch_is_a_runner_part(monkeypatch, state_slots, seconds):
    """The plain dispatch, or the one a producer with state transfer slots binds
    over it, which copies the staged state first."""
    runner, clock, registry = _stage_runner(monkeypatch, 1, state_slots=state_slots)
    connector = SimpleNamespace(
        start_load_kv=lambda meta: clock.advance(0.25),
        note_state_stages=lambda stages: None,
    )
    monkeypatch.setattr(runner_module, "get_kvconnector", lambda: connector)
    builder = SimpleNamespace(relocate_state_slots=lambda stages: clock.advance(0.5))
    monkeypatch.setattr(runner_module.ModelRunner, "state_builder", builder)
    runner.process_kvconnector_output(SimpleNamespace(state_stages={3: (0, 1)}))
    assert values(registry)["connector"] == seconds
    monkeypatch.setattr(connector, "start_load_kv", mock.Mock(side_effect=OSError))
    with pytest.raises(OSError):  # timed up to the failure
        runner.process_kvconnector_output(SimpleNamespace(state_stages={3: (0, 1)}))
    assert values(registry)["connector"] == 2 * seconds - 0.25


def test_out_wait_is_the_wait_for_a_deferred_outputs_ids(monkeypatch):
    runner, clock, registry = _stage_runner(monkeypatch, 3, ipc=True)

    def receive(_queue):
        clock.advance(0.5)
        return np.array([9, 8])

    runner._pp_pending_out = [([4, 5], None)]
    runner.tokenID_processor = SimpleNamespace(
        token_ids_cpu=None, recv_async_output=receive
    )
    assert runner.pp_collect_output().token_ids == [(9,), (8,)]
    assert values(registry)["out_wait"] == 0.5


# -- Downstream engine loop ---------------------------------------------------


def _downstream_loop(monkeypatch, script, *, kv=True, async_last=False):
    """Run `_downstream_busy_loop` over `script`, one (held, batch) per
    iteration, on a fake clock where every operation takes a fixed time; the
    loop parts it charged."""
    registry, clock = CollectorRegistry(), FakeClock()
    monkeypatch.setenv("ATOM_ENABLE_METRICS_DEVICE_TIMER", "1")
    timed = functools.partial(PPLoopMetrics, clock=clock, registry=registry)
    monkeypatch.setattr(pp_core_module, "PPLoopMetrics", timed)
    proc = pp_core_module.PPEngineCoreProc.__new__(pp_core_module.PPEngineCoreProc)
    proc.pp_rank, proc.dp_rank = 3, 0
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


@pytest.mark.parametrize("timer", [0, 1])
@pytest.mark.parametrize("pp_rank", [0, 1])
def test_the_device_timer_times_a_stages_runners_and_a_later_stages_loop(
    monkeypatch, pp_rank, timer
):
    """A real stage's constructor and busy loop, shut down in its first round."""

    def engine_core_init(self, config, input_address, output_address):
        self.label = "pp"
        self.scheduler = mock.MagicMock()
        self.utility_handler, self.utility_queue = mock.MagicMock(), None
        self.runner_mgr = SimpleNamespace(
            call_func=lambda name, *args, **kwargs: calls.append(name)
        )
        self.kv_transfer_enabled = False

    calls, loops = [], []
    core = pp_core_module.PPEngineCoreProc
    monkeypatch.setenv("ATOM_PP_IPC", "0")
    monkeypatch.setenv("ATOM_ENABLE_METRICS_DEVICE_TIMER", str(timer))
    monkeypatch.setattr(core.__bases__[0], "__init__", engine_core_init)
    monkeypatch.setattr(core, "pull_and_process_input_queue", lambda self: True)
    monkeypatch.setattr(core, "_drain_kv_work_at_exit", lambda self: None)
    monkeypatch.setattr(pp_core_module, "PPStageTransport", lambda *a, **k: None)
    monkeypatch.setattr(
        pp_core_module, "PPLoopMetrics", lambda *a, **k: loops.append((a, k))
    )
    config = SimpleNamespace(
        pipeline_parallel_size=2,
        tensor_parallel_size=1,
        kv_transfer_config={},
        parallel_config=SimpleNamespace(
            pipeline_parallel_rank=pp_rank,
            data_parallel_rank=3,
            pp_meta_addrs=[],
            pp_token_addr="",
        ),
    )
    core(config, "in", "out").busy_loop()
    assert calls == ["time_pp_stage"] * timer + ["flush_pp_send"]
    assert loops == [((1,), {"dp_rank": 3})] * (pp_rank * timer)
