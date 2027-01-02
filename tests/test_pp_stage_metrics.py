# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`atom:pp_stage_seconds` / `atom:pp_stage_steps` of a runner with
`ModelRunner`'s own `run_model` and of a real downstream engine loop, whose
operations each take their own time on a fake clock."""

import functools
from collections import deque
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from aiter_stub import atom_without_aiter
from prometheus_client import CollectorRegistry

from atom.metrics.pp_stage import PPLoopMetrics, PPStageMetrics

runner_module = None  # bound by `_engine_modules` for the whole file
pp_core_module = None


@pytest.fixture(scope="module", autouse=True)
def _engine_modules():
    """The real runner and PP engine core; AITER stood in for on a CPU job."""
    global runner_module, pp_core_module
    with atom_without_aiter() as load:
        runner_module = load("atom.model_engine.model_runner")
        pp_core_module = load("atom.model_engine.pp_engine_core")
        yield


class FakeClock:
    now = 100.0
    device_idle = False  # whether the device has run every event so far

    def __call__(self):
        return self.now

    def takes(self, seconds, value=None):
        """An operation that takes `seconds`, then returns or raises `value`."""

        def operation(*args, **kwargs):
            self.now += seconds
            if isinstance(value, Exception):
                raise value
            return value

        return operation


class FakeEvent:
    """An event of a device that takes twice the host's time."""

    def __init__(self, clock):
        self.clock = clock

    def record(self):
        self.at = 2 * self.clock()

    def query(self):
        return self.clock.device_idle

    def elapsed_time(self, end):
        assert self.query(), "read before completion"
        return (end.at - self.at) * 1000.0


def values(registry, pp_rank=1, dp_rank=3):
    """{part: seconds} of a stage, plus "steps" when it has the step counter."""
    ranks = {"pp_rank": str(pp_rank), "dp_rank": str(dp_rank)}
    return {
        sample.labels.get("part", "steps"): sample.value
        for family in registry.collect()
        for sample in family.samples
        if sample.name.endswith("_total") and ranks.items() <= sample.labels.items()
    }


def _batch(req_ids=(1,), meta=None, output=True, ack=False, dummy=False):
    return SimpleNamespace(
        req_ids=list(req_ids),
        connector_meta_output=meta,
        produces_output=lambda: output,
        pp_completion_ack=ack,
        is_dummy_run=dummy,
    )


def _stage_runner(monkeypatch, pp_rank, **attach_options):
    """A timed runner of stage `pp_rank` of 4: the real `run_model` between a
    `prepare` of 8 and a `post` of 256."""
    monkeypatch.setattr("atom.metrics.summed_counters.WRITE_INTERVAL_S", 0.0)
    clock, registry = FakeClock(), CollectorRegistry()
    event = mock.Mock(side_effect=lambda enable_timing: FakeEvent(clock))
    monkeypatch.setattr(torch.cuda, "Event", event)
    attach_options.update(clock=clock, registry=registry)
    attach = functools.partial(PPStageMetrics.attach, **attach_options)
    monkeypatch.setattr(PPStageMetrics, "attach", attach)

    mode = mock.MagicMock(unsafe=True, use_cudagraph=False, pcp_groups=None)
    mode.sync.prefill_across_dp = [True]
    mode.running_tokens = mode.scheduled_tokens = 4
    context = mock.MagicMock()
    context.context.forward_mode = mode
    group = SimpleNamespace(
        world_size=4, is_first_rank=pp_rank == 0, is_last_rank=pp_rank == 3
    )
    for name, value in {
        "get_forward_context": lambda: context,
        "get_pp_group": lambda: group,
        "build_run_label": lambda **kwargs: "prefill",
        "recv_intermediate_tensors": clock.takes(16, SimpleNamespace(tensors={})),
        "async_send_intermediate_tensors": clock.takes(128),
    }.items():
        monkeypatch.setattr(runner_module, name, value)

    runner = runner_module.ModelRunner.__new__(runner_module.ModelRunner)
    runner.rank = 0
    parallel = mock.Mock(pipeline_parallel_rank=pp_rank, data_parallel_rank=3)
    runner.config = mock.Mock(pipeline_parallel_size=4, parallel_config=parallel)
    # Only the last stage's `run_model` slices the forward's output.
    hidden = mock.MagicMock()
    hidden.__getitem__.side_effect = clock.takes(1024)
    runner.model = torch.nn.Module()
    runner.model.forward = clock.takes(32, hidden)
    runner.gpu_forward_metrics = runner.sp_mega_moe = runner.pp_aux_relay = None
    runner._pp_share_indexer_ready = True
    runner._pp_ipc = runner._pp_send_needs_sparse = runner._pp_pending_send = False
    runner._dynamic_chunking = runner._detailed_label_suffix = mock.Mock()
    prepare, post = clock.takes(8), clock.takes(256, "output")
    runner.forward = lambda batch: post(runner.run_model(prepare(), batch))
    runner.process_kvconnector_output = clock.takes(4, OSError())
    runner.pp_collect_output = clock.takes(2, "ids")
    runner.time_pp_stage()
    return runner, clock, registry


@pytest.mark.parametrize(
    "pp_rank, recv, send, post", [(0, 0, 128, 0), (1, 16, 128, 0), (3, 16, 0, 1024)]
)
def test_a_stage_charges_each_operation(monkeypatch, pp_rank, recv, send, post):
    runner, clock, registry = _stage_runner(monkeypatch, pp_rank)
    assert runner.forward(_batch()) == "output"
    assert values(registry, pp_rank)["steps"] == 1  # written without a poll
    with pytest.raises(OSError):  # timed up to the failure
        runner.process_kvconnector_output("metadata")
    assert values(registry, pp_rank)["connector"] == 4
    assert runner.pp_collect_output() == "ids"
    assert torch.cuda.Event.call_count == (3 if recv else 2)
    runner.poll_forward_metrics()
    host = {
        "prepare": 8,
        "recv_wait": recv,
        "launch": 32,
        "send": send,
        "post": post + 256,
        "connector": 4,
        "out_wait": 2,
        "steps": 1,
    }
    assert values(registry, pp_rank) == host | {"gpu_recv_wait": 0, "gpu_forward": 0}
    clock.device_idle = True  # until here its parts were not waited for
    runner.poll_forward_metrics()
    device = {"gpu_recv_wait": 2 * recv, "gpu_forward": 64}
    assert values(registry, pp_rank) == host | device


def test_a_peer_of_tp_rank_0_is_not_timed():
    peer = runner_module.ModelRunner.__new__(runner_module.ModelRunner)
    peer.rank = 1
    peer.time_pp_stage()
    assert vars(peer) == {"rank": 1}


def test_dummy_and_empty_steps_count_nothing(monkeypatch):
    runner, _, registry = _stage_runner(monkeypatch, 1)
    for batch in (None, _batch(dummy=True), _batch(req_ids=())):
        runner.forward(batch)
    assert set(values(registry).values()) == {0} and not torch.cuda.Event.called


def test_dropped_and_invalid_device_samples(monkeypatch, caplog):
    runner, clock, registry = _stage_runner(monkeypatch, 1, max_pending=1)
    runner.forward(_batch())
    runner.forward(_batch())  # the first is still pending: this one has no events
    clock.device_idle = True
    runner.forward(_batch())  # reads the first and reuses its events
    monkeypatch.setattr(FakeEvent, "elapsed_time", mock.Mock(side_effect=[-1.0, 1.0]))
    runner.poll_forward_metrics()
    got = values(registry)
    assert (got["gpu_recv_wait"], got["gpu_forward"], got["steps"]) == (32, 64, 3)
    assert "Invalid PP stage device timing" in caplog.text
    assert torch.cuda.Event.call_count == 3


def test_a_forward_that_raises_counts_no_step_and_frees_its_events(monkeypatch):
    runner, clock, registry = _stage_runner(monkeypatch, 1)
    with monkeypatch.context() as patch, pytest.raises(OSError):
        patch.setattr(runner.model, "forward", clock.takes(5, OSError()))
        runner.forward(_batch())
    clock.now += 1000  # between two forwards: in no part
    clock.device_idle = True
    runner.forward(_batch())
    runner.poll_forward_metrics()
    got = values(registry)
    assert (got["steps"], got["prepare"], got["launch"]) == (1, 2 * 8, 32)
    assert (got["gpu_forward"], torch.cuda.Event.call_count) == (64, 3)


def _busy_loop(monkeypatch, script, *, timer=1, last=True, ipc=False):
    """Run a downstream stage's `busy_loop` over `script`, one received batch
    (None: a time-out) or "held" per iteration, every operation taking a fixed
    time; the loop parts it charged and the names of its runner calls."""
    monkeypatch.setattr("atom.metrics.summed_counters.WRITE_INTERVAL_S", 0.0)
    clock, registry = FakeClock(), CollectorRegistry()
    monkeypatch.setenv("ATOM_ENABLE_METRICS_DEVICE_TIMER", str(timer))
    timed = functools.partial(PPLoopMetrics, clock=clock, registry=registry)
    monkeypatch.setattr(pp_core_module, "PPLoopMetrics", timed)
    monkeypatch.setattr(pp_core_module.time, "sleep", clock.takes(7))
    proc = pp_core_module.PPEngineCoreProc.__new__(pp_core_module.PPEngineCoreProc)
    proc.pp_rank, proc.is_head, proc.is_last = 1, False, last
    proc.pp_last_async_out = ipc
    proc.kv_transfer_enabled, proc._is_rl_weights_offloaded = True, False
    proc.scheduler, proc.utility_queue = mock.Mock(kv_connector=None), None
    proc.utility_handler = mock.Mock(process_queue=clock.takes(1))
    proc._poll_and_send_kv_status = clock.takes(50)
    steps, calls = deque(script), []
    proc.pull_and_process_input_queue = lambda: not steps
    proc._is_engine_held = lambda: steps[0] == "held" and bool(steps.popleft())

    def recv_metadata(timeout_ms):
        batch = steps.popleft()
        clock.now += timeout_ms if batch is None else 10
        return batch

    def call_func(name, *args, wait_out=False):
        calls.append(name)
        clock.now += {"forward": 300, "pp_collect_output": 40}.get(name, 3)
        pending = name == "forward" and ipc and args[0].produces_output()
        return "PP_OUTPUT_PENDING" if pending else None

    proc.runner_mgr = SimpleNamespace(call_func=call_func)
    proc.pp_transport = mock.Mock(
        recv_metadata=recv_metadata, send_completion=clock.takes(4)
    )
    proc.busy_loop()
    return {part: s for part, s in values(registry, dp_rank=0).items() if s}, calls


OUTPUT, CHUNK, ACK = _batch(), _batch(output=False), _batch(output=False, ack=True)
WITH_KV, KV_ONLY = _batch(meta="metadata"), _batch(req_ids=(), meta="metadata")


@pytest.mark.parametrize(
    "stage, script, expected",
    [
        (
            {"last": True},
            ["held", None, WITH_KV, KV_ONLY, CHUNK, ACK],
            {
                "loop_util": 6,
                "loop_held": 50 + 7,
                "loop_meta": 40,
                "loop_idle": 100 + 50 + 3,
                "loop_connector": 6,
                "loop_rpc": 900,
                "loop_kv": 200,
                "loop_report": 4 + 4,
            },
        ),
        ({"timer": 0}, [OUTPUT], {}),
        # A middle stage reports nothing.
        (
            {"last": False},
            [OUTPUT, ACK],
            {"loop_util": 2, "loop_meta": 20, "loop_rpc": 600, "loop_kv": 100},
        ),
        # Over IPC an output is collected and reported (40 + 4) after the next
        # launch, when held, or after a poll of 0 that found nothing.
        (
            {"last": True, "ipc": True},
            [OUTPUT, OUTPUT, "held", OUTPUT, None, ACK],
            {
                "loop_util": 6,
                "loop_held": 44 + 50 + 7,
                "loop_meta": 40,
                "loop_rpc": 1200,
                "loop_kv": 200,
                "loop_report": 44 + 44 + 4,
            },
        ),
    ],
)
def test_a_downstream_loop_charges_each_branch(monkeypatch, stage, script, expected):
    parts, calls = _busy_loop(monkeypatch, script, **stage)
    assert parts == expected
    # Without the device timer nothing is timed, here or on the runner.
    assert ("time_pp_stage" in calls) == bool(expected)
