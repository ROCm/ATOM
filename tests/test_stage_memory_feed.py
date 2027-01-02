# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The PP head's `stage_memory` gate fed by every stage rank's memory report over
its ZMQ channel (`ATOM_KV_MEMORY_PLAN`): a stage over its plan stops admission while
work in flight can drain it, and the gate reopens once it has."""

import logging
import os
import tempfile
import time
from types import SimpleNamespace

import pytest
from aiter_stub import atom_without_aiter
from conftest import MockConfig

from atom.distributed.pp_transport import PPStageMemoryPusher, PPStageMemoryReceiver
from atom.model_engine.memory_plan import DeviceMemory, StageMemoryReport, StagePlan
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import Sequence
from atom.model_engine.stage_memory import StageMemoryGate, stage_memory_gate
from atom.sampling_params import SamplingParams

GIB = 1 << 30
TOTAL = 288 * GIB
PLANNED = 270 * GIB
WORKSPACE = 10 * GIB
NON_TORCH = 8 * GIB
# allocated bytes at which a stage's next step peak reaches its plan
AT_PLAN = PLANNED - NON_TORCH - WORKSPACE


@pytest.fixture(scope="module")
def runner_module():
    with atom_without_aiter() as load:
        yield load("atom.model_engine.model_runner")


@pytest.fixture
def ends():
    """Sockets a test opens, closed after it."""
    opened = []
    yield opened
    for end in opened:
        end.close()


@pytest.fixture
def addr():
    with tempfile.TemporaryDirectory() as tmp:
        yield f"ipc://{os.path.join(tmp, 'stage_memory')}"


@pytest.fixture
def allocated(runner_module, monkeypatch):
    """Each fake stage's allocated bytes, by its device."""
    by_device = {}

    def read(device):
        used = by_device[device]
        return DeviceMemory(
            total=TOTAL, free=TOTAL - used - NON_TORCH, reserved=used, allocated=used
        )

    monkeypatch.setattr(runner_module, "read_device_memory", read)
    return by_device


def stage(runner_module, addr, pp_rank, ends):
    """A stage rank's runner, as far as its metrics push reaches."""
    runner = runner_module.ModelRunner.__new__(runner_module.ModelRunner)
    runner.device = f"stage{pp_rank}"
    runner.rank = 0
    runner.config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            pipeline_parallel_rank=pp_rank, pp_stage_memory_addr=addr
        )
    )
    runner.gpu_forward_metrics = None
    runner.memory_plan = StagePlan(
        total=TOTAL,
        planned_peak=PLANNED,
        workspace=WORKSPACE,
        non_torch=NON_TORCH,
        margin=TOTAL // 100,
        kv_bytes=40 * GIB,
    )
    ends.append(SimpleNamespace(close=lambda: close_pusher(runner)))
    return runner


def close_pusher(runner):
    if runner._stage_memory_out is not None:
        runner._stage_memory_out.close()


def head(addr, ends):
    """A PP2 head's scheduler on the stage memory channel: 8-token prompts, two to
    a 16-token step."""
    config = MockConfig(
        pipeline_parallel_size=2,
        parallel_config=SimpleNamespace(
            pipeline_parallel_rank=0,
            data_parallel_rank=0,
            data_parallel_size=1,
            pp_stage_memory_addr=addr,
        ),
        max_num_seqs=32,
        max_num_batched_tokens=16,
        num_kvcache_blocks=2000,
        max_model_len=64,
    )
    sched = Scheduler(config)
    ends.append(sched.stage_memory._receiver)
    return sched


def request(first):
    return Sequence(
        list(range(first, first + 8)), 4, sampling_params=SamplingParams(max_tokens=1)
    )


def admitted(sched, *seqs):
    for seq in seqs:
        sched.add(seq)
    out = sched.schedule()
    return [] if out is None else list(out[1])


def wait_until(condition, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "the head never took the report"
        time.sleep(0.01)


def finish(sched, batch, seqs):
    """The last stage completed `batch`: each request's one token is in."""
    sched.release_pp_inflight(batch)
    out = ScheduledBatchOutput(
        req_ids=list(batch.req_ids),
        token_ids=[(7,)] * len(seqs),
        num_rejected=None,
        num_bonus=None,
        draft_token_ids=None,
    )
    sched.postprocess(list(seqs.values()), out, batch=batch)


def test_a_stage_over_its_plan_closes_the_gate_and_reopens_once_it_drains(
    runner_module, addr, allocated, ends
):
    sched = head(addr, ends)
    gate = sched.stage_memory
    sched.add(request(1000))  # work in flight, which drains it
    batch, _ = sched.schedule()
    sched.mark_pp_inflight(batch)
    stages = [stage(runner_module, addr, p, ends) for p in (0, 1)]
    allocated.update(stage0=200 * GIB, stage1=AT_PLAN + GIB)
    for runner in stages:
        runner.poll_forward_metrics()
    wait_until(lambda: gate.over_plan() is not None)
    over = gate.over_plan()
    assert (over.pp_rank, over.tp_rank, over.headroom) == (1, 0, -GIB)
    fresh = request(9)
    assert admitted(sched, fresh) == []

    # Its work drained: allocated bytes fall, whatever the allocator caches.
    allocated["stage1"] = 200 * GIB
    stages[1].poll_forward_metrics()
    wait_until(lambda: gate.over_plan() is None)
    assert fresh.id in sched.schedule()[1]


def test_a_stage_over_its_plan_with_nothing_in_flight_admits_one_at_a_time(
    runner_module, addr, allocated, ends, caplog
):
    sched = head(addr, ends)
    gate = sched.stage_memory
    stages = [stage(runner_module, addr, p, ends) for p in (0, 1)]
    # Idle stage 1 kept 1 MiB past its plan (a buffer a library keeps after first use).
    allocated.update(stage0=200 * GIB, stage1=AT_PLAN + (1 << 20))
    for runner in stages:
        runner.poll_forward_metrics()
    wait_until(lambda: gate.over_plan() is not None)
    first, second = request(9), request(30)
    for seq in (first, second):
        sched.add(seq)
    with caplog.at_level(logging.ERROR, logger="atom"):
        batch, seqs = sched.schedule()
    assert list(seqs) == [first.id]
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1 and "PP stage 1 (TP rank 0)" in errors[0]
    sched.mark_pp_inflight(batch)
    for _ in range(3):
        # Fresh reports, the same bytes: the request in flight holds the stop.
        for runner in stages:
            runner.poll_forward_metrics()
        time.sleep(0.06)
        assert admitted(sched) == []
    finish(sched, batch, seqs)
    assert not sched.running
    assert admitted(sched) == [second.id]


def report_of(pp_rank, allocated):
    """Stage `pp_rank`'s report at `allocated` bytes."""
    return StageMemoryReport(
        pp_rank=pp_rank,
        tp_rank=0,
        total=TOTAL,
        planned_peak=PLANNED,
        workspace=WORKSPACE,
        margin=TOTAL // 100,
        kv_bytes=0,
        reserved=allocated,
        allocated=allocated,
        non_torch=NON_TORCH,
    )


def test_with_nothing_in_flight_every_rank_over_its_plan_is_judged():
    gate = StageMemoryGate()
    gate.update(report_of(1, AT_PLAN + GIB))  # over its plan, within its margin
    gate.update(report_of(2, 268 * GIB))  # past its margin
    assert gate.stops(drainable=False)  # stage 2's report predates the drain
    gate.update(report_of(2, 268 * GIB))
    with pytest.raises(RuntimeError, match=r"PP stage 2 \(TP rank 0\)"):
        gate.stops(drainable=False)


def test_a_rank_silent_since_the_drain_fails_the_head_past_the_stale_bound():
    gate = StageMemoryGate(stale_s=0.05)
    gate.update(report_of(1, TOTAL))
    assert gate.stops(drainable=True)
    assert gate.stops(drainable=False)  # its report after the drain decides
    time.sleep(0.06)
    with pytest.raises(RuntimeError, match="reported"):
        gate.stops(drainable=False)


def test_the_channel_keeps_only_each_ranks_latest_report(addr, ends):
    receiver = PPStageMemoryReceiver(addr)
    stage0, stage1 = PPStageMemoryPusher(addr), PPStageMemoryPusher(addr)
    ends.extend((stage0, stage1, receiver))

    def report(pp_rank, allocated):
        return StageMemoryReport(pp_rank, 0, TOTAL, PLANNED, 0, 0, 0, 0, allocated, 0)

    for allocated in (1, 2, 3):
        stage0.push(report(0, allocated))
    stage1.push(report(1, 7))
    time.sleep(0.3)  # every push delivered: nothing queues behind the latest
    taken = sorted((w["pp_rank"], w["allocated"]) for _, w in receiver.take())
    assert taken == [(0, 3), (1, 7)]


def test_only_a_pp_head_with_the_channel_receives(addr, ends, monkeypatch):
    def config(pp_rank, address):
        return SimpleNamespace(
            parallel_config=SimpleNamespace(
                pipeline_parallel_rank=pp_rank, pp_stage_memory_addr=address
            ),
        )

    for plain in (config(0, ""), config(1, addr), SimpleNamespace()):
        assert stage_memory_gate(plain) is None
    monkeypatch.setenv("ATOM_METRICS_UPDATE_INTERVAL_S", "1")
    gate = stage_memory_gate(config(0, addr))
    ends.append(gate._receiver)
    assert gate._stale_s == 5.0
    gate.close()
    assert gate._receiver._sock.closed


@pytest.mark.parametrize("interval, stale_s", [("2", 10.0), ("30", 60.0)])
def test_reports_are_stale_no_sooner_than_two_metrics_pushes(
    addr, ends, monkeypatch, interval, stale_s
):
    """A healthy rank reports once per interval: the bound never runs out first."""
    monkeypatch.setenv("ATOM_METRICS_UPDATE_INTERVAL_S", interval)
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            pipeline_parallel_rank=0, pp_stage_memory_addr=addr
        ),
    )
    gate = stage_memory_gate(config)
    ends.append(gate._receiver)
    assert gate._stale_s == stale_s


def test_a_healthy_report_after_the_drain_reopens_past_the_stale_bound():
    gate = StageMemoryGate(stale_s=0.05)
    gate.update(report_of(1, TOTAL))  # past its margin, sent with work in flight
    assert gate.stops(drainable=True)
    assert gate.stops(drainable=False)  # waits for the post-drain report
    gate.update(report_of(1, 200 * GIB))  # drained: back under its plan
    time.sleep(0.06)
    assert not gate.stops(drainable=False)


def test_a_report_sent_while_an_admitted_request_ran_waits_for_the_next_drain():
    """Over plan within its margin with nothing in flight, the head admits one;
    the rank then reports past its margin while that request runs, and nothing
    consults the gate until it is done: the next request waits for a report
    sent after this drain, it does not fail on that in-flight one."""
    gate = StageMemoryGate(stale_s=0.05)
    gate.update(report_of(1, AT_PLAN + GIB))
    assert not gate.stops(drainable=False)  # admitted: the pipeline was empty
    time.sleep(0.01)
    gate.update(report_of(1, 268 * GIB))  # sent while it ran
    assert gate.stops(drainable=False)
    gate.update(report_of(1, 268 * GIB))  # sent after the drain
    with pytest.raises(RuntimeError, match=r"PP stage 1 \(TP rank 0\)"):
        gate.stops(drainable=False)


def test_a_request_parked_on_a_kv_load_holds_the_stop():
    """It resumes without the gate: with a rank over its plan, nothing more is
    admitted while it is parked, as while one runs."""
    sched = Scheduler(MockConfig(num_kvcache_blocks=100))
    sched.stage_memory = StageMemoryGate()
    sched.stage_memory.update(report_of(1, AT_PLAN + GIB))  # within its margin
    assert not sched._stage_memory_stops()
    sched._num_parked_remote_kv = 1
    assert sched._stage_memory_stops()
    sched._num_parked_remote_kv = 0
    assert not sched._stage_memory_stops()


def test_a_scheduler_off_a_pp_head_has_no_gate():
    sched = Scheduler(MockConfig(num_kvcache_blocks=100))
    assert sched.stage_memory is None and not sched._stage_memory_stops()


def test_a_runner_off_pp_sends_nothing(runner_module, allocated):
    runner = stage(runner_module, "", 0, [])
    allocated["stage0"] = 200 * GIB
    runner.poll_forward_metrics()
    assert runner._stage_memory_out is None
