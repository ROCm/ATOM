# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A parallel switch retires a P/D prefill server after its step
(`EngineCore.pd_retire`): what is not prefilled ends, for another P."""

import queue

from conftest import MockConfig
from test_pause_generation import _engine, _run

from atom.model_engine.engine_utility import PD_RETIRE_CMD
from atom.model_engine.request import SERVER_ABORT_REASON, server_abort
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import Sequence, SequenceStatus
from atom.sampling_params import SamplingParams

STOPPED = SERVER_ABORT_REASON + "parallel switch: stopped"


def _partly_prefilled():
    """A 200-token prompt one 64-token chunk in, and one that waits."""
    sched = Scheduler(MockConfig(num_kvcache_blocks=256, max_model_len=4096))
    long = Sequence(list(range(200)), 4, SamplingParams(max_tokens=1))
    later = Sequence(list(range(1000, 1100)), 4, SamplingParams(max_tokens=1))
    sched.add(long)
    batch, active = sched.schedule()
    sched.postprocess(
        list(active.values()),
        ScheduledBatchOutput([], [], None, None, None, is_deferred_out=True),
        batch=batch,
    )
    sched.add(later)
    return sched, long, later


def test_retire_ends_the_unfinished_prefill_and_the_waiting_one():
    sched, long, later = _partly_prefilled()
    assert list(sched.running) == [long] and not long.prefill_completed
    free_before = sched.block_manager.kv.num_free
    engine = _engine(sched)
    engine.output_queue = queue.Queue()

    reply = _run(engine, PD_RETIRE_CMD, {"reason": STOPPED})

    assert reply == {
        "cmd": PD_RETIRE_CMD,
        "result": {"stopped": 1, "waiting": 1, "still_served": []},
    }
    assert not sched.running and not sched.waiting
    for seq in (long, later):
        assert seq.status == SequenceStatus.FINISHED
        assert server_abort(seq.leave_reason) == "parallel switch: stopped"
    # its blocks are back (no connector holds them here)
    assert sched.block_manager.kv.num_free > free_before
    handed_out = [s for item in engine.output_queue.queue for s in item]
    assert long in handed_out
    # scheduling goes on (saves and transfers in flight finish)
    assert not engine._generation_paused


def test_evacuate_ends_every_running_request_with_its_tokens():
    from test_pause_generation import _running

    from atom.model_engine.engine_utility import PD_EVACUATE_CMD

    sched, seqs = _running(2)
    engine = _engine(sched)
    engine.output_queue = queue.Queue()
    reason = SERVER_ABORT_REASON + "parallel switch: stopped (evacuated)"

    reply = _run(engine, PD_EVACUATE_CMD, {"reason": reason})

    assert reply == {
        "cmd": PD_EVACUATE_CMD,
        "result": {"stopped": 2, "waiting": 0, "parked": 0, "pinned": 0},
    }
    assert not sched.running
    for seq in seqs:
        assert seq.status == SequenceStatus.FINISHED
        assert server_abort(seq.leave_reason) == "parallel switch: stopped (evacuated)"
    assert not engine._generation_paused
