# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""``pause_generation`` on a P/D deployment.

Two shapes: the dedicated prefill / decode instances of a disaggregated pair (their own engine classes,
``PrefillScheduler`` has no admission), and a plain engine with a P/D KV connector, where a request can wait
for a remote-KV receive.
"""

import pytest
from aiter_stub import stubbed_aiter
from conftest import MockConfig
from test_mixed_kv_owners import receive, scheduler
from test_pause_generation import _engine, _run, _wait

with stubbed_aiter():
    from atom.model_engine import engine_core
from atom.model_engine.engine_utility import PAUSE_GENERATION_CMD, RESUME_GENERATION_CMD
from atom.model_engine.scheduler import PrefillLimits, PrefillScheduler, Scheduler
from atom.model_engine.sequence import SequenceStatus


def _prefill_engine():
    """A prefill instance on its real scheduler class (built bare: it needs the decode side's shared memory)."""
    return _engine(
        PrefillScheduler.__new__(PrefillScheduler), engine_core.PrefillEngineCore
    )


@pytest.mark.parametrize("cls", ["prefill", "decode"])
def test_a_keep_pause_and_its_resume_work_on_a_dedicated_pd_instance(cls):
    engine = (
        _prefill_engine()
        if cls == "prefill"
        else _engine(
            Scheduler(MockConfig(num_kvcache_blocks=64)), engine_core.DecodeEngineCore
        )
    )

    assert "error" not in _run(engine, PAUSE_GENERATION_CMD, {"pause_id": "p1"})
    assert engine._generation_paused and engine._pause_id == "p1"
    assert "error" not in _run(engine, RESUME_GENERATION_CMD, {"pause_id": "p1"})

    assert not engine._generation_paused and engine._pause_id is None


def test_a_wait_is_refused_by_the_prefill_instance_and_its_scheduler_stays_as_it_was():
    engine = _prefill_engine()

    reply = _run(engine, PAUSE_GENERATION_CMD, {"mode": "wait", "pause_id": "p1"})

    assert "cannot pause with mode='wait'" in reply["error"]
    assert not engine._generation_paused and engine._pause_id is None
    # the manager reopens what a refused pause had closed: it reaches every scheduler class
    assert "error" not in _run(engine, RESUME_GENERATION_CMD, {"pause_id": "p1"})


@pytest.mark.parametrize("mixed", [True, False])
def test_a_wait_lets_a_receive_in_flight_land_then_holds_it_until_the_resume(mixed):
    sched = scheduler(mixed, pages=100)
    seq = receive(
        sched, ready=False
    )  # admitted: blocks allocated, the transfer in flight
    engine = _engine(sched)
    _wait(engine)

    assert not engine.is_drained(), "the transfer writes into the request's blocks"
    sched.finished_recving_kv_req_ids.append(str(seq.id))  # the receive landed
    assert (
        engine.is_drained()
    ), "it has produced no token: held like any waiting request"

    # neither path that starts a landed receive starts it during the pause
    limits = sched._promote_mixed_remote_decodes(PrefillLimits(32, 0, 0))
    assert limits.num_decodes == 0 and not sched.running
    _, active = sched.schedule()
    assert seq.id not in active and not sched.running and list(sched.waiting) == [seq]
    assert seq.status == SequenceStatus.WAITING_FOR_REMOTE_KVS
    assert not sched.has_forward_work() and engine.is_drained()

    assert "error" not in _run(engine, RESUME_GENERATION_CMD, {"pause_id": "p1"})

    _, active = sched.schedule()
    assert seq.id in active and list(sched.running) == [seq]


def test_a_failed_receive_is_held_too():
    sched = scheduler(True, pages=100)
    seq = receive(sched, ready=False)
    sched.failed_recving_kv_req_ids.append(str(seq.id))
    engine = _engine(sched)
    _wait(engine)

    assert engine.is_drained(), "nothing in flight: the request has produced no token"
    _, active = sched.schedule()
    assert seq.id not in active and not sched.running and list(sched.waiting) == [seq]

    _run(engine, RESUME_GENERATION_CMD, {"pause_id": "p1"})
    assert not sched._admission_closed
