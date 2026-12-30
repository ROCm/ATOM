# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_PREFILL_LATE_PLAN_MS: the next pass is scheduled with the requests that follow
the outputs the last one brought. The engine's own loop and step, over a stand-in
scheduler and runner and a clock of the test's."""

import logging
import queue
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from aiter_stub import stubbed_aiter

with stubbed_aiter():
    from atom.model_engine import engine_core as core
    from atom.model_engine import late_plan

NAME = "ATOM_PREFILL_LATE_PLAN_MS"
POSTPROCESS_S = 0.004


class Clock:
    """`time` for the hook. A sleep is over at once, and what arrives in it is there."""

    def __init__(self):
        self.now, self.slept, self.arrivals = 100.0, [], []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds
        for at, arrive in self.arrivals:
            if at <= self.now:
                arrive()
        self.arrivals = [a for a in self.arrivals if a[0] > self.now]


@pytest.fixture
def clock(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(late_plan, "time", clock)
    return clock


def config(dp=1, **fields):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_size=dp), **fields
    )


def request():
    return core.Sequence([1, 2, 3], block_size=4)


@pytest.fixture
def engine(monkeypatch, clock):
    """An `EngineCore` whose scheduler puts all it has been given into the next pass
    (``passes``) and whose runner calls ``launched`` as a pass begins."""
    monkeypatch.setattr(core.tracing, "record_forward", lambda *a: None)
    engine = core.EngineCore.__new__(core.EngineCore)
    engine.label = "test"
    engine.kv_transfer_enabled = False
    engine._ingested_seqs = 0
    engine._is_rl_weights_offloaded = engine._weight_sync_fenced = False
    engine._generation_paused = False
    engine.input_queue, engine.utility_queue = queue.Queue(), queue.Queue()
    engine._wake_event = threading.Event()
    engine.utility_handler = Mock()
    engine.passes, engine.tokens, waiting = [], 16384, []

    def schedule():
        engine.passes.append([seq.id for seq in waiting])
        waiting.clear()
        batch = SimpleNamespace(
            req_ids=[1],
            total_tokens_num_prefill=engine.tokens,
            total_seqs_num_prefill=1,
            total_seqs_num_decode=0,
        )
        return batch, {}

    engine.scheduler = Mock(
        extend=waiting.extend,
        is_finished=lambda: False,
        schedule=schedule,
        take_rejected=list,
        prefill_delayer=None,
        is_deferred_out=True,
    )
    engine.runner_mgr = Mock(call_func=lambda name, batch, wait_out: engine.launched())
    engine._poll_kv_transfer_progress = lambda: False

    def postprocess(*args):
        clock.now += POSTPROCESS_S

    engine._postprocess = postprocess
    return engine


def two_passes(engine, clock, arrives_s, arrival):
    """Run the loop for two passes; ``arrival`` is put in ``arrives_s`` behind the start
    of the first, a request came with the pass itself."""
    first, second = request(), request()
    engine.input_queue.put_nowait([first])

    def launched():
        if len(engine.passes) == 1:
            engine.input_queue.put_nowait([second])
            clock.arrivals.append(
                (
                    clock.now + arrives_s,
                    lambda: engine.input_queue.put_nowait([arrival]),
                )
            )
        else:
            engine.input_queue.put_nowait([core.get_exit_sequence()])
        return SimpleNamespace()

    engine.launched = launched
    engine.busy_loop()
    assert engine.passes[0] == [first.id]
    return second.id


@pytest.mark.parametrize(
    "hold_ms, tokens, arrives_ms, held_ms, taken",
    [
        ("60", 16384, 20, 60, True),
        ("60", 32768, 60, 60, True),
        ("60", 16384, 61, 60, False),
        ("60", 4096, 14, 15, True),  # a quarter of the pass, a quarter of the time
        ("60", 4096, 16, 15, False),
        ("60", 512, 1, 0, False),  # over before the outputs are handed on
        ("60", 0, 1, 0, False),  # a decode step
        ("0", 16384, 1, 0, False),
        (None, 16384, 1, 0, False),
    ],
)
def test_the_next_pass_has_what_follows_the_last_outputs(
    monkeypatch, engine, clock, hold_ms, tokens, arrives_ms, held_ms, taken
):
    monkeypatch.delenv(NAME, raising=False)
    if hold_ms is not None:
        monkeypatch.setenv(NAME, hold_ms)
    hook = late_plan.late_plan_hook(engine, config())
    engine.step_hooks = () if hook is None else (hook,)
    engine.tokens = tokens
    late = request()
    second = two_passes(engine, clock, arrives_ms / 1e3, late)
    assert engine.passes[1:] == [[second] + ([late.id] if taken else [])]
    # counted from the start of the pass, and once
    wanted = [held_ms / 1e3 - POSTPROCESS_S] if held_ms else []
    assert clock.slept == pytest.approx(wanted)


def test_an_exit_request_in_the_hold_ends_the_loop(monkeypatch, engine, clock):
    monkeypatch.setenv(NAME, "60")
    engine.step_hooks = (late_plan.late_plan_hook(engine, config()),)

    def launched():
        assert len(engine.passes) < 5, "the loop goes on"
        return SimpleNamespace()

    def leave():
        engine.input_queue.put_nowait([core.get_exit_sequence()])

    engine.launched = launched
    clock.arrivals.append((clock.now + 0.01, leave))
    engine.input_queue.put_nowait([request()])
    engine.busy_loop()
    assert len(engine.passes) == 2


@pytest.mark.parametrize(
    "cls, dp, deferred, why",
    [
        ("DPEngineCoreProc", 2, True, "a DP group"),
        ("PrefillEngineCore", 1, True, "one stage"),
        ("EngineCore", 1, False, "at its end"),
    ],
)
def test_other_engines_schedule_at_once_and_say_why(
    monkeypatch, caplog, cls, dp, deferred, why
):
    engine = SimpleNamespace(
        label="test",
        runs_step_hooks=getattr(core, cls).runs_step_hooks,
        scheduler=SimpleNamespace(is_deferred_out=deferred),
    )
    caplog.set_level(logging.INFO, logger="atom")
    monkeypatch.setenv(NAME, "60")
    assert late_plan.late_plan_hook(engine, config(dp)) is None
    (line,) = [r.message for r in caplog.records if NAME in r.message]
    assert "stays off" in line and why in line
    caplog.clear()
    monkeypatch.delenv(NAME)
    assert late_plan.late_plan_hook(engine, config(dp)) is None
    assert not caplog.records


@pytest.mark.parametrize("hold_ms", ["60", "0"])
@pytest.mark.parametrize("kv", [True, False])
def test_the_engine_has_it_ahead_of_the_kv_hooks(monkeypatch, hold_ms, kv):
    """What lands while it waits is then still theirs to see. The engine's constructor,
    with nothing behind it."""
    monkeypatch.setenv(NAME, hold_ms)
    answers = {"get_num_blocks": {"num_kvcache_blocks": 8}, "allocate_kv_cache": True}
    runner = Mock(call_func=lambda name, *a, wait_out: answers.get(name))
    monkeypatch.setattr(core, "AsyncIOProcManager", lambda *a, **kw: runner)
    monkeypatch.setattr(core, "Scheduler", lambda *a, **kw: Mock(is_deferred_out=True))
    monkeypatch.setattr(core, "kv_transfer_step_hooks", lambda *a: ("kv hook",))
    for name in ("KVOutputAggregator", "EngineUtilityHandler", "held_first_tokens"):
        monkeypatch.setattr(core, name, Mock())
    monkeypatch.setattr(core.progress_doorbell, "serve", lambda config: None)
    monkeypatch.setattr(core.tracing, "initialize", lambda: None)
    monkeypatch.setattr(
        core, "init_exit_handler", lambda engine: setattr(engine, "_finalizer", None)
    )
    for name in ("process_output_sockets", "process_input_sockets", "_take_block_info"):
        monkeypatch.setattr(core.EngineCore, name, lambda *a: None)
    for name in ("_freeze_after_startup", "_send_ready_signal"):
        monkeypatch.setattr(core.EngineCore, name, lambda self: None)
    monkeypatch.setattr(core.EngineCore, "state_runtime", None, raising=False)
    fields = {"kv_transfer_config": {"kv_connector": "any"} if kv else {}}
    fields |= {"tp_world_size": 1, "pcp_group_size": 1, "pipeline_parallel_size": 1}
    fields |= {"runner_qualname": "", "is_multinode_tp": False, "enforce_eager": True}
    fields |= {"enable_dynamic_chunking": False, "disagg_is_decode": False}
    fields |= {"weight_sync_runner": None, "prefill_admit_policy": "fixed"}
    setup = config(**fields)
    setup.parallel_config.control_address = "control"
    engine = core.EngineCore(setup, "input", "output")
    wanted = [late_plan.LatePlan] * (hold_ms != "0") + [str] * kv  # "kv hook"
    assert [type(hook) for hook in engine.step_hooks] == wanted
