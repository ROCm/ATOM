# SPDX-License-Identifier: MIT
"""The two busy loops, driven over a scripted schedule against real stats.

Step-mode throughput has state that only the loop can get wrong: `bump_step`
must see every forward and `note_idle` / `note_busy` must bracket exactly the
passes where none ran. Asserting that on an `EngineStats` built by hand proves
nothing about either loop: the DP loop runs a dummy on a pass where this rank
has nothing scheduled but a peer has requests, and that pass is a step.

Executed by AST extraction, so the loops under test are the real ones with no
torch, aiter or GPU present.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from atom.model_engine.dp_sync_gate import DPSyncGate
from atom.model_engine.engine_stats import EngineStats

ENGINE_CORE = Path(__file__).resolve().parents[1] / "atom/model_engine/engine_core.py"

INTERVAL_STEPS = 4

WORK, STALLED, IDLE, OFFLOAD = "work", "stalled", "idle", "offload"


def _extract(class_name: str, method: str):
    """The real method, compiled with stubs for the module globals it reads."""
    tree = ast.parse(ENGINE_CORE.read_text())
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    func = next(
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == method
    )
    scope: dict = {
        "envs": SimpleNamespace(
            ATOM_METRICS_UPDATE_INTERVAL_S=1e9, ATOM_DP_SYNC_INTERVAL=1
        ),
        "DPSyncGate": DPSyncGate,
        "logger": SimpleNamespace(info=lambda *a, **k: None, exception=lambda *a: None),
        "tracing": SimpleNamespace(shutdown=lambda: None),
        "time": SimpleNamespace(monotonic=lambda: 0.0, sleep=lambda _: None),
        "HELD_POLL_S": 0.0,
        "yield_gil": lambda: None,
        "worker_gc_on_step": lambda: 0,
        "worker_gc_on_idle": lambda _now=None: 0,
    }
    exec(  # noqa: S102 - execute only AST nodes from this repository's source.
        compile(ast.Module([func], []), str(ENGINE_CORE), "exec"), scope
    )
    return scope[method], scope


class _Engine:
    """Enough of an engine for one busy loop, driven by a pass schedule.

    `schedule` is one `(now, state)` per pass; the loop exits when it runs out.
    The three states are separate on purpose -- collapsing them onto one flag
    is what hides the passes where a forward does not run:

    - `WORK`     requests exist and a batch is scheduled: a forward runs.
    - `STALLED`  requests exist but none can be scheduled, so `is_finished()`
                 is False while `_process_engine_step()` returns False. Real:
                 a deferred offload save, or decode spinning for PrefillDone.
    - `IDLE`     nothing to run. Engine-wide, which `note_idle` requires.
    - `OFFLOAD`  RL rollout parked the weights; both loops skip the pass.
    """

    _report_backlog = False
    _idle_when_blocked = False
    _dp_group_hidden_work = False
    _complete_last_checkpoint_copies = _extract(
        "EngineCore", "_complete_last_checkpoint_copies"
    )[0]

    def __init__(self, schedule, interval_steps=INTERVAL_STEPS):
        self._schedule = list(schedule)
        self._pass = -1
        self.stats = EngineStats(
            enable_log_stats=True,
            engine_index=0,
            throughput_log_interval_s=1e9,
            throughput_log_interval_steps=interval_steps,
        )
        self.stats._throughput_last_log_time = 0.0
        self.scheduler = SimpleNamespace(
            engine_stats=self.stats,
            heartbeat_throughput=lambda now: None,
            is_finished=lambda: self._state is IDLE,
            prefill_delayer=None,
            block_manager=SimpleNamespace(
                complete_previous_checkpoint_batch=lambda: None
            ),
            publish_kv_events=lambda: None,
            shutdown_kv_events=lambda: None,
            close_kv_connector=lambda: None,
        )
        self.utility_queue = None
        self.utility_handler = SimpleNamespace(
            process_queue=lambda *a: self._advance(),
            push_metrics=lambda: None,
        )
        self.label = "test"
        self._is_rl_weights_offloaded = False
        self._weight_sync_fenced = False
        self._generation_paused = False
        self.forwards = 0
        self.dummies = 0

    def _advance(self):
        self._pass += 1
        if self._pass >= len(self._schedule):
            raise StopIteration
        self._now, self._state = self._schedule[self._pass]

    # -- collaborators the loop bodies call ---------------------------------

    def now(self):
        return self._now

    def pull_and_process_input_queue(self):
        return False

    def _is_engine_held(self):
        # The base loop reads True as "sleep a tick and skip this pass",
        # which is all the schedule needs to express.
        return self._state is OFFLOAD

    def _report_held_kv_work(self):
        pass

    def _sync_dp_state(self, local_unfinished, shutdown, offloaded, hidden=False):
        # Mirrors the real `local_unfinished`: STALLED has requests, so
        # the rank reports unfinished even though no forward will run.
        return (
            self._state in (WORK, STALLED),
            False,
            self._state is OFFLOAD,
            False,
        )

    def _validate_dp_sync_interval(self, interval):
        # This single-engine harness has no peer interval to disagree with.
        return interval

    def _process_engine_step(self):
        if self._state is not WORK:
            return False
        self.forwards += 1
        return True

    def _execute_dummy_batch(self):
        self.dummies += 1

    def has_pending_kv_work(self):
        return False

    def _advance_idle_kv_transfer(self):
        raise AssertionError("no KV work was scripted")

    def _wait_for_input(self):
        pass

    def _drain_kv_work_at_exit(self):
        return None


def _run(class_name, schedule, **kw):
    loop, scope = _extract(class_name, "busy_loop")
    engine = _Engine(schedule, **kw)
    scope["time"].monotonic = engine.now
    with pytest.raises(StopIteration):
        loop(engine)
    return engine


# A burst, a long silence, a second burst. The window stays open across all of
# it -- it closes on the step count, which the silence does not advance -- so
# the silence is exactly what must not reach the divisor.
BURST_IDLE_BURST = [
    (0.0, WORK),
    (1.0, WORK),
    (2.0, IDLE),  # work has drained
    (3.0, IDLE),
    (603.0, WORK),
    (604.0, WORK),
]


@pytest.mark.parametrize("class_name", ["EngineCore", "DPEngineCoreProc"])
def test_a_silent_stretch_is_not_charged_to_the_window(class_name):
    stats = _run(class_name, BURST_IDLE_BURST).stats
    assert stats._throughput_last_log_time == pytest.approx(601.0)
    assert 604.0 - stats._throughput_last_log_time == pytest.approx(3.0)


@pytest.mark.parametrize("class_name", ["EngineCore", "DPEngineCoreProc"])
def test_every_pass_with_a_forward_is_counted(class_name):
    """And no pass without one is."""
    engine = _run(class_name, BURST_IDLE_BURST)
    forwards = engine.forwards + engine.dummies
    assert engine.stats._throughput_steps == forwards
    assert engine.forwards == 4  # the four passes that had work


@pytest.mark.parametrize(
    "schedule",
    [
        [(0.0, IDLE), (1.0, IDLE), (601.0, WORK)],  # startup
        [(0.0, WORK), (1.0, IDLE), (2.0, IDLE)],  # the pass after the last request
    ],
)
def test_the_dp_loop_runs_no_dummy_while_no_rank_has_requests(schedule):
    """A dummy keeps an idle rank company for a peer's forward; with no
    request anywhere there is no such forward, on any pass."""
    engine = _run("DPEngineCoreProc", schedule)
    assert engine.dummies == 0


def test_the_dp_loop_has_no_stalled_state_it_pads_with_a_dummy():
    """Same schedule as below, and the difference is the point.

    DP reports STALLED as unfinished -- requests exist -- so the pass reaches
    the forward pair, finds nothing scheduled and runs a dummy. There is no
    "has work but no forward" pass on this loop, which is why `note_busy`
    sitting before the pair is correct there and wrong on the base loop.
    """
    engine = _run(
        "DPEngineCoreProc",
        [(0.0, WORK), (1.0, STALLED), (301.0, STALLED), (601.0, WORK), (602.0, WORK)],
    )
    assert engine.dummies == 2  # the two stalled passes
    assert engine.stats._throughput_steps == 5  # every pass ran a forward
    assert engine.stats._throughput_last_log_time == 0.0  # nothing was idle


def test_requests_that_cannot_be_scheduled_are_not_work():
    """`is_finished()` is False and no forward runs: the base loop's own case.

    A deferred offload save keeps `deferred_free_blocks` non-empty while
    `_schedule` has nothing to return, and `DecodeEngineCore` spins the same
    way waiting for PrefillDone. Keying the window on "has requests" charges
    those seconds to tokens no forward produced.
    """
    engine = _run(
        "EngineCore",
        [(0.0, WORK), (1.0, STALLED), (301.0, STALLED), (601.0, WORK), (602.0, WORK)],
    )
    assert engine.forwards == 3
    assert engine.stats._throughput_steps == 3  # the stalled passes are not steps
    assert engine.stats._throughput_last_log_time == pytest.approx(600.0)


@pytest.mark.parametrize(
    "class_name, origin",
    # Base skips the pass via `_is_engine_held`, DP via the
    # `global_held` branch; both leave the window open across it.
    [("EngineCore", 600.0), ("DPEngineCoreProc", 600.0)],
)
def test_parked_weights_are_not_charged_to_the_window(class_name, origin):
    """An RL rollout offloads the weights for minutes between phases."""
    engine = _run(
        class_name,
        [(0.0, WORK), (1.0, OFFLOAD), (301.0, OFFLOAD), (601.0, WORK), (602.0, WORK)],
    )
    assert engine.forwards == 3
    assert engine.stats._throughput_last_log_time == pytest.approx(origin)


@pytest.mark.parametrize("class_name", ["EngineCore", "DPEngineCoreProc"])
def test_time_mode_loops_leave_the_origin_alone(class_name):
    """The default path: every deployment that never sets the step interval."""
    engine = _run(class_name, BURST_IDLE_BURST, interval_steps=0)
    assert engine.stats._throughput_last_log_time == 0.0


def test_an_idle_pass_with_kv_work_completes_the_last_checkpoint_copies():
    """The base loop, idle with KV work pending (a save waiting on a store the
    last forward began, `ATOM_SCHED_SAVE_PENDING_CKPT`): the last batch's
    checkpoint copies complete before the idle drain, as on the DP loop. Only
    a `schedule()` would complete them otherwise, and none runs until the
    next request."""
    calls = []

    class _Pending(_Engine):
        def has_pending_kv_work(self):
            return self._state is IDLE

        def _advance_idle_kv_transfer(self):
            calls.append("drain")

    loop, scope = _extract("EngineCore", "busy_loop")
    engine = _Pending([(0.0, WORK), (1.0, IDLE), (2.0, IDLE)])
    engine.scheduler.block_manager.complete_previous_checkpoint_batch = (
        lambda: calls.append("complete")
    )
    scope["time"].monotonic = engine.now
    with pytest.raises(StopIteration):
        loop(engine)
    assert calls == ["complete", "drain"] * 2


@pytest.mark.parametrize("class_name", ["EngineCore", "DPEngineCoreProc"])
def test_an_engine_without_a_block_manager_completes_nothing(class_name):
    """RapidServe's prefill scheduler has no block manager: the idle pass
    with KV work pending only drains, on both loops (each completes through
    `_complete_last_checkpoint_copies`)."""
    calls = []

    class _Pending(_Engine):
        def has_pending_kv_work(self):
            return self._state is IDLE

        def _advance_idle_kv_transfer(self):
            calls.append("drain")

    loop, scope = _extract(class_name, "busy_loop")
    engine = _Pending([(0.0, WORK), (1.0, IDLE)])
    engine.scheduler.block_manager = None
    scope["time"].monotonic = engine.now
    with pytest.raises(StopIteration):
        loop(engine)
    assert calls == ["drain"]


@pytest.mark.parametrize("cls_name", ["EngineCore", "DPEngineCoreProc"])
def test_worker_gc_hooks_match_step_and_idle_passes(cls_name):
    loop, scope = _extract(cls_name, "busy_loop")
    steps, idles = [], []
    scope["worker_gc_on_step"] = lambda: steps.append(1) or 0
    scope["worker_gc_on_idle"] = lambda now=None: idles.append(now) or 0
    engine = _Engine([(1.0, OFFLOAD), (2.0, WORK), (3.0, STALLED), (4.0, IDLE)])
    scope["time"].monotonic = engine.now
    with pytest.raises(StopIteration):
        loop(engine)
    assert len(steps) == engine.forwards + engine.dummies
    assert idles == ([1.0, 3.0, 4.0] if cls_name == "EngineCore" else [1.0, 4.0])
