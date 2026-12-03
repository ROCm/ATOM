# SPDX-License-Identifier: MIT
"""Execute the real DP loop on independent CPU threads with paired collectives.

The transport and model forward are faked; the loop, interval check, state
reduction and sync gate are the repository's code. This covers control-flow
agreement without importing the GPU engine or replacing the loop with a model.
"""

import ast
import queue
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from atom.model_engine.dp_sync_gate import MAX_DP_SYNC_INTERVAL, DPSyncGate
from atom.model_engine.engine_utility import EngineUtilityHandler

SOURCE = Path(__file__).resolve().parents[1] / "atom/model_engine/engine_core.py"


class _Scalar:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value


class _Tensor:
    def __init__(self, values):
        self.values = list(values)

    def __getitem__(self, index):
        return _Scalar(self.values[index])

    def tolist(self):
        return list(self.values)


class _Group:
    def __init__(self, size):
        self.barrier = threading.Barrier(size, timeout=5)
        self.values = [None] * size

    def exchange(self, rank, kind, tick, values):
        self.values[rank] = (kind, tick, list(values))
        self.barrier.wait()
        entries = list(self.values)
        self.barrier.wait()
        assert len({(kind, tick) for kind, tick, _ in entries}) == 1, entries
        return [max(column) for column in zip(*(x[2] for x in entries))]


UTILITY_SOURCE = SOURCE.with_name("engine_utility.py")


def _class_methods(scope, class_name, names, source=SOURCE):
    cls = next(
        node
        for node in ast.parse(source.read_text(encoding="utf-8")).body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    methods = [
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    exec(  # noqa: S102 - only the named methods from repository source.
        compile(ast.Module(methods, []), str(SOURCE), "exec"), scope
    )
    return {name: scope[name] for name in names}


def _loop_methods(scope):
    return _class_methods(
        scope,
        "DPEngineCoreProc",
        {"busy_loop", "_validate_dp_sync_interval", "_sync_dp_state"},
    )


class _Scheduler(SimpleNamespace):
    """Records what the drain handler does to ``admission_closed`` (``admission_log``)."""

    @property
    def admission_closed(self):
        return self.__dict__.get("_closed", False)

    @admission_closed.setter
    def admission_closed(self, closed):
        self.__dict__["_closed"] = closed
        self.admission_log.append("close" if closed else "open")


def _drain_handler(scope):
    """The repository's own handlers of ``pause_generation`` (``mode="drain"``) and ``resume_generation``."""
    scope.update(
        PAUSE_GENERATION_CMD="pause_generation",
        RESUME_GENERATION_CMD="resume_generation",
    )
    return _class_methods(
        scope,
        "EngineUtilityHandler",
        {"_handle_pause_generation", "_handle_resume_generation"},
        UTILITY_SOURCE,
    )


def _run(intervals, work, commands=None, shutdown_at=32, startup_error=None, skew=None):
    """``_run_loops`` with the engine classes the drain handler refuses (P/D instances, PP) stubbed: none here."""
    none = type("NoEngine", (), {})
    modules = {
        "atom.model_engine.engine_core": SimpleNamespace(
            PrefillEngineCore=none, DecodeEngineCore=none
        ),
        "atom.model_engine.pp_engine_core": SimpleNamespace(PPEngineCoreProc=none),
    }
    with patch.dict(sys.modules, modules):
        return _run_loops(intervals, work, commands, shutdown_at, startup_error, skew)


def _run_loops(
    intervals, work, commands=None, shutdown_at=32, startup_error=None, skew=None
):
    """A command enters on its specified round and is consumed on a sync round: ``(attr, value)`` sets an
    attribute of the engine, a callable is run with the engine (a command that reaches the real handlers).
    """
    group = _Group(len(intervals))
    engines, failures = [], []
    commands = commands or {}
    skew = skew or {}  # seconds a rank's clock is ahead
    for rank, interval in enumerate(intervals):
        engine = SimpleNamespace(
            rank=rank,
            tick=-1,
            events=[],
            pending=[],
            _report_backlog=False,
            _idle_when_blocked=False,
            _dp_group_hidden_work=False,
            _dp_slot=None,
            _dp_command_due=False,
            _dp_expired_id=0,
            skew=skew.get(rank, 0.0),
            output_queue=queue.Queue(),  # where a failed dp_sync command answers
            _shutting_down=False,
            _is_rl_weights_offloaded=False,
            _weight_sync_fenced=False,
            _generation_paused=False,
            admission=[],
            label=f"rank-{rank}",
            dp_group=group,
            utility_queue=None,
            cleaned=False,
        )

        def group_max_each(values, group, e=engine):
            if startup_error is not None:
                raise startup_error
            # The real payload is int64.
            assert all(-(1 << 63) <= v < 1 << 63 for v in values), values
            values = group.exchange(e.rank, "bounds", e.tick, values)
            e.events.append(("bounds", e.tick))
            return tuple(values)

        def all_reduce(tensor, *, op, group, e=engine):
            kind = "state"
            tensor.values = group.exchange(e.rank, kind, e.tick, tensor.values)
            e.events.append((kind, e.tick))

        scope = {
            "DPSyncGate": DPSyncGate,
            "MAX_DP_SYNC_INTERVAL": MAX_DP_SYNC_INTERVAL,
            "group_max_each": group_max_each,
            "envs": SimpleNamespace(
                ATOM_DP_SYNC_INTERVAL=interval, ATOM_METRICS_UPDATE_INTERVAL_S=1e9
            ),
            "torch": SimpleNamespace(
                tensor=lambda values, **kw: _Tensor(values),
                int64=None,
                distributed=SimpleNamespace(
                    all_reduce=all_reduce, ReduceOp=SimpleNamespace(MAX=None)
                ),
            ),
            "time": SimpleNamespace(
                monotonic=lambda: 0,
                sleep=lambda _: None,
                time=lambda e=engine: 1000.0 + e.skew,
            ),
            "EngineUtilityHandler": EngineUtilityHandler,
            "logger": SimpleNamespace(
                info=lambda *a: None, warning=lambda *a: None, exception=lambda *a: None
            ),
            "tracing": SimpleNamespace(shutdown=lambda: None),
        }
        for name, method in {**_loop_methods(scope), **_drain_handler(scope)}.items():
            setattr(engine, name, method.__get__(engine))
        # what the manager sends this rank: ``pause_generation(mode="drain")`` / ``resume_generation``
        engine.resume_generation = lambda e=engine: setattr(
            e, "_generation_paused", False
        )
        engine.drain = lambda action, e=engine: (
            e._handle_pause_generation({"mode": "drain"})
            if action == "close"
            else e._handle_resume_generation({})
        )
        engine.engine = engine
        engine._is_engine_held = lambda e=engine: bool(
            e._is_rl_weights_offloaded or e._weight_sync_fenced or e._generation_paused
        )

        def pull(e=engine):
            if (e.rank, e.tick) in commands:
                e.pending.append(commands[e.rank, e.tick])
            return e.tick >= shutdown_at

        def process_queue(_queue, _engine, e=engine):
            for command in e.pending:
                if callable(command):
                    command(e)
                elif command[0] == "dp_call":
                    # the real handler holds it in the engine's slot
                    held = queue.Queue()
                    held.put_nowait(("recapture", command[1]))
                    e._has_pending_utility = True
                    e.handler.process_queue(held, e)
                    e.events.append(("dp_call_queued", e.tick + 1))
                    continue
                else:
                    setattr(e, *command)
                e.events.append(("utility", e.tick + 1))
            e.pending.clear()

        def step(dummy=False, e=engine):
            assert not (
                e._is_rl_weights_offloaded
                or e._weight_sync_fenced
                or e._generation_paused
            )
            group.exchange(e.rank, "step", e.tick, [1])
            e.events.append(("dummy" if dummy else "forward", e.tick))

        def process_step(e=engine, do_step=step):
            # schedule() polls the delayer on locally idle ranks too, before
            # deciding whether the forward will be real or dummy.
            e.scheduler.prefill_delayer.should_allow_prefill()
            if not work(e.rank, e.tick):
                return False
            do_step()
            return True

        engine.handler = EngineUtilityHandler(None, queue.Queue(), label=engine.label)
        engine.pull_and_process_input_queue = pull
        engine.utility_handler = SimpleNamespace(
            process_queue=process_queue,
            push_metrics=lambda: None,
            _execute_utility_command=lambda cmd, args, e=engine: e.events.append(
                ("dp_call", e.tick, args["request_id"])
            ),
        )
        engine.scheduler = _Scheduler(
            admission_log=engine.admission,
            heartbeat_throughput=lambda now, e=engine: setattr(e, "tick", e.tick + 1),
            is_finished=lambda e=engine: not work(e.rank, e.tick),
            has_running_decode=lambda: False,
            engine_stats=SimpleNamespace(
                note_busy=lambda now: None,
                note_idle=lambda now: None,
                bump_step=lambda: None,
            ),
            prefill_delayer=SimpleNamespace(
                should_allow_prefill=lambda e=engine: (
                    group.exchange(e.rank, "prefill", e.tick, [1]),
                    e.events.append(("prefill", e.tick)),
                ),
                notify_idle=lambda: None,
            ),
            block_manager=SimpleNamespace(
                complete_previous_checkpoint_batch=lambda: None
            ),
            publish_kv_events=lambda: None,
            shutdown_kv_events=lambda e=engine: setattr(e, "cleaned", True),
            close_kv_connector=lambda: None,
        )
        engine._process_engine_step = process_step
        engine._execute_dummy_batch = lambda do_step=step: do_step(dummy=True)
        engine.has_pending_kv_work = lambda: False
        engine._drain_kv_work_at_exit = lambda: None
        engine._report_held_kv_work = lambda: None
        engines.append(engine)

    def run(engine):
        try:
            engine.busy_loop()
        except (ValueError, RuntimeError, AssertionError) as exc:
            failures.append((engine.rank, exc))

    threads = [threading.Thread(target=run, args=(e,), daemon=True) for e in engines]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert not any(thread.is_alive() for thread in threads), "DP loop did not finish"
    assert all(e.cleaned for e in engines), "startup/loop failure bypassed cleanup"
    return engines, failures


@pytest.mark.parametrize("interval", [1, 2, 8, 16])
def test_uneven_work_keeps_real_and_dummy_steps_paired(interval):
    engines, failures = _run([interval] * 4, lambda r, t: r == 0 and t < 20)
    assert not failures
    steps = [
        [t for kind, t in e.events if kind in ("dummy", "forward")] for e in engines
    ]
    assert all(x == steps[0] for x in steps)
    assert len(steps[0]) >= 20
    assert any(kind == "dummy" for kind, _ in engines[1].events)
    for engine in engines:
        assert [t for kind, t in engine.events if kind == "prefill"] == steps[0]
    syncs = [[t for kind, t in e.events if kind == "state"] for e in engines]
    assert all(x == syncs[0] for x in syncs)
    assert syncs[0][: 20 // interval] == list(range(0, 20, interval))[: 20 // interval]


@pytest.mark.parametrize(
    "attribute",
    ["_generation_paused", "_is_rl_weights_offloaded", "_weight_sync_fenced"],
)
def test_one_rank_hold_releases_and_rearms_on_a_sync_round(attribute):
    engines, failures = _run(
        [8] * 4,
        lambda r, t: t < 24,
        {(1, 1): (attribute, True), (1, 12): (attribute, False)},
    )
    assert not failures
    assert ("utility", 8) in engines[1].events
    assert ("utility", 13) in engines[1].events
    for engine in engines:
        syncs = [t for kind, t in engine.events if kind == "state"]
        assert list(range(8, 14)) == [t for t in syncs if 8 <= t <= 13]
        steps = [t for kind, t in engine.events if kind in ("forward", "dummy")]
        assert not any(8 <= t < 13 for t in steps)
        assert 13 in steps and 21 in syncs


@pytest.mark.parametrize("intervals", [[1, 8], [2, 8, 16, 2]])
def test_mismatched_intervals_fail_on_all_ranks_before_state_or_forward(intervals):
    engines, failures = _run(intervals, lambda r, t: True)
    assert len(failures) == len(intervals)
    assert all(isinstance(exc, ValueError) for _, exc in failures)
    assert all("ATOM_DP_SYNC_INTERVAL must match" in str(exc) for _, exc in failures)
    assert all(e.events == [("bounds", -1)] for e in engines)


@pytest.mark.parametrize(
    "intervals",
    [[1, None], [None, 8, 16, None], [1, 17], [17, 17], [1 << 70, 1 << 70]],
)
def test_invalid_interval_fails_on_all_ranks_before_any_other_collective(intervals):
    engines, failures = _run(intervals, lambda r, t: True)
    assert len(failures) == len(intervals)
    assert all(
        isinstance(exc, ValueError) and "invalid value" in str(exc)
        for _, exc in failures
    )
    assert all(e.events == [("bounds", -1)] for e in engines)


def test_idle_then_new_work_restarts_with_a_sync():
    engines, failures = _run([8] * 2, lambda r, t: 4 <= t < 10 or 20 <= t < 24)
    assert not failures
    for engine in engines:
        assert ("state", 4) in engine.events and ("forward", 4) in engine.events
        assert ("state", 20) in engine.events and ("forward", 20) in engine.events


def test_shutdown_drains_existing_work_with_sync_on_every_remaining_round():
    engines, failures = _run([8] * 2, lambda r, t: t < 18 + r, shutdown_at=3)
    assert not failures
    for engine in engines:
        syncs = [t for kind, t in engine.events if kind == "state"]
        # A locally latched shutdown becomes global at the next sync (round 8).
        assert list(range(8, 20)) == [t for t in syncs if 8 <= t <= 19]
        assert any(kind == "forward" and t == 17 for kind, t in engine.events)


def test_a_lost_peer_at_startup_shuts_down_like_a_state_sync():
    """The startup agreement failing (a dead peer) shuts the loop down as
    `_sync_dp_state` does, instead of raising out of `busy_loop`."""
    engines, failures = _run(
        [1, 1], lambda r, t: False, startup_error=RuntimeError("peer lost")
    )
    assert not failures
    assert all(e._shutting_down and e.cleaned for e in engines)
    assert all(
        kind not in ("bounds", "forward") for e in engines for kind, _ in e.events
    )


@pytest.mark.parametrize("interval", [1, 8])
def test_a_drain_needs_no_group_state_uneven_ranks_drain_apart_and_stay_paired(
    interval,
):
    """A drain that reaches every rank through the loop's command gate (the repository's own drain handler and
    drain reply run on each rank) closes the scheduler's admission and holds no engine, so the loop is the one it
    always was: a rank that drained early (its ``is_finished`` is what the manager's poll reads) takes dummy steps
    while a peer still finishes, every rank steps in lockstep until the last one is done, and the end of the scope
    reopens admission."""
    busy_until = (10, 3, 0, 0)
    drained_at = {}
    probes = {}

    def work(rank, tick):
        busy = tick < busy_until[rank]
        if not busy:
            drained_at.setdefault(rank, tick)
        return busy

    def close(e):
        probes[e.rank] = (e.tick, e.drain("close")["drained"])

    def reopen(e):
        e.drain("open")

    commands = {}
    for rank in range(4):
        commands[rank, 1] = close
        commands[rank, 12] = reopen
    engines, failures = _run([interval] * 4, work, commands)

    assert not failures
    assert all(
        e.admission == ["close", "open"] for e in engines
    ), "closed, then reopened"
    assert all(
        sum(kind == "utility" for kind, _ in e.events) == 2 for e in engines
    ), "both commands went through the gate"
    assert all(
        drained == (tick >= busy_until[rank])
        for rank, (tick, drained) in probes.items()
    ), probes
    assert [drained_at[r] for r in range(4)] == [10, 3, 0, 0]
    steps = [
        [t for kind, t in e.events if kind in ("dummy", "forward")] for e in engines
    ]
    assert all(x == steps[0] for x in steps) and len(steps[0]) >= 10
    assert any(kind == "dummy" for kind, _ in engines[1].events)
    assert not any(e._generation_paused for e in engines), "no rank was held"


# -- dp_sync commands through the real loop -------------------------------------


def _rid(n):
    return f"{n:x}".ljust(32, "0")  # a uuid4 hex


def _dp_call(n, deadline=1100.0):
    return (
        "dp_call",
        {"dp_sync": True, "request_id": _rid(n), "deadline": deadline},
    )


def _dp_runs(engine):
    return [
        (tick, request_id)
        for kind, tick, *rest in engine.events
        if kind == "dp_call"
        for request_id in rest
    ]


@pytest.mark.parametrize("interval", [1, 2, 8])
def test_every_rank_runs_a_dp_sync_command_in_the_same_round(interval):
    # The command reaches the ranks at different ticks; it runs once, where the last
    # one holds it, and on a round that votes (every 8th with interval 8).
    arrival = {0: 1, 1: 5, 2: 3, 3: 2}
    engines, failures = _run(
        [interval] * 4,
        lambda r, t: t < 30,
        {(rank, tick): _dp_call(1) for rank, tick in arrival.items()},
    )

    assert not failures
    runs = [_dp_runs(e) for e in engines]
    assert all(r == runs[0] for r in runs) and len(runs[0]) == 1, runs
    tick, request_id = runs[0][0]
    assert request_id == _rid(1) and tick >= max(arrival.values())
    for e in engines:
        assert ("state", tick) in e.events, "a round that votes"
        # before this round's step, not after it
        order = [kind for kind, t, *_ in e.events if t == tick]
        assert order.index("dp_call") < min(
            order.index(k) for k in ("forward", "dummy") if k in order
        )


def test_commands_one_after_the_other_arrive_in_a_different_order_on_each_rank():
    # The second is sent when the first has run on every rank (one at a time): the ranks
    # that were last for the first are first for the second.
    commands = {
        (0, 1): _dp_call(1),
        (1, 4): _dp_call(1),
        (2, 3): _dp_call(1),
        (0, 12): _dp_call(2),
        (1, 9): _dp_call(2),
        (2, 10): _dp_call(2),
    }
    engines, failures = _run([1] * 3, lambda r, t: t < 30, commands)

    assert not failures
    runs = [_dp_runs(e) for e in engines]
    assert all(r == runs[0] for r in runs)
    assert [rid for _, rid in runs[0]] == [_rid(1), _rid(2)]
    assert runs[0][0][0] >= 4 and runs[0][1][0] >= 12


def test_a_dp_sync_command_runs_in_a_round_the_group_holds():
    # Every rank is paused from tick 1; the call arrives at tick 3 and still runs, and
    # no forward or dummy runs in the rounds that hold.
    commands = {(r, 1): ("_generation_paused", True) for r in range(3)}
    commands.update({(r, 3): _dp_call(1) for r in range(3)})
    engines, failures = _run([1] * 3, lambda r, t: t < 12, commands, shutdown_at=14)

    assert not failures
    runs = [_dp_runs(e) for e in engines]
    assert all(r == runs[0] and len(r) == 1 for r in runs)
    tick, _ = runs[0][0]
    for e in engines:
        held_from = next(t for kind, t, *_ in e.events if kind == "utility")
        assert tick >= held_from, "it ran in a held round"
        assert not any(
            kind in ("forward", "dummy") and t >= held_from for kind, t, *_ in e.events
        ), "nothing forwards while held"


def test_a_command_the_group_finds_expired_runs_nowhere_and_a_late_copy_is_dropped():
    # Rank 0's clock is 5 s ahead, so only it sees the deadline (1002) pass: the group
    # decides, the others do not run it either; rank 2's copy arrives after that.
    commands = {(r, 1): _dp_call(1, deadline=1002.0) for r in (0, 1, 3)}
    commands[(2, 14)] = _dp_call(1, deadline=1002.0)
    engines, failures = _run(
        [1] * 4, lambda r, t: t < 30, commands, shutdown_at=24, skew={0: 5.0}
    )

    assert not failures
    for e in engines:
        assert _dp_runs(e) == [], f"rank {e.rank} ran it"
        assert e._dp_slot is None
    for e in (engines[0], engines[1], engines[3]):
        ((_, reply),) = list(e.output_queue.queue)
        assert (
            reply["request_id"] == _rid(1) and "none of them ran it" in reply["error"]
        )
    assert engines[2].output_queue.empty(), "the late copy is dropped, not answered"


def test_a_rank_without_the_command_keeps_the_others_waiting_not_running():
    commands = {(r, 1): _dp_call(1) for r in range(3)}  # rank 3 never gets it
    engines, failures = _run([1] * 4, lambda r, t: t < 20, commands, shutdown_at=20)

    assert not failures
    assert all(_dp_runs(e) == [] and e.output_queue.empty() for e in engines)
    assert all((e._dp_slot is not None) == (e.rank < 3) for e in engines)
