# SPDX-License-Identifier: MIT
"""Execute the real DP loop on independent CPU threads with paired collectives.

The transport and model forward are faked; the loop, interval check, state
reduction and sync gate are the repository's code. This covers control-flow
agreement without importing the GPU engine or replacing the loop with a model.
So are the rounds of an engine held for a utility command whose runners work
with the other engines' (`EngineUtilityHandler._together_on_every_rank`).
"""

import ast
import queue
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from atom.model_engine.collective_rpc import RpcResult
from atom.model_engine.dp_sync_gate import MAX_DP_SYNC_INTERVAL, DPSyncGate
from atom.model_engine.engine_utility import (
    WEIGHTS_IN_USE_CMD,
    WEIGHTS_STOPPED_CMD,
    EngineUtilityHandler,
)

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
    def __init__(self, size, same_round=True):
        self.barrier = threading.Barrier(size, timeout=5)
        self.values = [None] * size
        # False: an engine's held rounds pair with any round of its peers.
        self.same_round = same_round

    def exchange(self, rank, kind, tick, values):
        self.values[rank] = (kind, self.same_round and tick, list(values))
        self.barrier.wait()
        entries = list(self.values)
        self.barrier.wait()
        assert len({(kind, tick) for kind, tick, _ in entries}) == 1, entries
        return [max(column) for column in zip(*(x[2] for x in entries))]


def _loop_methods(scope):
    body = ast.parse(SOURCE.read_text(encoding="utf-8")).body
    cls = next(
        node
        for node in body
        if isinstance(node, ast.ClassDef) and node.name == "DPEngineCoreProc"
    )
    names = {
        "busy_loop",
        "_validate_dp_sync_interval",
        "_sync_dp_state",
        "hold_round",
        # ATOM_DP_STATE_VOTE_PIGGYBACK and ATOM_DP_STATE_GLOO_TIMEOUT_S.
        "_take_forward_vote",
        "_piggyback_round_ok",
        "_state_vote_gloo",
    }
    methods = [
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    # The loop's own exception, as the module defines it.
    timeout_cls = next(
        node
        for node in body
        if isinstance(node, ast.ClassDef) and node.name == "DPStateVoteTimeout"
    )
    exec(  # noqa: S102 - only the named methods from repository source.
        compile(ast.Module([timeout_cls, *methods], []), str(SOURCE), "exec"), scope
    )
    return {name: scope[name] for name in names}


def _run(
    intervals,
    work,
    commands=None,
    shutdown_at=32,
    startup_error=None,
    same_round=True,
    piggyback=False,
    max_rounds=256,
    gloo_timeout_s=0.0,
    state_error=None,
    clock=None,
    tweak=None,
):
    """A command enters on its specified round and is consumed on a sync round:
    an (attribute, value) to set, or what runs on the engine.

    ``piggyback``: ATOM_DP_STATE_VOTE_PIGGYBACK, a bool or one per rank. The
    step's exchange then carries the engine's outgoing vote as the metadata
    gather does (has_vote MIN, flags MAX) and hands the group's back.
    ``gloo_timeout_s``: ATOM_DP_STATE_GLOO_TIMEOUT_S's own group in place;
    ``state_error(engine)`` returns an exception its state all_reduce raises,
    or None; ``clock()`` is `time.monotonic`. ``tweak(engine)`` runs on each
    engine before its loop starts."""
    group = _Group(len(intervals), same_round)
    engines, failures = [], []
    commands = commands or {}
    if not isinstance(piggyback, (list, tuple)):
        piggyback = [piggyback] * len(intervals)
    for rank, interval in enumerate(intervals):
        engine = SimpleNamespace(
            rank=rank,
            tick=-1,
            events=[],
            gate_charge_stops=[],
            pending=[],
            _report_backlog=False,
            _idle_when_blocked=False,
            _dp_group_hidden_work=False,
            _shutting_down=False,
            _is_rl_weights_offloaded=False,
            _weight_sync_fenced=False,
            _generation_paused=False,
            # DPEngineCoreProc class defaults: gloo state vote, no idle wait.
            _state_group=None,
            _idle_sync_wait_s=0.0,
            label=f"rank-{rank}",
            dp_group=group,
            cleaned=False,
            drained=False,
            errors=[],
            # The piggyback's state, as `DPEngineCoreProc.__init__` leaves it.
            _vote_piggyback=piggyback[rank],
            _vote_pb_max_rounds=max_rounds,
            _outgoing_dp_vote=None,
            _last_fwd_dp_vote=None,
            # Its own group object, on the same ranks.
            _state_gloo_group=(
                SimpleNamespace(exchange=group.exchange) if gloo_timeout_s > 0 else None
            ),
            _state_gloo_timeout_s=gloo_timeout_s,
            _state_vote_timed_out=False,
            dp_rank=rank,
        )
        # A utility command waits from its round's input pull until the next
        # `process_queue`.
        engine.utility_queue = SimpleNamespace(empty=lambda e=engine: not e.pending)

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
            if state_error is not None and (exc := state_error(e)) is not None:
                e.events.append(("state failed", e.tick))
                raise exc
            if e._state_gloo_group is not None:
                assert group is e._state_gloo_group  # not the DP CPU group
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
                monotonic=clock or (lambda: 0), sleep=lambda _: None
            ),
            "logger": SimpleNamespace(
                info=lambda *a: None,
                warning=lambda *a: None,
                exception=lambda *a: None,
                error=lambda *a, e=engine: e.errors.append(a),
            ),
            "tracing": SimpleNamespace(shutdown=lambda: None),
            # `EngineCore.hold_round` is a sleep: an event here.
            "super": lambda e=engine: SimpleNamespace(
                hold_round=lambda: e.events.append(("held", e.tick))
            ),
        }
        for name, method in _loop_methods(scope).items():
            setattr(engine, name, method.__get__(engine))

        def pull(e=engine):
            if (e.rank, e.tick) in commands:
                e.pending.append(commands[e.rank, e.tick])
            return e.tick >= shutdown_at

        def process_queue(_queue, _engine, e=engine):
            for command in e.pending:
                if callable(command):
                    command(e)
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
            if not e._vote_piggyback:
                group.exchange(e.rank, "step", e.tick, [1])
            else:
                # The metadata gather's vote rows (`sync_dp_metadata`).
                vote = e._outgoing_dp_vote
                has = 0 if vote is None else 1
                rows = group.exchange(
                    e.rank, "step", e.tick, [1, -has, *(vote or (0,) * 6)]
                )
                e._last_fwd_dp_vote = tuple(rows[2:]) if -rows[1] == 1 else None
            e.events.append(("dummy" if dummy else "forward", e.tick))

        def process_step(e=engine, do_step=step):
            # schedule() polls the delayer on locally idle ranks too, before
            # deciding whether the forward will be real or dummy.
            e.scheduler.prefill_delayer.should_allow_prefill()
            if not work(e.rank, e.tick):
                return False
            do_step()
            return True

        engine.pull_and_process_input_queue = pull
        engine.utility_handler = SimpleNamespace(
            process_queue=process_queue, push_metrics=lambda: None
        )
        engine.scheduler = SimpleNamespace(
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
            stop_charging_admission_gates=lambda e=engine: e.gate_charge_stops.append(
                e.tick
            ),
            publish_kv_events=lambda: None,
            shutdown_kv_events=lambda e=engine: setattr(e, "cleaned", True),
            close_kv_connector=lambda: None,
        )
        engine._process_engine_step = process_step
        engine._execute_dummy_batch = lambda do_step=step: do_step(dummy=True)
        engine.has_pending_kv_work = lambda: False
        engine._advance_pool_before_idle = lambda: None
        engine._drain_kv_work_at_exit = lambda e=engine: setattr(e, "drained", True)
        engine._report_held_kv_work = lambda: None
        if tweak is not None:
            tweak(engine)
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
        # A held round runs no admission pass: no gate is charged.
        assert engine.gate_charge_stops == list(range(8, 13))


def _weights_command(cmd, args, runners, replies):
    """`cmd` as its real handler runs it on an engine of the loop. What the
    runners of every engine do together is one exchange of `runners`."""
    working = []  # the threads of that exchange

    def run(engine):
        def utility_rpc(method, payload, timeout):
            if method != "await_forwards":
                working.append(threading.current_thread())
                runners.exchange(engine.rank, method, 0, [1])
            return [RpcResult(payload.request_id, 0)]

        handler = EngineUtilityHandler(
            SimpleNamespace(utility_rpc=utility_rpc), queue.Queue(), label=engine.label
        )
        handler.engine = engine
        engine.pause_generation = lambda deadline: setattr(
            engine, "_generation_paused", True
        )
        engine.resume_generation = lambda: setattr(engine, "_generation_paused", False)
        replies.append(handler._execute_utility_command(cmd, args))
        # Its peer holds rounds until its own thread has ended, however long
        # that takes, and each is a round of this engine's: with the thread
        # gone first, at most one, so the rounds the test names stay in order.
        for thread in working:
            thread.join()

    return run


def _step_runs(engine):
    """How many paired steps ran between the state syncs after the last command."""
    last = max(i for i, (kind, _) in enumerate(engine.events) if kind == "utility")
    runs = [0]
    for kind, _ in engine.events[last + 1 :]:
        if kind == "state":
            runs.append(0)
        elif kind in ("forward", "dummy"):
            runs[-1] += 1
    return [n for n in runs if n]


@pytest.mark.parametrize("interval", [1, 2, 8])
@pytest.mark.parametrize(
    "cmd, args",
    [
        (WEIGHTS_STOPPED_CMD, {"undo": True}),
        (WEIGHTS_IN_USE_CMD, {"changed": True}),
    ],
)
def test_one_engine_starts_what_the_runners_do_together_a_round_later(
    interval, cmd, args
):
    # A weight cache daemon's restore (the runners undo what they did to the
    # weights) and the resume after its load (they start again from them).
    # The engine that reads the command first holds rounds, whose state syncs
    # are what let its peer get to the command a round later.
    runners, replies = _Group(2), []
    together = _weights_command(cmd, args, runners, replies)
    at = -(-5 // interval) * interval  # the first sync round after round 4
    if cmd == WEIGHTS_STOPPED_CMD:
        commands = {(0, 4): together, (1, at): together}
        commands.update({(r, 20): ("_generation_paused", False) for r in (0, 1)})
    else:
        commands = {(r, 4): ("_generation_paused", True) for r in (0, 1)}
        at += 4  # held from that sync round on, so every round syncs
        commands.update({(0, at - 1): together, (1, at): together})

    engines, failures = _run(
        [interval] * 2,
        lambda r, t: r == 0 and t < 40,
        commands,
        shutdown_at=60,
        same_round=False,
    )

    assert not failures
    # No collective waited for a peer that never came.
    assert not any(e._shutting_down for e in engines)
    assert len(replies) == 2 and not any("error" in reply for reply in replies)
    first, later = engines
    assert ("held", at - 1) in first.events
    seen = later.events.index
    assert seen(("state", at)) < seen(("utility", at + 1))
    # Resumed, both skip the same rounds' syncs again.
    runs = _step_runs(first)
    assert runs == _step_runs(later)
    assert len(runs) >= 2 and set(runs) == {interval}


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
