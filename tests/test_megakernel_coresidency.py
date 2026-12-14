# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""AITER_MEGAKERNEL with the RCCL state vote (`megakernel_coresidency`), CPU only.

aiter's megakernel is an all-resident grid no other kernel may share the GPU
with (aiter mega_moe_gfx1250/megakernel/__init__.py:12, :50-53); the engine
core's RCCL state vote is a kernel on the same GPU, and with deferred output a
forward still runs when its RPC returns. Checked here:

- the startup check: what it refuses and accepts, and that the engine core
  runs it before it builds the vote's RCCL group;
- on the real DP loop (`test_dp_sync_interval`'s harness): with the piggyback
  and no periodic vote, every RCCL vote that follows a launched forward first
  waits for it -- the first round after busy -> idle, command, hold and
  shutdown rounds -- and nothing else waits; without the wait the check below
  catches the vote beside the forward;
- the runner's wait is an event on its stream, not a device-wide sync, and the
  RPC name the engine core sends is a runner method;
- the capture loop runs every bucket's forward eagerly before recording it, so
  the megakernel compiles and lines its ranks up outside the capture (aiter
  `MegaKernel.forward` -> `_line_up`), which is what `warmup_compact_plan` would
  otherwise have to do.
"""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_dp_sync_interval import _Tensor, _run
from test_dp_vote_piggyback import _assert_paired, _random_case

from atom.model_engine import megakernel_coresidency as mc

ROOT = Path(__file__).resolve().parents[1]
ENGINE_CORE = ROOT / "atom/model_engine/engine_core.py"
MODEL_RUNNER = ROOT / "atom/model_engine/model_runner.py"


def _class(path, name):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)


def _method(path, cls, name):
    return next(
        n
        for n in _class(path, cls).body
        if isinstance(n, ast.FunctionDef) and n.name == name
    )


def _call_lines(node, name):
    lines = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            f = sub.func
            called = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
            if called == name:
                lines.append(sub.lineno)
    return lines


# ---- (4) the startup check -------------------------------------------------


@pytest.mark.parametrize(
    "value,on",
    [
        ("1", True),
        ("true", True),
        ("True", True),
        (" 1 ", True),
        ("0", False),
        ("", False),
        ("yes", False),
        ("TRUE", False),
    ],
)
def test_the_switch_reads_as_aiter_reads_it(value, on):
    """aiter's `read_megakernel`: `.strip() in ("1", "true", "True")`."""
    assert mc.megakernel_requested({"AITER_MEGAKERNEL": value}) is on
    assert mc.megakernel_requested({}) is False


@pytest.mark.parametrize(
    "megakernel,backend", [(False, "rccl"), (True, "gloo"), (False, "gloo")]
)
def test_without_the_megakernel_or_with_a_gloo_vote_nothing_is_needed(
    megakernel, backend
):
    assert (
        mc.check_vote_coresidency(
            megakernel=megakernel,
            state_backend=backend,
            piggyback=False,
            max_rounds=256,
        )
        is False
    )


def test_the_megakernel_with_the_rccl_vote_waits_for_the_launched_forward():
    assert mc.check_vote_coresidency(
        megakernel=True, state_backend="rccl", piggyback=True, max_rounds=0
    )


@pytest.mark.parametrize(
    "piggyback,max_rounds,named",
    [
        (False, 0, ["ATOM_DP_STATE_VOTE_PIGGYBACK=1"]),
        (True, 256, ["ATOM_DP_STATE_VOTE_PIGGYBACK_MAX_ROUNDS=0 (got 256)"]),
        (True, 1, ["ATOM_DP_STATE_VOTE_PIGGYBACK_MAX_ROUNDS=0 (got 1)"]),
        (
            False,
            8,
            [
                "ATOM_DP_STATE_VOTE_PIGGYBACK=1",
                "ATOM_DP_STATE_VOTE_PIGGYBACK_MAX_ROUNDS=0 (got 8)",
            ],
        ),
    ],
)
def test_busy_round_votes_beside_the_megakernel_are_refused(
    piggyback, max_rounds, named
):
    with pytest.raises(mc.MegakernelCoresidencyError) as err:
        mc.check_vote_coresidency(
            megakernel=True,
            state_backend="rccl",
            piggyback=piggyback,
            max_rounds=max_rounds,
        )
    for text in named:
        assert text in str(err.value)
    # It says why: the requirement it enforces, where aiter states it.
    assert "megakernel/__init__.py:12" in str(err.value)
    assert isinstance(err.value, ValueError)


def test_the_engine_core_checks_before_it_loads_anything():
    """First thing in `__init__`: before `EngineCore.__init__` starts the
    runners (model load, graph capture) and before the vote's RCCL group, so a
    refused configuration fails in seconds, on every rank."""
    init = _method(ENGINE_CORE, "DPEngineCoreProc", "__init__")
    checks = _call_lines(init, "check_vote_coresidency")
    starts = _call_lines(init, "__init__")  # super().__init__(...)
    builds = _call_lines(init, "_init_state_rccl_group")
    assert checks and starts and builds
    assert max(checks) < min(starts) < min(builds)
    # Its verdict is what `_sync_dp_state` reads.
    assigned = [
        t.attr
        for n in ast.walk(init)
        if isinstance(n, ast.Assign) and _call_lines(n, "check_vote_coresidency")
        for t in n.targets
        if isinstance(t, ast.Attribute)
    ]
    assert assigned == ["_vote_waits_forward"]


# ---- (2) on the real DP loop -----------------------------------------------


class _Buf(_Tensor):
    """The RCCL vote's device buffer (`DPEngineCoreProc._state_buf`)."""

    def copy_(self, other):
        self.values = list(other.values)


def _rccl_vote(waits=True):
    """The engine as `__init__` leaves it with the RCCL vote (its own group on
    the same ranks) and `check_vote_coresidency`'s verdict; the runner's wait
    is an event in the engine's record."""

    def tweak(engine):
        engine._state_group = SimpleNamespace(exchange=engine.dp_group.exchange)
        engine._state_buf = _Buf([0] * 5)
        engine._vote_waits_forward = waits

        def call_func(name, *args, wait_out=False, e=engine):
            assert name == "wait_launched_steps" and wait_out
            e.events.append(("wait", e.tick))
            return True

        engine.runner_mgr = SimpleNamespace(call_func=call_func)

    return tweak


def _waits(engine):
    """The rule, over one engine's record: no RCCL vote while a forward it
    launched may still run, and no wait without a launched forward. Returns
    the rounds that waited."""
    launched, waited = False, []
    for kind, tick in engine.events:
        if kind in ("forward", "dummy"):
            launched = True
        elif kind == "wait":
            assert launched, f"rank {engine.rank}: waited with no forward, round {tick}"
            launched = False
            waited.append(tick)
        elif kind == "state":
            assert (
                not launched
            ), f"rank {engine.rank}: RCCL vote beside the launched forward, round {tick}"
    return waited


def test_only_the_vote_after_busy_to_idle_waits():
    """One vote opens the busy phase (nothing launched yet), the forwards carry
    the vote, and the round after the last forward votes: that one waits for
    it; the idle rounds after it launched nothing."""
    engines, failures = _run(
        [1] * 4,
        lambda r, t: r == 0 and t < 20,
        piggyback=True,
        max_rounds=0,
        tweak=_rccl_vote(),
    )
    assert not failures, failures
    _assert_paired(engines)
    for engine in engines:
        states = [t for kind, t in engine.events if kind == "state"]
        assert 0 in states and not any(1 <= t <= 20 for t in states)
        assert _waits(engine) == [21]


def test_command_and_hold_rounds_wait_for_the_forward_before_them():
    """A utility command read on a voting round mid-busy, and a hold: each
    voting round right after a forward waits, every rank alike."""
    commands = {
        (1, 6): ("_other_command", 6),
        (2, 12): ("_generation_paused", True),
        (2, 15): ("_generation_paused", False),
    }
    engines, failures = _run(
        [1] * 4,
        lambda r, t: t < 24,
        commands,
        piggyback=True,
        max_rounds=0,
        tweak=_rccl_vote(),
    )
    assert not failures, failures
    _assert_paired(engines)
    waited = [_waits(e) for e in engines]
    assert all(w == waited[0] for w in waited)
    # The command round, the hold, and the end of the busy phase at least.
    assert len(waited[0]) >= 3


@pytest.mark.parametrize("seed", range(40))
def test_random_work_commands_and_shutdowns_never_vote_beside_a_forward(seed):
    work, commands, shutdown_at, _ = _random_case(seed)
    engines, failures = _run(
        [1] * 4,
        work,
        commands,
        shutdown_at=shutdown_at,
        piggyback=True,
        max_rounds=0,
        tweak=_rccl_vote(),
    )
    assert not failures, failures
    _assert_paired(engines)
    for engine in engines:
        _waits(engine)


def test_without_the_wait_a_vote_lands_beside_the_forward():
    """The teeth: the same loop with the wait off puts the busy -> idle vote
    beside the forward launched one round earlier, and the rule above sees it."""
    engines, failures = _run(
        [1] * 4,
        lambda r, t: r == 0 and t < 20,
        piggyback=True,
        max_rounds=0,
        tweak=_rccl_vote(waits=False),
    )
    assert not failures, failures
    with pytest.raises(AssertionError, match="beside the launched forward"):
        _waits(engines[0])


def test_a_gloo_vote_never_waits():
    """No RCCL group: the vote is no GPU kernel, so nothing waits even with
    the flag set (the startup check never sets it with gloo)."""

    def gloo(engine):
        _rccl_vote()(engine)
        engine._state_group = None

    engines, failures = _run(
        [1] * 4,
        lambda r, t: r == 0 and t < 20,
        piggyback=True,
        max_rounds=0,
        tweak=gloo,
    )
    assert not failures, failures
    assert not any(kind == "wait" for e in engines for kind, _ in e.events)


# ---- the runner's side ------------------------------------------------------


def test_the_runner_waits_for_an_event_on_its_stream_not_the_device():
    fn = _method(MODEL_RUNNER, "ModelRunner", "wait_launched_steps")
    calls = []

    class Event:
        def record(self, stream=None):
            calls.append(("record", stream))

        def synchronize(self):
            calls.append(("synchronize",))

    def device_sync(*_):
        calls.append(("device sync",))

    scope = {
        "torch": SimpleNamespace(
            cuda=SimpleNamespace(Event=Event, synchronize=device_sync)
        )
    }
    exec(  # noqa: S102 - the repository's own method source.
        compile(ast.Module([fn], []), str(MODEL_RUNNER), "exec"), scope
    )
    # A non-None reply: the engine core waits for one.
    assert scope["wait_launched_steps"](SimpleNamespace()) is True
    # Recorded on the current stream (no stream argument), then waited for.
    assert calls == [("record", None), ("synchronize",)]


def test_the_rpc_the_engine_core_sends_is_a_runner_method():
    sent = {
        n.args[0].value
        for n in ast.walk(
            _method(ENGINE_CORE, "DPEngineCoreProc", "_wait_launched_forward")
        )
        if isinstance(n, ast.Call)
        and getattr(n.func, "attr", None) == "call_func"
        and n.args
        and isinstance(n.args[0], ast.Constant)
    }
    assert sent == {"wait_launched_steps"}
    methods = {
        n.name
        for n in _class(MODEL_RUNNER, "ModelRunner").body
        if isinstance(n, ast.FunctionDef)
    }
    assert sent <= methods


# ---- (3) every bucket's forward runs eagerly before its capture --------------


def test_every_captured_bucket_runs_its_forward_eagerly_first():
    """aiter's megakernel compiles and lines its ranks up (a cross-rank
    barrier) at its first launch for a bound (`MegaKernel.forward` ->
    `_line_up`), which must not be inside a capture. The capture loop's eager
    forward of the same bucket, under the same forward context, is that first
    launch: it comes before the recording in the loop over the buckets."""
    capture = _method(MODEL_RUNNER, "ModelRunner", "capture_cudagraph")
    loops = [
        n
        for n in ast.walk(capture)
        if isinstance(n, ast.For)
        and isinstance(n.target, ast.Name)
        and n.target.id == "bs"
    ]
    assert len(loops) == 1
    loop = loops[0]
    context = _call_lines(loop, "set_forward_context")
    eager = [
        n.lineno
        for n in ast.walk(loop)
        if isinstance(n, ast.Assign)
        and any(getattr(t, "id", None) == "model_output" for t in n.targets)
        and _call_lines(n, "model")
    ]
    record = _call_lines(loop, "record")
    assert context and eager and record
    assert max(context) < min(eager) < min(record)
