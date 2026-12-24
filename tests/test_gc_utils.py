# SPDX-License-Identifier: MIT

"""`gc.freeze()` is what removes the collector's cost; these pin what it costs.

Freezing is the only knob here that changes what the collector *may not touch*,
so the two things worth a test are the two ways it can be wrong: freezing too
much (garbage made permanent, or never handed back) and freezing too little
(the safety net gone, which would make it `gc.disable()` in disguise).

Each case carries the failure shape it guards, because a happy-path assertion
would pass against a `freeze_gc_heap` that did nothing at all.
"""

from __future__ import annotations

import gc
import json
import weakref
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

from atom.utils.gc_utils import (
    SyncWorkerGCController,
    _owner,
    activate_worker_gc,
    arm_reclaim_watch,
    freeze_gc_heap,
    gc_census,
    gc_paused,
    reclaim_watch,
    tune_gc,
    unfreeze_gc_heap,
    worker_gc_on_idle,
    worker_gc_on_step,
    worker_gc_steps_paused,
)


class _Cycle:
    """A reference cycle: unreachable by refcount, only the collector frees it."""

    def __init__(self):
        self.self_ref = self


@pytest.fixture(autouse=True)
def _leave_gc_as_found():
    """Every test here mutates interpreter-global state.

    Thresholds and the reclaim watch are restored too: they are process-wide,
    and a test that left them raised would silently change how often the
    collector runs for every test after it in the same process.
    """
    from atom.utils import gc_utils

    was_enabled = gc.isenabled()
    thresholds = gc.get_threshold()
    baseline, warned = gc_utils._reclaim_baseline, gc_utils._reclaim_warned
    gc_utils._worker_gc_controller = SyncWorkerGCController()
    yield
    unfreeze_gc_heap()
    gc_utils._worker_gc_controller = SyncWorkerGCController()
    gc.collect()
    gc.set_threshold(*thresholds)
    gc_utils._reclaim_baseline, gc_utils._reclaim_warned = baseline, warned
    if was_enabled:
        gc.enable()


@pytest.mark.parametrize("enabled", [True, False])
def test_a_pause_leaves_the_collector_as_it_found_it(enabled):
    """A recorder pauses inside `ModelRunner`'s pause: turning the collector on
    there would leave the rest of that capture unguarded."""
    (gc.enable if enabled else gc.disable)()
    with gc_paused():
        assert not gc.isenabled()
    assert gc.isenabled() is enabled
    with pytest.raises(RuntimeError), gc_paused():
        raise RuntimeError
    assert gc.isenabled() is enabled


def test_freezing_takes_the_live_heap_out_of_the_collectors_reach():
    live = [object() for _ in range(64)]
    gc.collect()
    before = gc.get_freeze_count()

    freeze_gc_heap("test")

    assert gc.get_freeze_count() > before, "nothing was frozen"
    # Control: what the frozen set is for. `gc.get_objects()` reports only what
    # a collection would still walk, so the drop is the cost that goes away.
    assert len(gc.get_objects()) < len(live), (
        "the live heap is still visible to the collector, so freezing bought " "nothing"
    )


def test_new_objects_are_still_collected_after_a_freeze():
    """This is what separates freezing from `gc.disable()`.

    Freezing forfeits only what was alive at that instant. A cycle created by
    later code -- a code path added next year -- must still be reclaimed, or
    this becomes an unbounded leak instead of a bounded one.
    """
    freeze_gc_heap("test")

    # `gc.collect()` runs even when the collector is disabled, so calling it
    # proves only that the object is not frozen -- it would pass just as well
    # against a `freeze_gc_heap` that also called `gc.disable()`. What has to
    # be shown is that a collection still fires *on its own*.
    assert gc.isenabled(), "freezing disabled the collector"

    fired: list[int] = []
    gc.callbacks.append(
        lambda phase, info: fired.append(1) if phase == "stop" else None
    )
    try:
        threshold = gc.get_threshold()[0]
        for _ in range(threshold * 4):
            _Cycle()  # dropped immediately; only the collector can free it
            if fired:
                break
    finally:
        gc.callbacks.pop()

    assert fired, (
        "no automatic collection ran after the freeze -- the safety net for "
        "cycles written by later code is gone, which makes this gc.disable()"
    )


def test_garbage_alive_at_freeze_time_is_not_made_permanent():
    """`gc.freeze()` moves every generation across exactly as it finds it, so
    freezing without collecting first would make current garbage permanently
    unreclaimable. `freeze_gc_heap` collects all three generations first."""
    _Cycle()  # garbage right now, but no collection has run to notice
    freeze_gc_heap("test")

    unfreeze_gc_heap()
    # Nothing left for a collection to find: the freeze helper already took it.
    assert gc.collect() == 0, "a cycle was carried into the permanent generation"


def test_unfreezing_makes_the_startup_heap_reclaimable_again():
    """Required on engine shutdown. Without it an engine torn down inside a
    live interpreter leaves its weights unreachable *and* uncollectable, which
    presents as a GPU memory leak rather than as anything about GC."""
    doomed = _Cycle()
    gc.collect()  # promote it, so it is part of the heap being frozen
    freeze_gc_heap("test")
    del doomed

    # Control: frozen, it is beyond the collector's reach.
    assert gc.collect() == 0, "the frozen object was collected; nothing to prove"

    unfreeze_gc_heap()
    assert gc.get_freeze_count() == 0
    assert gc.collect() > 0, "unfreezing did not hand the object back"


def test_freezing_twice_is_additive_and_harmless():
    """The disaggregated decode path freezes a second time, once its block pool
    exists -- it is built later in `DecodeEngineCore.__init__`, after the base
    freeze has already run."""
    freeze_gc_heap("first")
    later = [object() for _ in range(64)]
    assert any(o is later for o in gc.get_objects())
    freeze_gc_heap("second")

    # Not `get_freeze_count() > first`: any frozen object that dies in between (a
    # pytest-xdist worker's other thread frees some) shrinks the count. A frozen
    # object is outside every generation `gc.get_objects()` lists.
    assert not any(
        o is later for o in gc.get_objects()
    ), "the second freeze caught nothing"
    assert len(later) == 64  # and did not disturb what it froze


def test_the_frozen_count_cannot_be_mirrored_so_nothing_scrape_side_reads_it():
    """`gc.get_freeze_count()` is too slow for a scrape -- `_gc_metrics` has
    the measurement -- and caching it here, the obvious answer, is wrong: the
    count is not a function of this module's calls, which is what the middle of
    this test shows. Hence no `atom:gc_frozen_objects` gauge to keep in step.
    """
    freeze_gc_heap("test")
    unfreeze_gc_heap()
    assert gc.get_freeze_count() == 0

    gc.collect()  # touches nothing this module owns

    assert gc.get_freeze_count() > 0, (
        "CPython no longer repopulates the permanent generation on its own -- "
        "a mirror maintained at freeze/unfreeze would now be safe, and this "
        "test is the reason there isn't one"
    )


def test_every_serving_frontend_applies_the_gc_policy():
    """The axis, not one instance of it.

    This coverage has gone stale twice already: #1980 reached the API server
    but not the disaggregated EngineCores, whose `run_engine` does not call the
    base one; and the first version of this change reached those but not
    atomesh, which builds its own engine and never runs the FastAPI lifespan.
    Both misses are silent -- the process simply keeps its 200ms pauses.

    So the rule is checked rather than the instances: a process that builds an
    engine and then serves has to apply the policy.
    """
    import ast
    import pathlib

    root = pathlib.Path(__file__).resolve().parent.parent / "atom"
    frontends = sorted(
        p
        for p in root.rglob("*.py")
        # `examples/` are batch scripts: they exit, they do not serve.
        if ".create_engine(" in p.read_text() and "examples/" not in p.as_posix()
    )
    assert frontends, "no engine frontend found; this test has stopped checking"
    missing = [
        p.relative_to(root).as_posix()
        for p in frontends
        # The call, not the import: an unused import passes for the name.
        if "freeze_gc_heap(" not in p.read_text()
    ]
    assert not missing, (
        f"these build an engine and serve, but never apply the GC policy: "
        f"{missing}. Add tune_gc/maybe_attach_gc_debug_callback/freeze_gc_heap "
        f"once startup is done, as atom/entrypoints/openai/api_server.py does."
    )
    bad = [
        f"{p.relative_to(root).as_posix()}:{fn}"
        for p in frontends
        for n in ast.walk(ast.parse(p.read_text(encoding="utf-8")))
        if isinstance(n, ast.Call)
        and (
            (fn := ast.unparse(n.func)) in ("activate_worker_gc", "gc.disable")
            or fn.endswith(".activate_worker_gc")
        )
    ]
    assert not bad, f"serving frontends must retain automatic GC: {bad}"


def test_a_process_has_exactly_one_name():
    """`ps`, the freeze line and the debug callback all take a name, and they
    have to be the same string: under dp>1 a name that omits the dp rank makes
    every rank's logs identical, which is the case worth telling apart."""
    from types import SimpleNamespace as NS

    from atom.utils import engine_process_name, worker_process_name

    def cfg(pp=1, dp=1, pp_rank=0, dp_rank=0):
        return NS(
            pipeline_parallel_size=pp,
            parallel_config=NS(
                pipeline_parallel_rank=pp_rank,
                data_parallel_size=dp,
                data_parallel_rank=dp_rank,
            ),
        )

    assert engine_process_name(cfg()) == "EngineCore"
    assert engine_process_name(cfg(dp=4, dp_rank=2)) == "EngineCore_DP2"
    assert engine_process_name(cfg(pp=2, pp_rank=1)) == "EngineCore_PP1"

    assert worker_process_name(cfg(), 3) == "TP3"
    assert worker_process_name(cfg(dp=4, dp_rank=2), 3) == "DP2TP3"
    # A worker can be built without a config; naming must not be what fails.
    assert worker_process_name(None, 3) == "TP3"

    # Control: dp ranks must not collide, which is what a rank-blind name does.
    names = {worker_process_name(cfg(dp=4, dp_rank=r), 0) for r in range(4)}
    assert len(names) == 4, f"dp ranks share a name: {names}"


def test_the_worker_rpc_returns_something():
    """`AsyncIOProc.busy_loop` replies only `if out is not None`, so an RPC
    target that returns None hangs its `wait_out=True` caller forever. The
    EngineCore freezes its workers through exactly such a call, and a server
    started with the first version of it never reached "ready".

    Read from source rather than imported: `model_runner` pulls in aiter, which
    the non-GPU CI runner does not have, and a contract about what the code
    says needs no runtime anyway.
    """
    import ast
    import pathlib

    src = (
        pathlib.Path(__file__).resolve().parent.parent
        / "atom"
        / "model_engine"
        / "model_runner.py"
    ).read_text()
    fn = next(
        (
            node
            for cls in ast.parse(src).body
            if isinstance(cls, ast.ClassDef) and cls.name == "ModelRunner"
            for node in cls.body
            if isinstance(node, ast.FunctionDef) and node.name == "freeze_gc_heap"
        ),
        None,
    )
    assert fn is not None, "ModelRunner.freeze_gc_heap is gone; who freezes workers?"
    assert any(
        isinstance(n, ast.Return) and n.value is not None for n in ast.walk(fn)
    ), (
        "ModelRunner.freeze_gc_heap returns None, which deadlocks the "
        "EngineCore's call_func(..., wait_out=True)"
    )


def test_the_env_gate_turns_it_off(monkeypatch):
    from atom.utils import envs

    monkeypatch.setattr(envs, "ATOM_GC_FREEZE", False)
    gc.collect()
    before = gc.get_freeze_count()
    freeze_gc_heap("test")
    assert gc.get_freeze_count() == before


class _Counted:
    """A type distinctive enough that the census cannot find it by accident."""


class _HostileDict(dict):
    """A dict subclass whose iteration raises, standing in for any mapping
    that computes its keys. The census walks whatever the process allocated,
    so it meets these; it must not run their code to describe them."""

    def __iter__(self):
        raise AssertionError("the census iterated a subclass it should skip")


def test_the_census_counts_by_type():
    """The whole point is naming the type that dominates, so a census that
    reported only totals -- which the generation sizes already give -- would
    pass a shape-only assertion."""
    held = [_Counted() for _ in range(37)]
    gc.collect()  # promote to gen 2, which is what the census reads

    # Untruncated: `top` is a display bound, and in a full test run this
    # process holds thousands of distinct types, so a ranked slice drops a
    # 37-instance one and the assertion below fails for a reason that has
    # nothing to do with counting.
    counts = {r["type"]: r["count"] for r in gc_census(top=10**6)["by_type"]}

    assert counts.get("_Counted", 0) >= 37
    assert len(held) == 37


def test_the_census_never_reads_what_a_container_holds():
    """The tracked dicts on this process are overwhelmingly parsed request
    state -- tool schemas, metadata maps, `extra_body` -- whose keys the client
    chose. An earlier version fingerprinted containers by their contents, which
    put those keys in the body of an endpoint that has no authentication and no
    rate limit, so one tenant could read another's.

    `_HostileDict` is the enforcement rather than the illustration: it raises
    if anything iterates it, so reintroducing the fingerprint fails here
    instead of in production.
    """
    client_supplied = "acme_internal_tool_id"
    held = [{client_supplied: i, "payload": [i]} for i in range(400)]
    hostile = [_HostileDict(a=1) for _ in range(4)]
    gc.collect()

    census = gc_census(top=10**6)  # must not raise

    # Serialised, because the endpoint returns it as JSON: the key must not
    # reach the client through any field, not merely through the one removed.
    assert client_supplied not in json.dumps(census)
    assert len(held) == 400 and len(hostile) == 4


@pytest.mark.parametrize("top", [0, -1, -100])
def test_a_nonsensical_row_bound_does_not_silently_shorten_the_answer(top):
    """Slicing is the trap: `[:0]` returns nothing and `[:-1]` drops the
    smallest row, and both read as a complete census rather than as a bad
    argument. The bound is caller-controlled -- it is a query parameter."""
    held = [_Counted() for _ in range(37)]
    gc.collect()

    rows = gc_census(top=top)["by_type"]

    assert len(rows) == 1, "a clamped bound must still return the ranking's head"
    assert len(held) == 37


def test_a_negative_type_bound_yields_no_types_rather_than_almost_all():
    """`[:-3]` is "all but the last three", which is not what anyone typing a
    negative number meant, and the row still looks well formed."""
    census = gc_census(top=5, types_per_owner=-3)

    assert all(row["types"] == [] for row in census["by_owner"])


def test_no_env_means_no_process_touches_its_thresholds(monkeypatch):
    """There is no per-process default. Raising these does not make a pass
    cheaper, only rarer, so the same scan lands in fewer and longer pauses --
    a trade nothing here has measured, and one the API server and a worker
    would not make on the same terms anyway."""
    from atom.utils import envs

    monkeypatch.setattr(envs, "ATOM_GC_THRESHOLD", "")
    gc.set_threshold(700, 10, 10)

    tune_gc()

    assert gc.get_threshold() == (700, 10, 10)


def test_the_env_sets_the_thresholds(monkeypatch):
    """The one way to change them, and it has to work without a redeploy."""
    from atom.utils import envs

    monkeypatch.setattr(envs, "ATOM_GC_THRESHOLD", "123,4,5")
    gc.set_threshold(700, 10, 10)

    tune_gc()

    assert gc.get_threshold() == (123, 4, 5)


@pytest.mark.parametrize(
    "value",
    [
        "20000,fifty,50",  # not a number
        "20000,50,50,50",  # one too many -- set_threshold raises on this
        "999",  # one too few -- set_threshold would half-apply it
        ",,",
        "  ",
        # Out of range. CPython accepts each of these and stores it: `0,...`
        # turns automatic collection off, and negatives are nonsense.
        "0,0,0",
        "0,10,10",
        "-1,10,10",
        "700,-1,10",
        # Past C long. `set_threshold` raises OverflowError here, which is an
        # ArithmeticError -- so a guard catching only ValueError and TypeError
        # lets through the one exception this call actually produces.
        "70000000000000000000,10,10",
        "9223372036854775808,10,10",
        # The same overflow further along the tuple, which is a different bug:
        # `set_threshold` converts and stores one argument at a time, so these
        # raise only after the earlier values are live. Measured on 3.12.3,
        # they left (1, 10, 10) and (100000, 50, 10) behind -- the first
        # collecting on nearly every allocation -- while the log said the value
        # had been ignored. Overflowing only `t0` cannot catch this: nothing is
        # written before it fails.
        "1,9223372036854775808,10",
        "100000,50,9223372036854775808",
        "700,50,70000000000000000000",
    ],
)
def test_a_malformed_env_leaves_the_thresholds_alone(monkeypatch, value):
    """A typo is a mistake to surface. Running on half-parsed numbers would
    present as an unexplained performance change, not as a typo -- and running
    on none at all is worse: `tune_gc` is called unguarded in four processes,
    and in a worker a raise lands between "load model runner success" and
    "ready", where `wait_server_ready.sh` reports nothing."""
    from atom.utils import envs

    monkeypatch.setattr(envs, "ATOM_GC_THRESHOLD", value)
    gc.set_threshold(700, 10, 10)

    tune_gc()

    assert gc.get_threshold() == (700, 10, 10)


@pytest.mark.parametrize("value", ["700,0,0", "1,1,1", "100000,50,50"])
def test_an_aggressive_setting_is_the_operators_call(monkeypatch, value):
    """The negative control for the range check, and the reason it is not
    `all(x >= 1)`. Only `t0` gates collection; `t1` and `t2` are ratios, where
    zero means gen-1 and gen-2 run on *every* gen-0 pass. That is expensive
    here -- gen 2 was measured at 979 ms in a worker -- but it is a coherent
    thing to ask a tuning knob for, and refusing it needs a reason this has."""
    from atom.utils import envs

    monkeypatch.setattr(envs, "ATOM_GC_THRESHOLD", value)
    gc.set_threshold(700, 10, 10)

    tune_gc()

    assert gc.get_threshold() == tuple(int(x) for x in value.split(","))


def test_the_watch_is_quiet_while_nothing_is_reclaimed():
    """The expected steady state for this process, and what says that spacing
    its collections out would be free."""
    gc.collect()
    arm_reclaim_watch()

    assert reclaim_watch("test") == 0


def test_the_watch_notices_a_cycle_being_reclaimed():
    """The positive control. Without it the test above passes against a watch
    that returns zero unconditionally -- which is exactly what a watch whose
    baseline was armed at the wrong moment would do."""
    gc.collect()
    arm_reclaim_watch()
    _Cycle()  # unreachable by refcount; only the collector frees it
    gc.collect()

    assert reclaim_watch("test") > 0


def test_the_watch_warns_once():
    """At four thousand streams a per-check line would bury the log. The
    counter in /metrics is the continuous signal; the warning only has to make
    someone look at it."""
    gc.collect()
    arm_reclaim_watch()
    _Cycle()
    gc.collect()

    first = reclaim_watch("test")
    from atom.utils import gc_utils

    warned_after_first = gc_utils._reclaim_warned
    second = reclaim_watch("test")

    assert first > 0 and second > 0  # still reports, just does not re-warn
    assert warned_after_first is True


def test_an_unarmed_watch_reports_nothing_rather_than_guessing():
    """Before the baseline exists the counters carry startup's own collections
    -- 18,826 objects in one measured run -- and reporting those would fire the
    warning on every process at boot."""
    from atom.utils import gc_utils

    gc_utils._reclaim_baseline = None

    assert reclaim_watch("test") == 0


def _fn_from(path: str):
    """A function whose code claims to come from `path`, to test attribution
    without importing the library it names."""
    import types

    return types.FunctionType(compile("x = 1", path, "exec"), {})


def test_objects_are_attributed_to_the_library_that_built_them():
    """The type table says "22.8 coroutines per stream"; the question it does
    not answer is whose they are, which is the one that decides whether the
    count can be reduced at all."""
    assert _owner(_fn_from("/x/site-packages/fastapi/routing.py")) == "fastapi"
    assert _owner(_fn_from("/x/site-packages/starlette/responses.py")) == "starlette"
    assert _owner(_fn_from("/app/ATOM/atom/entrypoints/openai/api_server.py")) == "atom"
    # Longest-match ordering: a starlette path must not fall into a shorter one.
    assert _owner(_fn_from("/x/site-packages/uvicorn/protocols/http/h11_impl.py")) == (
        "uvicorn"
    )
    # Instances are attributed by their class's module, not by any code object.
    assert _owner(gc.callbacks) == "unattributable"  # a plain list
    assert _owner(_Counted()).startswith(("module:", "stdlib"))


def test_a_module_prefix_does_not_swallow_a_longer_name():
    """`atom` must not claim `atomic_whatever`. Matching on the root package
    and not `startswith` is the difference, and nothing in this repo's own
    imports would have shown it."""

    class _Impostor:
        pass

    _Impostor.__module__ = "atomicwrites.core"

    assert _owner(_Impostor()) == "module:atomicwrites"


def test_a_container_is_reported_as_unattributable_rather_than_guessed():
    """A tuple of two cells belongs to whoever built the closure, and that is
    not recoverable from the tuple. Guessing would make the breakdown read as
    precision it does not have."""
    for obj in ({}, [], (), set(), frozenset()):
        assert _owner(obj) == "unattributable"


def test_attribution_does_not_touch_the_object_it_attributes():
    """`getattr(obj, "__code__", None)` looks harmless and is not: it runs the
    object's `__getattr__` and its descriptors, so a census would execute the
    code it is measuring. A torch module's deprecation shim firing a warning
    from inside this probe is how it was found, so the guard is a dispatch on
    `type(obj)` and this pins it."""
    touched = []

    class _Watched:
        def __getattr__(self, name):
            touched.append(name)
            raise AttributeError(name)

    who = _owner(_Watched())

    assert touched == [], f"attribution read {touched} off the object"
    assert who != "error"


def test_one_hostile_object_does_not_take_down_the_census():
    """Whatever the process allocated ends up here, including objects whose
    class attributes raise. It is the diagnostic path; it must not be the
    reason a debug call fails."""

    class _Meta(type):
        @property
        def __module__(cls):
            raise RuntimeError("nope")

    class _Hostile(metaclass=_Meta):
        pass

    assert _owner(_Hostile()) == "error"


def test_the_owner_breakdown_accounts_for_every_object():
    """Sums to the generation size. A breakdown that silently dropped a third
    of the set would still look like a clean answer, and the whole point of it
    is deciding what fraction is reducible."""
    held = [_Counted() for _ in range(50)]
    gc.collect()

    census = gc_census(top=5, types_per_owner=1)
    total = sum(row["count"] for row in census["by_owner"])

    assert total == census["generations"]["2"]
    assert len(held) == 50


def test_the_free_counters_ride_along():
    """`collected` is the number that says whether raising thresholds defers
    real work, and it costs nothing -- a caller that walked every object to
    learn it would be paying a second time."""
    census = gc_census(top=1)

    assert len(census["stats"]) == 3
    assert all("collected" in s for s in census["stats"])
    assert set(census["generations"]) == {"0", "1", "2"}
    assert len(census["thresholds"]) == 3


def _dead_cycle(promote_gen: int | None = None):
    c = _Cycle()
    if promote_gen is not None:
        gc.collect(promote_gen)
    return weakref.ref(c)


def test_sync_worker_gc_lifecycle_pause_and_reset(monkeypatch, caplog):
    from atom.utils import gc_utils

    monkeypatch.delenv("ATOM_DISABLE_WORKER_GC", raising=False)
    monkeypatch.setenv("ATOM_GC_FREEZE", "1")
    with caplog.at_level("WARNING", logger="atom"):
        assert not activate_worker_gc("off_unfrozen") and not caplog.records
    freeze_gc_heap("off")
    assert not activate_worker_gc("off") and gc.isenabled()
    gc.disable()
    unfreeze_gc_heap()
    assert not gc.isenabled()
    gc.enable()
    monkeypatch.setenv("ATOM_GC_FREEZE", "0")
    monkeypatch.setenv("ATOM_DISABLE_WORKER_GC", "1")
    with caplog.at_level("WARNING", logger="atom"):
        assert freeze_gc_heap("nofreeze") == 0 and not activate_worker_gc("nofreeze")
    assert "ATOM_DISABLE_WORKER_GC=1 ignored" in caplog.text
    ctrl = gc_utils._worker_gc_controller
    assert not ctrl._active and gc.isenabled()
    monkeypatch.setenv("ATOM_GC_FREEZE", "1")
    assert not activate_worker_gc("unfrozen") and gc.isenabled()

    monkeypatch.setenv("ATOM_GC_SYNC_INTERVAL_STEPS", "2")
    monkeypatch.setenv("ATOM_GC_IDLE_INTERVAL_S", "5.0")
    assert freeze_gc_heap("w") > 0 and gc.isenabled()
    with gc_paused():
        assert activate_worker_gc("w") is True
    assert ctrl._active and not gc.isenabled()
    assert (ctrl.sync_interval_steps, ctrl.idle_interval_s) == (2, 5.0)
    assert (ctrl.idle_min_gen0_count, ctrl.gen1_every, ctrl.gen2_every) == (256, 10, 50)
    assert worker_gc_on_step() == 0 and ctrl._step_count == 1
    with worker_gc_steps_paused():
        with worker_gc_steps_paused():
            assert worker_gc_on_step() == 0
        assert worker_gc_on_step() == 0 and ctrl._step_count == 1
    with pytest.raises(RuntimeError), worker_gc_steps_paused():
        assert worker_gc_on_step() == 0
        raise RuntimeError
    step_r = _dead_cycle()
    assert worker_gc_on_step() > 0 and step_r() is None
    assert (ctrl._step_count, ctrl._periodic_sweeps) == (2, 1)
    assert worker_gc_on_idle(ctrl._last_idle_mono + 1.0) == 0
    last_mono = ctrl._last_idle_mono
    gc.enable()
    assert activate_worker_gc("w") is True and not gc.isenabled()
    assert (ctrl._step_count, ctrl._last_idle_mono) == (2, last_mono)
    cyc_r = [_dead_cycle() for _ in range(300)]
    assert worker_gc_on_idle(ctrl._last_idle_mono + 10.0) > 0
    assert all(x() is None for x in cyc_r)
    unfreeze_gc_heap()
    assert not ctrl._active and gc.isenabled()
    state = (ctrl._step_count, ctrl._periodic_sweeps, ctrl._idle_sweeps)
    assert state == (0, 0, 0) and ctrl._last_idle_mono == 0.0
    monkeypatch.setenv("ATOM_GC_FREEZE", "0")
    assert freeze_gc_heap("reinit") == 0 and not activate_worker_gc("reinit")


def test_sync_worker_gc_periodic_and_idle_sweeps():
    kw = {"sync_interval_steps": 4, "idle_interval_s": 60.0, "gen1_every": 2}
    ctrl = SyncWorkerGCController(**kw, gen2_every=4, idle_min_gen0_count=64)
    bad_init = (
        ("sync_interval_steps", 0),
        ("idle_interval_s", -0.5),
        ("idle_min_gen0_count", -1),
        ("gen1_every", 0),
        ("gen2_every", 0),
    )
    for k, v in bad_init:
        with pytest.raises(ValueError, match=k):
            SyncWorkerGCController(**{k: v})
    with pytest.raises(ValueError, match="sync_interval_steps"):
        ctrl.activate("bad", sync_interval_steps=0)
    for bad_s in (-0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="idle_interval_s"):
            ctrl.activate("bad", sync_interval_steps=99, idle_interval_s=bad_s)
    assert ctrl.sync_interval_steps == 4 and gc.isenabled()
    pre_r = [_dead_cycle() for _ in range(80)]
    assert ctrl.on_step() == 0 and ctrl.on_idle(99.0) == 0 and pre_r[0]() is not None
    assert ctrl.activate("dp0") is None and ctrl._active and not gc.isenabled()
    g2_r = _dead_cycle(2)
    g1_r = _dead_cycle(0)
    g0_r = _dead_cycle()
    assert [ctrl.on_step() for _ in range(3)] == [0, 0, 0] and g0_r() is not None
    assert ctrl.on_step() > 0 and g0_r() is None and g1_r() is not None
    assert [ctrl.on_step() for _ in range(3)] == [0, 0, 0]
    assert ctrl.on_step() > 0 and g1_r() is None and g2_r() is not None
    for _ in range(7):
        ctrl.on_step()
    assert g2_r() is not None
    assert ctrl.on_step() > 0 and g2_r() is None and ctrl._periodic_sweeps == 4

    ctrl.activate("off", idle_interval_s=0.0)
    cr = [_dead_cycle() for _ in range(80)]
    assert ctrl.on_idle(ctrl._last_idle_mono + 100.0) == 0 and cr[0]() is not None
    ctrl.activate("idle", idle_interval_s=5.0)
    gc.collect(2)
    t0 = ctrl._last_idle_mono
    assert ctrl.on_idle(t0 + 2.0) == 0 and ctrl.on_idle(t0 + 6.0) == 0
    br = [_dead_cycle() for _ in range(80)]
    assert ctrl.on_idle(t0 + 8.0) == 0 and ctrl._idle_sweeps == 0
    assert ctrl.on_idle(t0 + 12.0) > 0 and all(x() is None for x in br)
    assert gc.get_count()[1] == 1
    i2_keep = _dead_cycle(2)
    i1_r = _dead_cycle(0)
    assert ctrl.on_idle(t0 + 18.0) > 0 and i1_r() is None and i2_keep() is not None
    assert ctrl.on_idle(t0 + 24.0) == 0 and i2_keep() is not None
    assert ctrl._idle_sweeps == 3
    i2_no_c2 = _dead_cycle(2)
    g0_4 = [_dead_cycle() for _ in range(80)]
    assert ctrl.on_idle(t0 + 30.0) > 0 and all(x() is None for x in g0_4)
    assert i2_no_c2() is not None and ctrl._idle_sweeps == 4
    for dt in (36.0, 42.0, 48.0):
        ctrl.on_idle(t0 + dt)
        assert i2_no_c2() is not None
    assert ctrl.on_idle(t0 + 54.0) > 0 and i2_no_c2() is None
    assert ctrl._idle_sweeps == 8


def test_sync_worker_gc_engine_and_runner_wiring(monkeypatch):
    def noop(*_a, **_k):
        return None

    def stub(names="", nones="", **kw):
        d = {**dict.fromkeys(names.split(), noop), **dict.fromkeys(nones.split(), None)}
        return SimpleNamespace(**d, **kw)

    def patch(obj, **kw):
        for k, v in kw.items():
            monkeypatch.setattr(obj, k, v)

    with atom_without_aiter() as load:
        mods = ("engine_core", "pp_engine_core", "model_runner")
        ec, pp, mr = (load(f"atom.model_engine.{m}") for m in mods)
        ev: list[tuple] = []
        patch(ec, freeze_gc_heap=lambda n: ev.append(("f", n)))
        patch(ec, activate_worker_gc=lambda n: ev.append(("a", n)))
        rm = stub(call_func=lambda f, wait_out=False: ev.append(("r", f, wait_out)))
        ec.EngineCore._freeze_after_startup(stub(_process_name="EC0", runner_mgr=rm))
        assert ev == [("f", "EC0"), ("a", "EC0"), ("r", "freeze_gc_heap", True)]

        ev.clear()
        patch(pp, worker_gc_on_step=lambda: ev.append(("s",)) or 0)
        patch(pp, worker_gc_on_idle=lambda t: ev.append(("i", t)))
        patch(pp.time, monotonic=lambda: 9.0, sleep=noop)
        patch(pp.tracing, record_forward=noop)
        b_pp = stub("", "connector_meta_output", req_ids=[1], produces_output=lambda: 1)
        sched_seq = iter([None, (b_pp, []), (b_pp, []), None])
        in_flight, retire = [], iter([0, 0, 1, 1]).__next__
        h_ns = (
            "_report_held_kv_work _advance_idle_kv_transfer _wait_for_input "
            "_poll_kv_transfer_progress _poll_dynamic_chunking_calibration "
            "_drain_kv_work_at_exit"
        )
        s_ns = (
            "heartbeat_throughput publish_kv_events shutdown_kv_events "
            "close_kv_connector mark_pp_inflight take_rejected"
        )
        sched = stub(s_ns, "kv_connector", metrics=stub("record_forward"))
        sched.schedule = lambda: next(sched_seq)
        sched.is_finished = iter([False, False, True]).__next__
        uh = stub("process_queue push_metrics")
        head = stub(h_ns, "utility_queue", utility_handler=uh, scheduler=sched)
        head.__dict__.update(_in_flight=in_flight, pp_max_inflight=2)
        head.__dict__.update(kv_transfer_enabled=False, _stages_push_load_terminals=0)
        head.has_pending_kv_work = lambda: False
        head._run_then_publish_kv_events = lambda fn: fn()
        head.runner_mgr, head.pp_transport = stub("call_func"), stub("send_metadata")
        head.pull_and_process_input_queue = iter([False] * 6 + [True]).__next__
        head._is_engine_held = iter([True] + [False] * 5).__next__
        head._collect_pp_completions = lambda _m: [
            in_flight.pop(0) for _ in range(retire())
        ]
        head._pp_head_step = pp.PPEngineCoreProc._pp_head_step.__get__(head)
        pp.PPEngineCoreProc._head_busy_loop(head)
        assert ev == [("i", 9.0), ("i", 9.0), ("s",), ("s",), ("i", 9.0)]

        ev.clear()
        patch(pp.time, monotonic=lambda: 7.0)
        rx = iter([None, stub("produces_output", pp_completion_ack=False, req_ids=[1])])
        ds_ns = "_report_held_kv_work _poll_and_send_kv_status push_metrics"
        ds = stub(ds_ns, "utility_queue", utility_handler=uh, is_last=False)
        ds.scheduler = stub("close_kv_connector", "kv_connector")
        ds.kv_transfer_enabled, ds._report_last_stage = False, lambda u: u.clear()
        ds.pull_and_process_input_queue = iter([False, False, False, True]).__next__
        ds._is_engine_held = iter([True, False, False]).__next__
        ds.pp_transport = stub(recv_metadata=lambda **_k: next(rx))
        ds.runner_mgr = stub(call_func=lambda *_a, **_k: "ok")
        pp.PPEngineCoreProc._downstream_busy_loop(ds)
        assert ev == [("i", 7.0), ("i", 7.0), ("s",)]

        ev.clear()
        n1 = "get_kvconnector destroy_dist_env reset_forward_context"
        noops = f"{n1} prepare_token_constraints"
        patch(mr, **dict.fromkeys(noops.split(), noop))
        patch(mr, freeze_gc_heap=lambda n: ev.append(("f", n)) or 42)
        patch(mr, activate_worker_gc=lambda n: ev.append(("a", n)))
        patch(mr, unfreeze_gc_heap=lambda: ev.append(("u",)))
        patch(mr, worker_gc_on_step=lambda: ev.append(("s",)) or 0)
        patch(mr, get_pp_group=lambda: stub(world_size=1, is_last_rank=True))
        patch(mr, get_forward_context=lambda: stub("", "spec_decode_metadata"))
        cur_s = stub("wait_event synchronize")
        patch(mr.torch.cuda, empty_cache=noop, current_stream=lambda: cur_s)
        patch(mr.torch.cuda, stream=lambda _s: nullcontext())
        r = mr.RapidServeModelRunner.__new__(mr.RapidServeModelRunner)
        r_ns = (
            "_advance_forward_vars _gate_staging_reuse _mark_staging_h2d_enqueued "
            "_settle_target_pcp_split _finish_pp_aux _kv_after_forward "
            "_run_post_forward_state_stores _record_forward_vars_event "
            "_record_kv_cache_ready"
        )
        r_nones = (
            "profiler structured_compile_executor attn_metadata_builder "
            "eplb_manager _prefill_streams"
        )
        pcfg = stub(pipeline_parallel_rank=0, data_parallel_size=1)
        pcfg.data_parallel_rank = 0
        cfg = stub(pipeline_parallel_size=1, enable_expert_parallel=False)
        cfg.parallel_config = pcfg
        r.__dict__.update(dict.fromkeys(r_ns.split(), noop), rank=0, config=cfg)
        r.__dict__.update(dict.fromkeys(r_nones.split(), None), still_running=True)
        r.__dict__.update(vision_embeddings={}, spec_status_deferred=False)
        r._dp_draft_lockstep_active = lambda: False
        r.postprocess = lambda *_, **__: "out"
        z1, z48 = torch.zeros(1, dtype=torch.int64), torch.zeros((1, 8))
        r.prepare_model = lambda _b: (z1, torch.zeros(1), None, None, True, False)
        r.run_model = lambda _i, _b: torch.zeros((1, 4))
        r.compute_logits, r.run_lm_head = (lambda _h: z48), (lambda *_: (None, z48))
        r.sampler = lambda *_, **__: torch.tensor([3], dtype=torch.int32)
        r._decode_streams = {1.0: stub("wait_event")}
        r._done_event = r._model_fwd_event = stub("record")
        assert mr.ModelRunner.freeze_gc_heap(r) == 42
        assert ev == [("f", "TP0"), ("a", "TP0")]
        ev.clear()
        b_kw = {"flush_prev": False, "is_dummy_run": False}
        b_out = stub("", "required_channel state_maintenance_ops", **b_kw)
        b_out.__dict__.update(produces_output=lambda: True, temperatures=[0.0])
        b_out.cu_stream_fraction = 1.0
        b_mid = stub("", "state_maintenance_ops", req_ids=[1], **b_kw)
        b_mid.produces_output = lambda: False
        assert mr.ModelRunner.forward(r, b_out) == "out"
        mr.ModelRunner.forward(r, b_mid)
        assert r.forward(b_out) == "out" and r.prefill_forward(b_out) == [3]
        r.exit()
        assert ev == [("s",), ("s",), ("s",), ("s",), ("u",)]
