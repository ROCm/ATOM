# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Garbage-collector policy for the serving processes.

CPython's gen-2 pass is stop-the-world and traverses every tracked container,
so its cost tracks the live heap -- which here is almost all startup state
(model, compiled graph, tokenizer, KV block pool) that is never garbage.
Measured on DeepSeek-V4-Flash-DSpark tp1: 268 ms in the EngineCore, 979 ms in a
ModelRunner worker, 265 ms in the API server, each reclaiming 0 objects.

That is the argument for freezing rather than tuning thresholds: freezing
removes the static startup heap from every scan. The API server hot loop was
measured acyclic (so reference counting takes it), whereas worker subsystems
still build runtime cycles and rely on either automatic GC or bounded
step/idle sweeps under `ATOM_DISABLE_WORKER_GC=1`.
"""

import gc
import logging
import math
import time
import types
from collections.abc import Iterator
from contextlib import contextmanager

logger = logging.getLogger("atom")


def tune_gc() -> None:
    """Raise this interpreter's collection thresholds from `ATOM_GC_THRESHOLD`.

    Per-interpreter, so every process that serves calls it for itself -- an
    enumeration here has gone stale twice, so the rule is the documentation and
    `tests/test_gc_utils.py` is what checks it.

    No default: raising these spaces passes out without making one cheaper, so
    the same total scan lands in fewer, longer stop-the-world pauses -- a trade
    against tail latency that nothing here has measured. `freeze_gc_heap` is
    the lever that removes work rather than rescheduling it. Thresholds govern
    CPython's automatic collector (`ATOM_DISABLE_WORKER_GC=0`, the default, and
    startup before `freeze_gc_heap`); once `ATOM_DISABLE_WORKER_GC=1` arms in a
    frozen worker, `SyncWorkerGCController` drives its collections instead.
    """
    from atom.utils import envs

    thresholds = envs.ATOM_GC_THRESHOLD
    if not thresholds:
        return
    old = gc.get_threshold()
    # Ignoring a bad value has to cover applying it too: this runs unguarded in
    # four processes, and in a ModelRunner worker a raise here lands between
    # "load model runner success" and "ready", where nothing reports it.
    # `OverflowError` is the one `set_threshold` actually raises, and it is an
    # ArithmeticError, so the other two do not cover it.
    try:
        t = tuple(int(x) for x in thresholds.split(","))
        if len(t) != len(old):
            raise ValueError(f"want {len(old)} values, got {len(t)}")
        # CPython accepts both of these and neither means what it looks like.
        # `t[0] == 0` stops automatic collection (measured: nothing reclaimed
        # over 50k cycles) while `reclaim_watch` and `atom:gc_collected` read
        # like the healthy case. The other two are ratios, where zero means
        # *more* collection, so only a negative one is meaningless.
        if t[0] < 1 or min(t) < 0:
            raise ValueError(f"t0 must be >= 1 and none negative, got {t}")
        gc.set_threshold(*t)
    except (ValueError, TypeError, OverflowError) as exc:
        # `set_threshold` converts and stores one argument at a time, so an
        # overflow on the second or third leaves the earlier ones applied:
        # `1,2**63,10` lands on `(1, 10, 10)` and logs that it ignored the
        # value. Restoring is what makes "ignored" true, whatever the reason --
        # and it is a no-op on the paths that never reached the call.
        gc.set_threshold(*old)
        logger.warning("[gc] bad ATOM_GC_THRESHOLD=%r (%s), ignored", thresholds, exc)
        return
    logger.info("[gc] thresholds %s -> %s", old, gc.get_threshold())


# Whether this process's collector finds anything at all -- the number that
# decides whether spacing its passes out would be free, and the one thing about
# it that can change without anyone noticing. Baseline after the freeze,
# because everything before it reclaimed plenty.
_reclaim_baseline: tuple[int, ...] | None = None
_reclaim_warned = False


def arm_reclaim_watch() -> None:
    """Record what has been reclaimed so far, so later growth is visible.

    Called once, after `freeze_gc_heap`. Before that point the counters carry
    startup's collections -- 18,826 objects in one measured run -- and a watch
    armed there would report that as steady-state growth on its first check.
    """
    global _reclaim_baseline, _reclaim_warned
    _reclaim_baseline = tuple(s["collected"] for s in gc.get_stats())
    _reclaim_warned = False


def reclaim_watch(context: str) -> int:
    """How many generations have reclaimed something since the watch was armed.

    Zero is the expected answer for the API server, measured over a full GSM8K
    run at its thresholds. A non-zero answer is not a fault: it says this
    process builds reference cycles, which is what would make spacing its
    collections out cost something rather than nothing.

    Blind to one case, and it is the one that matters most: a cycle promoted to
    gen-2 before it becomes garbage is reclaimed only by a gen-2 pass, so where
    those are rare it is neither collected nor counted here. `/debug/gc_census`
    reports the gen-2 size, which is what would show it.

    Warns once -- at four thousand streams a repeating line buries the log.
    `atom:gc_collected_total` is the continuous signal; this only makes someone
    look.
    """
    global _reclaim_warned
    if _reclaim_baseline is None:
        return 0
    now = tuple(s["collected"] for s in gc.get_stats())
    grew = [g for g, (was, is_) in enumerate(zip(_reclaim_baseline, now)) if is_ > was]
    if grew and not _reclaim_warned:
        _reclaim_warned = True
        logger.warning(
            "[gc] %s: generations %s reclaimed objects since startup (%s -> %s). "
            "This process builds reference cycles, so raising its "
            "ATOM_GC_THRESHOLD would defer real work rather than nothing. See "
            "atom:gc_collected_total.",
            context,
            grew,
            _reclaim_baseline,
            now,
        )
    return len(grew)


_heap_frozen = False


def freeze_gc_heap(context: str) -> int:
    """Move everything alive now into the permanent generation, which
    collections skip. Call once, between "startup done" and "traffic starts".
    Returns the total frozen count.

    Collecting first is not optional: `gc.freeze()` takes every generation as
    it finds it, so current garbage would be made permanently unreclaimable.
    One full pass suffices -- `gc.collect()` covers all three generations, and
    freezing does not care which one an object ended up in.

    Objects created afterwards are still tracked, and under the default
    `ATOM_DISABLE_WORKER_GC=0` automatic collection stays on -- a cycle written
    by later code is still caught automatically (or on explicit step/idle
    boundaries in workers that opt into `ATOM_DISABLE_WORKER_GC=1`). What
    freezing forfeits is anything alive *now* that later becomes garbage, which
    in these processes outlives the process anyway. `unfreeze_gc_heap` covers
    the one case where that is false: tearing an engine down in-process.
    """
    global _heap_frozen
    from atom.utils import envs

    if not envs.ATOM_GC_FREEZE:
        return 0
    gc.collect()
    before = gc.get_freeze_count()
    gc.freeze()
    total = gc.get_freeze_count()
    _heap_frozen = True
    logger.info(
        "[gc] %s: froze %d objects (%d already frozen)", context, total - before, before
    )
    return total


def unfreeze_gc_heap() -> None:
    """Hand the permanent generation back. Required on engine shutdown: a
    frozen object is invisible to the collector, so an engine destroyed inside
    a live interpreter would leave its weights and KV cache unreachable *and*
    uncollectable, which presents as a GPU memory leak. Also clears the
    startup-freeze flag and disarms `SyncWorkerGCController` (resetting its
    counters and re-enabling automatic GC when armed)."""
    global _heap_frozen
    _heap_frozen = False
    _worker_gc_controller.deactivate()
    frozen = gc.get_freeze_count()
    if frozen:
        logger.info("[gc] unfroze %d objects", frozen)
    gc.unfreeze()


def _validate_min_int(name: str, value: int, min_value: int) -> int:
    val = int(value)
    if val < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value!r}")
    return val


def _validate_idle_interval_s(seconds: float) -> float:
    val = float(seconds)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(
            f"idle_interval_s must be finite and nonnegative, got {seconds!r}"
        )
    return val


class SyncWorkerGCController:
    """Opt-in step-synchronized GC safety valve for frozen worker processes.

    Intended for `EngineCore` and `ModelRunner` workers after `freeze_gc_heap`
    moves startup state into CPython's permanent generation -- not for frontend
    HTTP processes (`APIServer` / `atomesh`), where per-request async frameworks
    allocate coroutine and closure graphs.

    Disabling automatic GC (`gc.disable()`) keeps individual DP/EP ranks from
    firing uncorrelated stop-the-world pauses mid-step while bounding cyclic
    garbage on two paths:
    1. Step hook (`on_step()`): every `sync_interval_steps` (>= 1) calls in
       engines and `ModelRunner` workers, run `gc.collect(0)` with deterministic
       escalation to gen-1 / gen-2 every `gen1_every` / `gen2_every` periodic
       sweeps so promoted cycles are reclaimed.
    2. Idle hook (`on_idle()`): in engine processes during idle or held windows
       (throttled by `idle_interval_s`), sweep once `gc.get_count()` reports at
       least `idle_min_gen0_count` net gen-0 container allocations or non-zero
       gen-0 / gen-1 collection counts (`count1` / `count2`) since the last
       higher-generation pass.

    Default cadence basis:
    - `sync_interval_steps=2000`: spaces bounded post-freeze gen-0 sweeps to
      multi-second intervals (~3-20 s at steady decode step rates) while
      keeping `ModelRunner` workers collected under continuous load.
    - `gen1_every=10` / `gen2_every=50`: heuristic escalation (gen-1 ratio
      matching CPython's default `threshold1=10`, gen-2 every 100,000 steps)
      so promoted cycles do not accumulate over long runs.
    - `idle_interval_s=15.0` / `idle_min_gen0_count=256` / gen-2 every 4th
      idle sweep (`>= 60 s`): conservative poll throttle below CPython's
      gen-0 threshold (700) that reclaims idle engine cycles once churn or
      pending higher-generation counts exist.
    """

    def __init__(
        self,
        *,
        sync_interval_steps: int = 2000,
        idle_interval_s: float = 15.0,
        idle_min_gen0_count: int = 256,
        gen1_every: int = 10,
        gen2_every: int = 50,
    ) -> None:
        self.sync_interval_steps = _validate_min_int(
            "sync_interval_steps", sync_interval_steps, 1
        )
        self.idle_interval_s = _validate_idle_interval_s(idle_interval_s)
        self.idle_min_gen0_count = _validate_min_int(
            "idle_min_gen0_count", idle_min_gen0_count, 0
        )
        self.gen1_every = _validate_min_int("gen1_every", gen1_every, 1)
        self.gen2_every = _validate_min_int("gen2_every", gen2_every, 1)
        self._active = False
        self._steps_paused = 0
        self._step_count = 0
        self._periodic_sweeps = 0
        self._idle_sweeps = 0
        self._last_idle_mono = 0.0

    def activate(
        self,
        context: str = "",
        *,
        sync_interval_steps: int | None = None,
        idle_interval_s: float | None = None,
    ) -> None:
        """Disable automatic cyclic GC and arm the synchronized safety valve.

        Idempotent: a second call (e.g. `DecodeEngineCore`'s post-pool
        re-freeze) updates intervals if provided without resetting counters.
        """
        new_steps = (
            _validate_min_int("sync_interval_steps", sync_interval_steps, 1)
            if sync_interval_steps is not None
            else self.sync_interval_steps
        )
        new_idle = (
            _validate_idle_interval_s(idle_interval_s)
            if idle_interval_s is not None
            else self.idle_interval_s
        )
        self.sync_interval_steps = new_steps
        self.idle_interval_s = new_idle
        gc.disable()
        if self._active:
            return
        self._last_idle_mono = time.monotonic()
        self._active = True
        logger.info(
            "[gc] %s: synchronized worker GC active "
            "(auto GC disabled, sync_interval_steps=%d, idle_interval_s=%.1f)",
            context,
            self.sync_interval_steps,
            self.idle_interval_s,
        )

    def deactivate(self) -> None:
        """Disarm the safety valve, reset counters, and re-enable automatic GC."""
        if not self._active:
            return
        self._active = False
        self._step_count = 0
        self._periodic_sweeps = 0
        self._idle_sweeps = 0
        self._last_idle_mono = 0.0
        gc.enable()

    def on_step(self) -> int:
        """Advance the step counter and run a bounded sweep on cadence.

        Safe on the hot path: non-trigger steps increment the step counter and
        check modulo without allocating GC-tracked containers. Call outside
        graph capture.
        """
        if not self._active or self._steps_paused:
            return 0
        step = self._step_count + 1
        self._step_count = step
        if step % self.sync_interval_steps != 0:
            return 0
        self._periodic_sweeps += 1
        if self._periodic_sweeps % self.gen2_every == 0:
            gen = 2
        elif self._periodic_sweeps % self.gen1_every == 0:
            gen = 1
        else:
            gen = 0
        return gc.collect(gen)

    def on_idle(self, now: float) -> int:
        """Run a bounded collection during engine idle or held windows."""
        if not self._active or self.idle_interval_s <= 0.0:
            return 0
        if now - self._last_idle_mono < self.idle_interval_s:
            return 0
        self._last_idle_mono = now
        c0, c1, c2 = gc.get_count()
        if c0 < self.idle_min_gen0_count and c1 == 0 and c2 == 0:
            return 0
        self._idle_sweeps += 1
        # Escalate to gen-2 at most every 4 idle sweeps (>= 60 s at 15 s default).
        if c2 > 0 and self._idle_sweeps % 4 == 0:
            return gc.collect(2)
        if c1 > 0:
            return gc.collect(1)
        return gc.collect(0)


_worker_gc_controller = SyncWorkerGCController()


def activate_worker_gc(context: str) -> bool:
    """Arm synchronized worker GC when ``freeze_gc_heap`` froze the startup
    heap and ``ATOM_DISABLE_WORKER_GC`` is enabled.

    Returns ``False`` (leaving automatic GC enabled) when
    ``ATOM_DISABLE_WORKER_GC=0``, or logs a warning and returns ``False`` when
    ``ATOM_DISABLE_WORKER_GC=1`` is set without a frozen startup heap.
    """
    from atom.utils import envs

    if not envs.ATOM_DISABLE_WORKER_GC:
        return False
    if not _heap_frozen:
        logger.warning(
            "[gc] %s: ATOM_DISABLE_WORKER_GC=1 ignored because startup heap "
            "was not frozen (requires ATOM_GC_FREEZE=1 and freeze_gc_heap); "
            "keeping automatic GC",
            context,
        )
        return False
    _worker_gc_controller.activate(
        context,
        sync_interval_steps=envs.ATOM_GC_SYNC_INTERVAL_STEPS,
        idle_interval_s=envs.ATOM_GC_IDLE_INTERVAL_S,
    )
    return True


def worker_gc_on_step() -> int:
    """Step-boundary hook invoked once per completed engine or runner step."""
    return _worker_gc_controller.on_step()


def worker_gc_on_idle(now: float) -> int:
    """Idle-window hook invoked when an engine process has no active step."""
    return _worker_gc_controller.on_idle(now)


@contextmanager
def worker_gc_steps_paused() -> Iterator[None]:
    """Suppress ``worker_gc_on_step()`` counting during synthetic forwards
    (e.g. post-startup ``warmup_mixed_cache`` on graph recapture or RL wake)."""
    _worker_gc_controller._steps_paused += 1
    try:
        yield
    finally:
        _worker_gc_controller._steps_paused -= 1


@contextmanager
def gc_paused() -> Iterator[None]:
    """No automatic collection inside, for code that records a CUDA graph; the
    collector is left as it was found, so a pause nests in another (and stays
    disabled if synchronized worker GC activated inside the pause).

    A dead `CUDAGraph` synchronizes the device and a dead Triton kernel unloads
    its module; HIP refuses both during a capture and invalidates it. A dead
    tensor that another stream used then aborts the process: the allocator
    throws from its free.
    """
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled and not _worker_gc_controller._active:
            gc.enable()


def maybe_attach_gc_debug_callback(context: str) -> None:
    """Under ``ATOM_GC_DEBUG``, log every collection.

    Deliberately expensive: it counts the tracked set on each pass, which cost
    ~90s of extra startup on a V4-Flash tp1. It is also the only way to see
    these pauses -- a stall in the EngineCore idles the workers, and an idle
    worker emits no trace event at all.
    """
    from atom.utils import envs

    if not envs.ATOM_GC_DEBUG:
        return

    started: dict[str, float | int] = {"at": 0.0, "tracked": 0}

    def _log(phase: str, info: dict) -> None:
        gen = info.get("generation")
        if gen is None:
            return
        if phase == "start":
            started["at"] = time.perf_counter()
            started["tracked"] = len(gc.get_objects(gen))
            return
        logger.info(
            "[gc] %s: gen-%d took %.2f ms, reclaimed %s of %d tracked",
            context,
            gen,
            (time.perf_counter() - started["at"]) * 1e3,
            info.get("collected", "?"),
            started["tracked"],
        )

    gc.callbacks.append(_log)
    logger.info("[gc] %s: debug callback attached", context)


def _most_common(counts: dict[str, int], n: int) -> list[str]:
    """The `n` most frequent keys, rendered `key xCOUNT`."""
    return [f"{k} x{c}" for k, c in sorted(counts.items(), key=lambda kv: -kv[1])[:n]]


# (label, path marker, module prefix). Ordered: the first hit wins, so a more
# specific entry must come before any prefix of it.
_OWNERS = tuple(
    (name, f"/{name}/", name)
    for name in (
        "atom",
        "fastapi",
        "starlette",
        "uvicorn",
        "h11",
        "anyio",
        "pydantic",
        "msgspec",
        "transformers",
    )
)

# Exact type -> where its code object lives. Keyed on `type(obj)` rather than
# probed with `getattr`, which would run the object's `__getattr__` and its
# descriptors -- for a census, executing the code it is measuring.
_CODE_ATTR = {
    types.CoroutineType: "cr_code",
    types.AsyncGeneratorType: "ag_code",
    types.GeneratorType: "gi_code",
    types.FrameType: "f_code",
    types.FunctionType: "__code__",
}
_PLAIN_CONTAINERS = frozenset({tuple, list, dict, set, frozenset})


def _owner(obj: object) -> str:
    """Which library this object came from, or why it cannot be said.

    Code-carrying objects go by the file their code compiled from, instances by
    their class's module.

    Plain containers have no owner: a `tuple` of two cells belongs to whoever
    built the closure, and that is not recoverable from the tuple. They are
    reported as `unattributable` rather than dropped -- a breakdown missing a
    third of the set would read as precision it does not have.
    """
    try:
        kind = type(obj)
        if kind is types.MethodType:
            obj, kind = obj.__func__, types.FunctionType  # code lives on the function
        attr = _CODE_ATTR.get(kind)
        if attr is not None:
            path = getattr(getattr(obj, attr, None), "co_filename", "")
            for name, marker, _ in _OWNERS:
                if marker in path:
                    return name
            return "site-other" if "/site-packages/" in path else "stdlib"
        if kind in _PLAIN_CONTAINERS:
            return "unattributable"
        module = kind.__module__ or ""
        root = module.split(".", 1)[0]  # not startswith: "atom" must not eat "atomic"
        for name, _, prefix in _OWNERS:
            if root == prefix:
                return name
        return f"module:{root}" if root else "unattributable"
    except Exception:  # noqa: BLE001 - a census must not fail on one odd object
        return "error"


def gc_census(top: int = 30, types_per_owner: int = 2) -> dict:
    """What the collector actually rescans, broken down by type.

    The generation sizes say the collector is expensive; this says what it is
    expensive *on*, which is the only form of the answer you can act on. Read
    against `freeze_gc_heap`: everything counted here was allocated after the
    freeze, so at a serving concurrency it is per-request state, and dividing
    by the in-flight request count gives the per-stream object cost that
    thresholds do not change.

    On demand and never on a timer: it walks every tracked object, which takes
    roughly a second at a million of them, so the caller runs it off the event
    loop. That is also why `gc.get_stats()` is included -- those counters are
    free, so a caller that only needs "is anything being reclaimed" should read
    them and not this.

    Types and owners only. An earlier version also fingerprinted plain
    containers by their contents, which on this process meant serialising the
    keys of parsed request bodies into the response; naming what a dict holds
    is exactly the thing that cannot be reported from a live serving heap.

    What is absent is as informative as what is here. A dict or tuple whose
    contents are all atomic is *untracked* by the collector on its first pass,
    so it never appears and never costs a scan; one holding a list or an
    instance stays. Per-request state built out of scalars is therefore free,
    and the same state with one list in it is not -- which is the difference
    this census exists to find.
    """
    # Slicing is silent about a nonsensical bound: `[:0]` returns nothing and
    # `[:-1]` drops the smallest row, both of which read as a real answer.
    top = max(1, top)
    types_per_owner = max(0, types_per_owner)
    gen2 = gc.get_objects(2)

    by_type: dict[str, int] = {}
    by_owner: dict[str, int] = {}
    owner_types: dict[str, dict[str, int]] = {}
    for obj in gen2:
        name = type(obj).__qualname__
        by_type[name] = by_type.get(name, 0) + 1
        who = _owner(obj)
        by_owner[who] = by_owner.get(who, 0) + 1
        per_owner = owner_types.setdefault(who, {})
        per_owner[name] = per_owner.get(name, 0) + 1
    ranked = sorted(by_type.items(), key=lambda kv: -kv[1])[:top]

    return {
        # `len(gen2)` rather than a third `get_objects(2)`: that call
        # materialises the whole generation, and this one is already held.
        "generations": {
            "0": len(gc.get_objects(0)),
            "1": len(gc.get_objects(1)),
            "2": len(gen2),
        },
        # Walks the permanent generation, so it belongs to a caller that is
        # already walking. Nothing on a scrape path may ask for it.
        "frozen": gc.get_freeze_count(),
        "thresholds": list(gc.get_threshold()),
        # `collected` is the one that decides whether raising thresholds is
        # free here or is deferring real work.
        "stats": gc.get_stats(),
        "by_type": [{"type": n, "count": c} for n, c in ranked],
        "by_owner": [
            {
                "owner": who,
                "count": c,
                "types": _most_common(owner_types[who], types_per_owner),
            }
            for who, c in sorted(by_owner.items(), key=lambda kv: -kv[1])
        ],
    }
