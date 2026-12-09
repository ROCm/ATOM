# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The standalone V4.1 indexer's kernels, built in the background.

Every decode width the graphs take needs its kernels before its first step.
Built where the indexer is created (``StepKernels``), every rank traces every
kernel -- FlyDSL traces a kernel before its disk cache can hit, ~8 s each --
and the build gate reads each one's compiled code, which a serving process
holds only after that trace: minutes of the server's start.

So the kernels go through aiter's FlyDSL AOT cache (``FlyDSLAotCache``): an
entry is built once (trace, compile, ``export_to_c``) and a process loads its
object without tracing. A rank's ``Preloader`` starts when the model is
installed, before the warmup and the graph capture: child processes build
the entries (``COMPILE_ONLY``, CPU placeholders: no GPU, and no GIL shared
with the warmup) and hold each to the build gate, its verdict kept next to
the entry; the rank's thread then loads the objects. Every child walks the
keys from its own offset, so the node's builders take disjoint shares first
(an entry under construction is waited for on its file lock). No collective:
under DP attention the ranks reach the indexer's creation at different steps.

A key the preloader does not hold (another plan, a failed build, no verdict,
a build past ``BUILD_TIMEOUT_S``) is built where the indexer is created, as
without it.

Needs aiter's FlyDSL AOT cache (``aiter.ops.flydsl.aot_cache``, aiter #8356)
and its bound-launcher preload (``aot_launch``, aiter #8451), both in aiter
since 2026-11-23: an aiter without them builds every key at the creation
(``indexer_dispatch._start_preloader`` / ``_spawn_build`` log the miss).
"""

from __future__ import annotations

import dataclasses
import hashlib
import logging
import os
import pickle
import subprocess
import threading
import time
from pathlib import Path

import torch

from atom.mono.dsa_indexer import build
from atom.mono.dsa_indexer import plan as ip
from atom.mono.dsa_indexer import tp_plan as tp
from atom.mono.runtime.step_begin import FENCE_BYTES

logger = logging.getLogger("atom")

# the kernel kinds a width needs: the producer and selecting build, the local
# REINDEX build, the FULL build (the last two where the workspace holds them)
KINDS = ("indexer", "reindex", "full")
# the kinds slowest to build first (TP8: ~45 s, ~16 s, ~11 s a kernel)
BUILD_ORDER = ("indexer", "full", "reindex")
# how long a child waits for another's gate verdict of an entry it found
_VERDICT_WAIT_S = 120.0
# a rank's build processes' budget, from the preloader's start: past it they
# are killed, and the creating rank stops waiting for them (and for the load
# after them, ``_LOAD_GRACE_S`` more): the keys they did not leave are built
# where the indexer is created.
BUILD_TIMEOUT_S = 1800.0
_LOAD_GRACE_S = 300.0


@dataclasses.dataclass(frozen=True)
class KeyPlan:
    """What a width's indexer builds are keyed on, known at install time
    (``MonoIndexer._width_keys`` makes the same keys from the indexer)."""

    bound_max: int
    fp4: bool
    mfma: bool
    world: int
    full_ratio: int | None
    local: bool
    full: bool
    bucketed: bool
    hidden: int
    query_rank: int

    @property
    def peer_plain(self) -> int:
        if self.world <= 1:
            return 0
        return tp.layout_bytes(tp.peer_layout(build.MAX_ROWS, self.world)) + FENCE_BYTES

    def width(self, rows: int) -> int:
        return build.width_bucket(rows) if self.bucketed else rows

    def key(self, rows: int) -> build.IndexerBuild:
        world = tp.kernel_world(self.world, rows, self.bound_max)
        return build.IndexerBuild(
            rows,
            self.bound_max,
            self.fp4,
            self.mfma,
            world=world,
            peer_plain=self.peer_plain if world > 1 else 0,
            hidden_size=self.hidden,
            query_rank=self.query_rank,
        )

    def kinds(self) -> tuple:
        on = (True, self.local, self.full and self.full_ratio is not None)
        return tuple(k for k, o in zip(KINDS, on) if o)

    def kind_key(self, kind: str, rows: int) -> build.IndexerBuild:
        key = self.key(rows)
        if kind == "reindex":
            return build.reindex_build(key)
        if kind == "full":
            return build.full_build(key, self.full_ratio)
        return key


def full_ratio_of(model):
    """The smallest compression ratio of the non-producing FULL layers."""
    return min(
        (
            block.attn.indexer.spec.ratio
            for block in model.layers
            if block.attn.indexer is not None
            and block.attn.indexer.spec.candidate_source is None
            and not block.attn.indexer.spec.produces_candidates
        ),
        default=None,
    )


def key_plan(model, max_model_len, mfma, world, workspace, pad_ratios_max) -> KeyPlan:
    from atom.models.deepseek_v41.mono.kernels.dims import HIDDEN, Q_RANK

    ratios = {b.attn.indexer.spec.ratio for b in model.layers if b.attn.indexer}
    return KeyPlan(
        bound_max=ip.cdiv(max_model_len, ip.CHUNK) * ip.CHUNK,
        fp4=True,
        mfma=mfma,
        world=world,
        full_ratio=full_ratio_of(model),
        local=workspace.local_scratch is not None,
        full=workspace.full_scratch is not None,
        bucketed=len(ratios) <= pad_ratios_max,
        hidden=HIDDEN,
        query_rank=Q_RANK,
    )


_CACHE = None
_CACHE_LOCK = threading.Lock()


def _cache():
    """The AOT cache of these kernels: its entries are filed under the
    contents of every ``atom/mono`` source (the kernels and what they import),
    so an edit there makes new ones."""
    global _CACHE
    with _CACHE_LOCK:
        if _CACHE is None:
            from aiter.ops.flydsl.aot_cache import FlyDSLAotCache

            mono = Path(__file__).resolve().parents[3] / "mono"
            _CACHE = FlyDSLAotCache(
                "atom_v41_mono_indexer",
                sources=[str(mono)],
                env=["ROCM_PATH"],
            )
        return _CACHE


_SOURCES = None


def _sources_digest() -> str:
    """The contents of every ``atom/mono`` source (the cache's declared
    sources, ``_cache``), hashed once a process: a verdict is kept under the
    sources it was made from."""
    global _SOURCES
    with _CACHE_LOCK:
        if _SOURCES is None:
            mono = Path(__file__).resolve().parents[3] / "mono"
            h = hashlib.sha256()
            for p in sorted(mono.rglob("*.py")):
                h.update(str(p.relative_to(mono)).encode())
                h.update(p.read_bytes())
            _SOURCES = h.hexdigest()
        return _SOURCES


def _verdict_path(key) -> Path:
    """Where ``key``'s gate verdict is kept: next to its entries, under the
    sources' digest as they are."""
    name = hashlib.sha256(repr(key).encode()).hexdigest()[:32]
    return _cache().directory() / "gate" / f"{name}-{_sources_digest()[:16]}.pkl"


def launcher_for(key: build.IndexerBuild, device: int):
    """``key``'s launcher through the AOT cache (``_run_compiled``): a handle
    that builds the FlyDSL launcher only to build the entry or to fall back
    to the JIT."""
    from aiter.ops.flydsl.aot_launch import lazy_launcher

    from atom.mono.dsa_indexer import kernel

    return lazy_launcher(
        _cache(),
        dataclasses.astuple(key),
        lambda: kernel.build_indexer(key),
        device=device,
    )


def _spawn_build(keys, device: int):
    """A child process building ``keys``' entries and gate verdicts (under
    ``COMPILE_ONLY``, on CPU placeholders), or raises where it cannot start.
    It exits 0 once every key has both, 3 where it would file them under
    another fingerprint."""
    import sys
    import tempfile

    from aiter.ops.flydsl.aot_cache import _cu_num, _target_arch, fingerprint

    # the target named, not queried: the child needs no GPU (aiter's AOT
    # replay switch takes its FP8 dtype from GPU_ARCHS)
    arch = _target_arch()
    env = dict(os.environ)
    env.update(
        COMPILE_ONLY="1",
        FLYDSL_GPU_ARCH=arch,
        GPU_ARCHS=arch,
        AITER_AOT_REPLAY="1",
        CU_NUM=str(_cu_num()),
    )
    spec = {"keys": list(keys), "device": device, "fingerprint": fingerprint()}
    with tempfile.NamedTemporaryFile("wb", suffix=".pkl", delete=False) as f:
        pickle.dump(spec, f)
    return subprocess.Popen(
        [sys.executable, "-m", __name__, f.name], env=env, stdin=subprocess.DEVNULL
    )


def _gate(exe) -> tuple:
    """A compiled launcher's gate verdict and kernel names; compiled here
    (a trace, compile-only) where the AOT build left it no binary to read."""
    from atom.mono.runtime import code_objects as co
    from atom.mono.runtime.build_gate import elf_refusal
    from atom.mono.runtime.compile import compile_kernels

    try:
        elfs = co.launcher_code_objects(exe)
    except co.CodeObjectError:
        compile_kernels([(exe, build.ABI)])
        elfs = co.launcher_code_objects(exe)
    return elf_refusal(elfs), co.kernel_names(exe)


def _write_verdict(path: Path, verdict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_bytes(pickle.dumps(verdict))
    os.replace(tmp, path)


def _compiled_here(exe) -> bool:
    """Whether ``exe`` (a FlyDSL ``JitFunction``) compiled in this process:
    its ``_last_compiled`` (FlyDSL ``compiler/jit_function.py``). A FlyDSL
    without it fails the key (built at the indexer's creation) rather than
    leaving every key to the verdict wait."""
    if not hasattr(exe, "_last_compiled"):
        raise RuntimeError("FlyDSL JitFunction has no _last_compiled")
    return exe._last_compiled is not None


def _build_one(key, device, args) -> None:
    """``key``'s entry built (or found) and its verdict kept: by the child
    that compiled the entry, else waited for, else read here."""
    from atom.mono.dsa_indexer import kernel

    path = _verdict_path(key)
    if path.exists():  # another builder's, entry and verdict
        return
    made = []

    def make():
        made.append(kernel.build_indexer(key))
        return made[-1]

    _cache().launch((dataclasses.astuple(key), device), make, *args)
    # compiled here: the gate reads this compile's code objects; else the
    # entry was another builder's, whose verdict follows it
    if made and _compiled_here(made[-1]):
        _write_verdict(path, _gate(made[-1]))
        return
    deadline = time.monotonic() + _VERDICT_WAIT_S
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(0.5)
    if not path.exists():
        _write_verdict(path, _gate(made[-1] if made else kernel.build_indexer(key)))


def _build_main(path: str) -> int:
    """The child of ``_spawn_build``."""
    import flydsl.expr as fx
    from aiter.ops.flydsl.aot_cache import fingerprint

    with open(path, "rb") as f:
        spec = pickle.load(f)
    os.unlink(path)
    if fingerprint() != spec["fingerprint"]:
        logger.warning("V4.1 indexer AOT build: another fingerprint; not built")
        return 3
    device = torch.device("cuda", spec["device"])
    args = (*build.ABI.zeros(), fx.Stream(None))
    failed = 0
    for key in spec["keys"]:
        try:
            _build_one(key, device, args)
        except Exception:
            logger.exception("V4.1 indexer AOT build of %s failed", key)
            failed += 1
    return 1 if failed else 0


def _builders() -> int:
    """The build processes a rank starts: the host's CPUs shared over its
    GPUs' ranks (a trace holds a CPU), at most 4."""
    per_rank = (os.cpu_count() or 1) // (8 * max(torch.cuda.device_count(), 1))
    return max(1, min(4, per_rank))


def _load(handle, args) -> bool:
    """``handle``'s entry loaded into this process without a launch; False
    where there is none to load (the key is left to ``StepKernels``)."""
    from aiter.ops.flydsl.aot_launch import preload_bound

    return preload_bound(handle, args) is not None


class Preloader:
    """Every width's kernels, built by a child process a rank and loaded by
    one background thread."""

    def __init__(self, plan: KeyPlan, widths, what="V4.1 Mono indexer"):
        self.plan, self.what = plan, what
        self.widths = sorted(
            {plan.width(w) for w in widths if 0 < w <= build.MAX_ROWS}, reverse=True
        )
        # the slowest builds first (the producer and selecting one ~3x the
        # others): the builders' first keys are the ones the wait is on
        kinds = sorted(plan.kinds(), key=BUILD_ORDER.index)
        self.keys = [plan.kind_key(k, w) for k in kinds for w in self.widths]
        self.device = torch.cuda.current_device()
        self.handles = {key: launcher_for(key, self.device) for key in self.keys}
        # key -> (gate refusal or None, kernel names), loaded keys only
        self.verdicts = {}
        self._done = threading.Event()
        self._started = None
        # past the wait's budget: every key is left to StepKernels from then
        # on, whatever the thread still loads
        self._late = False

    def start(self) -> Preloader:
        if not self.keys:
            self._done.set()
            return self
        dist = torch.distributed
        on = dist.is_available() and dist.is_initialized()
        rank, ranks = (dist.get_rank(), dist.get_world_size()) if on else (0, 1)
        # every build process from its own offset: the node's builders take
        # disjoint shares first, then find (or wait on) the others' entries
        n = _builders()
        total = ranks * n
        orders = []
        for b in range(rank * n, (rank + 1) * n):
            shift = b * len(self.keys) // total
            orders.append(self.keys[shift:] + self.keys[:shift])
        self._started = time.monotonic()
        threading.Thread(
            target=self._work, args=(orders,), name="v41-indexer-aot", daemon=True
        ).start()
        return self

    def _work(self, orders) -> None:
        order = orders[0]
        try:
            torch.cuda.set_device(self.device)
            children = []
            for keys in orders:
                try:
                    children.append(_spawn_build(keys, self.device))
                except Exception:
                    logger.exception("%s: no AOT build process", self.what)
            deadline = self._started + BUILD_TIMEOUT_S
            for child in children:
                try:
                    code = child.wait(timeout=max(0.0, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                    logger.warning(
                        "%s: AOT build process killed after %.0f s; its keys "
                        "are built where the indexer is created",
                        self.what,
                        BUILD_TIMEOUT_S,
                    )
                    continue
                if code:
                    logger.warning("%s: AOT build process exited %d", self.what, code)
            args = (*build.ABI.zeros(), torch.cuda.current_stream(self.device))
            for key in order:
                try:
                    path = _verdict_path(key)
                    if path.exists() and _load(self.handles[key], args):
                        self.verdicts[key] = pickle.loads(path.read_bytes())
                except Exception:
                    logger.exception("%s: loading %s failed", self.what, key)
            logger.info(
                "%s: %d of %d kernels built and loaded in the background in %.0f s",
                self.what,
                len(self.verdicts),
                len(self.keys),
                time.monotonic() - self._started,
            )
        finally:
            self._done.set()

    def launchers(self, keys):
        """``keys``' launchers where this preloader holds every one past the
        gate (key -> launcher), False where the gate refused one, None where
        it does not hold one (built by ``StepKernels`` instead), as for every
        key once the build and load ran past their budget (``BUILD_TIMEOUT_S``
        + ``_LOAD_GRACE_S`` from the start)."""
        if not self._done.is_set():
            left = self._started + BUILD_TIMEOUT_S + _LOAD_GRACE_S - time.monotonic()
            if not self._done.wait(timeout=max(0.0, left)):
                if not self._late:
                    logger.warning(
                        "%s: background build not done in %.0f s; building here",
                        self.what,
                        BUILD_TIMEOUT_S + _LOAD_GRACE_S,
                    )
                self._late = True
        if self._late:
            return None
        out = {}
        for key in keys:
            verdict = self.verdicts.get(key)
            if verdict is None:
                return None
            why, _ = verdict
            if why:
                logger.warning("%s: build gate: %s: %s", self.what, why, key)
                return False
            out[key] = self.handles[key]
        return out

    def names(self, keys) -> list:
        return sorted({n for key in keys for n in self.verdicts[key][1]})


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO)
    sys.exit(_build_main(sys.argv[1]))
