# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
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
without it. An entry and its verdict are keyed on the build key and the
indexer's sources (``build.SOURCES``: the poll spacing included), the cache
on those sources and the variables they read.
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

from atom.models.deepseek_v41.mono.indexer_plan import KeyPlan
from atom.mono import polling_env
from atom.mono.dsa_indexer import build

logger = logging.getLogger("atom")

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


_CACHE = None
_CACHE_LOCK = threading.Lock()


def _cache():
    """The AOT cache of these kernels: filed under the sources
    ``build.SOURCES`` hashes (``atom/mono`` and the FP4 cache addressing) and
    the variables they read (``ATOM_MONO_POLL_SLEEP_UNITS``: ``polling.py``
    bakes it into the kernels' ``s_sleep``)."""
    global _CACHE
    with _CACHE_LOCK:
        if _CACHE is None:
            from aiter.ops.flydsl.aot_cache import FlyDSLAotCache

            atom = Path(__file__).resolve().parents[3]
            _CACHE = FlyDSLAotCache(
                "atom_v41_mono_indexer",
                sources=[str(atom / "mono"), str(atom / "model_ops/indexer/layout.py")],
                env=["ROCM_PATH", polling_env.ENV],
            )
        return _CACHE


def _entry_key(key) -> tuple:
    """An AOT entry's key: the build key's values and the indexer's sources
    (``build.SOURCES``, as the JIT key has them: ``build_key.key_tuple``)."""
    return (dataclasses.astuple(key), build.SOURCES)


def _verdict_path(key) -> Path:
    """Where ``key``'s gate verdict is kept: next to its entries, under the
    entry's key."""
    name = hashlib.sha256(repr(_entry_key(key)).encode()).hexdigest()[:32]
    return _cache().directory() / "gate" / f"{name}.pkl"


def launcher_for(key: build.IndexerBuild, device: int):
    """``key``'s launcher through the AOT cache (``_run_compiled``): a handle
    that builds the FlyDSL launcher only to build the entry or to fall back
    to the JIT."""
    from aiter.ops.flydsl.aot_launch import lazy_launcher

    from atom.mono.dsa_indexer import kernel

    return lazy_launcher(
        _cache(),
        _entry_key(key),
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

    from aiter.jit.utils.chip_info import get_cu_num, get_gfx
    from aiter.ops.flydsl.aot_cache import fingerprint

    # the target named, not queried: the child needs no GPU (aiter's AOT
    # replay switch takes its FP8 dtype from GPU_ARCHS)
    arch = get_gfx()
    env = dict(os.environ)
    env.update(
        COMPILE_ONLY="1",
        FLYDSL_GPU_ARCH=arch,
        GPU_ARCHS=arch,
        AITER_AOT_REPLAY="1",
        CU_NUM=str(get_cu_num()),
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
    """Whether ``exe`` compiled in this process: it holds a compiled
    artifact (``code_objects.compiled_artifact``)."""
    from atom.mono.runtime import code_objects as co

    try:
        co.compiled_artifact(exe)
    except co.CodeObjectError:
        return False
    return True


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

    _cache().launch((_entry_key(key), device), make, *args)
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
            {plan.width(w) for w in widths if 0 < w <= plan.rows}, reverse=True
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
                except OSError:  # no process to start: the keys build at creation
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
