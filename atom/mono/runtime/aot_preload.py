# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A runner's kernels, built in the background before its ``StepKernels``
needs them.

Built where the runner is created (``StepKernels``), every rank traces every
kernel -- FlyDSL traces a kernel before its disk cache can hit, seconds each
-- and the build gate reads each one's compiled code, which a serving
process holds only after that trace: minutes of the server's start.

So the kernels go through aiter's FlyDSL AOT cache (``FlyDSLAotCache``): an
entry is built once (trace, compile, ``export_to_c``) and a process loads its
object without tracing. The owning component starts its ``AotPreloader``
at install or bind: V4.1's indexer and runners at the model's install, before
the warmup and the graph capture; the LM head, and Kimi-K3's, MiniMax-M3's and
the DSA indexer's runners, whose plans need the bound weights, at their bind.
Child processes build the entries
(``COMPILE_ONLY``, CPU placeholders, for the target
``aiter.jit.utils.chip_info`` names: no GPU, and no GIL shared with the
warmup) and hold each to the build gate, its verdict kept next to the entry
under the entry's key; the rank's thread then loads the objects. Every child
walks the keys from its own offset, so the node's builders take disjoint
shares first (an entry under construction is waited for on its file lock).
No collective: under DP attention the ranks reach the runner's creation at
different steps.

A preloader takes one ``AotKernels`` description or an ``AotFamily`` that
selects it by key. The indexer and the runners (``aot_keys``) use one
description each, and the LM head selects between picks and ratio.
``StepKernels`` uses a preloaded step if every key passes the gate. A
refusal rejects the step. A missing key
(another plan, a failed build, no verdict, a build past ``BUILD_TIMEOUT_S``)
is built where the runner is created, as without it.
"""

from __future__ import annotations

import hashlib
import importlib
import logging
import os
import pickle
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch

from atom.mono.runtime.build_gate import elf_refusal

logger = logging.getLogger("atom")

# how long a child waits for another's gate verdict of an entry it found
_VERDICT_WAIT_S = 120.0
# a rank's build processes' budget, from the preloader's start: past it they
# are killed, and the creating rank stops waiting for them (and for the load
# after them, ``_LOAD_GRACE_S`` more): the keys they did not leave are built
# where the runner is created.
BUILD_TIMEOUT_S = 1800.0
_LOAD_GRACE_S = 300.0


@dataclass(frozen=True)
class AotKernels:
    """A model's kernels in the AOT cache: ``name`` the cache's, filed under
    ``sources`` (paths) and ``env`` (the variables they read); a build key's
    entry key (``entry_key``: everything that changes its code), fresh
    launcher (``build``), arguments (``abi``, a ``KernelAbi``) and verdict on
    its compile's code objects (``gate``). Pickled into the build processes:
    its functions module-level."""

    what: str
    name: str
    sources: tuple
    env: tuple
    entry_key: Callable
    build: Callable
    abi: Callable
    gate: Callable = elf_refusal

    def for_key(self, key):
        """A single cache serves every key in this job."""
        return self


@dataclass(frozen=True)
class AotFamily:
    """Select the cache for each key while sharing one build queue and worker budget."""

    what: str
    for_key: Callable[[object], AotKernels]


def _aot_module(name: str):
    """aiter's FlyDSL AOT runtime module ``name`` (``aot_cache`` or
    ``aot_launch``): ``aiter.aot.flydsl`` since aiter moved it there (ROCm/aiter
    #9671), ``aiter.ops.flydsl`` on an aiter from before the move."""
    try:
        return importlib.import_module(f"aiter.aot.flydsl.{name}")
    except ModuleNotFoundError as e:
        # only the new package missing falls back; an import error inside
        # the module itself is raised as is
        if e.name not in ("aiter.aot", "aiter.aot.flydsl", f"aiter.aot.flydsl.{name}"):
            raise
        return importlib.import_module(f"aiter.ops.flydsl.{name}")


_CACHES = {}
_CACHES_LOCK = threading.Lock()


def aot_cache(spec: AotKernels):
    """``spec``'s ``FlyDSLAotCache``, one a process."""
    with _CACHES_LOCK:
        if spec.name not in _CACHES:
            _CACHES[spec.name] = _aot_module("aot_cache").FlyDSLAotCache(
                spec.name, sources=list(spec.sources), env=list(spec.env)
            )
        return _CACHES[spec.name]


def _verdict_path(spec: AotKernels, key) -> Path:
    """Where ``key``'s gate verdict is kept: next to its entries, under the
    entry's key."""
    name = hashlib.sha256(repr(spec.entry_key(key)).encode()).hexdigest()[:32]
    return aot_cache(spec).directory() / "gate" / f"{name}.pkl"


def launcher_for(spec: AotKernels, key, device: int):
    """``key``'s launcher through the AOT cache (``_run_compiled``): a handle
    that builds the FlyDSL launcher only to build the entry or to fall back
    to the JIT."""
    return _aot_module("aot_launch").lazy_launcher(
        aot_cache(spec), spec.entry_key(key), lambda: spec.build(key), device=device
    )


def _spawn_build(spec: AotKernels | AotFamily, keys, device: int):
    """A child process building ``keys``' entries and gate verdicts (under
    ``COMPILE_ONLY``, on CPU placeholders), or raises where it cannot start.
    It exits 0 once every key has both, 3 where it would file them under
    another fingerprint."""
    import sys
    import tempfile

    from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime

    fingerprint = _aot_module("aot_cache").fingerprint

    # this GPU's arch, named to the child, which then needs no GPU (aiter's AOT
    # replay switch takes the arch and its FP8 dtype from GPU_ARCHS)
    arch = get_gfx_runtime()
    env = dict(os.environ)
    env.update(
        COMPILE_ONLY="1",
        FLYDSL_GPU_ARCH=arch,
        GPU_ARCHS=arch,
        AITER_AOT_REPLAY="1",
        CU_NUM=str(get_cu_num()),
    )
    job = {
        "spec": spec,
        "keys": list(keys),
        "device": device,
        "fingerprint": fingerprint(),
    }
    with tempfile.NamedTemporaryFile("wb", suffix=".pkl", delete=False) as f:
        pickle.dump(job, f)
    return subprocess.Popen(
        [sys.executable, "-m", __name__, f.name], env=env, stdin=subprocess.DEVNULL
    )


def _gate(spec: AotKernels, key, exe) -> tuple:
    """A compiled launcher's gate verdict and kernel names; compiled here
    (a trace, compile-only) where the AOT build left it no binary to read."""
    from atom.mono.runtime import code_objects as co
    from atom.mono.runtime.compile import compile_kernels

    try:
        elfs = co.launcher_code_objects(exe)
    except co.CodeObjectError:
        compile_kernels([(exe, spec.abi(key))])
        elfs = co.launcher_code_objects(exe)
    return spec.gate(elfs), co.kernel_names(exe)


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


def _build_one(spec: AotKernels, key, device, stream) -> None:
    """``key``'s entry built (or found) and its verdict kept: by the child
    that compiled the entry, else waited for, else read here."""
    path = _verdict_path(spec, key)
    if path.exists():  # another builder's, entry and verdict
        return
    made = []

    def make():
        made.append(spec.build(key))
        return made[-1]

    args = (*spec.abi(key).zeros(), stream)
    aot_cache(spec).launch((spec.entry_key(key), device), make, *args)
    # compiled here: the gate reads this compile's code objects; else the
    # entry was another builder's, whose verdict follows it
    if made and _compiled_here(made[-1]):
        _write_verdict(path, _gate(spec, key, made[-1]))
        return
    deadline = time.monotonic() + _VERDICT_WAIT_S
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(0.5)
    if not path.exists():
        exe = made[-1] if made else spec.build(key)
        _write_verdict(path, _gate(spec, key, exe))


def _build_main(path: str) -> int:
    """The child of ``_spawn_build``."""
    import flydsl.expr as fx

    fingerprint = _aot_module("aot_cache").fingerprint

    with open(path, "rb") as f:
        job = pickle.load(f)
    os.unlink(path)
    spec = job["spec"]
    if fingerprint() != job["fingerprint"]:
        logger.warning("%s AOT build: another fingerprint; not built", spec.what)
        return 3
    device = torch.device("cuda", job["device"])
    stream = fx.Stream(None)
    failed = 0
    for key in job["keys"]:
        try:
            _build_one(spec.for_key(key), key, device, stream)
        except Exception:
            logger.exception("%s AOT build of %s failed", spec.what, key)
            failed += 1
    return 1 if failed else 0


def _builders() -> int:
    """The build processes one preloader starts: the host's CPUs shared over
    its GPUs' ranks (a trace holds a CPU), at most 4. A rank may run several
    preloaders at once (V4.1's runners' one, which its target and draft
    share, beside its standalone indexer's and its LM head's), each with
    this many."""
    per_rank = (os.cpu_count() or 1) // (8 * max(torch.cuda.device_count(), 1))
    return max(1, min(4, per_rank))


def _load(handle, args) -> bool:
    """``handle``'s entry loaded into this process without a launch; False
    where there is none to load (the key is left to ``StepKernels``)."""
    return _aot_module("aot_launch").preload_bound(handle, args) is not None


class AotPreloader:
    """``keys`` (the ones the wait is on first), built by child processes a
    rank and loaded by one background thread; ``StepKernels`` takes their
    launchers (``launchers``)."""

    def __init__(self, spec: AotKernels | AotFamily, keys) -> None:
        self.spec, self.what = spec, spec.what
        self.keys = list(keys)
        self.device = torch.cuda.current_device()
        self.handles = {
            key: launcher_for(spec.for_key(key), key, self.device) for key in self.keys
        }
        # key -> (gate refusal or None, kernel names), loaded keys only
        self.verdicts = {}
        self._done = threading.Event()
        self._started = None
        # past the wait's budget: every key is left to StepKernels from then
        # on, whatever the thread still loads
        self._late = False

    def start(self) -> AotPreloader:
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
            target=self._work,
            args=(orders,),
            name=f"{self.what}-aot",
            daemon=True,
        ).start()
        return self

    def _work(self, orders) -> None:
        order = orders[0]
        try:
            torch.cuda.set_device(self.device)
            children = []
            for keys in orders:
                try:
                    children.append(_spawn_build(self.spec, keys, self.device))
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
                        "are built where the runner is created",
                        self.what,
                        BUILD_TIMEOUT_S,
                    )
                    continue
                if code:
                    logger.warning("%s: AOT build process exited %d", self.what, code)
            stream = torch.cuda.current_stream(self.device)
            for key in order:
                try:
                    spec = self.spec.for_key(key)
                    path = _verdict_path(spec, key)
                    args = (*spec.abi(key).zeros(), stream)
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
        """The kernel names of ``keys``, every one held."""
        return sorted({n for key in keys for n in self.verdicts[key][1]})


class NoPreload:
    """A rank's preloader where its own could not start (``aot_keys.start``,
    the V4.1 ``runner_aot.start``), which may be on that rank alone: it holds
    no key, so the rank's ``StepKernels`` still takes each step's vote with
    its peers (not held) and every rank builds the step at its prepare. A
    None there skips the vote its peers take, and the group's collectives
    pair up wrong."""

    def launchers(self, keys):
        return None

    def names(self, keys) -> list:
        return []


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO)
    sys.exit(_build_main(sys.argv[1]))
