# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Any mono runner's build keys in the AOT cache (``aot_preload``).

A runner's ``StepKernels`` builds its keys (``kernels.launcher``) where the
runner is created, and FlyDSL traces every key before its disk cache can hit:
seconds a key, on every rank, at every start. ``aot_preload`` builds them in
the background instead, from the model's install or the runner's bind, and a
start whose entries are on disk loads their objects without a trace. What it needs of a runner's
keys is what ``kernels`` already holds -- every key type's builder and
arguments (``@builds``) -- and what the JIT key holds besides the key: the
sources its builds are keyed on (``build_key.source_digest``). So one
``step_kernels`` serves every runner whose builds a frozen key decides
(``build_key``: a build compiles from its key alone):

- ``entry_key``: the key's type and fields (``dataclasses.astuple``) and the
  digest of ``source_paths``, the sources the runner's JIT key carries (its
  ``SOURCES``): a key edited or a source edited is another entry;
- ``build`` / ``abi``: the registered builder, afresh (``kernels.build``), and
  the key's arguments (``kernels.abi``), after importing ``modules`` -- the
  modules that register the runner's key types, which a build process that
  unpickles only the key would not import;
- the cache filed under the same sources (absolute paths) and the variables
  baked into the kernels: ``ROCM_PATH`` and the poll spacing
  (``polling_env.ENV``), and any the runner adds.

``step_keys`` is a runner's keys at the widths its graphs take, widest first:
the ones a cold start waits on longest come first. ``start`` starts a
runner's preloader on them, at the steps of its decode graphs
(``graph_rows``), where a plan bound with the runner names its keys only
there (Kimi-K3's, MiniMax-M3's, the DSA indexer's).
"""

import dataclasses
import functools
import importlib
import logging
from collections.abc import Callable, Iterable
from pathlib import Path

from atom.mono import polling_env
from atom.mono.plan.build_key import source_digest
from atom.mono.runtime import kernels
from atom.mono.runtime.aot_preload import AotKernels, AotPreloader, NoPreload
from atom.utils import envs

_ATOM = Path(__file__).resolve().parents[2]

logger = logging.getLogger("atom")


def _import(modules: tuple) -> None:
    """``modules`` imported: their ``@builds`` registered."""
    for name in modules:
        importlib.import_module(name)


def _entry_key(sources: str, key) -> tuple:
    """An AOT entry's key: ``key``'s type and fields and the sources digest
    ``sources``. Module-level (``functools.partial``): pickled into the build
    processes."""
    kind = type(key)
    return (f"{kind.__module__}.{kind.__qualname__}", dataclasses.astuple(key), sources)


def _build(modules: tuple, key):
    """``key``'s FlyDSL launcher, built afresh."""
    _import(modules)
    return kernels.build(key)


def _abi(modules: tuple, key):
    """The arguments ``key``'s launcher takes."""
    _import(modules)
    return kernels.abi(key)


def step_kernels(
    what: str,
    name: str,
    source_paths: tuple,
    modules: Iterable[str],
    env: tuple = (),
) -> AotKernels:
    """A runner's keys in the AOT cache ``name`` (logged as ``what``):
    ``source_paths`` its JIT key's sources (relative to the ``atom``
    package, as ``source_digest`` takes them), ``modules`` those registering
    its key types' builders, ``env`` variables its kernels read beyond
    ``ROCM_PATH`` and the poll spacing."""
    modules = tuple(modules)
    return AotKernels(
        what=what,
        name=name,
        sources=tuple(str(_ATOM / path) for path in source_paths),
        env=("ROCM_PATH", polling_env.ENV, *env),
        entry_key=functools.partial(_entry_key, source_digest(*source_paths)),
        build=functools.partial(_build, modules),
        abi=functools.partial(_abi, modules),
    )


def step_keys(kernels_of: Callable[[int], Iterable], widths) -> list:
    """Every key ``kernels_of(width)`` names at ``widths``, each once, the
    widest width's first."""
    keys = {}
    for width in sorted(set(widths), reverse=True):
        for key in kernels_of(width):
            keys.setdefault(key, None)
    return list(keys)


def request_rows(config) -> int:
    """A decode request's rows: its draft tokens and one, one without a
    speculative config."""
    spec = getattr(config, "speculative_config", None)
    return 1 + ((spec.num_speculative_tokens or 0) if spec is not None else 0)


def max_requests(config) -> int:
    """The widest decode batch the scheduler fills
    (``mixed_budget.max_schedulable_decode_bs``): ``ModelRunner`` captures no
    graph past it."""
    from atom.model_engine.mixed_budget import max_schedulable_decode_bs

    return max_schedulable_decode_bs(
        config.max_num_seqs, config.max_num_batched_tokens, request_rows(config)
    )


def capture_sizes(config) -> list[int]:
    """The capture ladder's batch sizes (``Config.capture_sizes``: the declared
    list, else the default one) ``ModelRunner`` captures: those up to
    ``max_requests``."""
    most = max_requests(config)
    return [int(s) for s in getattr(config, "capture_sizes", None) or [] if s <= most]


def graph_rows(config) -> list[int]:
    """The rows of the decode graphs: each captured batch size
    (``capture_sizes``) times a request's rows (``request_rows``), and a
    declared list taken as rows too where it is whole requests the scheduler
    fills (as ``indexer_dispatch.graph_widths``)."""
    per = request_rows(config)
    most = max_requests(config)
    declared = config.compilation_config.cudagraph_capture_sizes or []
    return sorted(
        {s * per for s in capture_sizes(config)}
        | {int(s) for s in declared if s % per == 0 and s // per <= most}
    )


def _served(kernels_of: Callable) -> Callable:
    """``kernels_of`` naming no None, and nothing at a step it refuses
    (``MonoUnsupported``): the runner refuses that step at its prepare."""
    from atom.mono.runtime.consensus import MonoUnsupported

    def served(step) -> list:
        try:
            return [key for key in kernels_of(step) if key is not None]
        except MonoUnsupported:
            return []

    return served


def start(
    spec: AotKernels, kernels_of: Callable, steps: Callable[[], Iterable]
) -> AotPreloader | NoPreload | None:
    """A runner's preloader (``StepKernels``'s): ``kernels_of``'s keys at
    ``steps()`` (``step_keys``), built and loaded in the background, started.
    None where switched off (``ATOM_MONO_AOT_PRELOAD=0``) or at no key, alike
    on every rank; where it cannot start (logged), maybe on one rank alone, a
    ``NoPreload``, so the rank still votes with its peers: the runner then
    builds each step at its prepare, as without it."""
    if not envs.ATOM_MONO_AOT_PRELOAD:
        return None
    try:
        keys = step_keys(_served(kernels_of), steps())
        return AotPreloader(spec, keys).start() if keys else None
    except Exception:
        logger.exception("%s: AOT preload not started; built at prepare", spec.what)
        return NoPreload()
