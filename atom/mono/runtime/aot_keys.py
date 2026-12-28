# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Any mono runner's build keys in the AOT cache (``aot_preload``).

A runner's ``StepKernels`` builds its keys (``kernels.launcher``) where the
runner is created, and FlyDSL traces every key before its disk cache can hit:
seconds a key, on every rank, at every start. ``aot_preload`` builds them in
the background instead, from the model's install or the runner's bind, and a
start whose entries are on disk loads their objects without a trace. What it
needs of a runner's keys is what ``kernels`` already holds: every key type's
builder and arguments (``@builds``). A loaded entry is not traced, so nothing
but its entry key and its cache's sources tell it was built from other code:
both are filed under every file the builders import
(``build_key.import_closure``). So one ``step_kernels`` serves every runner
whose builds a frozen key decides (``build_key``: a build compiles from its
key alone):

- ``entry_key``: the key's type and fields (``dataclasses.astuple``) and the
  digest of the builders' import closure: a key edited or a source edited is
  another entry;
- ``build`` / ``abi``: the registered builder, afresh (``kernels.build``), and
  the key's arguments (``kernels.abi``), after importing ``modules`` -- the
  modules that register the runner's key types, which a build process that
  unpickles only the key would not import;
- the cache filed under the same files and the variables baked into the
  kernels: ``ROCM_PATH`` and the poll spacing (``polling_env.ENV``), and any
  the runner adds.

``step_keys`` is a runner's keys at its steps, widest first: the ones a cold
start waits on longest come first. ``start`` starts a runner's preloader on
them, at the steps of its decode graphs (``graph_rows``: the batch sizes
``ModelRunner`` captures), where a plan bound with the runner names its keys
only there (Kimi-K3's, MiniMax-M3's, the DSA indexer's).
"""

import dataclasses
import functools
import importlib
import logging
from collections.abc import Callable, Iterable

from atom.model_engine.mixed_budget import captured_decode_sizes
from atom.mono import polling_env
from atom.mono.plan.build_key import import_closure, source_digest
from atom.mono.runtime import kernels
from atom.mono.runtime.aot_preload import AotKernels, AotPreloader, NoPreload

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
    what: str, name: str, modules: Iterable[str], env: tuple = ()
) -> AotKernels:
    """A runner's keys in the AOT cache ``name`` (logged as ``what``):
    ``modules`` those registering its key types' builders, the cache and
    every entry filed under the files they import (``import_closure``),
    ``env`` variables its kernels read beyond ``ROCM_PATH`` and the poll
    spacing."""
    modules = tuple(modules)
    sources = import_closure(*modules)
    return AotKernels(
        what=what,
        name=name,
        sources=sources,
        env=("ROCM_PATH", polling_env.ENV, *env),
        entry_key=functools.partial(_entry_key, source_digest(*sources)),
        build=functools.partial(_build, modules),
        abi=functools.partial(_abi, modules),
    )


def step_keys(kernels_of: Callable[[object], Iterable], steps) -> list:
    """Every key ``kernels_of(step)`` names at ``steps``, each once, the
    widest step's first (``steps`` sorted, last first: a width, or a tuple
    whose first item is one)."""
    keys = {}
    for step in sorted(set(steps), reverse=True):
        for key in kernels_of(step):
            keys.setdefault(key, None)
    return list(keys)


def num_tokens_per_req(config) -> int:
    """A decode request's tokens: its draft tokens and one, one without a
    speculative config."""
    spec = config.speculative_config
    return 1 if spec is None else 1 + spec.num_speculative_tokens


def graph_rows(config, block_rows: int = 0) -> list[int]:
    """The rows of the decode graphs ``ModelRunner`` captures, widest first:
    each captured batch size (``mixed_budget.captured_decode_sizes``, none
    under ``--enforce-eager``) times a request's tokens
    (``num_tokens_per_req``), or its block's rows for a DSpark draft
    (``block_rows``: a graph's requests one block each,
    ``MonoDraftModel.block_backbone``)."""
    tokens = num_tokens_per_req(config)
    return [s * (block_rows or tokens) for s in captured_decode_sizes(config, tokens)]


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
    spec: AotKernels, kernels_of: Callable, steps: Iterable
) -> AotPreloader | NoPreload:
    """A runner's preloader (``StepKernels``'s): ``kernels_of``'s keys at
    ``steps`` (``step_keys``), built and loaded in the background, started
    (at no key, one holding none: every rank still votes on each step). Where
    it cannot start (logged), maybe on one rank alone, a ``NoPreload``, so
    the rank still votes with its peers: the runner then builds each step at
    its prepare, as without it."""
    keys = step_keys(_served(kernels_of), steps)
    try:
        return AotPreloader(spec, keys).start()
    except Exception:
        logger.exception("%s: AOT preload not started; built at prepare", spec.what)
        return NoPreload()
