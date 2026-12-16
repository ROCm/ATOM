# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The standalone V4.1 indexer's kernels, built in the background
(``aot_preload``) from the model's install: every decode width the graphs
take needs its kernels before its first step.

The V4.1 specifics: the keys (``KeyPlan``'s, the slowest kinds first), the
builder (``kernel.build_indexer``) and its arguments (``build.ABI``). An
entry and its verdict are keyed on the build key and the indexer's sources
(``build.SOURCES``: the poll spacing included), the cache on those sources
and the variables they read.
"""

import dataclasses
from pathlib import Path

from atom.models.deepseek_v41.mono.indexer_plan import KeyPlan
from atom.mono import polling_env
from atom.mono.dsa_indexer import build
from atom.mono.runtime.aot_preload import AotKernels, AotPreloader

# the kinds slowest to build first (TP8: ~45 s, ~16 s, ~11 s a kernel)
BUILD_ORDER = ("indexer", "full", "reindex")

_ATOM = Path(__file__).resolve().parents[3]


def entry_key(key: build.IndexerBuild) -> tuple:
    """An AOT entry's key: the build key's values and the indexer's sources
    (``build.SOURCES``, as the JIT key has them: ``build_key.key_tuple``)."""
    return (dataclasses.astuple(key), build.SOURCES)


def _build(key: build.IndexerBuild):
    """``key``'s FlyDSL launcher, built afresh."""
    from atom.mono.dsa_indexer import kernel

    return kernel.build_indexer(key)


def _abi(key: build.IndexerBuild):
    """The arguments every indexer launcher takes."""
    return build.ABI


# filed under the sources ``build.SOURCES`` hashes (``build.SOURCE_PATHS``:
# ``atom/mono`` and the FP4 cache addressing) and the variables they read (``ATOM_MONO_POLL_SLEEP_UNITS``:
# ``polling.py`` bakes it into the kernels' ``s_sleep``)
KERNELS = AotKernels(
    what="V4.1 Mono indexer",
    name="atom_v41_mono_indexer",
    sources=tuple(str(_ATOM / path) for path in build.SOURCE_PATHS),
    env=("ROCM_PATH", polling_env.ENV),
    entry_key=entry_key,
    build=_build,
    abi=_abi,
)


def preload_keys(plan: KeyPlan, widths) -> list:
    """``widths``' keys (those ``plan`` serves, widest first), the slowest
    kinds first (the producer and selecting one ~3x the others): the
    builders' first keys are the ones the wait is on."""
    widths = sorted({plan.width(w) for w in widths if 0 < w <= plan.rows}, reverse=True)
    kinds = sorted(plan.kinds(), key=BUILD_ORDER.index)
    return [plan.kind_key(k, w) for k in kinds for w in widths]


def preloader(plan: KeyPlan, widths) -> AotPreloader:
    """Every width's kernels, built and loaded in the background once
    started."""
    return AotPreloader(KERNELS, preload_keys(plan, widths))
