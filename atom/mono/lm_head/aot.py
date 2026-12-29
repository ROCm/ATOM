# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Separate picks and ratio caches served by the same background builders."""

from pathlib import Path

from atom.mono import polling_env
from atom.mono.lm_head import kernel, ratio_launch
from atom.mono.plan.build_key import key_tuple
from atom.mono.runtime import kernels
from atom.mono.runtime.aot_preload import AotFamily, AotKernels, AotPreloader

_ATOM = Path(__file__).resolve().parents[2]


def picks_entry(key: kernel.PicksBuild) -> tuple:
    return key_tuple(key, kernel.SOURCES)


def ratio_entry(key: ratio_launch.RatioHeadBuild) -> tuple:
    return key_tuple(key, ratio_launch.SOURCES)


def _cache(name, paths, entry_key, build):
    return AotKernels(
        what="mono LM head",
        name=name,
        sources=tuple(str(_ATOM / path) for path in paths),
        env=("ROCM_PATH", polling_env.ENV),
        entry_key=entry_key,
        build=build,
        abi=kernels.abi,
    )


PICKS = _cache(
    "atom_mono_lm_head_picks", kernel.SOURCE_PATHS, picks_entry, kernel.build_lm_head
)
RATIO = _cache(
    "atom_mono_lm_head_ratio",
    ratio_launch.SOURCE_PATHS,
    ratio_entry,
    ratio_launch.build,
)
_CACHES = {kernel.PicksBuild: PICKS, ratio_launch.RatioHeadBuild: RATIO}


def cache_for(key) -> AotKernels:
    """The cache whose declared sources cover this launch."""
    return _CACHES[type(key)]


def preloader(keys) -> AotPreloader:
    """Build both modes in width order under a single worker budget."""
    return AotPreloader(AotFamily("mono LM head", cache_for), keys)
