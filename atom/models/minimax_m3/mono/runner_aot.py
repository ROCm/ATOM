# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The MiniMax-M3 mono runner's kernels -- the sparse layers' K1 (fused into
K4) and K4, and a mono dense prefix's -- built in the background
(``aot_preload``, through ``aot_keys``), as V4.1's runners'
(``deepseek_v41.mono.runner_aot``).

The plan (``M3Plan``) is bound with the weights, so the preload starts at
the runner's bind, before its first step's ``prepare``: the plan's keys at
each decode graph's width the dispatch routes to mono (``graph_rows``). A
start whose entries are on disk loads them without a trace. A key the
preloader does not hold (an eager width, a failed build) makes its step
build at its prepare, as without it; ``ATOM_MONO_AOT_PRELOAD=0`` builds
every step there.
"""

from atom.mono.runtime import aot_keys

# the modules registering the runner's key types (``kernels.builds``)
BUILDERS = (
    "atom.models.minimax_m3.mono.kernels.pre_attn",
    "atom.models.minimax_m3.mono.kernels.post_attn",
    "atom.models.minimax_m3.mono.kernels.dense_post",
)

# the sources its builds' JIT keys carry (``sources.SOURCES``)
SOURCE_PATHS = ("mono", "models/minimax_m3/mono")

# the variables the sources read beyond ``ROCM_PATH`` and the poll spacing,
# which aiter's cache keys by name
# (tests/compile_only/test_mono_runner_aot_builders.py)
ENV = ()

KERNELS = aot_keys.step_kernels(
    "MiniMax-M3 mono", "atom_m3_mono_runner", SOURCE_PATHS, BUILDERS, ENV
)


def graph_rows(config, max_rows: int) -> list[int]:
    """The decode graphs' row counts within ``max_rows``, a cudagraph's pad
    rows counted (as the dispatch routes a step)."""
    return [n for n in aot_keys.graph_rows(config) if n <= max_rows]


def start(plan):
    """``plan``'s preloader at the decode graphs' widths the dispatch routes
    to mono (``dispatch.MONO_MAX_ROWS``), started (``aot_keys.start``)."""
    from atom.config import get_current_atom_config
    from atom.models.minimax_m3.mono.dispatch import MONO_MAX_ROWS

    return aot_keys.start(
        KERNELS,
        plan.kernels,
        lambda: graph_rows(get_current_atom_config(), MONO_MAX_ROWS),
    )
