# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The Kimi-K3 mono runner's kernels -- each mono layer's K1 and K2, and the
DSA indexer's it hosts -- built in the background (``aot_preload``, through
``aot_keys``), as V4.1's runners' (``deepseek_v41.mono.runner_aot``).

The plan (``K3Plan``) is bound with the weights and the KDA state pools, so
the preload starts at the runner's bind, before its first step's
``prepare``: the plan's keys at each decode graph's step (``graph_steps``).
A start whose entries are on disk loads them without a trace. A key the
preloader does not hold (an eager width, a failed build) makes its step
build at its prepare, as without it; ``ATOM_MONO_AOT_PRELOAD=0`` builds
every step there.
"""

from atom.models.kimi_k3.mono.config import MAX_QLEN
from atom.mono.runtime import aot_keys

# the modules registering the runner's key types (``kernels.builds``): K1's,
# K2's and the DSA indexer's (whose key type ``dsa_indexer.build`` holds)
BUILDERS = (
    "atom.models.kimi_k3.mono.kernels.attention.kda",
    "atom.models.kimi_k3.mono.kernels.layer",
    "atom.mono.dsa_indexer.kernel",
)

# the sources its builds' JIT keys carry: K3's (``sources.SOURCES``) and the
# DSA indexer's (``dsa_indexer.build.SOURCE_PATHS``)
SOURCE_PATHS = ("mono", "models/kimi_k3/mono", "model_ops/indexer/layout.py")

# the variables the sources read beyond ``ROCM_PATH`` and the poll spacing,
# which aiter's cache keys by name
# (tests/compile_only/test_mono_runner_aot_builders.py)
ENV = ()

KERNELS = aot_keys.step_kernels(
    "Kimi-K3 mono", "atom_k3_mono_runner", SOURCE_PATHS, BUILDERS, ENV
)


def graph_steps(config, max_rows: int) -> list[tuple[int, int]]:
    """The decode graphs' steps within ``max_rows``, as ``plan.step_shape``
    names them -- ``(rows, query length)``: a verify's draft tokens and one
    a request, else one (``aot_keys.request_rows``)."""
    qlen = aot_keys.request_rows(config)
    if qlen > MAX_QLEN:
        return []
    return [(rows, qlen) for rows in aot_keys.graph_rows(config) if rows <= max_rows]


def start(plan, max_rows: int):
    """``plan``'s preloader at the decode graphs' steps, started
    (``aot_keys.start``)."""
    from atom.config import get_current_atom_config

    return aot_keys.start(
        KERNELS,
        plan.kernels,
        lambda: graph_steps(get_current_atom_config(), max_rows),
    )
