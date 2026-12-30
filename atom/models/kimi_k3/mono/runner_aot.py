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
build at its prepare, as without it.
"""

from atom.model_engine.mixed_budget import num_tokens_per_req
from atom.models.kimi_k3.mono.plan import qlen_refusal
from atom.mono.runtime import aot_keys

# the modules registering the runner's key types (``kernels.builds``): K1's,
# K2's and the DSA indexer's (whose key type ``dsa_indexer.build`` holds)
BUILDERS = (
    "atom.models.kimi_k3.mono.kernels.attention.kda",
    "atom.models.kimi_k3.mono.kernels.layer",
    "atom.mono.dsa_indexer.kernel",
)

# filed under the files the builders import (``aot_keys.step_kernels``)
KERNELS = aot_keys.step_kernels("Kimi-K3 mono", "atom_k3_mono_runner", BUILDERS)


def graph_steps(config, max_rows: int) -> list[tuple[int, int]]:
    """The decode graphs' steps within ``max_rows``, as ``plan.step_shape``
    names them -- ``(rows, query length)``: a request's tokens
    (``mixed_budget.num_tokens_per_req``) -- none at a query length the
    kernels have no build for (``plan.qlen_refusal``)."""
    qlen = num_tokens_per_req(config)
    if qlen_refusal(qlen):
        return []
    return [(rows, qlen) for rows in aot_keys.graph_rows(config) if rows <= max_rows]


def start(plan, max_rows: int):
    """``plan``'s preloader at the decode graphs' steps, started
    (``aot_keys.start``)."""
    from atom.config import get_current_atom_config

    steps = graph_steps(get_current_atom_config(), max_rows)
    return aot_keys.start(KERNELS, plan.kernels, steps)
