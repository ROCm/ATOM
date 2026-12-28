# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A model's DSA indexers' kernels on mono when they are its only mono
launches (``IndexerRunner.alone``), built in the background
(``aot_preload``, through ``aot_keys``), as V4.1's runners'
(``deepseek_v41.mono.runner_aot``). A host runner's (Kimi-K3's) are its
own keys, in its preloader.

A step's build is the bound indexers' (``IndexerRunner.key``), so the
preload starts at the runner's bind, before its first step's ``prepare``:
its key at each decode graph's step it serves (``graph_steps``). A start
whose entries are on disk loads them without a trace. A key the preloader
does not hold makes its step build at its prepare, as without it.
"""

from atom.model_engine.mixed_budget import num_tokens_per_req
from atom.mono.runtime import aot_keys

# the module registering the indexer's key type (``build.IxBuild``)
BUILDERS = ("atom.mono.dsa_indexer.kernel",)

# filed under the files the builder imports (``aot_keys.step_kernels``)
KERNELS = aot_keys.step_kernels("DSA indexer mono", "atom_dsa_indexer_mono", BUILDERS)


def graph_steps(config) -> list[tuple[int, int]]:
    """The decode graphs' steps, as ``dispatch.decode_qlen`` names them --
    ``(rows, query length)``: a request's tokens
    (``mixed_budget.num_tokens_per_req``)."""
    qlen = num_tokens_per_req(config)
    return [(rows, qlen) for rows in aot_keys.graph_rows(config)]


def start(runner):
    """``runner``'s preloader: its key at each decode graph's step it serves
    (``IndexerRunner.key``, None at one it does not), started
    (``aot_keys.start``)."""
    from atom.config import get_current_atom_config

    steps = graph_steps(get_current_atom_config())
    return aot_keys.start(KERNELS, lambda step: [runner.key(*step)], steps)
