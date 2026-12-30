# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The V4.1 mono runners' kernels (the target's and the DSpark draft's),
built in the background from the model's install (``aot_preload``, through
``aot_keys``), as the standalone indexer's are (``indexer_aot``).

The keys are the install's plans' (``runner.target_plan`` /
``draft_runner.draft_plan``) with their scratch placed as the runner places
it (``StepPlan.with_scratch_placed``, before any bind trims a launch), at
each width of the decode graphs it runs (``StepPlan.widths``), in one
preloader both runners take. A key a runner names that the preloader does
not hold -- a launch a bind changed, an eager width, a failed build -- makes
that step build where the runner is created, as without it
(``StepKernels``).
"""

from collections.abc import Callable
from dataclasses import replace

from atom.mono.runtime import aot_keys
from atom.mono.runtime.aot_preload import AotPreloader, NoPreload

# the modules registering the V4.1 runners' key types (``kernels.builds``):
# every build ``StepPlan.kernels`` names, which leaves out the LM head's (the
# head preloads and gates its own: ``MonoLmHead.prepare``)
# (tests/compile_only/test_deepseek_v41_mono_runner_aot.py)
BUILDERS = tuple(
    f"atom.models.deepseek_v41.mono.kernels.{name}"
    for name in (
        "attn_pre",
        "attn_post",
        "col_gather",
        "compress",
        "draft_ctx",
        "draft_head",
        "engram",
        "layer",
        "layer_post",
        "layer_run",
        "moe",
    )
)

# filed under the files the builders import (``aot_keys.step_kernels``)
KERNELS = aot_keys.step_kernels("V4.1 mono", "atom_v41_mono_runner", BUILDERS)


def runner_keys(plan, peer_embedding_fits: bool) -> Callable[[int], list]:
    """A runner's keys at a width: ``plan``'s, its scratch placed. Where its
    group can read the embedding from every rank's shard
    (``peer_embedding_fits``, ``peer_embedding.peer_embedding_fits``'s
    answer; the ranks may still refuse it at the bind) with the peer gather
    and without, else without: the draft's first K1 reads its rows
    (``embed_in``), the target's keys do not (taken once)."""
    placed = plan.with_scratch_placed()
    peer = (True, False) if peer_embedding_fits else (False,)
    plans = [replace(placed, embed_peer=e) for e in peer]
    return lambda width: [key for p in plans for key in p.kernels(width)]


def start(config, runners) -> AotPreloader | NoPreload:
    """One preloader of ``runners``' keys, started (``aot_keys.start``),
    which the target's and the DSpark draft's runners both take: one budget
    of build processes (``aot_preload._builders``). ``runners`` each ``(plan,
    peer_embedding_fits, serves)``: its plan, whether its group can read the
    embedding from the peers' shards (``runner_keys``), and whether its
    model routes a step of ``rows`` rows to it (``serves(rows)``; None:
    every one). Its keys at the widths of the decode graphs it runs
    (``aot_keys.graph_rows``, ``StepPlan.widths``); a step is ``(width,
    runner)``."""
    keys_of, steps = [], []
    for runner, (plan, peer_embedding_fits, serves) in enumerate(runners):
        keys_of.append(runner_keys(plan, peer_embedding_fits))
        widths = plan.widths(aot_keys.graph_rows(config, plan.block_rows))
        steps += [(w, runner) for w in widths if serves is None or serves(w)]
    return aot_keys.start(KERNELS, lambda step: keys_of[step[1]](step[0]), steps)
