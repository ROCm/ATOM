# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The V4.1 mono runners' kernels (the target's and the DSpark draft's),
built in the background from the model's install (``aot_preload``, through
``aot_keys``), as the standalone indexer's are (``indexer_aot``).

The keys are a plan's at the widths its graphs take: the install's plan
(``runner.target_plan`` / ``draft_runner.draft_plan``) with its scratch
placed as the runner places it (``StepPlan.with_scratch_placed``, before any
bind trims a launch), at each captured width it runs (``plan_widths``). A
key a runner names that the preloader does not hold -- a launch a bind
changed, an eager width, a failed build -- makes that step build where the
runner is created, as without it (``StepKernels``).
``ATOM_MONO_AOT_PRELOAD=0`` builds every step there.
"""

import logging
from dataclasses import replace

from atom.models.deepseek_v41.mono.sources import SOURCE_PATHS
from atom.mono.runtime import aot_keys
from atom.mono.runtime.aot_preload import AotPreloader, NoPreload
from atom.utils import envs

logger = logging.getLogger("atom")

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

# the variables the sources read beyond ``ROCM_PATH`` and the poll spacing:
# none reaches a runner build (the gfx1250 runner's, its XNACK report among
# them, and the hi path's, the contract harness's model path), but aiter's
# cache keys every variable its sources read by name, so a new one there is
# declared here (tests/compile_only/test_mono_runner_aot_builders.py)
ENV = ("ARCH", "HSA_XNACK", "MODEL")

# filed under the sources every V4.1 build's JIT key carries (``sources``)
KERNELS = aot_keys.step_kernels(
    "V4.1 mono", "atom_v41_mono_runner", SOURCE_PATHS, BUILDERS, ENV
)


def graph_rows(config, block_rows: int = 0) -> list[int]:
    """The rows of the decode graphs: each captured batch size
    (``aot_keys.capture_sizes``: those the scheduler fills) times a
    request's rows. The DSpark draft's (``block_rows``): its block, a graph's
    requests one each (``MonoDraftModel.block_backbone``). The target's: its
    draft tokens and one, and the declared list taken as rows too
    (``indexer_dispatch.graph_widths``), up to the batches the scheduler
    fills."""
    sizes = aot_keys.capture_sizes(config)
    if block_rows:
        return sorted({s * block_rows for s in sizes})
    from atom.models.deepseek_v41.mono.indexer_dispatch import graph_widths

    per = aot_keys.request_rows(config)
    most = aot_keys.max_requests(config) * per
    return sorted(
        {s * per for s in sizes} | {w for w in graph_widths(config) if w <= most}
    )


def plan_widths(plan, sizes) -> list[int]:
    """The widths of ``sizes`` (the graphs' rows) ``plan`` runs: each within
    its widest step, the DSpark draft's down to whole blocks (as
    ``contract.plan_widths``)."""
    block = plan.block_rows
    if not block:
        return sorted({s for s in sizes if 0 < s <= plan.max_rows})
    return sorted({min(s, plan.max_rows) // block * block for s in sizes} - {0})


def preload_keys(plan, widths) -> list:
    """``plan``'s keys at ``widths`` (its scratch placed), widest first.
    Where the runner may bind the peer embedding (``_bind_embedding``: TP >
    1, no DP attention; decided at its bind, after this), with it and
    without: the draft's first K1 reads its rows (``embed_in``), the
    target's keys do not (taken once)."""
    placed = plan.with_scratch_placed()
    peer = (True, False) if plan.tp > 1 and plan.dp == 1 else (placed.embed_peer,)
    plans = [replace(placed, embed_peer=e) for e in peer]
    return aot_keys.step_keys(
        lambda s: [key for p in plans for key in p.kernels(s)], widths
    )


def preloader(plan, widths) -> AotPreloader:
    """``plan``'s keys at ``widths``, built and loaded in the background once
    started."""
    return AotPreloader(KERNELS, preload_keys(plan, widths))


def start(plan, config, what: str, takes=None) -> AotPreloader | NoPreload | None:
    """``plan``'s preloader at the widths of ``config``'s graphs it runs
    (``graph_rows``) and its model routes to its runner (``takes(rows)``;
    None: every one), started; None where it is switched off or runs no
    width; a ``NoPreload`` where it cannot start (logged), so the rank still
    votes with its peers (``aot_keys.start``): the runner then builds every
    step where it is created, as without it."""
    if plan is None or not envs.ATOM_MONO_AOT_PRELOAD:
        return None
    try:
        widths = plan_widths(plan, graph_rows(config, plan.block_rows))
        widths = [w for w in widths if takes is None or takes(w)]
        return preloader(plan, widths).start() if widths else None
    except Exception:
        logger.exception("%s: AOT preload not started; built at creation", what)
        return NoPreload()
