# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""K2-DP: the MoE layer's BF16 latent projections on one rank of K3's decode
instance (DP attention, EP MoE through MegaMoE: TP 1), as TDM GEMV launches.

The production path runs them as three BF16 GEMMs that gfx1250 has no tuned
kernel for (LLM-Booster #738, c512: the router at 0.8 TB/s, the latent down at
1.2 and the latent up at 2.7, ~80 us of each MoE layer's step):

* the front (``build_dp_front``): ``router_logits = x @ gate^T`` (896 rows) and
  ``latent = x @ routed_expert_down_proj^T`` (3584 rows), both bf16, from one
  read of ``x``, the MLP-side AttnRes output;
* the up (``build_dp_up``): ``routed = normed @ routed_expert_up_proj^T`` (7168
  rows), behind the routed norm.

Each output is the f32 WMMA sum of its row rounded to bf16 once, as the
production GEMMs leave it (their summation order differs). Rows past the
step's are neither read nor written.

A CTA owns two 16-row tasks of one weight (``gemv_tdm_gfx1250.project``) and
walks the step's rows in groups of ``group_rows``: each group one TDM pipeline
over its rows, the weights re-read past the first (kept in L2 for that), its
outputs stored before the next group starts. The step's row count is a kernel
argument, so one build serves every width up to ``MAX_ROWS``.
"""

from dataclasses import dataclass
from types import SimpleNamespace

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import gpu, range_constexpr
from flydsl.expr.rocdl import cluster
from flydsl.expr.typing import Int32, Int64

from atom.models.kimi_k3.mono.kernels.stages import gemv_gfx1250
from atom.models.kimi_k3.mono.kernels.stages import gemv_tdm_gfx1250 as gemv_tdm
from atom.models.kimi_k3.mono.kernels.stages.gemv_layout import tdm_lds_words
from atom.models.kimi_k3.mono.sources import SOURCES
from atom.mono.device.ops import rsrc, traced
from atom.mono.plan.architecture import GFX1250
from atom.mono.runtime.abi import KernelAbi
from atom.utils import envs

HIDDEN = 7168
LATENT = 3584
EXPERTS = 896
THREADS = 256
WAVES = 8
ROWS = 16
# Token rows one TDM pipeline holds: four M16 tiles by default, the widest
# ``gemv_tdm.project`` is measured for. 80 (five) still fits its LDS with both
# token slabs and every weight stage, and walks a 160-row step in two groups,
# reading the weights twice rather than three times. 96 (six) fits once the
# pipeline keeps two weight slabs ahead instead of three; 112 (seven) and 128
# (eight) once its slabs are half as wide (``_tdm_shape``): steps of c192's
# ~16-25 requests x a k=4 verify then read the weights once. The host builds
# the sizes its width policy uses (``mono.k2_dp.WIDTH_POLICY``).
GROUP_ROWS = 64
GROUP_ROWS_CHOICES = (64, 80, 96, 112, 128)
# The widest step the buffers are sized for (a DP rank's rows: running requests
# times the verify width). Wider steps take the production GEMMs.
MAX_ROWS = 512
ACCUMULATOR_WORDS = WAVES * GFX1250.wave_size * gemv_gfx1250.ACCUMULATOR_ELEMENTS
# A CTA's two tasks; the epilogue gives a tile's two tasks a round of threads:
# thread t finishes task t // 128, token t % 128 // 8, rows 2 (t % 8) and + 1.
TASKS = 2
assert THREADS == TASKS * ROWS * 8
# Copies of the weights stay in L2: a CTA reads its 2 x 16 rows once a group.
_KEEP_WEIGHTS = 0

ROUTER_PAIRS = EXPERTS // (TASKS * ROWS)
LATENT_PAIRS = LATENT // (TASKS * ROWS)
FRONT_CTAS = ROUTER_PAIRS + LATENT_PAIRS
UP_CTAS = HIDDEN // (TASKS * ROWS)
# The TDM GEMV launches in clusters; every CTA of a cluster walks the same
# groups and slabs, so they meet at every cluster barrier.
assert FRONT_CTAS % 4 == 0 and UP_CTAS % 4 == 0

DP_FRONT_ABI = KernelAbi(
    ("x", "router_weight", "latent_weight", "router_logits", "latent", "rows")
)
DP_UP_ABI = KernelAbi(("x", "up_weight", "routed", "rows"))


@dataclass(frozen=True)
class DpProjectionKernel:
    name: str
    launcher: object
    grid: tuple[int]
    block: tuple[int]
    abi: KernelAbi
    launch_count: int = 1


# ``(slab, depth)`` by group rows in place of ``_tdm_shape``'s choice: for
# measuring other pipelines, never set in serving.
_TDM_SHAPE_OVERRIDE: dict[int, tuple[int, int]] = {}
# Half slabs' weight depth: 4 slabs of 256 columns hold the bytes 2 full slabs
# do; 6 and 8 measured no faster.
HALF_SLAB_DEPTH = 4


def _tdm_shape(group_rows: int) -> tuple[int, int]:
    """``(slab, depth)`` of a group's TDM pipeline: the K columns a slab, and the
    weight slabs it keeps in flight ahead of the one it multiplies.
    ``gemv_tdm``'s 512-column slabs at its default depth where the group's two
    token slabs and every weight stage fit a CTA's LDS, else at depth 2 (a
    96-row group: 2 x 96 token rows and 3 slabs of both tasks). Past that, half
    slabs (256 columns) at depth ``HALF_SLAB_DEPTH``: a 112-row group at 512
    fits depth 1 only, and a 128-row group none. Measured (front / up, 8 layers
    cycled): 96 rows 12.2 / 8.5 us at 512 x 2 against 12.8 / 9.0 at 256 x 4
    (twice the steps); 112 rows 13.9 / 9.4 at 256 x 4 against 16.0 / 9.7 at
    512 x 1; 128 rows 15.3 at 256 x 4, deeper no faster."""

    if group_rows in _TDM_SHAPE_OVERRIDE:
        return _TDM_SHAPE_OVERRIDE[group_rows]
    for slab, depth in (
        (gemv_tdm.SLAB, gemv_tdm.DEPTH),
        (gemv_tdm.SLAB, 2),
        (gemv_tdm.SLAB // 2, HALF_SLAB_DEPTH),
    ):
        words = sum(tdm_lds_words(group_rows, TASKS, depth=depth, slab=slab))
        if 4 * words <= GFX1250.max_workgroup_lds_bytes:
            return slab, depth
    raise ValueError(f"K2-DP group rows {group_rows}: no TDM pipeline fits the LDS")


def _overlay_lds(group_rows: int):
    """The CTA's LDS: the GEMV's, with both tasks' accumulators of every tile
    of a group overlaying it (the two do not fit side by side): they are written
    once every wave is past its last read of it."""

    slab, depth = _tdm_shape(group_rows)
    words = sum(tdm_lds_words(group_rows, TASKS, depth=depth, slab=slab))
    if 4 * words > GFX1250.max_workgroup_lds_bytes:
        raise ValueError(
            f"K2-DP group rows {group_rows}: slab {slab} at depth {depth} needs "
            f"{4 * words} B of LDS"
        )

    @fx.struct
    class GemvLds:
        gemv: fx.Array[fx.Int32, words, 16]

    @fx.struct
    class RedLds:
        red: fx.Array[fx.Float32, TASKS * (group_rows // ROWS) * ACCUMULATOR_WORDS, 16]

    @fx.union
    class OverlayLds:
        gemv: GemvLds
        red: RedLds

    return OverlayLds


def _group_rows(group_rows: int | None) -> int:
    """``group_rows``, else ``ATOM_KIMI_MONO_DP_GROUP_ROWS`` where it forces one
    (0 leaves the choice to the host's width policy), else ``GROUP_ROWS``."""
    if group_rows is None:
        group_rows = envs.ATOM_KIMI_MONO_DP_GROUP_ROWS or GROUP_ROWS
    rows = group_rows
    if rows not in GROUP_ROWS_CHOICES:
        raise ValueError(f"K2-DP group rows {rows}: not one of {GROUP_ROWS_CHOICES}")
    return rows


@traced
def _project_groups(
    lds, x, k, rows, w, w_rows, row0, out, out_rows, lane, wave, tid, group_rows
):
    """``out[r, row0 : row0 + 32] = bf16(x[r] @ w[row0 : row0 + 32]^T)`` for
    every step row ``r < rows``, ``group_rows`` rows a pipeline. ``out`` is
    row-major with ``out_rows`` bf16 a row."""

    task = tid // (ROWS * 8)
    local_token = tid % (ROWS * 8) // 8
    row_pair = tid % 8
    tiles = group_rows // ROWS
    groups = (rows + (group_rows - 1)) // group_rows
    for group in range(fx.Int32(0), groups):
        first = group * group_rows
        valid = fx.min(rows - first, fx.Int32(group_rows))
        accumulators = gemv_tdm.project(
            lds.gemv.ptr,
            x + fx.Int64(first) * fx.Int64(k * 2),
            k,
            group_rows,
            w,
            w_rows,
            k,
            [row0, row0 + ROWS],
            lane,
            wave,
            depth=_tdm_shape(group_rows)[1],
            valid=valid,
            slab_cols=_tdm_shape(group_rows)[0],
            weight_cache_policy=_KEEP_WEIGHTS,
        )
        # Every wave past its last read of the GEMV's LDS, which ``red`` overlays.
        gpu.barrier()
        for tile in range_constexpr(tiles):
            for index in range_constexpr(TASKS):
                gemv_gfx1250.store_accumulator(
                    accumulators[index][tile],
                    lds.red.ptr + (TASKS * tile + index) * ACCUMULATOR_WORDS,
                    wave,
                    lane,
                )
        gpu.barrier()
        for tile in range_constexpr(tiles):
            token = tile * ROWS + local_token
            if token < valid:
                slot = lds.red.ptr + (TASKS * tile + task) * ACCUMULATOR_WORDS
                low = gemv_gfx1250.row_sum(slot, 2 * row_pair, local_token, WAVES)
                high = gemv_gfx1250.row_sum(slot, 2 * row_pair + 1, local_token, WAVES)
                bo.buffer_store(
                    fx.Vector.from_elements([low, high], fx.Float32)
                    .to(fx.BFloat16)
                    .bitcast(fx.Int32)[0],
                    rsrc(out),
                    ((first + token) * out_rows + row0 + task * ROWS) // 2 + row_pair,
                )
        # The cluster's next group multicasts its first token slab into every
        # CTA's LDS, ``red`` included: no CTA may still be reading it.
        cluster.cluster_barrier()


def _wave_lane():
    tid = fx.thread_idx.x
    return tid, tid % GFX1250.wave_size, tid // GFX1250.wave_size


def build_dp_front(group_rows: int | None = None) -> DpProjectionKernel:
    """The router logits and the latent of a step's rows in one launch: CTA
    ``p < ROUTER_PAIRS`` owns router rows ``[32 p, 32 p + 32)``, the others
    latent rows ``[32 (p - ROUTER_PAIRS), + 32)``."""

    group_rows = _group_rows(group_rows)
    overlay_lds = _overlay_lds(group_rows)
    name = f"k3_k2_dp_gfx1250_front_g{group_rows}"
    sources = SOURCES

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        x: Int64,
        router_weight: Int64,
        latent_weight: Int64,
        router_logits: Int64,
        latent: Int64,
        rows: Int32,
    ):
        _ = sources
        tid, lane, wave = _wave_lane()
        pair = fx.Int32(fx.block_idx.x)
        is_router = pair < ROUTER_PAIRS
        w = is_router.select(router_weight, latent_weight)
        out = is_router.select(router_logits, latent)
        w_rows = is_router.select(fx.Int32(EXPERTS), fx.Int32(LATENT))
        row0 = is_router.select(pair, pair - ROUTER_PAIRS) * (TASKS * ROWS)
        union = fx.SharedAllocator().allocate(overlay_lds)
        lds = SimpleNamespace(gemv=union.gemv.peek().gemv, red=union.red.peek().red)
        _project_groups(
            lds,
            x,
            HIDDEN,
            rows,
            w,
            w_rows,
            row0,
            out,
            w_rows,
            lane,
            wave,
            tid,
            group_rows,
        )

    @flyc.jit
    def launch(
        x: Int64,
        router_weight: Int64,
        latent_weight: Int64,
        router_logits: Int64,
        latent: Int64,
        rows: Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _ = sources
        kernel(
            x,
            router_weight,
            latent_weight,
            router_logits,
            latent,
            rows,
            value_attrs=gemv_tdm.CLUSTER_LAUNCH["value_attrs"],
        ).launch(
            grid=(FRONT_CTAS,),
            block=(THREADS,),
            stream=stream,
            cluster=gemv_tdm.CLUSTER_LAUNCH["cluster"],
        )

    DP_FRONT_ABI.check(kernel, launch)
    return DpProjectionKernel(name, launch, (FRONT_CTAS,), (THREADS,), DP_FRONT_ABI)


def build_dp_up(group_rows: int | None = None) -> DpProjectionKernel:
    """The latent up-projection of a step's normed rows: CTA ``p`` owns rows
    ``[32 p, 32 p + 32)`` of the ``[HIDDEN, LATENT]`` weight."""

    group_rows = _group_rows(group_rows)
    overlay_lds = _overlay_lds(group_rows)
    name = f"k3_k2_dp_gfx1250_up_g{group_rows}"
    sources = SOURCES

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(x: Int64, up_weight: Int64, routed: Int64, rows: Int32):
        _ = sources
        tid, lane, wave = _wave_lane()
        row0 = fx.Int32(fx.block_idx.x) * (TASKS * ROWS)
        union = fx.SharedAllocator().allocate(overlay_lds)
        lds = SimpleNamespace(gemv=union.gemv.peek().gemv, red=union.red.peek().red)
        _project_groups(
            lds,
            x,
            LATENT,
            rows,
            up_weight,
            fx.Int32(HIDDEN),
            row0,
            routed,
            fx.Int32(HIDDEN),
            lane,
            wave,
            tid,
            group_rows,
        )

    @flyc.jit
    def launch(
        x: Int64,
        up_weight: Int64,
        routed: Int64,
        rows: Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _ = sources
        kernel(
            x,
            up_weight,
            routed,
            rows,
            value_attrs=gemv_tdm.CLUSTER_LAUNCH["value_attrs"],
        ).launch(
            grid=(UP_CTAS,),
            block=(THREADS,),
            stream=stream,
            cluster=gemv_tdm.CLUSTER_LAUNCH["cluster"],
        )

    DP_UP_ABI.check(kernel, launch)
    return DpProjectionKernel(name, launch, (UP_CTAS,), (THREADS,), DP_UP_ABI)
