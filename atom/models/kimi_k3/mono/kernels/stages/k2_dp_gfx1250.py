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
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.rocdl import cluster
from flydsl.expr.typing import Int32, Int64, T

from atom.models.kimi_k3.mono.kernels.stages import gemv_gfx1250
from atom.models.kimi_k3.mono.kernels.stages import gemv_tdm_gfx1250 as gemv_tdm
from atom.models.kimi_k3.mono.kernels.stages import k2_dp_route_gfx1250 as dp_route
from atom.models.kimi_k3.mono.kernels.stages.gemv_layout import tdm_lds_words
from atom.models.kimi_k3.mono.sources import SOURCES
from atom.mono.device.ops import (
    CM_DEV,
    bf_hi,
    bf_lo,
    butterfly,
    hw_rsq,
    ld_dev,
    ld_i32,
    rsrc,
    st_dev,
    traced,
    uniform,
)
from atom.mono.plan.architecture import GFX1250
from atom.mono.runtime.abi import KernelAbi
from atom.utils import envs

HIDDEN = 7168
LATENT = 3584
EXPERTS = 896
THREADS = 256
WAVES = 8
WAVE_SIZE = GFX1250.wave_size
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
GROUP_ROWS_CHOICES = (32, 48, 64, 80, 96, 112, 128)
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
DP_HEAD_ABI = KernelAbi(
    (
        "x",
        "router_weight",
        "latent_weight",
        "router_logits",
        "latent",
        "bias",
        "topk_ids",
        "topk_weights",
        "valid_rows",
        "flags",
        "epochs",
        "rows",
    )
)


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
    lds,
    x,
    k,
    rows,
    w,
    w_rows,
    row0,
    out,
    out_rows,
    lane,
    wave,
    tid,
    group_rows,
    out_cache_policy=0,
):
    """``out[r, row0 : row0 + 32] = bf16(x[r] @ w[row0 : row0 + 32]^T)`` for
    every step row ``r < rows``, ``group_rows`` rows a pipeline. ``out`` is
    row-major with ``out_rows`` bf16 a row, stored at ``out_cache_policy``
    (``CM_DEV`` where other CTAs of the launch read it)."""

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
                    cache_modifier=out_cache_policy,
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


def _head_lds(group_rows: int):
    """The front's LDS (``_overlay_lds``) with the routing waves' scratch
    overlaying it too: the routing starts past the GEMV's last read and its
    cluster's last barrier."""

    slab, depth = _tdm_shape(group_rows)
    words = sum(tdm_lds_words(group_rows, TASKS, depth=depth, slab=slab))

    @fx.struct
    class GemvLds:
        gemv: fx.Array[fx.Int32, words, 16]

    @fx.struct
    class RedLds:
        red: fx.Array[fx.Float32, TASKS * (group_rows // ROWS) * ACCUMULATOR_WORDS, 16]

    @fx.struct
    class RouteLds:
        route: fx.Array[fx.Float32, WAVES * dp_route.ROUTE_WORDS, 16]

    @fx.union
    class HeadLds:
        gemv: GemvLds
        red: RedLds
        route: RouteLds

    return HeadLds


@traced
def _route_rows(
    router_logits,
    bias,
    topk_ids,
    topk_weights,
    valid_rows,
    flags,
    epochs,
    rows,
    pair,
    tid,
    lane,
    wave,
    red,
    stage=2,
):
    """A router CTA's part past its logits: its flag, the other router CTAs'
    (every row's logits then stored, at device scope), then the routing of
    rows ``pair + ROUTER_PAIRS (wave + WAVES i)``, a wave a row.

    The launch's epoch is the CTA's count of launches so far plus one: every
    router CTA counts the same launches, so they agree without the host."""
    if const_expr(stage != 0):
        _route_flags_then_rows(
            router_logits,
            bias,
            topk_ids,
            topk_weights,
            valid_rows,
            flags,
            epochs,
            rows,
            pair,
            tid,
            lane,
            wave,
            red,
            stage,
        )


@traced
def _route_flags_then_rows(
    router_logits,
    bias,
    topk_ids,
    topk_weights,
    valid_rows,
    flags,
    epochs,
    rows,
    pair,
    tid,
    lane,
    wave,
    red,
    stage,
):
    if pair < ROUTER_PAIRS:
        epoch = ld_i32(epochs, pair) + 1
        # the barrier waits out every wave's logits stores before the flag
        gpu.barrier()
        if tid == 0:
            st_dev(epoch, flags, pair)
            bo.buffer_store(epoch, rsrc(epochs), pair)
        if tid < ROUTER_PAIRS:
            flag = fx.Int32(ld_dev(flags, tid))
            while flag != epoch:
                rocdl.s_sleep(1)
                flag = fx.Int32(ld_dev(flags, tid))
        gpu.barrier()
        if const_expr(stage == 2):
            valid = uniform(ld_i32(valid_rows, 0))
            first = pair + ROUTER_PAIRS * uniform(wave)
            stride = ROUTER_PAIRS * WAVES
            count = fx.max((rows - first + (stride - 1)) // stride, fx.Int32(0))
            for i in range(fx.Int32(0), count):
                dp_route.emit_dp_route(
                    router_logits,
                    bias,
                    topk_ids,
                    topk_weights,
                    first + i * stride,
                    valid,
                    lane,
                    red + uniform(wave) * dp_route.ROUTE_WORDS,
                )


def build_dp_head(group_rows: int | None = None, stage: int = 2) -> DpProjectionKernel:
    """``build_dp_front`` and the step's routing in one launch: the front as
    there (its outputs stored at device scope), then the router CTAs route
    every row from the logits (``k2_dp_route_gfx1250``: bit for bit D's
    production ``biased_grouped_topk``) into ``topk_ids`` / ``topk_weights``
    ([rows, 16] i32 / f32). ``bias``: the router's FP32 correction bias.
    ``valid_rows``: the device's count of real rows (pad rows route to -1).
    ``flags`` / ``epochs``: ``ROUTER_PAIRS`` i32 each, zeroed once, shared by
    every head launch on the device (they run in stream order)."""

    group_rows = _group_rows(group_rows)
    head_lds = _head_lds(group_rows)
    if stage not in (0, 1, 2):
        raise ValueError(f"head stage {stage}: 0 (front only), 1 (+ flags) or 2")
    name = f"k3_k2_dp_gfx1250_head_g{group_rows}" + ("" if stage == 2 else f"_s{stage}")
    sources = SOURCES

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        x: Int64,
        router_weight: Int64,
        latent_weight: Int64,
        router_logits: Int64,
        latent: Int64,
        bias: Int64,
        topk_ids: Int64,
        topk_weights: Int64,
        valid_rows: Int64,
        flags: Int64,
        epochs: Int64,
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
        union = fx.SharedAllocator().allocate(head_lds)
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
            out_cache_policy=CM_DEV,
        )
        _route_rows(
            router_logits,
            bias,
            topk_ids,
            topk_weights,
            valid_rows,
            flags,
            epochs,
            rows,
            pair,
            tid,
            lane,
            wave,
            union.route.peek().route.ptr,
            stage,
        )

    @flyc.jit
    def launch(
        x: Int64,
        router_weight: Int64,
        latent_weight: Int64,
        router_logits: Int64,
        latent: Int64,
        bias: Int64,
        topk_ids: Int64,
        topk_weights: Int64,
        valid_rows: Int64,
        flags: Int64,
        epochs: Int64,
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
            bias,
            topk_ids,
            topk_weights,
            valid_rows,
            flags,
            epochs,
            rows,
            value_attrs=gemv_tdm.CLUSTER_LAUNCH["value_attrs"],
        ).launch(
            grid=(FRONT_CTAS,),
            block=(THREADS,),
            stream=stream,
            cluster=gemv_tdm.CLUSTER_LAUNCH["cluster"],
        )

    DP_HEAD_ABI.check(kernel, launch)
    return DpProjectionKernel(name, launch, (FRONT_CTAS,), (THREADS,), DP_HEAD_ABI)


DP_NORM_UP_ABI = KernelAbi(
    ("x", "norm_weight", "up_weight", "normed", "routed", "flags", "epochs", "rows")
)
# The routed norm's threads: two 8-element runs a thread, 256 apart, the
# order AITER's rmsnorm2d_fwd reduces a 3584-wide row in (k2_tail_gfx1250).
NORM_RUN = 8
NORM_THREADS = LATENT // (2 * NORM_RUN)


def _norm_bf16_run(pointer, element):
    """Eight bf16 from ``element`` (16 B aligned) as fp32."""
    words = fx.Vector(
        bo.buffer_load(rsrc(pointer), element // 2, vec_width=4, dtype=T.i32)
    )
    values = []
    for w in range(4):
        word = fx.Int32(words[w])
        values += [bf_lo(word), bf_hi(word)]
    return values


@traced
def _norm_row(x, norm_weight, normed, token, tid, lane, wave, squares, eps):
    """``normed[token] = rmsnorm2d_fwd(x[token], norm_weight, eps)`` in bf16,
    stored at device scope: AITER's arithmetic as ``k2_tail_gfx1250`` keeps it
    (each thread's two runs squared and summed in order, the waves'
    butterflies 1 .. 16, the eight wave sums pairwise, the mean as the sum
    times ``v_rcp_f32`` of the width, ``eps`` added in f64, ``v_rsq_f32``, and
    ``(x * (w + 0)) * rstd`` rounded at each product)."""
    from atom.models.kimi_k3.mono.kernels.stages.k2_tail_gfx1250 import (
        _normalize,
        _rcp,
    )

    live = tid < NORM_THREADS
    base = (tid % WAVE_SIZE) * NORM_RUN + (tid // WAVE_SIZE) * (
        2 * NORM_RUN * WAVE_SIZE
    )
    base = live.select(base, fx.Int32(0))
    values = []
    for run in range_constexpr(2):
        values += _norm_bf16_run(
            x, token * LATENT + base + run * (NORM_RUN * WAVE_SIZE)
        )
    square = values[0] * values[0]
    for value in values[1:]:
        square = square + value * value
    total = live.select(square, fx.Float32(0.0))
    total = butterfly(total, (1, 2, 4, 8, 16), architecture=GFX1250)
    if lane == 0:
        fx.ptr_store(total, squares + wave)
    gpu.barrier()
    sums = [fx.ptr_load(squares + w) for w in range_constexpr(WAVES)]
    pairs = [sums[2 * i] + sums[2 * i + 1] for i in range_constexpr(WAVES // 2)]
    quads = [pairs[2 * i] + pairs[2 * i + 1] for i in range_constexpr(WAVES // 4)]
    total = quads[0] + quads[1]
    mean = fx.Float32(
        fx.Float64(total * _rcp(fx.Float32(float(LATENT)))) + fx.Float64(eps)
    )
    rstd = hw_rsq(mean)
    if live:
        for run in range_constexpr(2):
            at = base + run * (NORM_RUN * WAVE_SIZE)
            gains = _norm_bf16_run(norm_weight, at)
            out = [
                _normalize(v, g, rstd)
                for v, g in zip(values[run * NORM_RUN : (run + 1) * NORM_RUN], gains)
            ]
            words = (
                fx.Vector.from_elements(out, fx.Float32)
                .to(fx.BFloat16)
                .bitcast(fx.Int32)
            )
            bo.buffer_store(
                words, rsrc(normed), (token * LATENT + at) // 2, cache_modifier=CM_DEV
            )


@traced
def _norm_and_wait(
    x, norm_weight, normed, flags, epochs, rows, bid, tid, lane, wave, squares, eps
):
    """The GEMV's prologue: CTA ``bid`` normalizes row ``bid`` (if a step
    row), publishes its flag, and waits for every step row's."""
    epoch = ld_i32(epochs, bid) + 1
    if bid < rows:
        _norm_row(x, norm_weight, normed, bid, tid, lane, wave, squares, eps)
    # the barrier waits out every wave's normed stores before the flag
    gpu.barrier()
    if tid == 0:
        st_dev(epoch, flags, bid)
        bo.buffer_store(epoch, rsrc(epochs), bid)
    if tid < rows:
        flag = fx.Int32(ld_dev(flags, tid))
        while flag != epoch:
            rocdl.s_sleep(1)
            flag = fx.Int32(ld_dev(flags, tid))
    gpu.barrier()


@traced
def _store_group(lds, accumulators, out, out_rows, row0, valid, tid, lane, wave, tiles):
    """A one-group GEMV's outputs, as ``_project_groups`` stores them."""
    task = tid // (ROWS * 8)
    local_token = tid % (ROWS * 8) // 8
    row_pair = tid % 8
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
                (token * out_rows + row0 + task * ROWS) // 2 + row_pair,
            )


def norm_up_rows(group_rows: int) -> int:
    """The widest step a ``group_rows`` norm-up build serves: one group."""
    return _group_rows(group_rows)


def build_dp_norm_up(group_rows: int, eps: float) -> DpProjectionKernel:
    """The routed norm and the latent up-projection of a step's rows in one
    launch, bit for bit AITER's ``rmsnorm2d_fwd`` followed by ``build_dp_up``:
    while the first up-weight slabs stream in, CTA ``b < rows`` normalizes
    combine row ``b`` of ``x`` into ``normed`` (bf16 [rows, 3584] scratch),
    every CTA waits for every row's flag, then the up GEMV of
    ``build_dp_up`` reads ``normed`` into ``routed``. One group: a step of at
    most ``group_rows`` rows. ``flags`` / ``epochs``: ``UP_CTAS`` i32 each,
    zeroed once, shared by every norm-up launch on the device."""

    group_rows = _group_rows(group_rows)
    overlay_lds = _overlay_lds(group_rows)
    slab, depth = _tdm_shape(group_rows)
    tiles = group_rows // ROWS
    tag = f"{eps:.0e}".replace("-", "m").replace("+", "")
    name = f"k3_k2_dp_gfx1250_norm_up_g{group_rows}_e{tag}"
    sources = SOURCES
    if group_rows > UP_CTAS:
        raise ValueError(
            f"norm-up: CTA b normalizes row b; {group_rows} rows > {UP_CTAS} CTAs"
        )

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        x: Int64,
        norm_weight: Int64,
        up_weight: Int64,
        normed: Int64,
        routed: Int64,
        flags: Int64,
        epochs: Int64,
        rows: Int32,
    ):
        _ = sources
        tid, lane, wave = _wave_lane()
        bid = fx.Int32(fx.block_idx.x)
        row0 = bid * (TASKS * ROWS)
        union = fx.SharedAllocator().allocate(overlay_lds)
        lds = SimpleNamespace(gemv=union.gemv.peek().gemv, red=union.red.peek().red)

        def prologue():
            # the token slabs' LDS (``red`` overlays it) holds no copy yet
            _norm_and_wait(
                x,
                norm_weight,
                normed,
                flags,
                epochs,
                rows,
                bid,
                tid,
                lane,
                wave,
                lds.red.ptr,
                eps,
            )

        accumulators = gemv_tdm.project(
            lds.gemv.ptr,
            normed,
            LATENT,
            group_rows,
            up_weight,
            fx.Int32(HIDDEN),
            LATENT,
            [row0, row0 + ROWS],
            lane,
            wave,
            depth=depth,
            prologue=prologue,
            x_cache_policy=CM_DEV,
            valid=fx.min(rows, fx.Int32(group_rows)),
            slab_cols=slab,
            weight_cache_policy=_KEEP_WEIGHTS,
        )
        _store_group(
            lds,
            accumulators,
            routed,
            HIDDEN,
            row0,
            fx.min(rows, fx.Int32(group_rows)),
            tid,
            lane,
            wave,
            tiles,
        )

    @flyc.jit
    def launch(
        x: Int64,
        norm_weight: Int64,
        up_weight: Int64,
        normed: Int64,
        routed: Int64,
        flags: Int64,
        epochs: Int64,
        rows: Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _ = sources
        kernel(
            x,
            norm_weight,
            up_weight,
            normed,
            routed,
            flags,
            epochs,
            rows,
            value_attrs=gemv_tdm.CLUSTER_LAUNCH["value_attrs"],
        ).launch(
            grid=(UP_CTAS,),
            block=(THREADS,),
            stream=stream,
            cluster=gemv_tdm.CLUSTER_LAUNCH["cluster"],
        )

    DP_NORM_UP_ABI.check(kernel, launch)
    return DpProjectionKernel(name, launch, (UP_CTAS,), (THREADS,), DP_NORM_UP_ABI)


SCATTER_NORM_UP_ABI = KernelAbi(
    (
        "grouped",
        "ids",
        "weights",
        "peers",
        "counters",
        "epochs",
        "norm_weight",
        "up_weight",
        "normed",
        "out",
        "flags",
        "row_epochs",
        "rank",
    )
)


@traced
def _reduce_norm_row(
    mine, ids, norm_weight, normed, token, rank, rows, bank_rows, ranks, bank,
    tid, lane, wave, squares, eps,
):  # fmt: skip
    """Own row ``token``: the ranks' partials in the bulk scatter's banks
    summed in rank order in fp32 and rounded to bf16 (``_bulk_reduce``'s
    arithmetic, a pad row zero), then ``rmsnorm2d_fwd`` of it into
    ``normed[token]`` at device scope (``_norm_row``'s arithmetic). Each
    thread reduces the two runs of eight it normalizes: no round trip of the
    routed row through memory."""
    from atom.models.kimi_k3.mono.kernels.stages import dp_moe_exchange_gfx1250 as ex
    from atom.models.kimi_k3.mono.kernels.stages.k2_tail_gfx1250 import (
        _normalize,
        _rcp,
    )

    live = tid < NORM_THREADS
    base = (tid % WAVE_SIZE) * NORM_RUN + (tid // WAVE_SIZE) * (
        2 * NORM_RUN * WAVE_SIZE
    )
    base = live.select(base, fx.Int32(0))
    scheduled = ex._live(ids, rank * rows + token)
    local = rsrc(mine)
    values = []
    for run in range_constexpr(2):
        element = base + run * (NORM_RUN * WAVE_SIZE)
        copies = [
            ex._eight(
                local,
                bank // 2 + (p * bank_rows + token) * LATENT + element,
                ex.SCOPE_SYS_LOAD,
            )
            for p in range(ranks)
        ]
        reduced = copies[0]
        for copy in copies[1:]:
            reduced = [a + b for a, b in zip(reduced, copy)]
        values += [scheduled.select(ex.bf16_round(v), fx.Float32(0.0)) for v in reduced]
    square = values[0] * values[0]
    for value in values[1:]:
        square = square + value * value
    total = live.select(square, fx.Float32(0.0))
    total = butterfly(total, (1, 2, 4, 8, 16), architecture=GFX1250)
    if lane == 0:
        fx.ptr_store(total, squares + wave)
    gpu.barrier()
    sums = [fx.ptr_load(squares + w) for w in range_constexpr(WAVES)]
    pairs = [sums[2 * i] + sums[2 * i + 1] for i in range_constexpr(WAVES // 2)]
    quads = [pairs[2 * i] + pairs[2 * i + 1] for i in range_constexpr(WAVES // 4)]
    total = quads[0] + quads[1]
    mean = fx.Float32(
        fx.Float64(total * _rcp(fx.Float32(float(LATENT)))) + fx.Float64(eps)
    )
    rstd = hw_rsq(mean)
    if live:
        for run in range_constexpr(2):
            at = base + run * (NORM_RUN * WAVE_SIZE)
            gains = _norm_bf16_run(norm_weight, at)
            out = [
                _normalize(v, g, rstd)
                for v, g in zip(values[run * NORM_RUN : (run + 1) * NORM_RUN], gains)
            ]
            words = (
                fx.Vector.from_elements(out, fx.Float32)
                .to(fx.BFloat16)
                .bitcast(fx.Int32)
            )
            bo.buffer_store(
                words, rsrc(normed), (token * LATENT + at) // 2, cache_modifier=CM_DEV
            )


def build_scatter_norm_up(
    ranks: int,
    rows: int,
    group: tuple[int, int] | None,
    bank_rows: int,
    group_rows: int,
    eps: float,
) -> DpProjectionKernel:
    """The DP TP-sliced MoE section's tail in one launch: the bulk scatter's
    push (``dp_moe_exchange_gfx1250._bulk_push``, its ``UP_CTAS`` CTAs
    ``UP_CTAS / ranks`` a destination), then CTA ``b < rows`` reduces own row
    ``b`` from the ranks' partials and normalizes it (``_reduce_norm_row``:
    the bulk reduce's then ``rmsnorm2d_fwd``'s arithmetic), every CTA waits for
    every row's flag, and the latent up-projection (``build_dp_norm_up``'s
    GEMV) writes ``out`` ``[rows, HIDDEN]`` bf16. The up weights' first slabs
    are in flight under the exchange's wait. Bit for bit the bulk scatter,
    ``rmsnorm2d_fwd`` and ``build_dp_up`` in a row.

    ``counters`` / ``epochs`` / the banks: this build's own (``ranks`` i32,
    ``UP_CTAS`` i32, ``scatter_bulk_bank_bytes(ranks, bank_rows)``), apart from
    the bulk scatter's: its chunks a destination differ. ``flags`` /
    ``row_epochs``: ``UP_CTAS`` i32 each, zeroed once."""
    from atom.models.kimi_k3.mono.kernels.stages import dp_moe_exchange_gfx1250 as ex

    if UP_CTAS % ranks:
        raise ValueError(f"{ranks} ranks do not divide {UP_CTAS} CTAs")
    chunks = UP_CTAS // ranks
    if ex.ROW_WORDS8 % chunks:
        raise ValueError(f"a row's {ex.ROW_WORDS8} words do not split in {chunks}")
    words_a_chunk = ex.ROW_WORDS8 // chunks
    if bank_rows < rows:
        raise ValueError(f"banks of {bank_rows} rows cannot take {rows}")
    group_rows = _group_rows(group_rows)
    if rows > group_rows:
        raise ValueError(f"{rows} rows: one group of {group_rows} at most")
    overlay_lds = _overlay_lds(group_rows)
    slab, depth = _tdm_shape(group_rows)
    tiles = group_rows // ROWS
    bank_bytes = ranks * bank_rows * LATENT * 2
    flags_at = 2 * bank_bytes
    tag = f"{eps:.0e}".replace("-", "m").replace("+", "")
    name = (
        f"k3_dp_moe_scatter_norm_up_r{ranks}_s{rows}_g{group_rows}_e{tag}"
        + ("" if group is None else f"_e{group[0]}x{group[1]}")
        + ("" if bank_rows == rows else f"_b{bank_rows}")
    )
    sources = SOURCES

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        grouped: Int64,
        ids: Int64,
        weights: Int64,
        peers: Int64,
        counters: Int64,
        epochs: Int64,
        norm_weight: Int64,
        up_weight: Int64,
        normed: Int64,
        out: Int64,
        flags: Int64,
        row_epochs: Int64,
        rank: Int32,
    ):
        _ = sources
        tid, lane, wave = _wave_lane()
        bid = fx.Int32(fx.block_idx.x)
        row0 = bid * (TASKS * ROWS)
        epoch = ex._epoch_of(epochs, bid)
        bank = (epoch & 1) * bank_bytes
        union = fx.SharedAllocator().allocate(overlay_lds)
        lds = SimpleNamespace(gemv=union.gemv.peek().gemv, red=union.red.peek().red)

        def prologue():
            # the token slabs' LDS (``red`` overlays it) holds no copy yet
            ex._bulk_push(
                grouped, ids, weights, peers, counters, rank, rows, bank_rows,
                group, epoch, bank, flags_at, bid, tid, ranks, chunks,
                words_a_chunk,
            )  # fmt: skip
            row_epoch = ld_i32(row_epochs, bid) + 1
            if bid < rows:
                mine = ex.load_ptr64(peers, rank)
                if tid < ranks:
                    at = mine + fx.Int64(flags_at + tid * 4)
                    flag = ex._load32_sys(at)
                    while flag < epoch:
                        rocdl.s_sleep(1)
                        flag = ex._load32_sys(at)
                gpu.barrier()
                _reduce_norm_row(
                    mine, ids, norm_weight, normed, bid, rank, rows, bank_rows,
                    ranks, bank, tid, lane, wave, lds.red.ptr, eps,
                )  # fmt: skip
            # the barrier waits out every wave's normed stores before the flag
            gpu.barrier()
            if tid == 0:
                st_dev(row_epoch, flags, bid)
                bo.buffer_store(row_epoch, rsrc(row_epochs), bid)
            if tid < rows:
                flag = fx.Int32(ld_dev(flags, tid))
                while flag != row_epoch:
                    rocdl.s_sleep(1)
                    flag = fx.Int32(ld_dev(flags, tid))
            gpu.barrier()

        accumulators = gemv_tdm.project(
            lds.gemv.ptr,
            normed,
            LATENT,
            group_rows,
            up_weight,
            fx.Int32(HIDDEN),
            LATENT,
            [row0, row0 + ROWS],
            lane,
            wave,
            depth=depth,
            prologue=prologue,
            x_cache_policy=CM_DEV,
            valid=fx.Int32(rows),
            slab_cols=slab,
            weight_cache_policy=_KEEP_WEIGHTS,
        )
        _store_group(
            lds, accumulators, out, HIDDEN, row0, fx.Int32(rows), tid, lane, wave,
            tiles,
        )  # fmt: skip
        gpu.barrier()
        ex._store_epochs(epochs, epoch, bid, tid, UP_CTAS)

    @flyc.jit
    def launch(
        grouped: Int64,
        ids: Int64,
        weights: Int64,
        peers: Int64,
        counters: Int64,
        epochs: Int64,
        norm_weight: Int64,
        up_weight: Int64,
        normed: Int64,
        out: Int64,
        flags: Int64,
        row_epochs: Int64,
        rank: Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _ = sources
        kernel(
            grouped, ids, weights, peers, counters, epochs, norm_weight,
            up_weight, normed, out, flags, row_epochs, rank,
            value_attrs=gemv_tdm.CLUSTER_LAUNCH["value_attrs"],
        ).launch(
            grid=(UP_CTAS,),
            block=(THREADS,),
            stream=stream,
            cluster=gemv_tdm.CLUSTER_LAUNCH["cluster"],
        )  # fmt: skip

    SCATTER_NORM_UP_ABI.check(kernel, launch)
    return DpProjectionKernel(name, launch, (UP_CTAS,), (THREADS,), SCATTER_NORM_UP_ABI)


# -- Wide K2-DP: four tasks a CTA, K split over a CTA pair of the TDM cluster --
#
# At c192's 64-128 rows the TDM GEMV moves every token row of every slab
# through each CTA's LDS for only 32 weight rows (two tasks), so a CTA's LDS
# traffic is (rows + 32) / 32 times its weight bytes, and it, not HBM, sets the
# time (hot weights are no faster than cold ones). Four tasks (64 weight rows)
# a CTA halve the token traffic per weight byte; splitting K in two over a
# CTA pair keeps the CTA count. The pair (cluster ranks 2 p and 2 p + 1)
# exchanges its cross-wave sums at cluster scope: each CTA finishes two of the
# four tasks.
WIDE_TASKS = 4
WIDE_COPY_TASKS = 2
WIDE_ROWS = WIDE_TASKS * ROWS
WIDE_SPLIT = 2
WIDE_SLAB = gemv_tdm.SLAB // 2
WIDE_DEPTH = 4
# buffer cache policy scope field SCOPE_SE: the TDM cluster's shader engine
CM_CLUSTER = 8
WIDE_FRONT_CTAS = (EXPERTS + LATENT) // WIDE_ROWS * WIDE_SPLIT
WIDE_UP_CTAS = HIDDEN // WIDE_ROWS * WIDE_SPLIT
assert WIDE_FRONT_CTAS % 4 == 0 and WIDE_UP_CTAS % 4 == 0
assert EXPERTS % WIDE_ROWS == 0 and LATENT % WIDE_ROWS == 0
# a CTA's hand-over: two f32 a thread a token tile
WIDE_SCRATCH_WORDS_PER_TILE = 2 * THREADS

DP_WIDE_FRONT_ABI = KernelAbi(
    (
        "x",
        "router_weight",
        "latent_weight",
        "router_logits",
        "latent",
        "scratch",
        "rows",
    )
)
DP_WIDE_UP_ABI = KernelAbi(("x", "up_weight", "routed", "scratch", "rows"))


def wide_scratch_words(group_rows: int) -> int:
    """i32 words of the pair hand-over scratch a wide launch of ``group_rows``
    needs: ``WIDE_SCRATCH_WORDS_PER_TILE`` a token tile a CTA."""
    return (
        max(WIDE_FRONT_CTAS, WIDE_UP_CTAS)
        * (group_rows // ROWS)
        * WIDE_SCRATCH_WORDS_PER_TILE
    )


def _wide_lds(group_rows: int, depth: int):
    words = sum(tdm_lds_words(group_rows, WIDE_TASKS, depth=depth, slab=WIDE_SLAB))
    if 4 * words > GFX1250.max_workgroup_lds_bytes:
        raise ValueError(
            f"wide K2-DP: {group_rows} rows at depth {depth} need {4 * words} B of LDS"
        )

    @fx.struct
    class GemvLds:
        gemv: fx.Array[fx.Int32, words, 16]

    @fx.struct
    class RedLds:
        red: fx.Array[
            fx.Float32, WIDE_TASKS * (group_rows // ROWS) * ACCUMULATOR_WORDS, 16
        ]

    @fx.union
    class WideLds:
        gemv: GemvLds
        red: RedLds

    return WideLds


@traced
def _wide_project(
    lds,
    x,
    k_full,
    rows,
    w,
    w_rows,
    row0,
    out,
    out_rows,
    scratch,
    bid,
    lane,
    wave,
    tid,
    group_rows,
    depth,
    token_mask,
):
    """``out[r, row0 : row0 + 64] = bf16(x[r] @ w[row0 : row0 + 64]^T)`` for
    the step's rows, this CTA multiplying its half of K (cluster rank parity)
    and finishing two of the four tasks with its partner's sums."""
    from flydsl.expr.rocdl import cluster as hw_cluster

    rank = gemv_tdm._uniform(rocdl.cluster_workgroup_id_x())
    half = rank & 1
    kc = k_full // WIDE_SPLIT
    tiles = group_rows // ROWS
    valid = fx.min(rows, fx.Int32(group_rows))
    mask = (fx.Int32(5) << half) if token_mask else fx.Int32(0)
    accumulators = gemv_tdm.project(
        lds.gemv.ptr,
        x + fx.Int64(half) * fx.Int64(kc * 2),
        k_full,
        group_rows,
        w + fx.Int64(half) * fx.Int64(kc * 2),
        w_rows,
        kc,
        [row0 + ROWS * t for t in range(WIDE_TASKS)],
        lane,
        wave,
        depth=depth,
        valid=valid,
        slab_cols=WIDE_SLAB,
        weight_cache_policy=_KEEP_WEIGHTS,
        copy_tasks=WIDE_COPY_TASKS,
        w_stride=k_full,
        token_mask=mask,
    )
    gpu.barrier()
    for tile in range_constexpr(tiles):
        for index in range_constexpr(WIDE_TASKS):
            gemv_gfx1250.store_accumulator(
                accumulators[index][tile],
                lds.red.ptr + (WIDE_TASKS * tile + index) * ACCUMULATOR_WORDS,
                wave,
                lane,
            )
    gpu.barrier()
    pair_task = tid // (ROWS * 8)
    local_token = tid % (ROWS * 8) // 8
    row_pair = tid % 8
    # hand the partner the tasks it finishes: the low half finishes tasks 0-1,
    # the high half tasks 2-3
    given = 2 * (1 - half) + pair_task
    for tile in range_constexpr(tiles):
        slot = lds.red.ptr + (WIDE_TASKS * tile + given) * ACCUMULATOR_WORDS
        low = gemv_gfx1250.row_sum(slot, 2 * row_pair, local_token, WAVES)
        high = gemv_gfx1250.row_sum(slot, 2 * row_pair + 1, local_token, WAVES)
        bo.buffer_store(
            fx.Vector.from_elements([low, high], fx.Float32),
            rsrc(scratch),
            ((bid * tiles + tile) * THREADS + tid) * 2,
            cache_modifier=CM_CLUSTER,
        )
    rocdl.s_wait_storecnt(0)
    hw_cluster.cluster_barrier()
    kept = 2 * half + pair_task
    partner = bid ^ 1
    for tile in range_constexpr(tiles):
        token = tile * ROWS + local_token
        slot = lds.red.ptr + (WIDE_TASKS * tile + kept) * ACCUMULATOR_WORDS
        low = gemv_gfx1250.row_sum(slot, 2 * row_pair, local_token, WAVES)
        high = gemv_gfx1250.row_sum(slot, 2 * row_pair + 1, local_token, WAVES)
        theirs = fx.Vector(
            bo.buffer_load(
                rsrc(scratch),
                ((partner * tiles + tile) * THREADS + tid) * 2,
                vec_width=2,
                dtype=T.f32,
                cache_modifier=CM_CLUSTER,
            )
        )
        if token < valid:
            bo.buffer_store(
                fx.Vector.from_elements(
                    [low + fx.Float32(theirs[0]), high + fx.Float32(theirs[1])],
                    fx.Float32,
                )
                .to(fx.BFloat16)
                .bitcast(fx.Int32)[0],
                rsrc(out),
                (token * out_rows + row0 + kept * ROWS) // 2 + row_pair,
            )


def _wide_group_rows(group_rows: int) -> int:
    if group_rows not in (64, 80, 96, 112, 128):
        raise ValueError(f"wide K2-DP group rows {group_rows}")
    return group_rows


def build_dp_front_wide(
    group_rows: int, depth: int = WIDE_DEPTH, token_mask: bool = False
) -> DpProjectionKernel:
    """``build_dp_front``'s outputs from ``WIDE_FRONT_CTAS`` CTAs of four tasks,
    K split over each CTA pair (``_wide_project``); one group of up to
    ``group_rows`` rows. ``scratch``: ``wide_scratch_words(group_rows)`` i32.
    ``token_mask``: the pair sharing a K half multicasts its token slabs."""

    group_rows = _wide_group_rows(group_rows)
    wide_lds = _wide_lds(group_rows, depth)
    name = f"k3_k2_dp_gfx1250_front_wide_g{group_rows}_d{depth}" + (
        "_mc" if token_mask else ""
    )
    sources = SOURCES
    router_groups = EXPERTS // WIDE_ROWS

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        x: Int64,
        router_weight: Int64,
        latent_weight: Int64,
        router_logits: Int64,
        latent: Int64,
        scratch: Int64,
        rows: Int32,
    ):
        _ = sources
        tid, lane, wave = _wave_lane()
        bid = fx.Int32(fx.block_idx.x)
        row_group = bid // WIDE_SPLIT
        is_router = row_group < router_groups
        w = is_router.select(router_weight, latent_weight)
        out = is_router.select(router_logits, latent)
        w_rows = is_router.select(fx.Int32(EXPERTS), fx.Int32(LATENT))
        row0 = is_router.select(row_group, row_group - router_groups) * WIDE_ROWS
        union = fx.SharedAllocator().allocate(wide_lds)
        lds = SimpleNamespace(gemv=union.gemv.peek().gemv, red=union.red.peek().red)
        _wide_project(
            lds,
            x,
            HIDDEN,
            rows,
            w,
            w_rows,
            row0,
            out,
            w_rows,
            scratch,
            bid,
            lane,
            wave,
            tid,
            group_rows,
            depth,
            token_mask,
        )

    @flyc.jit
    def launch(
        x: Int64,
        router_weight: Int64,
        latent_weight: Int64,
        router_logits: Int64,
        latent: Int64,
        scratch: Int64,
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
            scratch,
            rows,
            value_attrs=gemv_tdm.CLUSTER_LAUNCH["value_attrs"],
        ).launch(
            grid=(WIDE_FRONT_CTAS,),
            block=(THREADS,),
            stream=stream,
            cluster=gemv_tdm.CLUSTER_LAUNCH["cluster"],
        )

    DP_WIDE_FRONT_ABI.check(kernel, launch)
    return DpProjectionKernel(
        name, launch, (WIDE_FRONT_CTAS,), (THREADS,), DP_WIDE_FRONT_ABI
    )


def build_dp_up_wide(
    group_rows: int, depth: int = WIDE_DEPTH, token_mask: bool = False
) -> DpProjectionKernel:
    """``build_dp_up``'s outputs from ``WIDE_UP_CTAS`` CTAs of four tasks, K
    split over each CTA pair (``_wide_project``)."""

    group_rows = _wide_group_rows(group_rows)
    wide_lds = _wide_lds(group_rows, depth)
    name = f"k3_k2_dp_gfx1250_up_wide_g{group_rows}_d{depth}" + (
        "_mc" if token_mask else ""
    )
    sources = SOURCES

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(x: Int64, up_weight: Int64, routed: Int64, scratch: Int64, rows: Int32):
        _ = sources
        tid, lane, wave = _wave_lane()
        bid = fx.Int32(fx.block_idx.x)
        row0 = bid // WIDE_SPLIT * WIDE_ROWS
        union = fx.SharedAllocator().allocate(wide_lds)
        lds = SimpleNamespace(gemv=union.gemv.peek().gemv, red=union.red.peek().red)
        _wide_project(
            lds,
            x,
            LATENT,
            rows,
            up_weight,
            fx.Int32(HIDDEN),
            row0,
            routed,
            HIDDEN,
            scratch,
            bid,
            lane,
            wave,
            tid,
            group_rows,
            depth,
            token_mask,
        )

    @flyc.jit
    def launch(
        x: Int64,
        up_weight: Int64,
        routed: Int64,
        scratch: Int64,
        rows: Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _ = sources
        kernel(
            x,
            up_weight,
            routed,
            scratch,
            rows,
            value_attrs=gemv_tdm.CLUSTER_LAUNCH["value_attrs"],
        ).launch(
            grid=(WIDE_UP_CTAS,),
            block=(THREADS,),
            stream=stream,
            cluster=gemv_tdm.CLUSTER_LAUNCH["cluster"],
        )

    DP_WIDE_UP_ABI.check(kernel, launch)
    return DpProjectionKernel(name, launch, (WIDE_UP_CTAS,), (THREADS,), DP_WIDE_UP_ABI)
