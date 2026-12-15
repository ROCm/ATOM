# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The D tail: one launch from a layer's attention core rows to what MegaMoE
takes, on one rank of K3's decode instance D (DP attention at TP 1, EP MoE).

The production path runs it as five launches (#954, c64 at 28 rows a rank:
o_proj 10.7 us, the MLP AttnRes 4.4, the router / latent down 12.2, top-k 3.2,
and their gaps, ~33.5 us a layer against ~10 us of weights). Here the phases
share one resident grid, and each phase's weights stream before it waits:

    CTA b < O_CTAS     o_proj rows ``[32 b, + 32)`` (FP8 in AITER's preshuffle,
                       E8M0 block scales) of the step's core rows: ``attn``
                       columns ``[32 b, + 32)``, stored at device scope; flag O
    CTA b < rows       after every O flag, token ``b``'s AttnRes: the prefix
                       plus ``attn`` (written back as ``prefix_out``) and the
                       bank's ``count`` blocks, scored, mixed and RMS-normed
                       by ``out_weight`` into ``y``; flag X
    CTA F0 + p         the K2-DP front's pair ``p``: router rows (p < 28) or
                       latent-down rows, BF16, their weight slabs issued
                       before the CTA waits on every row's X flag (the
                       GEMV's prologue); then ``k2_dp_gfx1250``'s routing
                       (router CTAs: AITER's ``biased_grouped_topk`` bit for
                       bit, pad rows to -1)

``attn``, ``y``, the logits and the latent cross CTAs at device scope. Every
CTA counts the launches in its ``epochs`` word, so all of them agree on the
launch's epoch with no host value; a flag carries it. The o_proj runs on BF16
core rows against the FP8 weights (no activation quant), as K2's o_proj does
on TP 8; the AttnRes is ``attn_res_gfx1250``'s arithmetic at 28 columns a
thread (two passes over the candidates: scores, then the mix).
"""

from dataclasses import dataclass
from types import SimpleNamespace

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.rocdl import cluster
from flydsl.expr.typing import Int32, Int64

from atom.models.kimi_k3.mono.kernels.stages import gemv_gfx1250
from atom.models.kimi_k3.mono.kernels.stages import gemv_tdm_gfx1250 as gemv_tdm
from atom.models.kimi_k3.mono.kernels.stages import k2_dp_gfx1250 as dp
from atom.models.kimi_k3.mono.kernels.stages import k2_dp_route_gfx1250 as dp_route
from atom.models.kimi_k3.mono.kernels.stages.attn_res_gfx1250 import (
    _seven_f32,
    _wave_sums,
)
from atom.models.kimi_k3.mono.kernels.stages.gemv_layout import tdm_lds_words
from atom.models.kimi_k3.mono.kernels.stages.k2_allreduce_gfx1250 import (
    _pack,
    _seven,
)
from atom.models.kimi_k3.mono.sources import SOURCES
from atom.mono.device.ops import (
    CM_DEV,
    butterfly,
    exp,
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

HIDDEN = dp.HIDDEN  # 7168
LATENT = dp.LATENT  # 3584
EXPERTS = dp.EXPERTS  # 896
PROJ = 12288  # the core rows at TP 1: 96 heads x 128
THREADS = dp.THREADS  # 256
WAVES = dp.WAVES  # 8
ROWS = dp.ROWS  # 16: a GEMV task's weight rows
TASKS = dp.TASKS  # 2 tasks a CTA
BLOCKS = 256  # the resident grid: a CTA a CU
O_CTAS = HIDDEN // (TASKS * ROWS)  # 224 o_proj CTAs
# the front: a router task a CTA, so the routing starts while the latent's two
# tasks a CTA still stream
ROUTER_CTAS = EXPERTS // ROWS  # 56
LATENT_CTAS = LATENT // (TASKS * ROWS)  # 112
F0 = BLOCKS - ROUTER_CTAS - LATENT_CTAS  # 88: the front's first CTA
MAX_ROWS = 64  # a step's rows: one TDM pipeline of 64 token rows
COLS = HIDDEN // THREADS  # 28 AttnRes columns a thread
SEVEN = 7
RUNS = COLS // SEVEN  # 4 runs of seven
X_BASE = O_CTAS  # flags: O[0, 224), X[224, 288), R[288, 344)
R_BASE = X_BASE + MAX_ROWS
FLAG_WORDS = R_BASE + ROUTER_CTAS
MAX_BLOCKS = 8  # the AttnRes bank blocks a layer reads at most
assert O_CTAS <= BLOCKS and F0 >= MAX_ROWS and RUNS * SEVEN == COLS
assert F0 % gemv_tdm.TDM_CLUSTER == 0 and (F0 + ROUTER_CTAS) % gemv_tdm.TDM_CLUSTER == 0

D_TAIL_ABI = KernelAbi(
    (
        "core",
        "w_o",
        "w_o_scale",
        "attn",
        "prefix",
        "blocks",
        "token_stride",
        "score_weight",
        "out_weight",
        "prefix_out",
        "y",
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
class DTailKernel:
    name: str
    launcher: object
    grid: tuple[int]
    block: tuple[int]
    abi: KernelAbi = D_TAIL_ABI


@dataclass(frozen=True)
class DTailShape:
    """A build's token rows (a multiple of 16, at most ``MAX_ROWS``) and its
    GEMVs' weight depths (slabs of each task in flight)."""

    rows: int = MAX_ROWS
    o_depth: int = gemv_tdm.FP8_DEPTH
    f_depth: int | None = None  # None: ``k2_dp``'s choice for the rows
    o_paired: bool = False  # the o_proj's FP8 slabs two a step
    f_copy_tasks: int = 1  # the front's tasks a weight copy moves

    @property
    def tiles(self) -> int:
        return self.rows // ROWS

    def front_shape(self) -> tuple[int, int]:
        slab, depth = dp._tdm_shape(self.rows)
        return slab, depth if self.f_depth is None else self.f_depth


def _gemv_words(shape: DTailShape) -> int:
    """The larger GEMV LDS of the two phases: the FP8 o_proj's and the BF16
    front's."""
    oproj = sum(
        tdm_lds_words(
            shape.rows, TASKS, True, shape.o_depth, 2 if shape.o_paired else 1
        )
    )
    slab, depth = shape.front_shape()
    front = sum(tdm_lds_words(shape.rows, TASKS, depth=depth, slab=slab))
    return max(oproj, front)


def _lds(shape: DTailShape):
    words = _gemv_words(shape)
    if 4 * words > GFX1250.max_workgroup_lds_bytes:
        raise ValueError(f"the D tail's GEMV needs {4 * words} B of LDS")

    @fx.struct
    class GemvLds:
        gemv: fx.Array[fx.Int32, words, 16]

    @fx.struct
    class RedLds:
        red: fx.Array[fx.Float32, TASKS * shape.tiles * dp.ACCUMULATOR_WORDS, 16]

    @fx.struct
    class RouteLds:
        route: fx.Array[fx.Float32, WAVES * dp_route.ROUTE_WORDS, 16]

    @fx.struct
    class MixLds:
        partial: fx.Array[fx.Float32, WAVES * 2 * (MAX_BLOCKS + 1), 16]
        total: fx.Array[fx.Float32, 2 * (MAX_BLOCKS + 1), 16]
        squares: fx.Array[fx.Float32, WAVES, 16]

    @fx.union
    class TailLds:
        gemv: GemvLds
        red: RedLds
        route: RouteLds
        mix: MixLds

    return TailLds


@traced
def _store_rows(
    lds, accumulators, out, out_rows, row0, rows, tid, wave, lane, tiles, tasks=TASKS
):
    """Both tasks' accumulators (every tile) to ``out[token, row0 + ..]`` as
    bf16, at device scope, for the tokens below ``rows`` (``k2_dp``'s
    ``_project_groups`` store)."""
    task = tid // (ROWS * 8)
    local_token = tid % (ROWS * 8) // 8
    row_pair = tid % 8
    # every wave past its last read of the GEMV's LDS, which ``red`` overlays
    gpu.barrier()
    for tile in range_constexpr(tiles):
        for index in range_constexpr(tasks):
            gemv_gfx1250.store_accumulator(
                accumulators[index][tile],
                lds.red.ptr + (TASKS * tile + index) * dp.ACCUMULATOR_WORDS,
                wave,
                lane,
            )
    gpu.barrier()
    for tile in range_constexpr(tiles):
        token = tile * ROWS + local_token
        if (token < rows) & (task < tasks):
            slot = lds.red.ptr + (TASKS * tile + task) * dp.ACCUMULATOR_WORDS
            low = gemv_gfx1250.row_sum(slot, 2 * row_pair, local_token, WAVES)
            high = gemv_gfx1250.row_sum(slot, 2 * row_pair + 1, local_token, WAVES)
            bo.buffer_store(
                fx.Vector.from_elements([low, high], fx.Float32)
                .to(fx.BFloat16)
                .bitcast(fx.Int32)[0],
                rsrc(out),
                (token * out_rows + row0 + task * ROWS) // 2 + row_pair,
                cache_modifier=CM_DEV,
            )
    # every store issued before the flag; the next multicast may overwrite LDS
    gpu.barrier()
    cluster.cluster_barrier()


@traced
def _publish(flags, word, epoch, tid):
    """The CTA's flag: after the barrier that follows its stores."""
    gpu.barrier()
    if tid == 0:
        st_dev(epoch, flags, word)


@traced
def _wait(flags, first, count, epoch, tid):
    """Until flags ``first .. first + count`` carry ``epoch`` (thread ``t``
    polls flag ``first + t``), then the CTA's barrier."""
    if tid < count:
        flag = fx.Int32(ld_dev(flags, first + tid))
        while flag != epoch:
            rocdl.s_sleep(1)
            flag = fx.Int32(ld_dev(flags, first + tid))
    gpu.barrier()


@traced
def _oproj(lds, core, w_o, w_o_scale, attn, rows, bid, tid, lane, wave, shape):
    row0 = bid * (TASKS * ROWS)
    accumulators = gemv_tdm.project(
        lds.gemv.ptr,
        core,
        PROJ,
        shape.rows,
        w_o,
        HIDDEN,
        PROJ,
        [row0, row0 + ROWS],
        lane,
        wave,
        w_scale=w_o_scale,
        depth=shape.o_depth,
        valid=rows,
        paired=shape.o_paired,
    )
    _store_rows(
        lds, accumulators, attn, HIDDEN, row0, rows, tid, wave, lane, shape.tiles
    )


def _store_seven_dev(pointer, element, values, odd: bool):
    """Seven BF16 at ``element`` at device scope: whole pairs as words, an odd
    end alone. ``odd``: the element's parity, known at trace time (a thread's
    runs start at ``28 tid + 7 r``)."""
    if not odd:
        for w in range_constexpr(3):
            bo.buffer_store(
                _pack(values[2 * w], values[2 * w + 1]),
                pointer,
                element // 2 + w,
                cache_modifier=CM_DEV,
            )
        bo.buffer_store(
            values[6].to(fx.BFloat16),
            pointer,
            element + 6,
            offset_is_bytes=False,
            cache_modifier=CM_DEV,
        )
    else:
        bo.buffer_store(
            values[0].to(fx.BFloat16),
            pointer,
            element,
            offset_is_bytes=False,
            cache_modifier=CM_DEV,
        )
        for w in range_constexpr(3):
            bo.buffer_store(
                _pack(values[2 * w + 1], values[2 * w + 2]),
                pointer,
                (element + 1) // 2 + w,
                cache_modifier=CM_DEV,
            )


@traced
def _reduce(values, lds, lane, wave, tid):
    """Each of ``values`` summed over the CTA: the wave sums side by side in
    LDS, then thread ``k`` sums reduction ``k`` over the waves."""
    count = len(values)
    sums = _wave_sums(values)
    if lane == 0:
        for k in range_constexpr(count):
            fx.ptr_store(sums[k], lds.mix.partial.ptr + wave * count + k)
    gpu.barrier()
    if tid < count:
        total = fx.ptr_load(lds.mix.partial.ptr + tid)
        for w in range_constexpr(1, WAVES):
            total = total + fx.ptr_load(lds.mix.partial.ptr + w * count + tid)
        fx.ptr_store(total, lds.mix.total.ptr + tid)
    gpu.barrier()
    return [fx.ptr_load(lds.mix.total.ptr + k) for k in range(count)]


@traced
def _attn_res(
    lds,
    attn,
    prefix,
    blocks,
    token_stride,
    score_weight,
    out_weight,
    prefix_out,
    y,
    token,
    count,
    eps,
    out_eps,
    flags,
    epoch,
    wait_o,
    tid,
    lane,
    wave,
):
    """Token ``token``'s MLP AttnRes, ``attn_res_gfx1250``'s mix with one
    addend (``attn``) and the out norm, 28 columns a thread. What does not
    depend on the o_proj -- the bank's blocks, the prefix, the weights and the
    blocks' scores -- is read and reduced before the CTA waits on it; then one
    read of ``attn`` and the prefix candidate's score."""
    row = token * HIDDEN
    starts = [tid * COLS + SEVEN * r for r in range(RUNS)]
    block_runs = [
        [_seven(rsrc(blocks), token * token_stride + b * HIDDEN + s) for s in starts]
        for b in range(count)
    ]
    prefix_runs = [_seven(rsrc(prefix), row + s) for s in starts]
    weights = [_seven_f32(rsrc(score_weight), s) for s in starts]
    gains = [_seven(rsrc(out_weight), s) for s in starts]

    def partials(runs):
        square = fx.Float32(0.0)
        dot = fx.Float32(0.0)
        for r in range_constexpr(RUNS):
            for j in range_constexpr(SEVEN):
                square = square + runs[r][j] * runs[r][j]
                dot = dot + runs[r][j] * weights[r][j]
        return [square, dot]

    def score(square, dot):
        return dot * hw_rsq(square * fx.Float32(1.0 / HIDDEN) + fx.Float32(eps))

    scores = []
    if const_expr(count > 0):
        sums = []
        for runs in block_runs:
            sums += partials(runs)
        totals = _reduce(sums, lds, lane, wave, tid)
        scores = [score(totals[2 * b], totals[2 * b + 1]) for b in range(count)]
    if const_expr(wait_o):
        _wait(flags, 0, O_CTAS, epoch, tid)
    last = []
    for r in range_constexpr(RUNS):
        a = _seven(rsrc(attn), row + starts[r], CM_DEV)
        run = [u + v for u, v in zip(prefix_runs[r], a)]
        _store_seven_dev(rsrc(prefix_out), row + starts[r], run, r % 2 == 1)
        last.append(run)
    totals = _reduce(partials(last), lds, lane, wave, tid)
    scores.append(score(totals[0], totals[1]))
    top = scores[0]
    for value in scores[1:]:
        top = fx.max(top, value)
    odds = [exp(value - top) for value in scores]
    denominator = odds[0]
    for p in odds[1:]:
        denominator = denominator + p
    candidates = block_runs + [last]
    mixed = []
    for r in range_constexpr(RUNS):
        run = []
        for j in range_constexpr(SEVEN):
            total = odds[0] * candidates[0][r][j]
            for c in range_constexpr(1, count + 1):
                total = total + odds[c] * candidates[c][r][j]
            run.append(total / denominator)
        mixed.append(run)
    square = fx.Float32(0.0)
    for run in mixed:
        for m in run:
            square = square + m * m
    square = butterfly(square, GFX1250.reduction_offsets, architecture=GFX1250)
    if lane == 0:
        fx.ptr_store(square, lds.mix.squares.ptr + wave)
    gpu.barrier()
    norm = fx.ptr_load(lds.mix.squares.ptr)
    for w in range_constexpr(1, WAVES):
        norm = norm + fx.ptr_load(lds.mix.squares.ptr + w)
    inverse = hw_rsq(norm * fx.Float32(1.0 / HIDDEN) + fx.Float32(out_eps))
    for r in range_constexpr(RUNS):
        _store_seven_dev(
            rsrc(y),
            row + starts[r],
            [m * inverse * g for m, g in zip(mixed[r], gains[r])],
            r % 2 == 1,
        )


@traced
def _front(
    lds,
    y,
    router_weight,
    latent_weight,
    router_logits,
    latent,
    flags,
    epoch,
    rows,
    pair,
    tid,
    lane,
    wave,
    shape,
    wait_mix=True,
):
    """Front CTA ``pair``: router rows ``[16 pair, + 16)`` (``pair <
    ROUTER_CTAS``), else latent rows ``[32 (pair - ROUTER_CTAS), + 32)``, its
    first weight slabs in flight before it waits on every row's mix."""
    slab, depth = shape.front_shape()

    def every_row_mixed():
        if const_expr(wait_mix):
            _wait(flags, X_BASE, rows, epoch, tid)

    def project(w, w_rows, task_rows):
        return gemv_tdm.project(
            lds.gemv.ptr,
            y,
            HIDDEN,
            shape.rows,
            w,
            w_rows,
            HIDDEN,
            task_rows,
            lane,
            wave,
            depth=depth,
            prologue=every_row_mixed,
            x_cache_policy=CM_DEV,
            valid=rows,
            slab_cols=slab,
        )

    if pair < ROUTER_CTAS:
        row0 = pair * ROWS
        accumulators = project(router_weight, EXPERTS, [row0])
        _store_rows(
            lds,
            accumulators,
            router_logits,
            EXPERTS,
            row0,
            rows,
            tid,
            wave,
            lane,
            shape.tiles,
            1,
        )
    else:
        row0 = (pair - ROUTER_CTAS) * (TASKS * ROWS)
        accumulators = project(latent_weight, LATENT, [row0, row0 + ROWS])
        _store_rows(
            lds,
            accumulators,
            latent,
            LATENT,
            row0,
            rows,
            tid,
            wave,
            lane,
            shape.tiles,
        )


@traced
def _route(
    router_logits,
    bias,
    topk_ids,
    topk_weights,
    valid_rows,
    flags,
    epoch,
    rows,
    pair,
    tid,
    lane,
    wave,
    red,
):
    """A router CTA past its logits: its flag, every router CTA's, then the
    routing of rows ``pair + ROUTER_CTAS (wave + WAVES i)``, a wave a row
    (``k2_dp_gfx1250``'s routing loop over this launch's router CTAs)."""
    if pair < ROUTER_CTAS:
        _publish(flags, R_BASE + pair, epoch, tid)
        _wait(flags, R_BASE, ROUTER_CTAS, epoch, tid)
        valid = uniform(ld_i32(valid_rows, 0))
        first = pair + ROUTER_CTAS * uniform(wave)
        stride = ROUTER_CTAS * WAVES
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


def build_d_tail(
    count: int,
    eps: float,
    out_eps: float,
    phases: str = "oafr",
    shape: DTailShape | None = None,
) -> DTailKernel:
    """The D tail of a layer whose MLP AttnRes reads ``count`` bank blocks
    (``eps``: ``mlp_res_norm``'s, ``out_eps``: ``post_attention_layernorm``'s).
    One build serves every step width up to ``MAX_ROWS`` (``rows``).
    ``phases`` (timing builds): the phases kept, of ``o`` (o_proj), ``a``
    (AttnRes), ``f`` (front), ``r`` (routing); a dropped phase's waits on it
    are dropped too, so its readers read stale data."""
    if not 0 <= count <= MAX_BLOCKS:
        raise ValueError(f"the D tail's AttnRes reads 0 to {MAX_BLOCKS} blocks")
    if not set(phases) <= set("oafr"):
        raise ValueError(f"D tail phases: some of o, a, f, r, not {phases!r}")
    shape = DTailShape() if shape is None else shape
    if shape.rows % ROWS or not ROWS <= shape.rows <= MAX_ROWS:
        raise ValueError(
            f"D tail rows {shape.rows}: a multiple of {ROWS} to {MAX_ROWS}"
        )
    tail_lds = _lds(shape)
    name = (
        f"k3_d_tail_gfx1250_b{count}_s{shape.rows}_o{shape.o_depth}"
        + ("p" if shape.o_paired else "")
        + ("" if shape.f_depth is None else f"_f{shape.f_depth}")
        + ("" if shape.f_copy_tasks == 1 else f"c{shape.f_copy_tasks}")
        + ("" if phases == "oafr" else f"_{phases}")
    )
    sources = SOURCES

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        core: Int64,
        w_o: Int64,
        w_o_scale: Int64,
        attn: Int64,
        prefix: Int64,
        blocks: Int64,
        token_stride: Int32,
        score_weight: Int64,
        out_weight: Int64,
        prefix_out: Int64,
        y: Int64,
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
        tid = fx.Int32(fx.thread_idx.x)
        lane = tid % GFX1250.wave_size
        wave = tid // GFX1250.wave_size
        bid = fx.Int32(fx.block_idx.x)
        union = fx.SharedAllocator().allocate(tail_lds)
        lds = SimpleNamespace(
            gemv=union.gemv.peek().gemv,
            red=union.red.peek().red,
            mix=union.mix.peek(),
        )
        epoch = ld_i32(epochs, bid) + 1
        if const_expr("o" in phases) and bid < O_CTAS:
            _oproj(lds, core, w_o, w_o_scale, attn, rows, bid, tid, lane, wave, shape)
            _publish(flags, bid, epoch, tid)
        if const_expr("a" in phases) and bid < rows:
            _attn_res(
                lds,
                attn,
                prefix,
                blocks,
                token_stride,
                score_weight,
                out_weight,
                prefix_out,
                y,
                bid,
                count,
                eps,
                out_eps,
                flags,
                epoch,
                "o" in phases,
                tid,
                lane,
                wave,
            )
            _publish(flags, X_BASE + bid, epoch, tid)
        if const_expr("f" in phases) and bid >= F0:
            pair = bid - F0
            _front(
                lds,
                y,
                router_weight,
                latent_weight,
                router_logits,
                latent,
                flags,
                epoch,
                rows,
                pair,
                tid,
                lane,
                wave,
                shape,
                "a" in phases,
            )
            if const_expr("r" in phases):
                _route(
                    router_logits,
                    bias,
                    topk_ids,
                    topk_weights,
                    valid_rows,
                    flags,
                    epoch,
                    rows,
                    pair,
                    tid,
                    lane,
                    wave,
                    union.route.peek().route.ptr,
                )
        if tid == 0:
            bo.buffer_store(epoch, rsrc(epochs), bid)

    @flyc.jit
    def launch(
        core: Int64,
        w_o: Int64,
        w_o_scale: Int64,
        attn: Int64,
        prefix: Int64,
        blocks: Int64,
        token_stride: Int32,
        score_weight: Int64,
        out_weight: Int64,
        prefix_out: Int64,
        y: Int64,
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
            core,
            w_o,
            w_o_scale,
            attn,
            prefix,
            blocks,
            token_stride,
            score_weight,
            out_weight,
            prefix_out,
            y,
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
            grid=(BLOCKS,),
            block=(THREADS,),
            stream=stream,
            cluster=gemv_tdm.CLUSTER_LAUNCH["cluster"],
        )

    D_TAIL_ABI.check(kernel, launch)
    return DTailKernel(name, launch, (BLOCKS,), (THREADS,))
