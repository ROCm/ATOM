# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gfx1250 routed experts of a whole decode step as one weight stream: the
gate/up (``build_expert_up``), the down with its gather-reduce
(``build_expert_down``), and both in one resident launch (``build_moe``),
each bit-identical to AITER's grouped MoE.

The gate/up: the step's expert union is built in each CTA's LDS from the routes (every
token's TOPK ids), with each expert's picks -- its (token, k) routes -- listed
contiguously, so an expert's weights are read once whatever the tokens. A task
is 256 gate|up rows (AITER's GUGU interleave) of one expert: wave w owns 32
rows and walks the whole K, its WMMA accumulating K in order. The rows stream
through the Tensor Data Mover a 512-column K tile at a time -- one 2-D copy of
the task's sixteen 16-row groups, each contiguous in AITER's preshuffle -- into
a ring of LDS stages that runs on across the CTA's tasks, so the next task's
first tiles are in flight under this one's last. Every token's MXFP4 latent
sits in LDS for the whole launch; a WMMA's tokens are its expert's picks, at
most three 16-pick tiles against the same LDS weights.

The epilogue is AITER gemm1's fused one (``stage1_act=3``, ``stage1_quant_out``):
its SiTUv2, each 32-intermediate block's E8M0 from its amax and the scaled
BF16 -> FP4 conversion -- a 64-row pair of waves a block -- stored a pick:
``inter[pick][48 words]``, ``isc[pick][12]`` (E8M0 bytes).
"""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.gemm_common_gfx1250 import batched_situv2, situv2_consts
from aiter.ops.flydsl.kernels.quant_utils import (
    emit_amax_e8m0_native_scale,
    emit_cvt_scalef32_pk8_fp4_bf16,
)
from aiter.utility.mx_types import MxDtypeInt
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int64, T

from atom.models.kimi_k3.mono.config import SITU_BETA, SITU_LINEAR_BETA
from atom.models.kimi_k3.mono.kernels.stages import gemv_tdm_gfx1250 as gemv_tdm
from atom.models.kimi_k3.mono.kernels.stages.moe_expert_gfx1250 import (
    _activation_fragment,
    _weight_scale_word,
    _wmma,
)
from atom.models.kimi_k3.mono.kernels.stages.moe_gfx1250 import _block_exclusive_scan32
from atom.models.kimi_k3.mono.kernels.stages.moe_layout import (
    EXPERTS,
    LATENT,
    TOPK,
)
from atom.models.kimi_k3.mono.sources import SOURCES
from atom.mono.device import queue as task_queue
from atom.mono.device.ops import (
    CM_DEV,
    ballot,
    lanes_below,
    ld_dev,
    popcount,
    readlane,
    rsrc,
    st_dev,
    traced,
    uniform,
)
from atom.mono.plan.architecture import GFX1250
from atom.mono.runtime.abi import KernelAbi
from atom.utils import envs

THREADS = 256
WAVES = THREADS // GFX1250.wave_size
TASK_ROWS = WAVES * 32
GROUPS = TASK_ROWS // 16
K_TILE = 512
K_STEP = 128
STEPS = K_TILE // K_STEP
GROUP_TILE_BYTES = 16 * K_TILE // 2
STAGE_BYTES = GROUPS * GROUP_TILE_BYTES
STAGES = 3
# A pick's gate/up output where a down on another CTA reads it: 48 FP4 words,
# then its 12 E8M0 codes, padded to a 256-byte row of its own cache lines.
INTER_ROW_WORDS = 64
# The fused MoE's LDS row stride of its down's activations: 4 words past a
# multiple of the 64 banks, so a WMMA operand's 16 rows land on distinct banks
# (at a multiple, every read was a 16-way conflict).
INTER_LDS_WORDS = INTER_ROW_WORDS + 4
LATENT_WORDS = LATENT // 8
LATENT_SCALES = LATENT // 32
# The fused MoE's latent lands by one TDM copy, whose padding has a
# power-of-two interval: a dword after every 64, so its rows sit
# LATENT_TDM_WORDS apart -- an odd count of banks on, distinct for 16 rows.
LATENT_PAD_EVERY = 64
LATENT_TDM_WORDS = LATENT_WORDS + LATENT_WORDS // LATENT_PAD_EVERY
assert LATENT_WORDS % LATENT_PAD_EVERY == 0 and LATENT_TDM_WORDS % 2 == 1
assert STEPS * 16 == LATENT_PAD_EVERY
INTER_GROUPS = 12  # MXFP4 blocks of an expert's 384 intermediates
INTER_WORDS = 48
# The 16-byte pieces of a pick's row the down reads: its FP4 words, then the
# piece holding its E8M0 codes.
INTER_PIECES = INTER_WORDS // 4 + 1
# A staged K tile (``build_moe``'s ``staged_acts``), gathered by the TDM with
# its ring item: a pick's row of the tile's 64 latent words and 4 pad words --
# 4 past a multiple of the 64 banks, so a WMMA operand's 16 rows land on
# distinct banks -- then, apart, the picks' 4 E8M0 words each.
STAGED_ROW_WORDS = K_TILE // 8 + 4
STAGED_SCALE_WORDS = K_TILE // 128
# A staged build's down tile output in LDS: a pick's 256 BF16 columns a row,
# 4 words past a multiple of the banks (a WMMA's 16 picks on distinct banks),
# written out a row a wave store -- whole cache lines, not a 32-byte piece of
# 16 picks' rows a store.
OUT_ROW_WORDS = 256 // 2 + 4


@dataclass(frozen=True)
class ExpertUpKernel:
    name: str
    launcher: object
    grid: tuple[int]


def _out_cm(fused):
    """A fused launch's outputs' cache policy: device scope, read in it."""
    return 0 if fused is None else CM_DEV


@traced
def _union(
    ids,
    rows,
    tid,
    lane,
    wave,
    lds,
    threads=THREADS,
    cache_modifier=0,
    group=None,
    split=None,
):
    """The step's ascending expert union and its picks, in LDS: ``slot[e]``
    an expert's union index, ``expert[u]``, ``start[u]``/``count[u]`` its run
    in ``picks`` (token * TOPK + k). Returns the union size. ``group``: (first
    expert, count) -- routes to any other expert are not this launch's (an
    expert-parallel group of a TP-sliced MoE): they join no union and no
    pick. ``split``: an expert with more picks than that takes several union
    entries of at most ``split`` picks each, consecutive in ``picks`` (each a
    task of its own, its weights streamed again), so no entry needs more M
    tiles than ``split`` picks; ``slot[e]`` is its first entry."""
    routes = rows * TOPK
    count, slot, start = lds["count"], lds["slot"], lds["start"]
    # The routes' loads go out first, their latency under the zeroing.
    loaded = [
        fx.Int32(
            bo.buffer_load(
                rsrc(ids),
                fx.min(tid + index * threads, routes - 1),
                vec_width=1,
                dtype=T.i32,
                cache_modifier=cache_modifier,
            )
        )
        for index in range((routes + threads - 1) // threads)
    ]
    for index in range_constexpr((EXPERTS + threads - 1) // threads):
        expert = tid + index * threads
        if expert < EXPERTS:
            fx.ptr_store(fx.Int32(0), count + expert)
    if const_expr(split is not None):  # noqa: SIM102
        if tid == 0:
            fx.ptr_store(fx.Int32(0), lds["hot"])
    gpu.barrier()
    rank = []
    for index in range_constexpr((routes + threads - 1) // threads):
        expert = loaded[index]
        live = tid + index * threads < routes
        if const_expr(group is not None):
            live = live & (expert >= group[0]) & (expert < group[0] + group[1])
        taken = fx.atomic_add(
            count + expert,
            live.select(fx.Int32(1), fx.Int32(0)),
            syncscope="workgroup",
        )
        rank.append((expert, taken, live))
    gpu.barrier()
    per = (EXPERTS + threads - 1) // threads
    first = tid * per
    present, picks = fx.Int32(0), fx.Int32(0)
    counted = []
    for index in range_constexpr(per):
        expert = first + index
        n = (expert < EXPERTS).select(
            fx.ptr_load(count + fx.min(expert, EXPERTS - 1)), fx.Int32(0)
        )
        counted.append(n)
        if const_expr(split is None):
            present = present + (n > 0).select(fx.Int32(1), fx.Int32(0))
        else:
            present = present + (n + (split - 1)) // split
        picks = picks + n
    union_base, union = _block_exclusive_scan32(
        present, lane, wave, lds["scan"], threads // GFX1250.wave_size
    )
    gpu.barrier()
    pick_base, _ = _block_exclusive_scan32(
        picks, lane, wave, lds["scan"], threads // GFX1250.wave_size
    )
    for index in range_constexpr(per):
        expert = first + index
        n = counted[index]
        if const_expr(split is None):
            if (expert < EXPERTS) & (n > 0):
                fx.ptr_store(union_base, slot + expert)
                fx.ptr_store(expert, lds["expert"] + union_base)
                fx.ptr_store(pick_base, start + union_base)
                fx.ptr_store(n, lds["picks_n"] + union_base)
            union_base = union_base + (n > 0).select(fx.Int32(1), fx.Int32(0))
        else:
            entries = (n + (split - 1)) // split
            if (expert < EXPERTS) & (n > 0):
                fx.ptr_store(union_base, slot + expert)
                fx.ptr_store(expert, lds["expert"] + union_base)
                fx.ptr_store(pick_base, start + union_base)
                fx.ptr_store(fx.min(n, fx.Int32(split)), lds["picks_n"] + union_base)
            if (expert < EXPERTS) & (n > split):
                # a hot expert: its further entries, and a place on the list
                # of experts whose picks _route_order puts in route order
                for entry in range(fx.Int32(1), entries, unroll=1):
                    fx.ptr_store(expert, lds["expert"] + union_base + entry)
                    fx.ptr_store(pick_base + entry * split, start + union_base + entry)
                    fx.ptr_store(
                        fx.min(n - entry * split, fx.Int32(split)),
                        lds["picks_n"] + union_base + entry,
                    )
                listed = fx.atomic_add(lds["hot"], fx.Int32(1), syncscope="workgroup")
                fx.ptr_store(expert, lds["hot"] + 1 + listed)
            union_base = union_base + entries
        pick_base = pick_base + n
    gpu.barrier()
    for index in range_constexpr(len(rank)):
        at = tid + index * threads
        expert, taken, live = rank[index]
        if live:
            where = fx.ptr_load(start + fx.ptr_load(slot + expert)) + taken
            fx.ptr_store(fx.Int32(at), lds["picks"] + where)
    gpu.barrier()
    if const_expr(split is not None):
        _route_order(ids, routes, slot, start, lds["picks"], lds["hot"], lane, wave,
                     threads, cache_modifier)  # fmt: skip
        gpu.barrier()
    return union


@traced
def _route_order(ids, routes, slot, start, picks, hot, lane, wave, threads,
                 cache_modifier):  # fmt: skip
    """The listed hot experts (``hot[0]`` of them at ``hot[1 ..]``: split over
    several union entries) take their picks in route order: the atomic
    placement orders an expert's picks differently on every CTA, which a
    whole-expert run may ignore but a split may not -- each CTA must cut the
    same picks into the same entries. A wave an expert, a ballot a 32 routes,
    their slots by the lanes below; with no hot expert, one LDS read."""
    waves = threads // GFX1250.wave_size
    listed = uniform(fx.ptr_load(hot))
    for turn in range(wave, listed, waves):
        expert = uniform(fx.ptr_load(hot + 1 + turn))
        base = fx.ptr_load(start + fx.ptr_load(slot + expert))
        placed = fx.Int32(0)
        for chunk in range(
            fx.Int32(0),
            fx.Int32((routes + GFX1250.wave_size - 1) // GFX1250.wave_size),
            unroll=1,
        ):
            route = chunk * GFX1250.wave_size + lane
            picked = fx.Int32(
                bo.buffer_load(
                    rsrc(ids),
                    fx.min(route, routes - 1),
                    vec_width=1,
                    dtype=T.i32,
                    cache_modifier=cache_modifier,
                )
            )
            mine = (route < routes) & (picked == expert)
            bal = ballot(mine)
            if mine:
                fx.ptr_store(route, picks + base + placed + lanes_below(bal, lane))
            placed = placed + popcount(bal)


def stable_union_words(threads=THREADS):
    """``_union_stable``'s scratch: a wave's count of every expert."""
    return threads // GFX1250.wave_size * EXPERTS


# The M-tile classes ``_union_stable``'s ``lpt`` packs into one scan word.
LPT_CLASS_BITS = 10


@traced
def _place_entries_lpt(counted, first, picks, lane, wave, lds, threads, split):
    """``_union_stable``'s entries with ``lpt``: an expert of ``n`` picks has
    ``ceil(n / split) - 1`` full entries (``split // 16`` M tiles) and a last
    one of the rest; entry indices run class by class, the most M tiles
    first, each class in expert order (one scan of the threads' per-class
    counts, packed ``LPT_CLASS_BITS`` a class). ``slot[e]`` is the entry with
    an expert's first picks, as without ``lpt``."""
    classes = split // 16
    if classes * 16 != split or not 1 <= classes <= 3:
        raise ValueError(f"lpt entries need a split of 16, 32 or 48 picks, got {split}")
    mask = (1 << LPT_CLASS_BITS) - 1

    def field(c):
        # class c (M tiles 1..classes): the heaviest in the lowest bits
        return (classes - c) * LPT_CLASS_BITS

    def last_tiles(n, entries):
        rest = n - fx.max(entries - 1, 0) * split
        return fx.max(fx.min((rest + 15) // 16, classes), 1)

    packed = fx.Int32(0)
    for index in range_constexpr(len(counted)):
        n = counted[index]
        entries = (n + (split - 1)) // split
        tail = last_tiles(n, entries)
        live = n > 0
        packed = packed + live.select(fx.max(entries - 1, 0), fx.Int32(0)) * (
            1 << field(classes)
        )
        for c in range_constexpr(1, classes + 1):
            packed = packed + (live & (tail == c)).select(
                fx.Int32(1 << field(c)), fx.Int32(0)
            )
    base, total = _block_exclusive_scan32(
        packed, lane, wave, lds["scan"], threads // GFX1250.wave_size
    )
    gpu.barrier()
    pick_base, _ = _block_exclusive_scan32(
        picks, lane, wave, lds["scan"], threads // GFX1250.wave_size
    )
    # class c's entries start past every heavier class's
    offset, union = {}, fx.Int32(0)
    for c in range_constexpr(classes, 0, -1):
        offset[c] = union
        union = union + ((total >> field(c)) & mask)
    if wave == 0:  # noqa: SIM102
        if lane < classes:
            # lds["classes"][c - 1]: class c's entries
            fx.ptr_store(
                (total >> ((classes - 1 - lane) * LPT_CLASS_BITS)) & mask,
                lds["classes"] + lane,
            )
    nxt = {c: offset[c] + ((base >> field(c)) & mask) for c in range(1, classes + 1)}
    for index in range_constexpr(len(counted)):
        expert = first + index
        n = counted[index]
        entries = (n + (split - 1)) // split
        full = fx.max(entries - 1, 0)
        tail = last_tiles(n, entries)
        live = (expert < EXPERTS) & (n > 0)
        heavy = nxt[classes]
        # the last entry: past the full ones when it is of their class
        last = nxt[1] if classes > 1 else heavy + full
        for c in range_constexpr(2, classes + 1):
            last = (tail == c).select(nxt[c] + (full if c == classes else 0), last)
        if live:
            fx.ptr_store((full > 0).select(heavy, last), lds["slot"] + expert)
            for entry in range(fx.Int32(0), full, unroll=1):
                fx.ptr_store(expert, lds["expert"] + heavy + entry)
                fx.ptr_store(pick_base + entry * split, lds["start"] + heavy + entry)
                fx.ptr_store(fx.Int32(split), lds["picks_n"] + heavy + entry)
            fx.ptr_store(expert, lds["expert"] + last)
            fx.ptr_store(pick_base + full * split, lds["start"] + last)
            fx.ptr_store(n - full * split, lds["picks_n"] + last)
        nxt[classes] = nxt[classes] + live.select(full, fx.Int32(0))
        for c in range_constexpr(1, classes + 1):
            nxt[c] = nxt[c] + (live & (tail == c)).select(fx.Int32(1), fx.Int32(0))
        pick_base = pick_base + n
    return union


@traced
def _union_stable(
    ids,
    rows,
    tid,
    lane,
    wave,
    lds,
    scratch,
    threads=THREADS,
    cache_modifier=0,
    group=None,
    split=None,
    lpt=False,
    mark=None,
):
    """``_union``'s arrays, with the picks placed the same way on every CTA,
    so a split expert's entries hold the same picks everywhere without
    ``_route_order``'s scan of every route a hot expert (one global load a 32
    routes, a wave an expert: ~50 us at 448 tokens of real, skewed routing).

    Wave ``w`` takes the routes ``w * span ..`` in order, 32 a step, and counts
    them on its own row of ``scratch`` (``stable_union_words`` i32: the ring's
    stages, unused before the first weights are issued), so no two waves race
    on a counter; then an expert's count is its waves' sum and a pick's place
    its wave's prefix plus its own count there. A pad route (``-1``) and,
    with ``group``, a route to another group's expert join nothing.

    ``lpt`` (with ``split``, at most 3 M tiles an entry): the entries numbered
    by their M tiles, the heaviest first (each class in expert order), so the
    gate/up tasks dealt round-robin go out longest first; ``lds["classes"]``
    gets each class's entry count (index M tiles - 1). Returns the union size
    either way."""
    routes = rows * TOPK
    waves = threads // GFX1250.wave_size
    span = -(-routes // waves)
    chunks = -(-span // GFX1250.wave_size)
    slot, start = lds["slot"], lds["start"]
    first_route = wave * span
    loaded = [
        fx.Int32(
            bo.buffer_load(
                rsrc(ids),
                fx.min(first_route + c * GFX1250.wave_size + lane, routes - 1),
                vec_width=1,
                dtype=T.i32,
                cache_modifier=cache_modifier,
            )
        )
        for c in range(chunks)
    ]
    for index in range_constexpr(-(-(waves * EXPERTS) // threads)):
        word = tid + index * threads
        if word < waves * EXPERTS:
            fx.ptr_store(fx.Int32(0), scratch + word)
    gpu.barrier()
    if mark is not None:
        mark(0)
    rank = []
    for c in range_constexpr(chunks):
        offset = c * GFX1250.wave_size + lane
        route = first_route + offset
        expert = loaded[c]
        live = (offset < span) & (route < routes) & (expert >= 0)
        if const_expr(group is not None):
            live = live & (expert >= group[0]) & (expert < group[0] + group[1])
        column = fx.max(fx.min(expert, EXPERTS - 1), 0)
        taken = fx.atomic_add(
            scratch + wave * EXPERTS + column,
            live.select(fx.Int32(1), fx.Int32(0)),
            syncscope="workgroup",
        )
        rank.append((column, taken, live, route))
    gpu.barrier()
    if mark is not None:
        mark(1)
    # an expert's count, and each wave's count replaced by its exclusive prefix
    per = (EXPERTS + threads - 1) // threads
    first = tid * per
    present, picks = fx.Int32(0), fx.Int32(0)
    counted = []
    # every wave's counts read before the first prefix stored: one LDS round
    # trip, not one a (wave, expert) behind each store's branch
    counts = [
        [
            fx.ptr_load(scratch + w * EXPERTS + fx.min(first + index, EXPERTS - 1))
            for w in range(waves)
        ]
        for index in range(per)
    ]
    for index in range_constexpr(per):
        expert = first + index
        column = fx.min(expert, EXPERTS - 1)
        run = fx.Int32(0)
        prefixes = []
        for w in range_constexpr(waves):
            prefixes.append(run)
            run = run + counts[index][w]
        if expert < EXPERTS:
            for w in range_constexpr(waves):
                fx.ptr_store(prefixes[w], scratch + w * EXPERTS + column)
        n = (expert < EXPERTS).select(run, fx.Int32(0))
        counted.append(n)
        if const_expr(split is None):
            present = present + (n > 0).select(fx.Int32(1), fx.Int32(0))
        else:
            present = present + (n + (split - 1)) // split
        picks = picks + n
    if const_expr(lpt):
        union = _place_entries_lpt(
            counted, first, picks, lane, wave, lds, threads, split
        )
    else:
        union_base, union = _block_exclusive_scan32(
            present, lane, wave, lds["scan"], threads // GFX1250.wave_size
        )
        gpu.barrier()
        pick_base, _ = _block_exclusive_scan32(
            picks, lane, wave, lds["scan"], threads // GFX1250.wave_size
        )
        for index in range_constexpr(per):
            expert = first + index
            n = counted[index]
            entries = 1 if split is None else (n + (split - 1)) // split
            if (expert < EXPERTS) & (n > 0):
                fx.ptr_store(union_base, slot + expert)
                fx.ptr_store(expert, lds["expert"] + union_base)
                fx.ptr_store(pick_base, start + union_base)
                fx.ptr_store(
                    n if split is None else fx.min(n, fx.Int32(split)),
                    lds["picks_n"] + union_base,
                )
            if const_expr(split is not None):  # noqa: SIM102
                if (expert < EXPERTS) & (n > split):
                    # a hot expert's further entries: its picks in order, cut alike
                    for entry in range(fx.Int32(1), entries, unroll=1):
                        fx.ptr_store(expert, lds["expert"] + union_base + entry)
                        fx.ptr_store(
                            pick_base + entry * split, start + union_base + entry
                        )
                        fx.ptr_store(
                            fx.min(n - entry * split, fx.Int32(split)),
                            lds["picks_n"] + union_base + entry,
                        )
            if const_expr(split is None):
                union_base = union_base + (n > 0).select(fx.Int32(1), fx.Int32(0))
            else:
                union_base = union_base + entries
            pick_base = pick_base + n
    gpu.barrier()
    if mark is not None:
        mark(2)
    # every pick's place read before the first store (a dead route's from
    # a clamped entry, unused): three LDS round trips, not three a route
    entry_of = [fx.ptr_load(slot + column) for column, _, _, _ in rank]
    first_pick = [
        fx.ptr_load(start + fx.max(fx.min(entry, routes - 1), 0)) for entry in entry_of
    ]
    wave_prefix = [
        fx.ptr_load(scratch + wave * EXPERTS + column) for column, _, _, _ in rank
    ]
    for index in range_constexpr(len(rank)):
        _, taken, live, route = rank[index]
        if live:
            fx.ptr_store(
                route,
                lds["picks"] + first_pick[index] + wave_prefix[index] + taken,
            )
    gpu.barrier()
    return union


@traced
def _stage_latent(latent, scales, rows, tid, lds, stride=LATENT_WORDS):
    """Every token's MXFP4 latent words (rows ``stride`` words apart) and E8M0
    scale bytes (four a word, a K step's) into LDS."""
    words = rows * LATENT_WORDS
    for index in range_constexpr((words + THREADS - 1) // THREADS):
        at = tid + index * THREADS
        if at < words:
            value = bo.buffer_load(rsrc(latent), at, vec_width=1, dtype=T.i32)
            fx.ptr_store(
                fx.Int32(value),
                lds["latq"] + at // LATENT_WORDS * stride + at % LATENT_WORDS,
            )
    scale_words = rows * LATENT_SCALES // 4
    for index in range_constexpr((scale_words + THREADS - 1) // THREADS):
        at = tid + index * THREADS
        if at < scale_words:
            word = bo.buffer_load(rsrc(scales), at, vec_width=1, dtype=T.i32)
            fx.ptr_store(fx.Int32(word), lds["latsc"] + at)
    gpu.barrier()


def _tile_source(w13, expert, block, tile, group_bytes=GROUP_TILE_BYTES):
    """Global address of task (``expert``, ``block``)'s K tile ``tile``: its
    first 16-row group's 4 KB, the next groups ``LATENT * 8`` bytes on."""
    group0 = expert * (2 * 384 // 16) + block * GROUPS
    return w13 + fx.Int64(group0) * (LATENT * 8) + fx.Int64(tile * group_bytes)


def _weight_operand(stage, wave, lane, step, group_bytes=GROUP_TILE_BYTES):
    """This wave's v16 weight operand of K step ``step`` of an LDS stage, laid
    out as ``moe_expert_gfx1250._weight_fragment`` reads AITER's preshuffle."""
    lane16 = lane % 16
    k_parity = lane // 16
    parts = []
    for output_half in range_constexpr(2):
        group = 2 * wave + output_half
        for k64_half in range_constexpr(2):
            word = (
                group * (group_bytes // 4)
                + step * 256
                + k64_half * 128
                + k_parity * 64
                + lane16 * 4
            )
            value = fx.Vector(
                fx.ptr_load(stage + word, result_type=fx.Vector.make_type(4, fx.Int32))
            )
            parts.extend([value[i] for i in range_constexpr(4)])
    return fx.Vector.from_elements(parts, fx.Int32)


def _situ(accumulator):
    """AITER's SiTUv2 of a wave's 32x16 gate|up accumulator: its lane's 8
    intermediates (each a GUGU pair of the 16)."""
    consts = situv2_consts(fx.Float32(SITU_BETA), fx.Float32(SITU_LINEAR_BETA))
    return batched_situv2(
        [(accumulator[2 * e], accumulator[2 * e + 1]) for e in range(8)],
        consts=consts,
        range_constexpr=range_constexpr,
    )


@traced
def _epilogue(
    lds,
    inter,
    isc,
    picks,
    count,
    block,
    pair,
    tile,
    lane,
    in_row=False,
    pairs=TASK_ROWS // 64,
    activated=False,
    situated=None,
):
    """One MXFP4 block (waves 2 ``pair``, + 1: 64 GUGU rows) of M tile
    ``tile``: AITER's SiTUv2, the block's E8M0 scale, its FP4 words at each
    pick. A lane holds rows 8 (lane / 16) .. + 8 and 16 + those of a 32-row
    tile, its token's: the lanes of a pick hold 16 intermediates each.
    ``in_row``: a pick's row ``INTER_ROW_WORDS`` wide with its codes past the
    FP4 words, stored at device scope for another CTA's down. ``activated``:
    the waves left their ``_situ`` in ``red`` (8 a lane), not accumulators.
    ``situated``: the block's two halves' ``_situ``, this wave's own (no
    ``red``)."""
    red = lds["red"]
    logical = [] if situated is None else situated
    for half in range_constexpr(0 if situated is not None else 2):
        slot = (2 * pair + half) * GFX1250.wave_size + lane
        if const_expr(activated):
            logical.append([fx.ptr_load(red + slot * 8 + e) for e in range(8)])
        else:
            physical = [fx.ptr_load(red + slot * 16 + e) for e in range(16)]
            logical.append(_situ(physical))
    peer = [[v.shuffle_xor(16, GFX1250.wave_size) for v in half] for half in logical]
    lower = logical[0][:4] + peer[0][:4] + logical[1][:4] + peer[1][:4]
    upper = peer[0][4:] + logical[0][4:] + peer[1][4:] + logical[1][4:]
    values = [(lane < 16).select(lower[e], upper[e]) for e in range_constexpr(16)]
    scale, code = emit_amax_e8m0_native_scale(
        values, wave_size=GFX1250.wave_size, dtype=MxDtypeInt.FP4_E2M1
    )
    index = tile * 16 + lane % 16
    if index < count:
        pick = fx.ptr_load(picks + index)
        group = block * pairs + pair
        parity = lane // 16
        for half in range_constexpr(2):
            packed = emit_cvt_scalef32_pk8_fp4_bf16(
                fx.Vector.from_elements(values[half * 8 : half * 8 + 8], fx.Float32)
                .to(fx.BFloat16)
                .ir_value(),
                scale,
                i32_ty=T.i32,
            )
            bo.buffer_store(
                fx.Int32(packed),
                rsrc(inter),
                pick * (INTER_ROW_WORDS if in_row else INTER_WORDS)
                + group * 4
                + parity
                + 2 * half,
                cache_modifier=CM_DEV if in_row else 0,
            )
        if lane < 16:
            if const_expr(in_row):
                bo.buffer_store(
                    fx.Int8(fx.Uint8(code)),
                    rsrc(inter),
                    (pick * INTER_ROW_WORDS + INTER_WORDS) * 4 + group,
                    cache_modifier=CM_DEV,
                )
            else:
                bo.buffer_store(
                    fx.Int8(fx.Uint8(code)), rsrc(isc), pick * INTER_GROUPS + group
                )


def build_expert_up(
    rows: int, stages: int = STAGES, k_tile: int = K_TILE
) -> ExpertUpKernel:
    """The gate/up of ``rows`` tokens' routes on a resident 256-CTA grid: a
    CTA's tasks are ``bid``, ``bid + 256``, .. of the union's 3 a expert."""
    if not 1 <= rows <= 48:
        raise ValueError(f"the streamed gate/up serves 1..48 rows, got {rows}")
    tiles = (rows + 15) // 16
    blocks = 2 * 384 // TASK_ROWS
    k_tiles = LATENT // k_tile
    steps = k_tile // K_STEP
    stage_bytes = GROUPS * 16 * k_tile // 2
    ring_words = stages * stage_bytes // 4
    routes = rows * TOPK

    @fx.struct
    class Lds:
        stages: fx.Array[fx.Int32, ring_words, 16]
        latq: fx.Array[fx.Int32, rows * LATENT_WORDS, 16]
        latsc: fx.Array[fx.Int32, rows * LATENT_SCALES // 4, 16]
        red: fx.Array[fx.Float32, WAVES * GFX1250.wave_size * 16, 16]
        count: fx.Array[fx.Int32, EXPERTS, 16]
        slot: fx.Array[fx.Int32, EXPERTS, 16]
        expert: fx.Array[fx.Int32, routes, 16]
        start: fx.Array[fx.Int32, routes, 16]
        picks_n: fx.Array[fx.Int32, routes, 16]
        picks: fx.Array[fx.Int32, routes, 16]
        scan: fx.Array[fx.Int32, WAVES, 16]

    name = f"k3_gfx1250_expert_up_tdm_s{rows}_st{stages}_k{k_tile}"
    sources = SOURCES

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        ids: Int64,
        latent: Int64,
        scales: Int64,
        w13: Int64,
        w13s: Int64,
        inter: Int64,
        isc: Int64,
    ):
        _ = sources
        tid = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(fx.block_idx.x)
        lane = tid % GFX1250.wave_size
        wave = tid // GFX1250.wave_size
        smem = fx.SharedAllocator().allocate(Lds).peek()
        lds = {
            name: getattr(smem, name).ptr
            for name in (
                "latq",
                "latsc",
                "red",
                "count",
                "slot",
                "expert",
                "start",
                "picks_n",
                "picks",
                "scan",
            )
        }
        union = uniform(_union(ids, rows, tid, lane, wave, lds))
        _stage_latent(latent, scales, rows, tid, lds)
        tasks = union * blocks
        mine = (tasks - bid + 255) // 256

        def task_of(n):
            task = bid + n * 256
            return task // blocks, task % blocks

        def issue(n, tile, stage):
            slot, block = task_of(n)
            expert = uniform(fx.ptr_load(lds["expert"] + fx.min(slot, union - 1)))
            if wave == 0:
                gemv_tdm.load_rows(
                    _tile_source(w13, expert, block, tile, stage_bytes // GROUPS),
                    LATENT * 4,
                    smem.stages.ptr + stage * (stage_bytes // 4),
                    GROUPS,
                    GROUPS,
                    padded=False,
                    cache_policy=1,
                    whole=True,
                    width=stage_bytes // GROUPS // 2,
                )

        flat = mine * k_tiles
        for ahead in range_constexpr(stages - 1):
            if ahead < flat:
                issue(ahead // k_tiles, ahead % k_tiles, ahead)
        n = fx.Int32(0)
        while n < mine:
            slot, block = task_of(n)
            expert = uniform(fx.ptr_load(lds["expert"] + slot))
            start = fx.ptr_load(lds["start"] + slot)
            count = uniform(fx.ptr_load(lds["picks_n"] + slot))
            picks = lds["picks"] + start
            row = block * TASK_ROWS + wave * 32
            tokens = [
                fx.ptr_load(picks + fx.min(m * 16 + lane % 16, count - 1)) // TOPK
                for m in range(tiles)
            ]
            accumulators = [fx.Vector.filled(16, 0.0, fx.Float32) for _ in range(tiles)]
            weight_scales = [
                _weight_scale_word(w13s, expert, 2 * 384, LATENT, row + lane, k_step)
                for k_step in range(k_tiles * steps)
            ]
            for tile_k in range_constexpr(k_tiles):
                flat_at = n * k_tiles + tile_k
                if flat_at + stages - 2 < flat:
                    rocdl.s_wait_tensorcnt(stages - 2)
                else:
                    rocdl.s_wait_tensorcnt(0)
                gpu.barrier()
                ahead = flat_at + stages - 1
                if ahead < flat:
                    issue(ahead // k_tiles, ahead % k_tiles, ahead % stages)
                stage = smem.stages.ptr + (flat_at % stages) * (stage_bytes // 4)
                for step in range_constexpr(steps):
                    k_step = tile_k * steps + step
                    weight = _weight_operand(
                        stage, wave, lane, step, stage_bytes // GROUPS
                    )
                    weight_scale = weight_scales[k_step]
                    for m in range_constexpr(tiles):
                        if m == 0 or m * 16 < count:
                            activation = _activation_fragment(
                                lds["latq"], LATENT_WORDS, tokens[m], k_step, lane
                            )
                            activation_scale = fx.ptr_load(
                                lds["latsc"] + tokens[m] * (LATENT_SCALES // 4) + k_step
                            )
                            accumulators[m] = _wmma(
                                weight,
                                activation,
                                accumulators[m],
                                weight_scale,
                                activation_scale,
                            )
            for m in range_constexpr(tiles):
                if m == 0 or m * 16 < count:
                    fx.ptr_store(
                        accumulators[m],
                        lds["red"] + (wave * GFX1250.wave_size + lane) * 16,
                    )
                    gpu.barrier()
                    if wave < TASK_ROWS // 64:
                        _epilogue(lds, inter, isc, picks, count, block, wave, m, lane)
                    gpu.barrier()
            n = n + 1

    @flyc.jit
    def launch(
        ids: Int64,
        latent: Int64,
        scales: Int64,
        w13: Int64,
        w13s: Int64,
        inter: Int64,
        isc: Int64,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _ = sources
        kernel(ids, latent, scales, w13, w13s, inter, isc).launch(
            grid=(256,), block=(THREADS,), stream=stream
        )

    return ExpertUpKernel(name, launch, (256,))


DOWN_ROWS = 16
DOWN_TASKS = LATENT // DOWN_ROWS
DOWN_STEPS = 384 // K_STEP
GROUP_DOWN_BYTES = 16 * 384 // 2


@dataclass(frozen=True)
class ExpertDownKernel:
    name: str
    launcher: object
    grid: tuple[int]


def _wmma16(weight, activation, accumulator, weight_scale, activation_scale):
    """AITER gemm2's FP4 x FP4 16x16x128 scaled WMMA: 16 weight rows a lane's
    eight (8 (lane / 16) ..) against its pick (lane % 16)."""
    return fx.Vector(
        rocdl.wmma_scale_f32_16x16x128_f8f6f4(
            T.vec(8, T.f32),
            weight.ir_value(),
            activation.ir_value(),
            accumulator.ir_value(),
            weight_scale,
            activation_scale,
        )
    )


def _past_picks(fragment, index, count, zero):
    """``fragment`` (v8 i32), zeros in a lane whose pick ``index`` is past
    ``count`` when ``zero``: a padding column's products are never stored."""
    if not zero:
        return fragment
    live = index < count
    return fx.Vector.from_elements(
        [live.select(fragment[e], fx.Int32(0)) for e in range_constexpr(8)], fx.Int32
    )


def _load_v8(resource, first, second):
    a = fx.Vector(bo.buffer_load(resource, first, vec_width=4, dtype=T.i32))
    b = fx.Vector(bo.buffer_load(resource, second, vec_width=4, dtype=T.i32))
    return fx.Vector.from_elements(
        [a[i] for i in range(4)] + [b[i] for i in range(4)], fx.Int32
    )


def _latent_fragment(latent, token, step, lane):
    """``_activation_fragment`` of the latent in global memory, its rows
    ``LATENT_WORDS`` apart: a K tile past those the fused MoE holds in LDS."""
    base = token * LATENT_WORDS + step * 16 + lane // 16 * 4
    return _load_v8(rsrc(latent), base, base + 8)


def _down_loads(c, slot, block, lane):
    """Expert ``slot``'s down weights and scales for rows 16 ``block`` .., and
    its first 16 picks' FP4 intermediates and E8M0 words: what the wave issues
    one expert ahead of its WMMAs."""
    lds = c["lds"]
    expert = uniform(fx.ptr_load(lds["expert"] + slot))
    start = fx.ptr_load(lds["start"] + slot)
    count = uniform(fx.ptr_load(lds["picks_n"] + slot))
    kgrp = lane // 16
    group = rsrc(c["w2"] + fx.Int64(expert * DOWN_TASKS + block) * GROUP_DOWN_BYTES)
    weights = [
        _load_v8(
            group,
            (step * 1024 + kgrp * 256 + (lane % 16) * 16) // 4,
            (step * 1024 + kgrp * 256 + (lane % 16) * 16 + 512) // 4,
        )
        for step in range(DOWN_STEPS)
    ]
    scales = [
        _weight_scale_word(c["w2s"], expert, LATENT, 384, block * 16 + lane % 16, step)
        for step in range(DOWN_STEPS)
    ]
    pick = fx.ptr_load(lds["picks"] + start + fx.min(lane % 16, count - 1))
    return [expert, start, count, pick, weights, scales, _pick_loads(c, pick, lane)]


def _pick_loads(c, pick, lane):
    """A pick's FP4 intermediate operands and E8M0 words, a K step each."""
    kgrp = lane // 16
    inter = rsrc(c["inter"])
    activations = [
        _load_v8(
            inter,
            pick * INTER_WORDS + step * 16 + kgrp * 4,
            pick * INTER_WORDS + step * 16 + 8 + kgrp * 4,
        )
        for step in range(DOWN_STEPS)
    ]
    codes = [
        fx.Int32(
            bo.buffer_load(
                rsrc(c["isc"]),
                pick * (INTER_GROUPS // 4) + step,
                vec_width=1,
                dtype=T.i32,
            )
        )
        for step in range(DOWN_STEPS)
    ]
    return activations, codes


@traced
def _down_expert(c, loaded, out, lane, valid):
    """``_down_loads``' expert against each of its picks, rounded to BF16
    (gemm2's output) into ``out[pick][16 rows]``; picks past 16 load here."""
    lds = c["lds"]
    _, start, count, pick, weights, scales, first = loaded
    kgrp = lane // 16
    for tile in range_constexpr(c["tiles"]):
        if tile == 0 or tile * 16 < count:
            index = tile * 16 + lane % 16
            activations, codes = first
            if const_expr(tile != 0):
                pick = fx.ptr_load(lds["picks"] + start + fx.min(index, count - 1))
                activations, codes = _pick_loads(c, pick, lane)
            accumulator = fx.Vector.filled(8, 0.0, fx.Float32)
            for step in range_constexpr(DOWN_STEPS):
                accumulator = _wmma16(
                    weights[step],
                    activations[step],
                    accumulator,
                    scales[step],
                    codes[step],
                )
            if (index < count) & valid:
                rounded = accumulator.to(fx.BFloat16).to(fx.Float32)
                for e in range_constexpr(8):
                    fx.ptr_store(rounded[e], out + pick * DOWN_ROWS + kgrp * 8 + e)


def build_expert_down(rows: int, threads: int = THREADS) -> ExpertDownKernel:
    """The routed down of ``rows`` tokens and its gather-reduce: CTA ``b`` <
    224 takes latent rows 16 ``b`` .., every union expert's (a wave every
    eighth), and sums each token's 16 picks in route order (AITER's
    ``moe_gather_reduce``) into ``routed[rows, LATENT]`` BF16."""
    if not 1 <= rows <= 48:
        raise ValueError(f"the streamed down serves 1..48 rows, got {rows}")
    tiles = (rows + 15) // 16
    waves = threads // GFX1250.wave_size
    routes = rows * TOPK

    @fx.struct
    class Lds:
        out: fx.Array[fx.Float32, routes * DOWN_ROWS, 16]
        count: fx.Array[fx.Int32, EXPERTS, 16]
        slot: fx.Array[fx.Int32, EXPERTS, 16]
        expert: fx.Array[fx.Int32, routes, 16]
        start: fx.Array[fx.Int32, routes, 16]
        picks_n: fx.Array[fx.Int32, routes, 16]
        picks: fx.Array[fx.Int32, routes, 16]
        scan: fx.Array[fx.Int32, waves, 16]

    name = f"k3_gfx1250_expert_down_s{rows}_t{threads}"
    sources = SOURCES

    @flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    def kernel(
        ids: Int64,
        route_weights: Int64,
        inter: Int64,
        isc: Int64,
        w2: Int64,
        w2s: Int64,
        routed: Int64,
    ):
        _ = sources
        tid = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(fx.block_idx.x)
        lane = tid % GFX1250.wave_size
        wave = tid // GFX1250.wave_size
        smem = fx.SharedAllocator().allocate(Lds).peek()
        lds = {
            name: getattr(smem, name).ptr
            for name in ("count", "slot", "expert", "start", "picks_n", "picks", "scan")
        }
        if bid < DOWN_TASKS:
            union = uniform(_union(ids, rows, tid, lane, wave, lds, threads))
            context = {
                "lds": lds,
                "w2": w2,
                "w2s": w2s,
                "inter": inter,
                "isc": isc,
                "tiles": tiles,
            }
            # One expert's loads in flight under the previous one's WMMAs.
            # Two register sets in turn: one expert's loads in flight under
            # the other's WMMAs, with no loop-carried copy to wait on.
            if wave < union:
                ahead = _down_loads(context, wave, bid, lane)
                slot = wave
                while slot < union:
                    behind = _down_loads(
                        context, fx.min(slot + waves, union - 1), bid, lane
                    )
                    _down_expert(context, ahead, smem.out.ptr, lane, True)
                    ahead = _down_loads(
                        context, fx.min(slot + 2 * waves, union - 1), bid, lane
                    )
                    _down_expert(
                        context, behind, smem.out.ptr, lane, slot + waves < union
                    )
                    slot = slot + 2 * waves
            gpu.barrier()
            pairs = rows * DOWN_ROWS // 2
            for index in range_constexpr((pairs + threads - 1) // threads):
                at = tid + index * threads
                if at < pairs:
                    token = at // (DOWN_ROWS // 2)
                    row = at % (DOWN_ROWS // 2) * 2
                    sums = [fx.Float32(0.0), fx.Float32(0.0)]
                    for k in range_constexpr(TOPK):
                        weight = fx.Float32(
                            bo.buffer_load(
                                rsrc(route_weights),
                                token * TOPK + k,
                                vec_width=1,
                                dtype=T.f32,
                            )
                        )
                        for e in range_constexpr(2):
                            value = fx.ptr_load(
                                smem.out.ptr + (token * TOPK + k) * DOWN_ROWS + row + e
                            )
                            sums[e] = sums[e] + weight * (fx.Float32(0.0) + value)
                    word = (
                        fx.Vector.from_elements(sums, fx.Float32)
                        .to(fx.BFloat16)
                        .bitcast(fx.Int32)[0]
                    )
                    bo.buffer_store(
                        word,
                        rsrc(routed),
                        (token * LATENT + bid * DOWN_ROWS + row) // 2,
                    )

    @flyc.jit
    def launch(
        ids: Int64,
        route_weights: Int64,
        inter: Int64,
        isc: Int64,
        w2: Int64,
        w2s: Int64,
        routed: Int64,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _ = sources
        kernel(ids, route_weights, inter, isc, w2, w2s, routed).launch(
            grid=(256,), block=(threads,), stream=stream
        )

    return ExpertDownKernel(name, launch, (256,))


DOWN_TILES = LATENT // TASK_ROWS
# The fused MoE streams 48 KB items through a ring of four: a gate/up K tile
# of 12 groups (192 rows, three MXFP4 blocks: four tasks an expert) or a down
# tile of 16 groups (256 rows). Three in flight keep a CU fed past the HBM
# latency, where two 64 KB stages did not.
UP_GROUPS = 12
UP_ROWS = UP_GROUPS * 16
UP_BLOCKS = 2 * 384 // UP_ROWS
UP_WAVES = UP_ROWS // 32
# A wide gate/up's WMMAs are waves 0..2's (a 64-row MXFP4 block each): 3..5
# stage the next K tile's activations (``build_moe``'s ``staged_acts``).
STAGE_WAVE0 = UP_ROWS // 64
STAGE_WAVES = UP_WAVES - STAGE_WAVE0
# A dynamic build's claimer: lane 0 of the scale issuer, its waves' least busy
CLAIMER_TID = (WAVES - 1) * 32
# A dynamic CTA's task count before its last claim has come back empty
TASKS_OPEN = 1 << 20
# A dynamic build's claims in LDS: the task << CLAIM_SHIFT | its expert, so an
# item's issue reads one word for both
CLAIM_SHIFT = 10
assert EXPERTS <= 1 << CLAIM_SHIFT
SLOT_BYTES = UP_GROUPS * GROUP_TILE_BYTES
RING = 4
assert GROUPS * GROUP_DOWN_BYTES == SLOT_BYTES
# An item's weight scales ride in with it (wave 1's TDM copy into a ring of
# their own): a gate/up K tile's 6 row groups x 4 K steps x 32 rows, a down
# tile's 8 x 3 x 32 -- 3 KB either way, read where a lane's row is.
SCALE_WORDS = 768
# The TDM copies' waves: a gate/up K tile's rows are waves 0..5's, so its two
# copies leave their path (a down tile's rows are every wave's).
WEIGHT_ISSUER = WAVES - 2
SCALE_ISSUER = WAVES - 1
assert UP_WAVES * STEPS * 32 == DOWN_STEPS * 8 * 32 == SCALE_WORDS
FLAG_WORDS = UP_BLOCKS
# What the fused MoE balances CTAs by: a down tile (48 KB) is 3 units, a
# gate/up task (7 tiles' bytes) 15 -- measured, not its bytes' 21: counted at
# its bytes, the CTAs with one fewer task took so many down tiles they ran
# last (S16..S48, several routings).
UP_UNITS = 15
DOWN_UNITS = GROUPS * GROUP_DOWN_BYTES // 16384
# The fused MoE's state words: unused, the CTAs done, the epoch, and a
# timed-out wait's record (0: none).
MOE_STATE_WORDS = 4
# Polls before a flag wait gives up and records itself: never a hung GPU.
POLL_LIMIT = 1 << 16


def profile_words() -> int:
    """A ``profile`` MoE's ``state`` words."""
    return MOE_STATE_WORDS + 256 * 12


MOE_ABI = KernelAbi(
    ("ids", "latent", "scales", "w13", "w13s", "w2", "w2s", "inter", "grouped", "flags", "state")
)  # fmt: skip


@dataclass(frozen=True)
class MoeKernel:
    name: str
    launcher: object
    grid: tuple[int]
    # its LDS struct and kernel body, for a launch that runs it as a part
    lds: object = None
    body: object = None
    abi: KernelAbi = MOE_ABI


def _realtime():
    """The 100 MHz device clock (gfx1250 has no s_memrealtime)."""
    from flydsl._mlir.dialects import llvm

    return fx.Int64(
        llvm.inline_asm(
            T.i64,
            [],
            "s_sendmsg_rtn_b64 $0, sendmsg(MSG_RTN_GET_REALTIME)\n s_wait_kmcnt 0",
            "=s",
            has_side_effects=True,
        )
    )


def _cycles():
    """The core-clock cycle counter's low word (``llvm.readcyclecounter``)."""
    from flydsl._mlir.dialects import llvm

    return fx.Int32(
        fx.Int64(llvm.call_intrinsic(T.i64, "llvm.readcyclecounter", [], [], []))
    )


def _lds_barrier():
    """A workgroup barrier for LDS alone: this wave's LDS traffic drained,
    then signal and wait. ``gpu.barrier``'s workgroup fence also waits out
    every global store first (s_wait_storecnt 0) -- an epilogue's device-scope
    stores, a down tile's output -- which nothing past these barriers reads;
    the one release that needs them (a gate/up flag) drains them itself. As
    side-effecting asm it keeps the compiler's memory ops on their side."""
    from flydsl._mlir.dialects import llvm

    llvm.inline_asm(
        None,
        [],
        "s_wait_dscnt 0x0\n s_barrier_signal -1\n s_barrier_wait -1",
        "",
        has_side_effects=True,
    )


@traced
def _bounded_wait(flags, slot, tag, state, bid):
    """Until expert ``slot``'s four gate/up flags carry ``tag``; past
    ``POLL_LIMIT`` polls the wait records (CTA, slot, a flag) in ``state[3]``
    and goes on."""
    polls = fx.Int32(0)
    v = fx.Vector(ld_dev(flags, slot * FLAG_WORDS, 4))
    while ((v[0] != tag) | (v[1] != tag) | (v[2] != tag) | (v[3] != tag)) & (
        polls < POLL_LIMIT
    ):
        rocdl.s_sleep(1)
        polls = polls + 1
        v = fx.Vector(ld_dev(flags, slot * FLAG_WORDS, 4))
    if polls >= POLL_LIMIT:
        record = (bid << 20) | (slot << 8) | (fx.Int32(v[0]) & 0xFF) | (1 << 30)
        st_dev(record, state, 3)


def _down_share(union, bid, ups, up_units=UP_UNITS):
    """CTA ``bid``'s down tiles (slot-major, ``DOWN_TILES`` an expert): a run
    of the early experts' and then one of the late experts' -- those whose
    gate/up is the last round's, by CTAs that run one more task -- as (first
    early, early count, first late, late count).

    The late tiles are spread over every CTA, a tile or two each and at the
    end of its run, so a late expert's down runs on several CTAs once its
    flags are up, not on the one or two whose run it fell in. The early runs
    keep every CTA's weight bytes about even: those with one more gate/up task
    take fewer, and the CTAs with fewer start first, on the lowest slots."""
    tasks = union * UP_BLOCKS
    rest = tasks % 256
    tiles = union * DOWN_TILES
    late_round = (rest > 0).select(ups, fx.max(ups - 1, 0))
    late_slot = late_round * (256 // UP_BLOCKS)
    early_tiles = late_slot * DOWN_TILES
    late_tiles = tiles - early_tiles
    total = tasks * up_units + early_tiles * DOWN_UNITS
    more = fx.max(total - 256 * (ups + 1) * up_units, 0)
    fewer = fx.max(total - 256 * ups * up_units, 0)
    first_class = 256 - rest

    def before(j):
        return fx.Int64(
            (j < first_class).select(
                j * fewer, first_class * fewer + (j - first_class) * more
            )
        )

    order = (bid >= rest).select(bid - rest, first_class + bid)
    whole = fx.max(before(fx.Int32(256)), fx.Int64(1))
    first = fx.Int32(before(order) * fx.Int64(early_tiles) // whole)
    last = fx.Int32(before(order + 1) * fx.Int64(early_tiles) // whole)
    late_first = early_tiles + bid * late_tiles // 256
    late_last = early_tiles + (bid + 1) * late_tiles // 256
    return first, last - first, late_first, late_last - late_first


# A balanced build's cost model (``build_moe``'s ``balanced``), fitted on
# per-CTA phase times of recorded K3 routes at 448 tokens: a gate/up task
# 6.3 us and 1.2 more an M tile past its first, a down tile 0.87 and 0.17.
UP_TASK_COST = 63
UP_TILE_COST = 12
DOWN_TILE_COST = 9
DOWN_EXTRA_COST = 2


def _cta_task(bid, n, ups, balanced):
    """CTA ``bid``'s ``n``-th gate/up task. Balanced: rounds below ``ups`` go
    out in CTA order, the last, partial round in reverse, so its tasks fall
    on the CTAs past the heavy first round's (the union's heaviest entries
    lead, ``_union_stable``'s ``lpt``)."""
    if not balanced:
        return bid + n * 256
    return (n < ups).select(bid + n * 256, ups * 256 + 255 - bid)


def _cta_tasks(bid, tasks, balanced):
    """CTA ``bid``'s gate/up task count (``_cta_task``'s)."""
    if not balanced:
        return (tasks - bid + 255) // 256
    return tasks // 256 + (bid >= 256 - tasks % 256).select(fx.Int32(1), fx.Int32(0))


@traced
def _down_share_balanced(
    union, bid, tid, lane, wave, lds, scratch, classes, even=False
):
    """``_down_share`` by cost, for ``lpt`` entries (class ``classes`` first):
    the late tiles spread as before; the early tiles cut into runs whose
    costs (``DOWN_TILE_COST`` + ``DOWN_EXTRA_COST`` an M tile past the first)
    fill each CTA up to the mean of gate/up (``UP_TASK_COST`` +
    ``UP_TILE_COST``) and early down cost, in CTA order: one scan of the
    CTAs' shortfalls. Every thread computes CTA ``tid``'s gate/up cost; the
    two words of CTA ``bid``'s run go through ``scratch``. ``even``: the
    gate/up tasks are claimed (``build_moe``'s ``dynamic``), so every CTA's
    early down cost is the same share."""
    count = {c: fx.ptr_load(lds["classes"] + (c - 1)) for c in range(1, classes + 1)}
    # class c's entries: positions [begin[c], end[c])
    begin, end, at = {}, {}, fx.Int32(0)
    for c in range_constexpr(classes, 0, -1):
        begin[c] = at
        at = at + count[c]
        end[c] = at

    def up_cost(entry):
        cost = fx.Int32(UP_TASK_COST)
        for c in range_constexpr(2, classes + 1):
            cost = (entry < end[c]).select(
                fx.Int32(UP_TASK_COST + UP_TILE_COST * (c - 1)), cost
            )
        return cost

    tasks = union * UP_BLOCKS
    ups = tasks // 256
    rest = tasks % 256
    mine = fx.Int32(0)
    if const_expr(not even):
        for r in range(fx.Int32(0), ups, unroll=1):
            mine = mine + up_cost((r * 256 + tid) // UP_BLOCKS)
        mine = mine + (tid >= 256 - rest).select(
            up_cost((ups * 256 + 255 - tid) // UP_BLOCKS), fx.Int32(0)
        )
    late_round = (rest > 0).select(ups, fx.max(ups - 1, 0))
    early_entries = fx.min(late_round * (256 // UP_BLOCKS), union)
    early_tiles = early_entries * DOWN_TILES
    # the early tiles' cost, class by class (a class's tiles adjacent)
    up_total = fx.Int32(0)
    down_total = fx.Int32(0)
    first_tile, tile_cost, first_cost, tile_end = {}, {}, {}, {}
    for c in range_constexpr(classes, 0, -1):
        up_total = up_total + count[c] * UP_BLOCKS * (
            UP_TASK_COST + UP_TILE_COST * (c - 1)
        )
        first_tile[c] = fx.min(begin[c], early_entries) * DOWN_TILES
        tile_end[c] = fx.min(end[c], early_entries) * DOWN_TILES
        tile_cost[c] = DOWN_TILE_COST + DOWN_EXTRA_COST * (c - 1)
        first_cost[c] = down_total
        down_total = down_total + (tile_end[c] - first_tile[c]) * tile_cost[c]
    target = (up_total + down_total) // 256
    # a unit more each: never every CTA's share zero
    short = fx.max(target - mine, 0) + 1
    before, whole = _block_exclusive_scan32(
        short, lane, wave, lds["scan"], 256 // GFX1250.wave_size
    )
    if tid == bid:
        fx.ptr_store(before, scratch)
        fx.ptr_store(before + short, scratch + 1)
    gpu.barrier()
    whole = fx.max(whole, 1)

    def tiles_below(share):
        """The early tiles whose cost starts below ``share`` of the whole."""
        cost = fx.Int32(fx.Int64(share) * fx.Int64(down_total) // fx.Int64(whole))
        below = fx.Int32(0)
        for c in range_constexpr(classes, 0, -1):
            span = tile_end[c] - first_tile[c]
            ahead = (cost - first_cost[c] + (tile_cost[c] - 1)) // tile_cost[c]
            below = below + fx.max(fx.min(ahead, span), 0)
        return below

    first = tiles_below(fx.ptr_load(scratch))
    last = tiles_below(fx.ptr_load(scratch + 1))
    gpu.barrier()
    late_tiles = union * DOWN_TILES - early_tiles
    late_first = early_tiles + bid * late_tiles // 256
    late_last = early_tiles + (bid + 1) * late_tiles // 256
    return first, last - first, late_first, late_last - late_first


def moe_lds_bytes(
    rows: int,
    ring: int = RING,
    resident: int = LATENT // K_TILE,
    slots: int | None = None,
    extra_words: int = 0,
    stage_words: int = 0,
    staged_words: int = 0,
) -> int:
    """The fused MoE's LDS at ``rows`` with a ``ring``-item weight ring and
    each token's first ``resident`` latent K tiles; ``slots``: its union
    entries at most (default one an expert); ``extra_words``: more words
    (the hot experts' list); ``stage_words``: the least the latent region
    holds (the down stages an entry's intermediate rows there);
    ``staged_words``: staged activations' buffers (with the down's rows and
    output tile in them), in place of every token's latent E8M0 bytes and the
    latent region."""
    if slots is None:
        slots = min(rows * TOPK, EXPERTS)
    return 4 * (
        ring * (SLOT_BYTES // 4 + SCALE_WORDS)
        + max(rows * resident * (STEPS * 16 + 1), stage_words)
        + (staged_words + 8 if staged_words else rows * (LATENT_SCALES // 4))
        + UP_WAVES * GFX1250.wave_size * 8
        + 2 * EXPERTS
        + 3 * slots
        + rows * TOPK
        + WAVES
        + 8
        + extra_words
    )


def _moe_fit(
    rows: int,
    ring: int | None,
    resident: int | None,
    slots: int | None = None,
    extra_words: int = 0,
    stage_words: int = 0,
    staged_slot_words: int = 0,
    staged_down_words: int = 0,
) -> tuple[int, int]:
    """The ring and resident latent K tiles a ``rows`` fused MoE runs: four
    items, as many of every token's latent K tiles as then fit (all seven to
    48 rows, five at 56..64), the rest read from global memory; a ring of
    three -- 7% slower at 48 rows -- only when asked. Past 64 rows (a DP
    step's tokens gathered from every rank) the ring of four keeps down to
    one resident tile, then a ring of three is tried. Staged activations
    (``staged_slot_words`` a ring item, ``staged_down_words`` the down's): no
    tile resident, the ring of four if it fits."""
    k_tiles = LATENT // K_TILE
    if rows < 1:
        raise ValueError(f"the fused MoE serves 1.. rows, got {rows}")
    if staged_slot_words:
        for r in (ring,) if ring else (RING, 3):
            staged = max(r * staged_slot_words, staged_down_words)
            fits = moe_lds_bytes(rows, r, 0, slots, extra_words, 0, staged)
            if fits <= GFX1250.max_workgroup_lds_bytes:
                return r, 0
        raise ValueError(f"the fused MoE's {rows}-row staged LDS does not fit")
    for r in (ring,) if ring else (RING,):
        for k in (resident,) if resident else range(k_tiles, 3, -1):
            fits = moe_lds_bytes(rows, r, k, slots, extra_words, stage_words)
            if fits <= GFX1250.max_workgroup_lds_bytes:
                return r, k
    if ring is None and resident is None:
        wider = [(RING, k) for k in (3, 2, 1)]
        wider += [(3, k) for k in range(k_tiles, 0, -1)]
        # no latent K tile resident: every one read from global memory (L2)
        wider += [(RING, 0), (3, 0)]
        for r, k in wider:
            fits = moe_lds_bytes(rows, r, k, slots, extra_words, stage_words)
            if fits <= GFX1250.max_workgroup_lds_bytes:
                return r, k
    raise ValueError(f"the fused MoE's {rows}-row LDS does not fit")


def build_moe(
    rows: int,
    profile: bool = False,
    publish_at: int = 1,
    up_units: int = UP_UNITS,
    rolled: bool | None = None,
    ring: int | None = None,
    resident: int | None = None,
    wide: bool | None = None,
    zero_pad: bool | None = None,
    group: tuple[int, int] | None = None,
    max_pick_tiles: int | None = None,
    stable_union: bool | None = None,
    staged_acts: bool | None = None,
    balanced: bool | None = None,
    dynamic: bool | None = None,
    down_direct: int = 0,
) -> MoeKernel:
    """The routed experts of ``rows`` tokens in one resident 256-CTA launch,
    with no grid barrier and no queue: every CTA works out the same static,
    byte-balanced plan -- its gate/up tasks (an expert's 192 rows, each pick's
    row ``INTER_ROW_WORDS`` wide at device scope) then a run of down tiles
    (``_down_share``) -- and streams all of its weights through one TDM ring.
    A down tile is an expert's 256 output rows against each of its picks, its
    BF16 rows (gemm2's) into ``grouped[route][LATENT]``; at a new expert the
    CTA waits on its three gate/up flags and stages its picks' rows.

    ``state`` (``MOE_STATE_WORDS`` i32, zeroed once): the CTA done last moves
    the epoch the flags are tagged with on, so a replay needs no reset.
    ``profile``: each CTA's phase stamps past it (5 words a CTA: start, plan,
    gate/up done, down done, down tiles) and its flag waits (2 words a CTA:
    100 MHz ticks, expert switches) past those; then (3 words a CTA) its
    core cycles in gate/up ring waits, epilogues and down ring waits, its
    gate/up cycles (a word a CTA), and the stamp once its first weights are
    issued (a word a CTA): ``profile_words()`` in all.

    ``rolled`` (default ``ATOM_KIMI_MONO_ROLLED_MOE``): a task's K tiles, its
    M tiles' epilogues, a down tile's M tiles and the ring's first copies run
    as runtime loops, and a switch stages its picks' rows a round an
    iteration, so a cold launch fetches one body of each.

    ``wide`` (default ``ATOM_KIMI_MONO_FUSED_MOE_WIDE``), rolled: a task's
    gate/up runs on three waves of 64 rows -- an MXFP4 block each, its two
    32-row halves' WMMAs on every activation fragment it reads -- so each
    fragment is read by half the waves, and a wave quantizes and stores its
    own block: no ``red``, no barrier.

    ``zero_pad`` (default ``ATOM_KIMI_MONO_FUSED_MOE_ZERO_PAD``): an M tile's
    lanes past its expert's picks feed the WMMAs zeros, not the last pick's
    activation -- at 40 rows an expert has 1-2 picks of a tile's 16, so most
    of every activation operand is padding; the stored outputs are the same.

    Served power-capped, the two together are 3% faster at 40 rows and 64:
    the same work at less switching runs at a higher clock.

    ``group`` (first expert, count): only routes to those experts -- one group of
    an expert-parallel split of a TP-sliced MoE; the weights' planes then hold
    that group alone, the caller passing each plane's base ``first`` experts
    back so global ids address them. Their ``grouped`` rows are this launch's;
    the other routes' rows are left as they were.

    ``max_pick_tiles``: the M tiles (16 picks each) a task's accumulators hold
    at most, whatever ``rows``. Without it they are sized for every token
    (``ceil(rows / 16)`` tiles, a register file's worth past 128 rows); with
    it, past ``16 * max_pick_tiles`` rows an expert with more picks than that
    takes several union entries (``_union``'s ``split``). For a DP step's
    gathered tokens, most of them pad rows or other ranks' few routes an
    expert.

    ``staged_acts`` (wide; default for a group's split launch, the DP
    section's): with each gate/up ring item the waves idle in the wide gate/up
    (3..5, an M tile each) issue TDM gathers of its picks' latent K tile and
    E8M0 bytes into that item's LDS slot, so they land with its weights, and
    the WMMAs read them there: an M tile's activations cost LDS reads, not a
    global round trip an M tile an item. No latent K tile is resident and no
    token's scales are held; the down's pick rows and its output tile (a pick
    row a wave store) reuse the slots.

    ``balanced`` (stable union with a split of at most 3 M tiles; off by
    default): the union's entries numbered heaviest first (``_union_stable``'s
    ``lpt``), the gate/up tasks' last round dealt in reverse (``_cta_task``)
    and the early down tiles cut by cost (``_down_share_balanced``), so a hot
    expert's 3-M-tile entries do not pile their tasks and tiles on a few CTAs.
    One GPU alone it is 1-4 us a layer faster; on the D server it is not: the
    down phase waits on flags of other CTAs' tasks, which presumes every CTA
    resident, and with the last round on the high (last-dispatched) CTAs a
    side stream's kernels holding CUs at the launch leave resident CTAs
    polling until ``POLL_LIMIT`` (DP16 c64 steps 17.9 -> 40-50 ms).

    ``dynamic`` (stable union with a split of at most 3 M tiles; default for
    a group's split launch, the DP section's): the gate/up
    tasks are claimed, not dealt -- a CTA takes the next one from ``state[0]``
    as it starts a task (the claim's round trip under three items; the first
    under the plan; a CTA's claims and its count of them are in registers,
    read from LDS once a task), the union's
    entries numbered heaviest first -- and the down tiles keep static runs of
    equal cost. A CTA in its down phase found the claims exhausted, so every
    gate/up task it waits on is a running CTA's: no wait depends on a CTA
    that is not resident yet (another stream's kernels holding CUs), which
    the dealt tasks' waits did.

    ``down_direct`` (a staged build's; 0 = off): a down tile whose entry has at
    most this many picks (16 at most: one M tile) stores its picks' pieces
    straight to ``grouped``, as an unstaged build does, and skips that tile's
    output barrier and LDS row round trip; larger entries keep the staged
    output. The same values go to the same addresses. One GPU, one group,
    uniform routes, us a layer at 16 against 0: 112 / 224 / 336 gathered
    tokens (an expert has 2-6 picks) 61.8 -> 60.1 / 69.3 -> 66.8 / 71.6 ->
    70.8; 448 / 560 (8-10 picks: more 16 B pieces than whole rows) 73.2 ->
    74.4 / 74.6 -> 78.0. A threshold below 16 mixes the two store paths in a
    CTA and gains nothing (2 / 4 / 6 at 112 tokens: 61.4 / 60.9 / 60.3)."""
    if rolled is None:
        rolled = envs.ATOM_KIMI_MONO_ROLLED_MOE
    if wide is None:
        wide = envs.ATOM_KIMI_MONO_FUSED_MOE_WIDE
    wide = bool(wide) and rolled
    if zero_pad is None:
        zero_pad = envs.ATOM_KIMI_MONO_FUSED_MOE_ZERO_PAD
    zero_pad = bool(zero_pad)
    halves = 2 if wide else 1
    routes = rows * TOPK
    tiles = (rows + 15) // 16
    split = None
    if max_pick_tiles is not None and tiles > max_pick_tiles:
        tiles = max_pick_tiles
        split = 16 * max_pick_tiles
    # union entries at most: one an expert it serves (a group's experts under
    # a group mask), and an extra one a split's worth of picks past the first
    served = EXPERTS if group is None else group[1]
    slots = min(routes, served + (0 if split is None else routes // split))
    # the hot experts' list (a count, then the experts past the split size)
    hot_words = 1 if split is None else 2 + routes // split
    # _union_stable (default for a group's split launch, the DP section's):
    # every CTA places the picks alike, so no hot expert's route-order scan
    if stable_union is None:
        stable_union = group is not None and split is not None
    stable_union = bool(stable_union)
    if balanced is None:
        # off: its static shares tie the down phase to the last-dispatched
        # CTAs' tasks (see the docstring); wanted again with dynamic claiming
        balanced = False
    if dynamic is None:
        # a group's split launch (the DP section's), staged as it is
        dynamic = (
            bool(wide)
            and bool(rolled)
            and stable_union
            and group is not None
            and split is not None
            and split <= 48
            and staged_acts is not False
        )
    dynamic = bool(dynamic)
    if dynamic and not (stable_union and split is not None and split <= 48):
        raise ValueError("a dynamic build needs the stable union and a split")
    if dynamic and balanced:
        raise ValueError("dynamic claims the tasks balanced deals")
    if dynamic and not rolled:
        raise ValueError("a dynamic build is a rolled one")
    balanced = bool(balanced)
    if balanced and not (stable_union and split is not None and split <= 48):
        raise ValueError("a balanced build needs the stable union and a split")
    if staged_acts is None:
        staged_acts = wide and group is not None and split is not None
    staged_acts = bool(staged_acts)
    if dynamic and not staged_acts:
        raise ValueError("a dynamic build stages its activations")
    if staged_acts and not wide:
        raise ValueError("staged activations need the wide gate/up's idle waves")
    if staged_acts and resident:
        raise ValueError("staged activations hold no latent K tile resident")
    if not 0 <= down_direct <= 16:
        raise ValueError("down_direct: an entry of at most 16 picks (one M tile)")
    # an unstaged down stores its pieces straight out already
    down_direct = down_direct if staged_acts else 0
    # a ring item's staged rows; the down's (after every gate/up item): its
    # picks' rows, then its output tile
    staged_slot_words = (STAGED_ROW_WORDS + STAGED_SCALE_WORDS) * tiles * 16
    staged_slot_words = staged_slot_words if staged_acts else 0
    # a staged build's down tile: its picks' rows a wave at a time
    out_rounds = -(-tiles * 16 // WAVES)
    # a down switch's 16-byte loads a thread: an entry's picks at most
    inter_rounds = -(-(rows if split is None else split) * INTER_PIECES // THREADS)
    # Past 48 rows every token's latent and a ring of four do not fit: a
    # token's last K tiles are read from global memory (L2), the ring kept.
    # the down stages an entry's intermediate rows where the latent lies:
    # an entry's picks at most (every token without a split)
    stage_words = (rows if split is None else split) * INTER_LDS_WORDS
    staged_down_words = stage_words + OUT_ROW_WORDS * tiles * 16
    if staged_acts:
        ring, resident = _moe_fit(
            rows, ring, resident, slots, hot_words, 0, staged_slot_words,
            staged_down_words,
        )  # fmt: skip
        staged_words = max(ring * staged_slot_words, staged_down_words)
    else:
        ring, resident = _moe_fit(rows, ring, resident, slots, hot_words, stage_words)
        staged_words = 0
    latq_words = resident * (STEPS * 16 + 1)
    # a staged build's down rows lie in its staged slots
    latq_size = 4 if staged_acts else max(rows * latq_words, stage_words)
    blocks = UP_BLOCKS
    k_tiles = LATENT // K_TILE
    # A CTA's gate/up tasks at most: 8 to 32 rows (a 512-expert union), 14 at
    # the whole 896.
    task_lanes = (slots * blocks + 255) // 256
    if task_lanes > 16:
        raise ValueError(f"{slots} union entries: more than 16 tasks a CTA")
    ring_words = ring * SLOT_BYTES // 4
    if stable_union and ring_words < stable_union_words():
        raise ValueError(f"a {ring}-item ring cannot hold the stable union's counts")

    @fx.struct
    class Lds:
        stages: fx.Array[fx.Int32, ring_words, 16]
        item_scales: fx.Array[fx.Int32, ring * SCALE_WORDS, 16]
        latq: fx.Array[fx.Int32, latq_size, 16]
        latsc: fx.Array[fx.Int32, 4 if staged_acts else rows * LATENT_SCALES // 4, 16]
        acts: fx.Array[fx.Int32, max(staged_words, 4), 16]
        red: fx.Array[fx.Float32, UP_WAVES * GFX1250.wave_size * 8, 16]
        count: fx.Array[fx.Int32, EXPERTS, 16]
        slot: fx.Array[fx.Int32, EXPERTS, 16]
        expert: fx.Array[fx.Int32, slots, 16]
        start: fx.Array[fx.Int32, slots, 16]
        picks_n: fx.Array[fx.Int32, slots, 16]
        picks: fx.Array[fx.Int32, routes, 16]
        scan: fx.Array[fx.Int32, WAVES, 16]
        hot: fx.Array[fx.Int32, hot_words, 16]
        classes: fx.Array[fx.Int32, 4, 16]
        claims: fx.Array[fx.Int32, 4, 16]

    name = (
        f"k3_gfx1250_moe_s{rows}_p{publish_at}_u{up_units}"
        + (f"_r{ring}" if ring != RING else "")
        + (f"_k{resident}" if resident != k_tiles else "")
        + ("_w" if wide else "")
        + ("_z" if zero_pad else "")
        + ("_rl" if rolled else "")
        + ("_profile" if profile else "")
        + ("" if group is None else f"_e{group[0]}x{group[1]}")
        + ("" if split is None else f"_t{max_pick_tiles}")
        + ("_su" if stable_union else "")
        + ("_sa" if staged_acts else "")
        + ("_lb" if balanced else "")
        + ("_dy" if dynamic else "")
        + (f"_dd{down_direct}" if down_direct else "")
    )
    sources = SOURCES

    @traced
    def body(
        smem,
        ids,
        latent,
        scales,
        w13,
        w13s,
        w2,
        w2s,
        inter,
        grouped,
        flags,
        state,
        fused=None,
    ):
        """The kernel on ``smem`` (an ``Lds``). ``fused``: the launch's part
        after the lite finish (``k2_fused_gfx1250``): ``epoch`` its tag's,
        ``wait_routes()`` until ``ids`` are in, ``down_done(tag)`` once the
        CTA's ``grouped`` rows are stored at device scope and drained."""
        tid = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(fx.block_idx.x)
        lane = tid % GFX1250.wave_size
        wave = tid // GFX1250.wave_size
        lds = {
            name: getattr(smem, name).ptr
            for name in (
                "latq",
                "latsc",
                "red",
                "count",
                "slot",
                "expert",
                "start",
                "picks_n",
                "picks",
                "scan",
                "hot",
                "classes",
            )
        }

        def stamp(i, value=None):
            if const_expr(profile):  # noqa: SIM102
                if tid == 0:
                    v = fx.Int32(_realtime()) if value is None else value
                    st_dev(v, state, MOE_STATE_WORDS + bid * 5 + i)

        stamp(0)
        claims = smem.claims.ptr
        # dynamic: the first claim out before the plan, its round trip under it
        first_claim = fx.Int32(0)
        if const_expr(dynamic):  # noqa: SIM102
            if tid == CLAIMER_TID:
                first_claim = fx.Int32(task_queue.take(task_queue.word(state)))

        def plan_mark(i):
            # a profile build's plan sub-stamps, past the per-item trace words
            if tid == 0:
                st_dev(
                    fx.Int32(_realtime()),
                    state,
                    MOE_STATE_WORDS + 256 * 12 + 256 * 64 * 3 + bid * 4 + i,
                )

        def publish(word):
            st_dev(tag, flags, word)

        def issue_latent():
            if const_expr(resident > 0):  # noqa: SIM102
                if wave == WEIGHT_ISSUER:
                    gemv_tdm.load_rows(
                        latent,
                        LATENT // 4,
                        lds["latq"],
                        rows,
                        rows,
                        padded=False,
                        whole=True,
                        width=resident * K_TILE // 4,
                        pad_every=LATENT_PAD_EVERY,
                    )
            if const_expr(not staged_acts):  # noqa: SIM102
                if wave == SCALE_ISSUER:
                    gemv_tdm.load_rows(
                        scales,
                        LATENT_SCALES // 2,
                        lds["latsc"],
                        rows,
                        rows,
                        padded=False,
                        whole=True,
                        width=LATENT_SCALES // 2,
                    )

        if const_expr(fused is not None):
            # The latent is the front's: in flight while the routes come in.
            issue_latent()
            fused["wait_routes"]()
        if const_expr(stable_union):
            union = uniform(
                _union_stable(
                    ids,
                    rows,
                    tid,
                    lane,
                    wave,
                    lds,
                    smem.stages.ptr,
                    cache_modifier=_out_cm(fused),
                    group=group,
                    split=split,
                    lpt=balanced or dynamic,
                    mark=plan_mark if profile else None,
                )
            )
        else:
            union = uniform(
                _union(
                    ids,
                    rows,
                    tid,
                    lane,
                    wave,
                    lds,
                    cache_modifier=_out_cm(fused),
                    group=group,
                    split=split,
                )
            )
        tasks = union * blocks
        ups = tasks // 256
        mine = _cta_tasks(bid, tasks, balanced)
        if const_expr(balanced or dynamic):
            first_down, early, first_late, late = _down_share_balanced(
                union, bid, tid, lane, wave, lds, smem.stages.ptr, split // 16,
                even=dynamic,
            )  # fmt: skip
        else:
            first_down, early, first_late, late = _down_share(union, bid, ups, up_units)
        downs = early + late
        up_items = mine * k_tiles
        flat = up_items + downs
        if const_expr(dynamic):
            # the first claim in LDS: the prologue issues its items
            if tid == CLAIMER_TID:
                first_expert = fx.ptr_load(
                    lds["expert"] + fx.min(first_claim // blocks, union - 1)
                )
                fx.ptr_store((first_claim << CLAIM_SHIFT) | first_expert, claims)
                fx.ptr_store(
                    (first_claim < tasks).select(fx.Int32(TASKS_OPEN), fx.Int32(0)),
                    claims + 3,
                )
            _lds_barrier()

        # The CTA's gate/up tasks (``have``): dealt, or (dynamic) claimed so
        # far -- ``TASKS_OPEN`` until a claim has come back empty -- and
        # (dynamic) the claims of the task it is at and of the next (``claim``,
        # ``claim_next``). Held in registers and read from LDS once a task,
        # past the claimer's store: read at every use (several an item, every
        # wave) they cost 2-3 us a layer (one GPU, one group, uniform routes,
        # 112 / 224 / 336 / 448 gathered tokens: 61.6 -> 59.9 / 69.2 -> 66.3 /
        # 71.4 -> 68.7 / 73.0 -> 70.2 us; the same bytes out).
        have = mine
        claim = fx.Int32(0)
        if const_expr(dynamic):
            have = uniform(fx.ptr_load(claims + 3))
            claim = uniform(fx.ptr_load(claims))
        claim_next = claim

        def flat_of(have):
            return have * k_tiles + downs

        def task_and_expert(n, at, claim, claim_next):
            """The CTA's ``n``-th gate/up task and its expert (dynamic: from
            the claim of the task it is at, ``at``, or of the next)."""
            if const_expr(dynamic):
                word = (n == at).select(claim, claim_next)
                return word >> CLAIM_SHIFT, word & ((1 << CLAIM_SHIFT) - 1)
            return _cta_task(bid, n, ups, balanced), task_expert(n)

        stamp(1)

        def down_tile(i):
            g = (i < early).select(first_down + i, first_late + i - early)
            return g // DOWN_TILES, g % DOWN_TILES

        # The experts the CTA streams, a lane each, read where an item issues
        # (no LDS round trip there): lane n < 8 its n-th gate/up task's,
        # lane 8 + j its early run's j-th slot, lane 24 + j its late run's.
        first_slot = first_down // DOWN_TILES
        late_slot = first_late // DOWN_TILES
        experts = fx.ptr_load(
            lds["expert"]
            + fx.min(
                (lane < 8).select(
                    _cta_task(bid, lane, ups, balanced) // blocks,
                    (lane < 24).select(first_slot + lane - 8, late_slot + lane - 24),
                ),
                union - 1,
            )
        )
        if const_expr(task_lanes > 8):
            # lane n < task_lanes - 8: its (8 + n)-th gate/up task's
            more_experts = fx.ptr_load(
                lds["expert"]
                + fx.min(_cta_task(bid, lane + 8, ups, balanced) // blocks, union - 1)
            )

        def task_expert(n):
            if const_expr(task_lanes > 8):
                return (n < 8).select(
                    readlane(experts, n), readlane(more_experts, fx.max(n - 8, 0))
                )
            return readlane(experts, n)

        def expert_lane(i, slot):
            return (i < early).select(8 + slot - first_slot, 24 + slot - late_slot)

        def issue(item, stage, have, at, claim, claim_next):
            buffer = smem.stages.ptr + stage * (SLOT_BYTES // 4)
            scale_buffer = smem.item_scales.ptr + stage * SCALE_WORDS
            if item < have * k_tiles:
                n = item // k_tiles
                task, expert = task_and_expert(n, at, claim, claim_next)
                group0 = expert * (2 * 384 // 16) + task % blocks * UP_GROUPS
                if wave == WEIGHT_ISSUER:
                    gemv_tdm.load_rows(
                        w13
                        + fx.Int64(group0) * (LATENT * 8)
                        + fx.Int64(item % k_tiles * GROUP_TILE_BYTES),
                        LATENT * 4,
                        buffer,
                        UP_GROUPS,
                        UP_GROUPS,
                        padded=False,
                        cache_policy=1,
                        whole=True,
                        width=GROUP_TILE_BYTES // 2,
                    )
                # n32k4: (expert, 32-row group, K step, row) words; a task's
                # row groups are 28 K steps (3584 bytes) apart.
                row_group0 = expert * (2 * 384 // 32) + task % blocks * UP_WAVES
                if wave == SCALE_ISSUER:
                    gemv_tdm.load_rows(
                        w13s
                        + fx.Int64(
                            row_group0 * (LATENT // 128) + item % k_tiles * STEPS
                        )
                        * 128,
                        LATENT // 128 * 64,
                        scale_buffer,
                        UP_WAVES,
                        UP_WAVES,
                        padded=False,
                        cache_policy=1,
                        whole=True,
                        width=STEPS * 64,
                    )
                if const_expr(staged_acts):  # noqa: SIM102
                    if gathers_acts():
                        gather_acts(item, task, stage)
            else:
                slot, tile = down_tile(item - have * k_tiles)
                expert = readlane(experts, expert_lane(item - have * k_tiles, slot))
                if wave == WEIGHT_ISSUER:
                    gemv_tdm.load_rows(
                        w2
                        + fx.Int64(expert * DOWN_TASKS + tile * GROUPS)
                        * GROUP_DOWN_BYTES,
                        GROUP_DOWN_BYTES // 2,
                        buffer,
                        GROUPS,
                        GROUPS,
                        padded=False,
                        cache_policy=1,
                        whole=True,
                        width=GROUP_DOWN_BYTES // 2,
                    )
                if wave == SCALE_ISSUER:
                    gemv_tdm.load_rows(
                        w2s
                        + fx.Int64((expert * (LATENT // 32) + tile * 8) * DOWN_STEPS)
                        * 128,
                        DOWN_STEPS * 64,
                        scale_buffer,
                        8,
                        8,
                        padded=False,
                        cache_policy=1,
                        whole=True,
                        width=DOWN_STEPS * 64,
                    )

        def ring_wait(item, have):
            if item + ring - 2 < flat_of(have):
                rocdl.s_wait_tensorcnt(ring - 2)
            else:
                rocdl.s_wait_tensorcnt(0)

        def wait_for(item, have):
            if const_expr(staged_acts):
                if gathers_acts():
                    # two gathers a gate/up item issued past this one, none a
                    # down item's
                    ahead = fx.min(have * k_tiles - 1 - item, ring - 2)
                    if ahead <= 0:
                        rocdl.s_wait_tensorcnt(0)
                    for k in range_constexpr(1, ring - 1):
                        if ahead == k:
                            rocdl.s_wait_tensorcnt(2 * k)
                else:
                    ring_wait(item, have)
            else:
                ring_wait(item, have)

        def acts_slot(stage):
            """Ring slot ``stage``'s staged rows: its picks' latent K tile rows
            (``STAGED_ROW_WORDS`` apart), then their E8M0 words."""
            return smem.acts.ptr + stage * staged_slot_words

        def gathers_acts():
            return (wave >= STAGE_WAVE0) & (wave < STAGE_WAVE0 + STAGE_WAVES)

        def gather_acts(item, task, stage):
            """Waves 3..5, M tile ``wave - 3`` each: the TDM gathers of gate/up
            ``item``'s picks' latent K tile and E8M0 bytes into ring slot
            ``stage``, issued with its weights. A tile past the picks issues
            them predicated off: every gate/up item two on each of these waves
            (a down item none)."""
            m = wave - STAGE_WAVE0
            slot_item = task // blocks
            start_item = fx.ptr_load(lds["start"] + slot_item)
            count_item = fx.ptr_load(lds["picks_n"] + slot_item)
            live = count_item - m * 16
            token = (
                fx.ptr_load(
                    lds["picks"]
                    + start_item
                    + fx.max(fx.min(m * 16 + lane % 16, count_item - 1), 0)
                )
                // TOPK
            )
            tokens_at = [readlane(token, i) for i in range(16)]
            k_tile = item % k_tiles
            rows_at = acts_slot(stage) + m * 16 * STAGED_ROW_WORDS
            gemv_tdm.gather_rows(
                latent + fx.Int64(k_tile * (K_TILE // 2)),
                LATENT_WORDS,
                rows_at,
                tokens_at,
                live,
                K_TILE // 8,
                rows,
                pad_every=K_TILE // 8,
                pad_dwords=STAGED_ROW_WORDS - K_TILE // 8,
            )
            gemv_tdm.gather_rows(
                scales + fx.Int64(k_tile * (K_TILE // 32)),
                LATENT_SCALES // 4,
                acts_slot(stage)
                + tiles * 16 * STAGED_ROW_WORDS
                + m * 16 * STAGED_SCALE_WORDS,
                tokens_at,
                live,
                STAGED_SCALE_WORDS,
                rows,
            )

        # Every token's latent and its E8M0 bytes, ahead of the issuers' first
        # weights: a TDM counter drains in order, so the first item's wait
        # covers them. A CTA with no gate/up task (whose down tiles reuse
        # this LDS) loads none.
        if const_expr(fused is None):  # noqa: SIM102
            if have > 0:
                issue_latent()
        if const_expr(fused is not None):  # noqa: SIM102
            if have == 0:
                # Its down rows land where the latent does.
                rocdl.s_wait_tensorcnt(0)
        if const_expr(rolled):
            for first_item in range(fx.Int32(0), fx.Int32(ring - 1), unroll=1):
                if first_item < flat_of(have):
                    issue(first_item, first_item, have, 0, claim, claim_next)
        else:
            for ahead in range_constexpr(ring - 1):
                if ahead < flat_of(have):
                    issue(fx.Int32(ahead), ahead, have, 0, claim, claim_next)
        if const_expr(profile):  # noqa: SIM102
            if tid == 0:
                st_dev(fx.Int32(_realtime()), state, MOE_STATE_WORDS + 256 * 11 + bid)
        # Read only now: a wave waits on this load where it reads it, and the
        # flags' tag is not needed before the first task's flag.
        if const_expr(fused is None):
            epoch = uniform(fx.Int32(ld_dev(state, 2)))
        else:
            epoch = fused["epoch"]
        tag = epoch + 1
        # A task's flag goes out a K tile into the next, its stores drained.
        pending = fx.Int32(-1)
        up_wait = fx.Int32(0)
        up_epilogue = fx.Int32(0)

        def clock():
            return _cycles() if profile else fx.Int32(0)

        def since(before):
            return clock() - before

        up_start = clock()
        n = fx.Int32(0)
        while n < have:
            task = _cta_task(bid, n, ups, balanced)
            if const_expr(dynamic):
                task = claim >> CLAIM_SHIFT
            # dynamic: the next task's claim out now, stored three items on
            next_claim = fx.Int32(0)
            if const_expr(dynamic):  # noqa: SIM102
                if tid == CLAIMER_TID:
                    next_claim = fx.Int32(task_queue.take(task_queue.word(state)))
            slot = task // blocks
            block = task % blocks
            start = fx.ptr_load(lds["start"] + slot)
            count = uniform(fx.ptr_load(lds["picks_n"] + slot))
            picks = lds["picks"] + start
            tokens = [
                fx.ptr_load(picks + fx.min(m * 16 + lane % 16, count - 1)) // TOPK
                for m in range(tiles)
            ]
            # wide: half h's M tile m at h * tiles + m.
            accumulators = [
                fx.Vector.filled(16, 0.0, fx.Float32) for _ in range(halves * tiles)
            ]
            if const_expr(rolled):
                for k_tile in range(fx.Int32(0), fx.Int32(resident), unroll=1):
                    k_item = n * k_tiles + k_tile
                    k_before = clock()
                    wait_for(k_item, have)
                    if k_tile == publish_at:
                        rocdl.s_wait_storecnt(0)
                    _lds_barrier()
                    up_wait = up_wait + since(k_before)
                    if (k_tile == publish_at) & (tid == 0) & (pending >= 0):
                        publish(pending)
                    if k_item + ring - 1 < flat_of(have):
                        issue(
                            k_item + ring - 1,
                            (k_item + ring - 1) % ring,
                            have,
                            n,
                            claim,
                            claim_next,
                        )
                    k_stage = smem.stages.ptr + (k_item % ring) * (SLOT_BYTES // 4)
                    if const_expr(wide):  # noqa: SIM102
                        if wave < UP_ROWS // 64:
                            w_scale = (
                                smem.item_scales.ptr
                                + (k_item % ring) * SCALE_WORDS
                                + 2 * wave * STEPS * 32
                                + lane
                            )
                            w_weights = [
                                _weight_operand(k_stage, 2 * wave + h, lane, step)
                                for h in range(2)
                                for step in range(STEPS)
                            ]
                            w_weight_scales = [
                                fx.ptr_load(w_scale + (h * STEPS + step) * 32)
                                for h in range(2)
                                for step in range(STEPS)
                            ]
                            w_latq = lds["latq"] + k_tile
                            for m in range_constexpr(tiles):
                                if m == 0 or m * 16 < count:
                                    for step in range_constexpr(STEPS):
                                        fragment = _past_picks(
                                            _activation_fragment(
                                                w_latq,
                                                latq_words,
                                                tokens[m],
                                                k_tile * STEPS + step,
                                                lane,
                                            ),
                                            m * 16 + lane % 16,
                                            count,
                                            zero_pad,
                                        )
                                        fragment_scale = fx.ptr_load(
                                            lds["latsc"]
                                            + tokens[m] * (LATENT_SCALES // 4)
                                            + k_tile * STEPS
                                            + step
                                        )
                                        for h in range_constexpr(2):
                                            accumulators[h * tiles + m] = _wmma(
                                                w_weights[h * STEPS + step],
                                                fragment,
                                                accumulators[h * tiles + m],
                                                w_weight_scales[h * STEPS + step],
                                                fragment_scale,
                                            )
                    if const_expr(not wide):  # noqa: SIM102
                        if wave < UP_WAVES:
                            k_scale = (
                                smem.item_scales.ptr
                                + (k_item % ring) * SCALE_WORDS
                                + wave * STEPS * 32
                                + lane
                            )
                            k_weights = [
                                _weight_operand(k_stage, wave, lane, step)
                                for step in range(STEPS)
                            ]
                            k_weight_scales = [
                                fx.ptr_load(k_scale + step * 32)
                                for step in range(STEPS)
                            ]
                            # A K tile's STEPS * 16 words hold one pad dword.
                            k_latq = lds["latq"] + k_tile
                            for m in range_constexpr(tiles):
                                if m == 0 or m * 16 < count:
                                    for step in range_constexpr(STEPS):
                                        accumulators[m] = _wmma(
                                            k_weights[step],
                                            _past_picks(
                                                _activation_fragment(
                                                    k_latq,
                                                    latq_words,
                                                    tokens[m],
                                                    k_tile * STEPS + step,
                                                    lane,
                                                ),
                                                m * 16 + lane % 16,
                                                count,
                                                zero_pad,
                                            ),
                                            accumulators[m],
                                            k_weight_scales[step],
                                            fx.ptr_load(
                                                lds["latsc"]
                                                + tokens[m] * (LATENT_SCALES // 4)
                                                + k_tile * STEPS
                                                + step
                                            ),
                                        )
            if const_expr(rolled and resident < k_tiles):
                for g_tile in range(fx.Int32(resident), fx.Int32(k_tiles), unroll=1):
                    g_item = n * k_tiles + g_tile
                    g_before = clock()
                    wait_for(g_item, have)
                    if const_expr(publish_at >= resident):  # noqa: SIM102
                        if g_tile == publish_at:
                            rocdl.s_wait_storecnt(0)
                    _lds_barrier()
                    up_wait = up_wait + since(g_before)
                    if const_expr(dynamic):  # noqa: SIM102
                        # the claimer's stores of K tile 3, a barrier on: the
                        # next task's claim, or that there is none
                        if g_tile == 4:
                            have = uniform(fx.ptr_load(claims + 3))
                            claim_next = uniform(fx.ptr_load(claims + (n + 1) % 2))
                    if const_expr(publish_at >= resident):  # noqa: SIM102
                        if (g_tile == publish_at) & (tid == 0) & (pending >= 0):
                            publish(pending)
                    if g_item + ring - 1 < flat_of(have):
                        issue(
                            g_item + ring - 1,
                            (g_item + ring - 1) % ring,
                            have,
                            n,
                            claim,
                            claim_next,
                        )
                    if const_expr(dynamic):  # noqa: SIM102
                        # the next task's claim in LDS a barrier before its first
                        # item issues (ring - 1 items ahead, from K tile 4 on)
                        if (g_tile == 3) & (tid == CLAIMER_TID):
                            next_expert = fx.ptr_load(
                                lds["expert"] + fx.min(next_claim // blocks, union - 1)
                            )
                            fx.ptr_store(
                                (next_claim << CLAIM_SHIFT) | next_expert,
                                claims + (n + 1) % 2,
                            )
                            if next_claim >= tasks:
                                fx.ptr_store(n + 1, claims + 3)
                    g_stage = smem.stages.ptr + (g_item % ring) * (SLOT_BYTES // 4)
                    if const_expr(wide):  # noqa: SIM102
                        if wave < UP_ROWS // 64:
                            v_scale = (
                                smem.item_scales.ptr
                                + (g_item % ring) * SCALE_WORDS
                                + 2 * wave * STEPS * 32
                                + lane
                            )
                            v_weights = [
                                _weight_operand(g_stage, 2 * wave + h, lane, step)
                                for h in range(2)
                                for step in range(STEPS)
                            ]
                            v_weight_scales = [
                                fx.ptr_load(v_scale + (h * STEPS + step) * 32)
                                for h in range(2)
                                for step in range(STEPS)
                            ]
                            g_acts = acts_slot(g_item % ring)
                            for m in range_constexpr(tiles):
                                if m == 0 or m * 16 < count:
                                    g_row = m * 16 + lane % 16
                                    for step in range_constexpr(STEPS):
                                        if const_expr(staged_acts):
                                            g_fragment = _past_picks(
                                                _activation_fragment(
                                                    g_acts,
                                                    STAGED_ROW_WORDS,
                                                    g_row,
                                                    step,
                                                    lane,
                                                ),
                                                g_row,
                                                count,
                                                zero_pad,
                                            )
                                            # a pad column's scale 1.0, not
                                            # an earlier item's bytes
                                            g_fragment_scale = (g_row < count).select(
                                                fx.ptr_load(
                                                    g_acts
                                                    + tiles * 16 * STAGED_ROW_WORDS
                                                    + g_row * STAGED_SCALE_WORDS
                                                    + step
                                                ),
                                                fx.Int32(0x7F7F7F7F),
                                            )
                                        else:
                                            g_fragment = _past_picks(
                                                _latent_fragment(
                                                    latent,
                                                    tokens[m],
                                                    g_tile * STEPS + step,
                                                    lane,
                                                ),
                                                g_row,
                                                count,
                                                zero_pad,
                                            )
                                            g_fragment_scale = fx.ptr_load(
                                                lds["latsc"]
                                                + tokens[m] * (LATENT_SCALES // 4)
                                                + g_tile * STEPS
                                                + step
                                            )
                                        for h in range_constexpr(2):
                                            accumulators[h * tiles + m] = _wmma(
                                                v_weights[h * STEPS + step],
                                                g_fragment,
                                                accumulators[h * tiles + m],
                                                v_weight_scales[h * STEPS + step],
                                                g_fragment_scale,
                                            )
                    if const_expr(not wide):  # noqa: SIM102
                        if wave < UP_WAVES:
                            g_scale = (
                                smem.item_scales.ptr
                                + (g_item % ring) * SCALE_WORDS
                                + wave * STEPS * 32
                                + lane
                            )
                            g_weights = [
                                _weight_operand(g_stage, wave, lane, step)
                                for step in range(STEPS)
                            ]
                            g_weight_scales = [
                                fx.ptr_load(g_scale + step * 32)
                                for step in range(STEPS)
                            ]
                            for m in range_constexpr(tiles):
                                if m == 0 or m * 16 < count:
                                    for step in range_constexpr(STEPS):
                                        accumulators[m] = _wmma(
                                            g_weights[step],
                                            _past_picks(
                                                _latent_fragment(
                                                    latent,
                                                    tokens[m],
                                                    g_tile * STEPS + step,
                                                    lane,
                                                ),
                                                m * 16 + lane % 16,
                                                count,
                                                zero_pad,
                                            ),
                                            accumulators[m],
                                            g_weight_scales[step],
                                            fx.ptr_load(
                                                lds["latsc"]
                                                + tokens[m] * (LATENT_SCALES // 4)
                                                + g_tile * STEPS
                                                + step
                                            ),
                                        )
            for tile_k in range_constexpr(0 if rolled else k_tiles):
                item = n * k_tiles + tile_k
                before = clock()
                wait_for(item, have)
                if const_expr(tile_k == publish_at):
                    rocdl.s_wait_storecnt(0)
                _lds_barrier()
                up_wait = up_wait + since(before)
                if const_expr(tile_k == publish_at):  # noqa: SIM102
                    if (tid == 0) & (pending >= 0):
                        publish(pending)
                if item + ring - 1 < flat_of(have):
                    issue(
                        item + ring - 1,
                        (item + ring - 1) % ring,
                        have,
                        n,
                        claim,
                        claim_next,
                    )
                stage = smem.stages.ptr + (item % ring) * (SLOT_BYTES // 4)
                # One branch a wave (6 and 7 hold no rows), then every K step's
                # weights and scales loaded ahead of the first tile's WMMA chain:
                # a tile's own branch held the loads behind each WMMA.
                if wave < UP_WAVES:
                    item_scale = (
                        smem.item_scales.ptr
                        + (item % ring) * SCALE_WORDS
                        + wave * STEPS * 32
                        + lane
                    )
                    weights = [
                        _weight_operand(stage, wave, lane, step)
                        for step in range(STEPS)
                    ]
                    weight_scales = [
                        fx.ptr_load(item_scale + step * 32) for step in range(STEPS)
                    ]
                    for m in range_constexpr(tiles):
                        if m == 0 or m * 16 < count:
                            for step in range_constexpr(STEPS):
                                k_step = tile_k * STEPS + step
                                accumulators[m] = _wmma(
                                    weights[step],
                                    _past_picks(
                                        (
                                            _activation_fragment(
                                                lds["latq"]
                                                + k_step * 16 // LATENT_PAD_EVERY,
                                                latq_words,
                                                tokens[m],
                                                k_step,
                                                lane,
                                            )
                                            if tile_k < resident
                                            else _latent_fragment(
                                                latent, tokens[m], k_step, lane
                                            )
                                        ),
                                        m * 16 + lane % 16,
                                        count,
                                        zero_pad,
                                    ),
                                    accumulators[m],
                                    weight_scales[step],
                                    fx.ptr_load(
                                        lds["latsc"]
                                        + tokens[m] * (LATENT_SCALES // 4)
                                        + k_step
                                    ),
                                )
            before = clock()
            if const_expr(wide):
                # Each wave its own block: its halves' SiTU, its scale and
                # stores, no exchange.
                up_tiles = fx.min((count + 15) // 16, tiles)
                for up_m in range(fx.Int32(0), up_tiles, unroll=1):
                    if wave < UP_ROWS // 64:
                        situated = []
                        for h in range_constexpr(2):
                            chosen = [accumulators[h * tiles][e] for e in range(16)]
                            for other in range_constexpr(1, tiles):
                                chosen = [
                                    (up_m == other).select(
                                        accumulators[h * tiles + other][e], chosen[e]
                                    )
                                    for e in range(16)
                                ]
                            situated.append(_situ(chosen))
                        _epilogue(
                            lds,
                            inter,
                            0,
                            picks,
                            count,
                            block,
                            wave,
                            up_m,
                            lane,
                            in_row=True,
                            pairs=UP_ROWS // 64,
                            activated=True,
                            situated=situated,
                        )
            elif const_expr(rolled):
                up_tiles = fx.min((count + 15) // 16, tiles)
                for up_m in range(fx.Int32(0), up_tiles, unroll=1):
                    if wave < UP_WAVES:
                        chosen = [accumulators[0][e] for e in range(16)]
                        for other in range_constexpr(1, tiles):
                            chosen = [
                                (up_m == other).select(
                                    accumulators[other][e], chosen[e]
                                )
                                for e in range(16)
                            ]
                        fx.ptr_store(
                            fx.Vector.from_elements(_situ(chosen), fx.Float32),
                            lds["red"] + (wave * GFX1250.wave_size + lane) * 8,
                        )
                    _lds_barrier()
                    if wave < UP_ROWS // 64:
                        _epilogue(
                            lds,
                            inter,
                            0,
                            picks,
                            count,
                            block,
                            wave,
                            up_m,
                            lane,
                            in_row=True,
                            pairs=UP_ROWS // 64,
                            activated=True,
                        )
                    _lds_barrier()
            for m in range_constexpr(0 if rolled else tiles):
                if m == 0 or m * 16 < count:
                    # Each wave its own SiTU: 6 waves' share, not 3's.
                    if wave < UP_WAVES:
                        fx.ptr_store(
                            fx.Vector.from_elements(_situ(accumulators[m]), fx.Float32),
                            lds["red"] + (wave * GFX1250.wave_size + lane) * 8,
                        )
                    _lds_barrier()
                    if wave < UP_ROWS // 64:
                        _epilogue(
                            lds,
                            inter,
                            0,
                            picks,
                            count,
                            block,
                            wave,
                            m,
                            lane,
                            in_row=True,
                            pairs=UP_ROWS // 64,
                            activated=True,
                        )
                    _lds_barrier()
            up_epilogue = up_epilogue + since(before)
            pending = slot * FLAG_WORDS + block
            claim = claim_next
            n = n + 1
        rocdl.s_wait_storecnt(0)
        _lds_barrier()
        if (tid == 0) & (pending >= 0):
            publish(pending)
        up_cycles = since(up_start)
        stamp(2)

        rows_lds = smem.acts.ptr if staged_acts else lds["latq"]
        # a staged build's down output tile, past its picks' rows
        out_lds = smem.acts.ptr + stage_words
        current = fx.Int32(-1)
        start = fx.Int32(0)
        count = fx.Int32(0)
        first_pick = fx.Int32(0)
        waited = fx.Int32(0)
        switches = fx.Int32(0)
        down_wait = fx.Int32(0)
        i = fx.Int32(0)
        while i < downs:
            slot, tile = down_tile(i)
            # An expert's picks change only at a switch: its run's tiles carry
            # them, off each tile's path.
            if slot != current:
                start = fx.ptr_load(lds["start"] + slot)
                count = uniform(fx.ptr_load(lds["picks_n"] + slot))
                first_pick = fx.ptr_load(
                    lds["picks"] + start + fx.min(lane % 16, count - 1)
                )
                before = fx.Int32(_realtime()) if profile else fx.Int32(0)
                if tid == 0:
                    _bounded_wait(flags, slot, tag, state, bid)
                _lds_barrier()
                if const_expr(profile):
                    waited = waited + (fx.Int32(_realtime()) - before)
                    switches = switches + 1
                if const_expr(rolled):
                    # The picks' rows as 16-byte pieces, every load out before
                    # the first store: one device-scope round trip a switch, not
                    # one a 4-byte word a thread (a 48-pick entry's took 12).
                    last_piece = count * INTER_PIECES - 1
                    piece_at = [
                        fx.min(tid + r * THREADS, last_piece)
                        for r in range_constexpr(inter_rounds)
                    ]
                    piece_row = [at // INTER_PIECES for at in piece_at]
                    piece_word = [
                        (at - row * INTER_PIECES) * 4
                        for at, row in zip(piece_at, piece_row)
                    ]
                    piece_pick = [
                        fx.ptr_load(lds["picks"] + start + row) for row in piece_row
                    ]
                    piece_value = [
                        ld_dev(inter, pick * INTER_ROW_WORDS + word, 4)
                        for pick, word in zip(piece_pick, piece_word)
                    ]
                    for r in range_constexpr(inter_rounds):
                        if tid + r * THREADS <= last_piece:
                            fx.ptr_store(
                                fx.Vector(piece_value[r]),
                                rows_lds
                                + piece_row[r] * INTER_LDS_WORDS
                                + piece_word[r],
                            )
                for index in range_constexpr(
                    0 if rolled else (rows * INTER_ROW_WORDS + THREADS - 1) // THREADS
                ):
                    at = tid + index * THREADS
                    if at < count * INTER_ROW_WORDS:
                        pick = fx.ptr_load(lds["picks"] + start + at // INTER_ROW_WORDS)
                        value = ld_dev(
                            inter, pick * INTER_ROW_WORDS + at % INTER_ROW_WORDS
                        )
                        fx.ptr_store(
                            fx.Int32(value),
                            rows_lds
                            + at // INTER_ROW_WORDS * INTER_LDS_WORDS
                            + at % INTER_ROW_WORDS,
                        )
            current = slot
            item = have * k_tiles + i
            before = clock()
            wait_for(item, have)
            _lds_barrier()
            down_wait = down_wait + since(before)
            if item + ring - 1 < flat_of(have):
                issue(
                    item + ring - 1,
                    (item + ring - 1) % ring,
                    have,
                    n,
                    claim,
                    claim_next,
                )
            stage = smem.stages.ptr + (item % ring) * (SLOT_BYTES // 4)
            item_scale = (
                smem.item_scales.ptr
                + (item % ring) * SCALE_WORDS
                + wave * DOWN_STEPS * 32
                + lane
            )
            out = tile * TASK_ROWS + wave * 32 + (lane // 16) * 8
            if const_expr(rolled):
                down_weights = [
                    _weight_operand(stage, wave, lane, step, GROUP_DOWN_BYTES)
                    for step in range(DOWN_STEPS)
                ]
                down_scales = [
                    fx.ptr_load(item_scale + step * 32) for step in range(DOWN_STEPS)
                ]
                down_tiles = fx.min((count + 15) // 16, tiles)
                for down_m in range(fx.Int32(0), down_tiles, unroll=1):
                    down_index = down_m * 16 + lane % 16
                    down_local = fx.min(down_index, count - 1)
                    down_acc = fx.Vector.filled(16, 0.0, fx.Float32)
                    for step in range_constexpr(DOWN_STEPS):
                        down_acc = _wmma(
                            down_weights[step],
                            _past_picks(
                                _activation_fragment(
                                    rows_lds, INTER_LDS_WORDS, down_local, step, lane
                                ),
                                down_index,
                                count,
                                zero_pad,
                            ),
                            down_acc,
                            down_scales[step],
                            fx.ptr_load(
                                rows_lds
                                + down_local * INTER_LDS_WORDS
                                + INTER_WORDS
                                + step
                            ),
                        )
                    if const_expr(staged_acts and down_direct > 0):  # noqa: SIM102
                        # an entry of few picks (one M tile): its pieces straight
                        # out, as an unstaged build's; no output barrier this tile
                        if (count <= down_direct) & (down_index < count):
                            direct_pick = fx.ptr_load(lds["picks"] + start + down_index)
                            for half in range_constexpr(2):
                                direct_packed = (
                                    fx.Vector.from_elements(
                                        [down_acc[half * 8 + e] for e in range(8)],
                                        fx.Float32,
                                    )
                                    .to(fx.BFloat16)
                                    .bitcast(fx.Int32)
                                )
                                bo.buffer_store(
                                    direct_packed,
                                    rsrc(grouped),
                                    (direct_pick * LATENT + out + half * 16) // 2,
                                    cache_modifier=_out_cm(fused),
                                )
                    if const_expr(staged_acts):
                        # the tile's output, a pick's row, in LDS
                        for half in range_constexpr(2):
                            fx.ptr_store(
                                fx.Vector.from_elements(
                                    [down_acc[half * 8 + e] for e in range(8)],
                                    fx.Float32,
                                )
                                .to(fx.BFloat16)
                                .bitcast(fx.Int32),
                                out_lds
                                + down_index * OUT_ROW_WORDS
                                + (out - tile * TASK_ROWS + half * 16) // 2,
                            )
                    else:
                        if down_index < count:
                            down_pick = fx.ptr_load(lds["picks"] + start + down_index)
                            for half in range_constexpr(2):
                                down_packed = (
                                    fx.Vector.from_elements(
                                        [down_acc[half * 8 + e] for e in range(8)],
                                        fx.Float32,
                                    )
                                    .to(fx.BFloat16)
                                    .bitcast(fx.Int32)
                                )
                                bo.buffer_store(
                                    down_packed,
                                    rsrc(grouped),
                                    (down_pick * LATENT + out + half * 16) // 2,
                                    cache_modifier=_out_cm(fused),
                                )
                if const_expr(staged_acts and down_direct == 0):
                    # Every wave's columns in: a pick's 512 bytes a wave store.
                    _lds_barrier()
                    row_at = [
                        tid // 32 + r * (THREADS // 32)
                        for r in range_constexpr(out_rounds)
                    ]
                    row_values = [
                        fx.ptr_load(
                            out_lds + fx.min(row, count - 1) * OUT_ROW_WORDS + lane * 4,
                            result_type=fx.Vector.make_type(4, fx.Int32),
                        )
                        for row in row_at
                    ]
                    row_picks = [
                        fx.ptr_load(lds["picks"] + start + fx.min(row, count - 1))
                        for row in row_at
                    ]
                    for r in range_constexpr(out_rounds):
                        if row_at[r] < count:
                            bo.buffer_store(
                                fx.Vector(row_values[r]),
                                rsrc(grouped),
                                (row_picks[r] * LATENT + tile * TASK_ROWS) // 2
                                + lane * 4,
                                cache_modifier=_out_cm(fused),
                            )
                if const_expr(staged_acts and down_direct > 0):  # noqa: SIM102
                    # only the entries past ``down_direct`` picks staged their tile
                    if count > down_direct:
                        # Every wave's columns in: a pick's 512 bytes a wave store.
                        _lds_barrier()
                        late_row_at = [
                            tid // 32 + r * (THREADS // 32)
                            for r in range_constexpr(out_rounds)
                        ]
                        late_row_values = [
                            fx.ptr_load(
                                out_lds
                                + fx.min(row, count - 1) * OUT_ROW_WORDS
                                + lane * 4,
                                result_type=fx.Vector.make_type(4, fx.Int32),
                            )
                            for row in late_row_at
                        ]
                        late_row_picks = [
                            fx.ptr_load(lds["picks"] + start + fx.min(row, count - 1))
                            for row in late_row_at
                        ]
                        for r in range_constexpr(out_rounds):
                            if late_row_at[r] < count:
                                bo.buffer_store(
                                    fx.Vector(late_row_values[r]),
                                    rsrc(grouped),
                                    (late_row_picks[r] * LATENT + tile * TASK_ROWS) // 2
                                    + lane * 4,
                                    cache_modifier=_out_cm(fused),
                                )
            for m in range_constexpr(0 if rolled else tiles):
                if m == 0 or m * 16 < count:
                    index = m * 16 + lane % 16
                    local = fx.min(index, count - 1)
                    accumulator = fx.Vector.filled(16, 0.0, fx.Float32)
                    for step in range_constexpr(DOWN_STEPS):
                        accumulator = _wmma(
                            _weight_operand(stage, wave, lane, step, GROUP_DOWN_BYTES),
                            _past_picks(
                                _activation_fragment(
                                    rows_lds, INTER_LDS_WORDS, local, step, lane
                                ),
                                index,
                                count,
                                zero_pad,
                            ),
                            accumulator,
                            fx.ptr_load(item_scale + step * 32),
                            fx.ptr_load(
                                rows_lds + local * INTER_LDS_WORDS + INTER_WORDS + step
                            ),
                        )
                    if index < count:
                        pick = (
                            first_pick
                            if m == 0
                            else fx.ptr_load(lds["picks"] + start + index)
                        )
                        for half in range_constexpr(2):
                            packed = (
                                fx.Vector.from_elements(
                                    [accumulator[half * 8 + e] for e in range(8)],
                                    fx.Float32,
                                )
                                .to(fx.BFloat16)
                                .bitcast(fx.Int32)
                            )
                            bo.buffer_store(
                                packed,
                                rsrc(grouped),
                                (pick * LATENT + out + half * 16) // 2,
                                cache_modifier=_out_cm(fused),
                            )
            i = i + 1
        stamp(3)
        stamp(4, downs)
        if const_expr(profile):  # noqa: SIM102
            if tid == 0:
                st_dev(waited, state, MOE_STATE_WORDS + 256 * 5 + bid * 2)
                st_dev(switches, state, MOE_STATE_WORDS + 256 * 5 + bid * 2 + 1)
                st_dev(up_wait, state, MOE_STATE_WORDS + 256 * 7 + bid * 3)
                st_dev(up_epilogue, state, MOE_STATE_WORDS + 256 * 7 + bid * 3 + 1)
                st_dev(down_wait, state, MOE_STATE_WORDS + 256 * 7 + bid * 3 + 2)
                st_dev(up_cycles, state, MOE_STATE_WORDS + 256 * 10 + bid)
        if const_expr(fused is not None):
            rocdl.s_wait_storecnt(0)
            _lds_barrier()
            fused["down_done"](tag)
        if tid == 0:  # noqa: SIM102
            if task_queue.take(task_queue.word(state + 4)) == 255:
                st_dev(fx.Int32(0), state, 1)
                if const_expr(dynamic):
                    st_dev(fx.Int32(0), state, 0)
                st_dev(epoch + 1, state, 2)

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        ids: Int64,
        latent: Int64,
        scales: Int64,
        w13: Int64,
        w13s: Int64,
        w2: Int64,
        w2s: Int64,
        inter: Int64,
        grouped: Int64,
        flags: Int64,
        state: Int64,
    ):
        _ = sources
        body(
            fx.SharedAllocator().allocate(Lds).peek(),
            ids,
            latent,
            scales,
            w13,
            w13s,
            w2,
            w2s,
            inter,
            grouped,
            flags,
            state,
        )

    @flyc.jit
    def launch(
        ids: Int64,
        latent: Int64,
        scales: Int64,
        w13: Int64,
        w13s: Int64,
        w2: Int64,
        w2s: Int64,
        inter: Int64,
        grouped: Int64,
        flags: Int64,
        state: Int64,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _ = sources
        kernel(
            ids, latent, scales, w13, w13s, w2, w2s, inter, grouped, flags, state
        ).launch(grid=(256,), block=(THREADS,), stream=stream)

    return MoeKernel(name, launch, (256,), Lds, body)
