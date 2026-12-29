# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A vocab head's dot ``bf16(x . W[v])`` over this rank's vocab rows, a task
a CTA: the part every head launch shares (the LM head, ``lm_head.kernel``;
DeepSeek-V4.1's draft head, ``deepseek_v41/mono/kernels/draft_head``).

``W`` is the LM head shard as loaded (row-major [vocab, K] bf16). A task's
``blocks`` blocks of ``row_groups_per_block`` row groups of 16 rows
(``task_shape``), a row group ``k_split`` waves (the MFMA's A; ``row_group``,
``k_split_index``), x's rows (every row of the step, in LDS: whole or in
``kparts`` K slices landed in turn) the B columns, 16 a chunk. The weights
stream in units of 128 K elements a wave: each load reads 4 rows x 256
contiguous bytes (whole cache lines), the unit normally goes through the wave's
own LDS tile into the MFMA's layout (same K order at any slicing), one bf16 MFMA
a 32-element step and chunk; a row group's waves take every ``k_split``-th
unit each, their sums added in split order before bf16 rounding. Two
splits own alternate chunks, each output produced once (``_scatter_logits``).

Direct builds read each MFMA's four 16-byte vectors per row in lane
order. The former staging space extends x's K slice. Once all waves have
finished reading x, its first tile per wave holds alternate split sums.

A build key using these provides ``num_tokens``, ``vocab_shard_size``, ``hidden``,
``prefetch`` (K steps in flight a wave), ``row_groups_per_block``,
``blocks`` and ``k_split`` (``task_shape``), ``chunks``, ``steps``,
``kparts`` / ``psteps`` / ``pitch`` (x's K slicing in LDS), ``a_stage`` (the
waves' staging tiles, ``stage_words``) and ``x_in_launch`` (x written by
this launch: read at device scope after every row's flag in the context's
``hxr``). ``reuse_weight`` allows a fitting shard to remain cached for the
following GEMM. ``direct`` selects lane-ordered weight loads. A direct
split uses ``lds_words`` to check that its partial sums fit.
"""

from typing import NamedTuple

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from atom.mono.device import target
from atom.mono.device.gemv import dma_rows
from atom.mono.device.hand_off import ACROSS_LAUNCHES, WITHIN_LAUNCH
from atom.mono.device.ops import (
    CM_NT,
    LOADS_STAY,
    bf16_round,
    butterfly,
    close_dma_group,
    dpp_pin,
    dpp_pin_tid,
    mfma_bf16,
    ring_copies_landed,
    rms_rstd,
    rsrc,
    traced,
    wave_of,
)
from atom.mono.device.pointers import VMCNT_MAX
from atom.mono.lm_head import tuning
from atom.mono.plan.execution import BLOCKS, THREADS, WAVES

RG = 16  # vocab rows a row group (the MFMA's M) and rows a chunk of x (its N)
KSTEP = 32  # K an MFMA step (the MFMA's K)
# K steps a weight unit: a wave's 16 rows x 128 elements, read 4 rows x 256
# contiguous bytes an instruction, through LDS into the MFMA's layout
UNIT = 4
STAGE_PITCH = UNIT * KSTEP // 2 + 4  # words a staged row (+4: bank spread)
# a wave's chunks of sums a staging tile holds (``_scatter_logits``): 4 f32 a lane
SUMS_PER_TILE = RG * STAGE_PITCH // (4 * 64)
LDS_BYTES = 160 * 1024
FUSE_CHUNKS = 4  # x's chunks from which a task's blocks share a pass (``fused_blocks``)


class TaskShape(NamedTuple):
    """CTA geometry shared by planning, peer allocation and the dot builds."""

    row_groups_per_block: int
    blocks: int
    k_split: int

    @property
    def supports_direct(self) -> bool:
        """Direct loads exchange partial sums between two waves of one block."""
        return self.k_split == 2 and self.blocks == 1


def task_shape(vocab_shard_size: int, hidden: int) -> TaskShape:
    """Pack whole K units into waves and the shard into at most BLOCKS CTAs."""
    split = tuning.k_split(vocab_shard_size, hidden)
    # Planning can precede shape_refusal. Only a tuned split needs this check.
    assert split == 1 or (split == 2 and hidden % (KSTEP * UNIT * split) == 0)
    row_groups = WAVES // split
    blocks = -(-vocab_shard_size // (row_groups * RG * BLOCKS))
    # Split reductions share one block's staging space.
    assert split == 1 or blocks == 1
    return TaskShape(row_groups, blocks, split)


def task_count(vocab_shard_size: int, hidden: int) -> int:
    """The dot's tasks (CTAs) over a ``vocab_shard_size``-row shard
    (``task_shape``)."""
    row_groups, blocks, _ = task_shape(vocab_shard_size, hidden)
    return -(-vocab_shard_size // (row_groups * RG * blocks))


def row_group(c):
    """The wave's row group of a block (``task_shape``)."""
    p = c["key"]
    if const_expr(p.k_split == 1):
        return c["wave"]
    return c["wave"] % p.row_groups_per_block


def k_split_index(c):
    """The wave's K split of its row group: units ``k_split_index`` + j
    ``k_split`` (``dot_blocks``)."""
    p = c["key"]
    return c["wave"] // p.row_groups_per_block


def lds_quad(c, at):
    """LDS words ``at`` .. + 3 (``at`` a multiple of 4) in one 16-byte read."""
    return fx.Vector(
        fx.ptr_load(c["lds"] + at, result_type=fx.Vector.make_type(4, fx.Int32))
    )


@traced
def x_ready(c):
    """``x_in_launch``: every row's flag (``hxr``), a lane a row."""
    p = c["key"]
    if const_expr(p.x_in_launch):
        lane = c["lane"]
        c["mailbox"].poll(
            [
                (c["hxr"], fx.min(lane + 64 * k, fx.Int32(p.num_tokens - 1)), 1)
                for k in range(-(-p.num_tokens // 64))
            ]
        )


def stage_words(tiles: int) -> int:
    """Every wave's ``tiles`` staging tiles (one a block a pass, ``fused``: a
    block's A operands are read step by step, after the pass's other blocks
    have staged theirs)."""
    return WAVES * RG * STAGE_PITCH * tiles


def weight_cache_modifier(
    arch: str, vocab_shard_size: int, hidden: int, reuse_weight: bool
) -> int:
    """Keep a bf16 shard in gfx950's MALL for the following draft GEMM
    when it fits. A larger shard streams through the cache and evicts
    its first rows before the next pass can reuse them."""
    if reuse_weight and 2 * vocab_shard_size * hidden <= target.MALL_BYTES.get(arch, 0):
        return 0
    return CM_NT


def issue(c, blk, u):
    """Weight unit ``u`` + ``k_split_index`` of the wave's 16 W rows of
    block ``blk`` (K steps UNIT that ..): load s reads rows 4 s .. + 3, 256
    contiguous bytes each (lane ``lane``: row 4 s + lane // 16, its 16 B at
    (lane % 16) 16), whole cache lines an instruction; a row group past
    ``vocab_shard_size`` reads 0 (past the descriptor)."""
    p, lane = c["key"], c["lane"]
    modifier = weight_cache_modifier(
        target.arch(), p.vocab_shard_size, p.hidden, p.reuse_weight
    )
    rg = (c["t"] * p.blocks + blk) * p.row_groups_per_block + row_group(c)
    live = rg < p.vocab_shard_size // RG
    loads = []
    for s in range_constexpr(RG // 4):
        if const_expr(p.direct):
            # MFMA A for K step s, eight bf16 elements per lane.
            row = rg * RG + lane % 16
            off = (
                row * (p.hidden // 2) + (u * UNIT + s) * (KSTEP // 2) + (lane // 16) * 4
            )
        else:
            row = rg * RG + 4 * s + lane // 16
            off = row * (p.hidden // 2) + u * (UNIT * KSTEP // 2) + (lane % 16) * 4
        if const_expr(p.k_split > 1):
            off = off + k_split_index(c) * (UNIT * KSTEP // 2)
        off = live.select(off, fx.Int32(p.vocab_shard_size * p.hidden // 2))
        load = bo.buffer_load(
            c["r_w"], off, vec_width=4, dtype=T.i32, cache_modifier=modifier
        )
        loads.append(fx.Vector(load))
    return loads


def stage_unit(c, loads, k):
    """A unit's loads (``issue``) into the wave's LDS tile ``k`` (the pass's
    k-th block); returns the word of lane ``lane``'s A operand of the unit's
    first K step (row lane % 16, K 8 (lane // 16) .. + 7; step t at
    + t KSTEP / 2), read where its MFMA uses it (``lds_quad``): the wave's
    own tile, in program order, no barrier."""
    p, lane = c["key"], c["lane"]
    tile = p.a_stage + (k * WAVES + c["wave"]) * (RG * STAGE_PITCH)
    for s in range_constexpr(RG // 4):
        at = tile + (4 * s + lane // 16) * STAGE_PITCH + (lane % 16) * 4
        fx.ptr_store(loads[s], c["lds"] + at)
    return tile + (lane % 16) * STAGE_PITCH + (lane // 16) * 4


@traced
def copy_x(c, part):
    """K slice ``part`` of x [rows, K] into LDS (row r at word r pitch) by
    LDS DMA (``gemv.dma_rows``: no VGPR holding x; a slice is whole weight
    units, 128-byte multiples), from x's one resource at the slice's column
    (a build-time byte); device scope where this launch wrote x
    (``x_in_launch``). The copies stay ahead of every later vector-memory op
    (``close_dma_group``)."""
    p = c["key"]
    k = p.psteps * KSTEP
    aux = (WITHIN_LAUNCH if p.x_in_launch else ACROSS_LAUNCHES).cache
    # the wave through an identity DPP move (``dpp_pin_tid``, convergent, so
    # kept in its block): the rows' M0 / SGPR offsets made at a block's first
    # copy and held by its later copies (the slices land on the same rows)
    wave = dpp_pin_tid(c["tid"], THREADS) // wave_of(None)
    dma_rows(
        rsrc(c["args"]["x"]),
        wave,
        c["lane"],
        p.num_tokens,
        2 * p.hidden,
        2 * k,
        c["lds"],
        p.pitch,
        aux,
        src_at=part * k * 2,
    )
    close_dma_group()


def fused_blocks(blocks: int, chunks: int) -> int:
    """Blocks a pass of ``dot_blocks`` takes over a task's ``blocks``: all of
    them from ``FUSE_CHUNKS`` chunks of x on, where x's LDS reads, landed and
    read once a pass, bound the dot; else one."""
    return blocks if chunks >= FUSE_CHUNKS else 1


def x_slices(steps: int, fits, k_split: int = 1) -> int | None:
    """The K slices x lands in (``copy_x``) over ``steps`` K steps: the
    fewest dividing the weight units, each slice whole ``k_split`` units (a
    unit of each K split, ``dot_blocks``), whose slice ``fits(slices)`` in
    LDS; None where none fits."""
    units = steps // UNIT
    return next(
        (
            kp
            for kp in range(1, units + 1)
            if units % kp == 0 and units // kp % k_split == 0 and fits(kp)
        ),
        None,
    )


def dot_layout(
    steps: int, blocks: int, chunks: int, words, options=(None,), k_split: int = 1
):
    """(fused, option, kparts) of a build's dot, in its LDS: the first of the
    build's own LDS ``options`` (in preference) with a slicing that fits, at
    the blocks a pass takes (``fused_blocks``', else one block where no K
    slicing fits beside its staging tiles), and x's fewest K slices that fit
    (``x_slices``, of its ``k_split``); ``words(kparts, fused, option)`` the
    build's LDS words. An option comes before the fusing: a later option is
    taken only where the earlier fits at no fusing. Where none fits: one
    block, the last option, the most slices -- past the LDS, which the build
    refuses."""
    for option in options:
        for fused in dict.fromkeys((fused_blocks(blocks, chunks), 1)):
            kp = x_slices(
                steps,
                lambda kp, f=fused, o=option: words(kp, f, o) * 4 <= LDS_BYTES,
                k_split,
            )
            if kp is not None:
                return fused, option, kp
    return 1, options[-1], steps // UNIT // k_split


@traced
def dot_blocks(c, blks, put):
    """Blocks ``blks``' logits in one pass over K: per weight unit each
    block's load ``prefetch`` K steps ahead over them all, the units through
    the wave's LDS tile (``stage_unit``) in turn, then a K step and 16-row
    chunk of x read once for one MFMA a block; ``put(c, blk, ch, vals)``
    each block's chunk's 4 logits a lane (x row lane % 16 + 16 ch, vocab rows
    4 (lane // 16) .. + 3 of the wave's group), rounded to bf16. A row's K
    order is the same however many blocks share the pass. A wave takes its
    K split's units (``k_split_index`` + j ``k_split``), its row group's
    sums added over the splits before the owning wave puts each chunk.

    x's K slices (``copy_x``) each land once every wave is past the last;
    each wave waits for its copies past the weight loads issued since, which
    stay in flight."""
    p, lane = c["key"], c["lane"]
    xrows = [
        fx.min(lane % 16 + RG * ch, fx.Int32(p.num_tokens - 1)) * p.pitch
        + (lane // 16) * 4
        for ch in range(p.chunks)
    ]
    if const_expr(p.k_split > 1):
        # the K split's unit of each ``k_split`` within the slice
        xrows = [xr + k_split_index(c) * (UNIT * KSTEP // 2) for xr in xrows]
    # x's rows' LDS words, made once a pass: a K step's read is its step's
    # immediate offset within the slice past them (past 64 KB a K step's
    # address is no read's offset, and LLVM would hold one a step); through
    # an identity DPP move in quads (``dpp_pin``), so a read is known
    # 16-byte aligned
    xbase = [c["ldsf"] + dpp_pin(xr // 4) * 4 for xr in xrows]
    accs = [
        [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(p.chunks)] for _ in blks
    ]
    units = p.steps // UNIT // p.k_split  # the wave's
    ahead = max(1, p.prefetch // UNIT // len(blks))
    q = [
        [issue(c, blk, j * p.k_split) for blk in blks] for j in range(min(ahead, units))
    ]
    n_pre = len(q)
    since_copy = 0  # weight loads issued past the last slice's copies
    for j in range_constexpr(units):
        u = j * p.k_split  # the unit of K split 0
        i0 = u * UNIT
        lands = i0 % p.psteps == 0 and (p.kparts > 1 or blks[0] == 0)
        # x's slices land past the blocks' first weight loads: they stream
        # while x is awaited (``x_ready``) and loaded
        if const_expr(lands):
            gpu.barrier()  # every wave past the last slice (or the last block)
            if const_expr(blks[0] == 0 and u == 0):
                x_ready(c)
            copy_x(c, i0 // p.psteps)
            since_copy = 0
        # the unit's weight loads issued before the wait for x's copies: the
        # wait drains only the loads issued before the copies
        if const_expr(j + n_pre < units):
            q.append([issue(c, blk, (j + n_pre) * p.k_split) for blk in blks])
            since_copy += len(blks) * RG // 4
            # the loads stay at their issue: under register pressure LLVM
            # sinks them to their unit, the prefetch gone
            rocdl.sched_barrier(LOADS_STAY)
        if const_expr(lands):
            ring_copies_landed(min(since_copy, VMCNT_MAX))
            gpu.barrier()
        if const_expr(not p.direct):
            arows = [stage_unit(c, loads, k) for k, loads in enumerate(q[j])]
        for t in range_constexpr(UNIT):
            # each block's A operand of step t, read for its step only: a
            # unit's quads held at once were 4 VGPRs a step a block
            if const_expr(p.direct):
                a = [q[j][0][t]]
            else:
                a = [lds_quad(c, ar + t * (KSTEP // 2)) for ar in arows]
            for ch in range_constexpr(p.chunks):
                b = fx.ptr_load(
                    xbase[ch] + (i0 + t) % p.psteps * (KSTEP // 2),
                    result_type=fx.Vector.make_type(4, fx.Float32),
                )
                for k in range_constexpr(len(blks)):
                    accs[k][ch] = mfma_bf16(
                        a[k].bitcast(fx.BFloat16),
                        b.bitcast(fx.BFloat16),
                        accs[k][ch],
                    )
    if const_expr(p.k_split == 2):
        _scatter_logits(c, blks, accs, put)
    else:
        for k in range_constexpr(len(blks)):
            for ch in range_constexpr(p.chunks):
                put(c, blks[k], ch, [bf16_round(accs[k][ch][e]) for e in range(4)])


def _sum_address(c, k, wave, i):
    if const_expr(c["key"].direct):
        tile = wave * (RG * STAGE_PITCH)
    else:
        tile = c["key"].a_stage + (k * WAVES + wave) * (RG * STAGE_PITCH)
    return c["ldsf"] + (tile + i * 256 + c["lane"] * 4)


@traced
def _scatter_logits(c, blks, accs, put):
    """Two waves share a row group. Send the other wave its chunks via
    the sender's staging tile. The owner adds split zero first and stores
    the result once. Every wave reaches both barriers of each round."""
    p = c["key"]
    assert len(blks) == 1 and p.k_split == 2
    split = k_split_index(c)
    stride = 2 if p.direct else 1
    if const_expr(stride == 2):
        # Both splits must finish reading x before its LDS becomes the exchange tile.
        assert p.lds_words >= stage_words(1)
        gpu.barrier()
    for ch0 in range_constexpr(0, p.chunks, SUMS_PER_TILE * stride):
        end = min(ch0 + SUMS_PER_TILE * stride, p.chunks)
        for ch in range_constexpr(ch0, end):
            if split != ch % 2:
                fx.ptr_store(
                    accs[0][ch], _sum_address(c, 0, c["wave"], (ch - ch0) // stride)
                )
        gpu.barrier()
        for ch in range_constexpr(ch0, end):
            if split == ch % 2:
                other = row_group(c) + (1 - ch % 2) * p.row_groups_per_block
                part = fx.Vector(
                    fx.ptr_load(
                        _sum_address(c, 0, other, (ch - ch0) // stride),
                        result_type=fx.Vector.make_type(4, fx.Float32),
                    )
                )
                own = accs[0][ch]
                total = own + part if ch % 2 == 0 else part + own
                put(c, blks[0], ch, [bf16_round(total[e]) for e in range(4)])
        gpu.barrier()


def dots(c, put):
    """Every block's logits (``dot_blocks``), ``fused`` blocks a pass."""
    p = c["key"]
    # unrolled: a runtime loop holds the next pass's addresses live beside
    # the prefetch and spills
    for b0 in range_constexpr(0, p.blocks, p.fused):
        if const_expr(b0 > 0):
            rocdl.sched_barrier(0)
        dot_blocks(c, tuple(range(b0, min(b0 + p.fused, p.blocks))), put)


def put_vocab_row(c, blk):
    """The first of the 4 vocab rows of this shard a lane's put of block
    ``blk`` holds (``dot_blocks``' ``put``: 4 (lane // 16) .. + 3 of the
    wave's row group)."""
    p = c["key"]
    rg = (c["t"] * p.blocks + blk) * p.row_groups_per_block + row_group(c)
    return rg * RG + (c["lane"] // 16) * 4


@traced
def row_rstd(c, groups, lives):
    """The final RMSNorm's rstd of a row a head norms (``common.norm_row``,
    V4.1's ``draft_head.tail_row``): ``groups`` this thread's 8-column f32
    groups of it, live where ``lives``, summed over the CTA through LDS
    (``a_red``), rounded as aiter's norm (``rms_rstd``)."""
    p, lane = c["key"], c["lane"]
    sq = fx.Float32(0.0)
    for k in range_constexpr(len(groups)):
        for e in range_constexpr(8):
            sq = sq + lives[k].select(groups[k][e] * groups[k][e], fx.Float32(0.0))
    sq = butterfly(sq, (1, 2, 4, 8, 16, 32))
    if lane == 0:
        fx.ptr_store(sq, c["ldsf"] + (p.a_red + c["wave"]))
    gpu.barrier()
    tot = fx.ptr_load(c["ldsf"] + p.a_red)
    for w in range_constexpr(1, WAVES):
        tot = tot + fx.ptr_load(c["ldsf"] + (p.a_red + w))
    return rms_rstd(tot, p.hidden, p.eps)
