# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A vocab head's dot ``bf16(x . W[v])`` over this rank's vocab rows, a task
a CTA: the part every head launch shares (the LM head, ``lm_head.kernel``;
DeepSeek-V4.1's draft head, ``deepseek_v41/mono/kernels/draft_head``).

``W`` is the LM head shard as loaded (row-major [vocab, K] bf16). A task's
``blocks`` blocks of ``VT`` rows, a wave 16 rows (the MFMA's A), x's rows
(every row of the step, in LDS: whole or in ``kparts`` K slices landed in
turn) the B columns, 16 a chunk. The weights stream in units of 128 K
elements a wave: each load reads 4 rows x 256 contiguous bytes (whole cache
lines), the unit goes through the wave's own LDS tile into the MFMA's layout
(same K order at any slicing), one bf16 MFMA a 32-element step and chunk.
Each logit, rounded to bf16, goes to the caller's ``put``.

A build key using these provides: ``rows``, ``vocab``, ``hidden``,
``prefetch`` (K steps in flight a wave), ``blocks``, ``chunks``, ``steps``,
``kparts`` / ``psteps`` / ``pitch`` (x's K slicing in LDS), ``a_stage`` (the
waves' staging tiles, ``stage_words``) and ``x_in_launch`` (x written by this
launch: read at device scope after every row's flag in the context's ``hxr``).
"""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from atom.mono.device.gemv import dma_rows
from atom.mono.device.ops import (
    CM_DEV,
    CM_NT,
    bf16_round,
    butterfly,
    close_dma_group,
    mfma_bf16,
    pin_s,
    pin_v,
    ring_copies_landed,
    rms_rstd,
    rsrc,
    traced,
)
from atom.mono.device.ring_gemv import VMCNT_MAX
from atom.mono.plan.execution import WAVES

RG = 16  # vocab rows a row group (the MFMA's M) and rows a chunk of x (its N)
KSTEP = 32  # K an MFMA step (the MFMA's K)
# K steps a weight unit: a wave's 16 rows x 128 elements, read 4 rows x 256
# contiguous bytes an instruction, through LDS into the MFMA's layout
UNIT = 4
STAGE_PITCH = UNIT * KSTEP // 2 + 4  # words a staged row (+4: bank spread)
VT = WAVES * RG  # vocab rows a block
LDS_BYTES = 160 * 1024
# sched_barrier mask: the classes that may cross it -- VALU, SALU, VMEM
# write, DS write, TRANS; not vector-memory reads, MFMAs nor DS reads (nor
# "all ALU", which takes MFMAs in, nor "all DS", which takes the reads in):
# x's B-operand reads hoisted units ahead hold a VGPR quad each
LOADS_STAY = 0x2 | 0x4 | 0x40 | 0x200 | 0x400
FUSE_CHUNKS = 4  # x's chunks from which a task's blocks share a pass (``fused_blocks``)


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
        c["mb"].poll(
            [
                (c["hxr"], fx.min(lane + 64 * k, fx.Int32(p.rows - 1)), 1)
                for k in range(-(-p.rows // 64))
            ]
        )


def stage_words(tiles: int) -> int:
    """Every wave's ``tiles`` staging tiles (one a block a pass, ``fused``: a
    block's A operands are read step by step, after the pass's other blocks
    have staged theirs)."""
    return WAVES * RG * STAGE_PITCH * tiles


def issue(c, blk, u):
    """Weight unit ``u`` of the wave's 16 W rows of block ``blk`` (K steps
    UNIT u ..): load s reads rows 4 s .. + 3, 256 contiguous bytes each (lane
    ``lane``: row 4 s + lane // 16, its 16 B at (lane % 16) 16), whole cache
    lines an instruction; a row group past ``vocab`` reads 0 (past the
    descriptor)."""
    p, lane = c["key"], c["lane"]
    rg = (c["t"] * p.blocks + blk) * WAVES + c["wave"]
    live = rg < p.vocab // RG
    loads = []
    for s in range_constexpr(RG // 4):
        row = rg * RG + 4 * s + lane // 16
        off = row * (p.hidden // 2) + u * (UNIT * KSTEP // 2) + (lane % 16) * 4
        off = live.select(off, fx.Int32(p.vocab * p.hidden // 2))
        load = bo.buffer_load(
            c["r_w"], off, vec_width=4, dtype=T.i32, cache_modifier=CM_NT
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
    aux = CM_DEV if p.x_in_launch else 0
    # the wave pinned: the rows' M0 / SGPR offsets made at each slice's copy,
    # not a set held over the whole dot (the slices land on the same rows)
    dma_rows(
        rsrc(c["args"]["x"]), pin_s(c["wave"]), c["lane"], p.rows, 2 * p.hidden,
        2 * k, c["lds"], p.pitch, aux, src_at=part * k * 2,
    )  # fmt: skip
    close_dma_group()


def fused_blocks(blocks: int, chunks: int) -> int:
    """Blocks a pass of ``dot_blocks`` takes over a task's ``blocks``: all of
    them from ``FUSE_CHUNKS`` chunks of x on, where x's LDS reads, landed and
    read once a pass, bound the dot; else one."""
    return blocks if chunks >= FUSE_CHUNKS else 1


def x_slices(steps: int, fits) -> int | None:
    """The K slices x lands in (``copy_x``) over ``steps`` K steps: the
    fewest dividing the weight units whose slice ``fits(slices)`` in LDS;
    None where none fits."""
    units = steps // UNIT
    return next(
        (kp for kp in range(1, units + 1) if units % kp == 0 and fits(kp)), None
    )


def dot_layout(steps: int, blocks: int, chunks: int, words, options=(None,)):
    """(fused, option, kparts) of a build's dot, in its LDS: the first of the
    build's own LDS ``options`` (in preference) with a slicing that fits, at
    the blocks a pass takes (``fused_blocks``', else one block where no K
    slicing fits beside its staging tiles), and x's fewest K slices that fit
    (``x_slices``); ``words(kparts, fused, option)`` the build's LDS words.
    An option comes before the fusing: a later option is taken only where
    the earlier fits at no fusing. Where none fits: one block, the last
    option, every unit its own slice -- past the LDS, which the build
    refuses."""
    for option in options:
        for fused in dict.fromkeys((fused_blocks(blocks, chunks), 1)):
            kp = x_slices(
                steps, lambda kp, f=fused, o=option: words(kp, f, o) * 4 <= LDS_BYTES
            )
            if kp is not None:
                return fused, option, kp
    return 1, options[-1], steps // UNIT


@traced
def dot_blocks(c, blks, put):
    """Blocks ``blks``' logits in one pass over K: per weight unit each
    block's load ``prefetch`` K steps ahead over them all, the units through
    the wave's LDS tile (``stage_unit``) in turn, then a K step and 16-row
    chunk of x read once for one MFMA a block; ``put(c, blk, ch, vals)``
    each block's chunk's 4 logits a lane (x row lane % 16 + 16 ch, vocab rows
    4 (lane // 16) .. + 3 of the wave's group), rounded to bf16. A row's K
    order is the same however many blocks share the pass.

    x's K slices (``copy_x``) each land once every wave is past the last;
    each wave waits for its copies past the weight loads issued since, which
    stay in flight."""
    p, lane = c["key"], c["lane"]
    xrows = [
        fx.min(lane % 16 + RG * ch, fx.Int32(p.rows - 1)) * p.pitch + (lane // 16) * 4
        for ch in range(p.chunks)
    ]
    # x's rows' LDS words, made once a pass: a K step's read is its step's
    # immediate offset within the slice past them (past 64 KB a K step's
    # address is no read's offset, and LLVM would hold one a step); pinned
    # in quads, so a read is known 16-byte aligned
    xbase = [c["ldsf"] + pin_v(xr // 4) * 4 for xr in xrows]
    accs = [
        [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(p.chunks)] for _ in blks
    ]
    units = p.steps // UNIT
    ahead = max(1, p.prefetch // UNIT // len(blks))
    q = [[issue(c, blk, u) for blk in blks] for u in range(min(ahead, units))]
    n_pre = len(q)
    since_copy = 0  # weight loads issued past the last slice's copies
    for u in range_constexpr(units):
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
        if const_expr(u + n_pre < units):
            q.append([issue(c, blk, u + n_pre) for blk in blks])
            since_copy += len(blks) * RG // 4
            # the loads stay at their issue: under register pressure LLVM
            # sinks them to their unit, the prefetch gone
            rocdl.sched_barrier(LOADS_STAY)
        if const_expr(lands):
            ring_copies_landed(min(since_copy, VMCNT_MAX))
            gpu.barrier()
        arows = [stage_unit(c, loads, k) for k, loads in enumerate(q[u])]
        for t in range_constexpr(UNIT):
            # each block's A operand of step t, read for its step only: a
            # unit's quads held at once were 4 VGPRs a step a block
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
    for k in range_constexpr(len(blks)):
        for ch in range_constexpr(p.chunks):
            put(c, blks[k], ch, [bf16_round(accs[k][ch][e]) for e in range(4)])


def dots(c, put):
    """Every block's logits (``dot_blocks``), ``fused`` blocks a pass."""
    p = c["key"]
    # unrolled: a runtime loop holds the next pass's addresses live beside
    # the prefetch and spills
    for b0 in range_constexpr(0, p.blocks, p.fused):
        if const_expr(b0 > 0):
            rocdl.sched_barrier(0)
        dot_blocks(c, tuple(range(b0, min(b0 + p.fused, p.blocks))), put)


@traced
def row_rstd(c, groups, lives):
    """The final RMSNorm's rstd of a row a head norms (``kernel.norm_row``,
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
