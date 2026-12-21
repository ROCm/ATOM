# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Device-side primitives of the mono kernels: wave reductions and shuffles, the
approximate hardware math, bf16 / fp8 packing, buffer resources, the
execution-model constants and the kernel symbol naming.

Ported from the FlyDSL GLM-5 layer kernel (ROCm/FlyDSL branch
``glm5-mla-moe-layer-monokernel`` @ 1e28fd8a,
``kernels/mla_moe_layer/shared_reuse_moe_kernel.py``). Only published flydsl APIs
and aiter's vendored ``buffer_ops`` / ``dpp_utils`` are used.

Every function but ``kernel_symbol`` and ``launcher`` is traced inside a
``@flyc.kernel`` body.

Raw boundaries kept, for want of an equivalent on the pinned FlyDSL:
``buffer_ops`` loads / stores (the kernels take raw Int64 addresses, no tensors
for ``make_buffer_tensor``); raw MFMA intrinsics (hand-laid operands: permlane
transposes, fp8 packing, MXFP4 scales); the LLVM intrinsics here (``expect``,
``s_memrealtime``, the approximate rsq / rcp / exp2) and the struct unpacking of
``permlane*_swap``.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, replace

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.dpp_utils import update_dpp_i32
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import T, as_ir_value

from atom.mono.device import target
from atom.mono.plan.build_key import kernel_symbol  # noqa: F401
from atom.mono.plan.execution import THREADS, WAVES
from atom.mono.polling import SPIN_PAUSE_ASM

# The gfx940 family's cache-policy words (`target.GFX940_SC1` and the rest),
# for the kernels that build for that family alone; a kernel built for gfx12
# too asks `target.cache_policy`. CM_NT: a weight a layer reads once streams
# past the caches it would only evict the step's reused data from.
CM_DEV = target.GFX940_SC1
CM_SYS = target.GFX940_SC0 | target.GFX940_SC1
CM_NT = target.GFX940_NT

# The wave sizes the cross-lane primitives are written for (their
# ``wave_size``): gfx9's 64 lanes (DPP row_bcast, v_permlane{16,32}_swap) and
# gfx12's 32 (no row_bcast or v_permlane32_swap; v_permlanex16 across the two
# rows). DPP within a 16-lane row and v_permlane16_swap are on both.
WAVE64 = 64
WAVE32 = 32
SUPPORTED_WAVE_SIZES = (WAVE64, WAVE32)


def wave_of(wave_size: int | None) -> int:
    """``wave_size``, or where None (every primitive's default) the wave of
    the target being traced for (``target.wave_size``)."""
    return target.wave_size() if wave_size is None else wave_size


# v_permlanex16's lane selects: lane i of a row reads lane i of the other row
_PERMLANEX16_SAME_LANE = (0x76543210, 0xFEDCBA98)
# ... every lane of a row reads lane 15 of the other row
_PERMLANEX16_LANE_15 = (0xFFFFFFFF, 0xFFFFFFFF)


def launcher(symbol):
    """``flyc.jit`` for the launcher of the kernel named ``symbol``
    (``kernel_symbol``), named ``launch_<stem>_<params>`` after it: FlyDSL
    names a launcher's cache directory after the function, on its first call.
    Renamed once jitted: the rewriter finds the function by its name."""
    name = re.fullmatch(r"_ZN4atom\d+(\w+)E", symbol)[1]

    def jit(fn):
        jitted = flyc.jit(fn)
        jitted.func.__name__ = f"launch_{name}"
        return jitted

    return jit


@dataclass(frozen=True)
class Resource:
    """A buffer resource built once (``bound``) for several accesses in a row
    -- one destination's stores of a push: ``rsrc`` hands it back as it is,
    so a lane-table base (``LaneAddr``) is read and its words built once, not
    at every store."""

    value: object


def bound(addr, nbytes=None) -> Resource:
    """``addr``'s buffer resource, built here once (``Resource``)."""
    return Resource(rsrc(addr, nbytes))


def rsrc(addr, nbytes=None):
    """``addr``'s buffer resource (a ``Resource`` is one already built)."""
    if const_expr(isinstance(addr, Resource)):
        return addr.value
    if const_expr(isinstance(addr, LaneTableAddr)):
        addr = addr.address()
    return bo.create_buffer_resource_from_addr(addr, num_records_bytes=nbytes)


def lds_dma(r, byte, lds, size, aux=0, offset=0, base=0):
    """An async buffer load of ``size`` bytes a lane at byte ``base`` +
    ``byte`` of the resource ``r`` into LDS (``base`` wave uniform, the
    instruction's SGPR offset: a lane's ``byte`` then stays one VGPR over
    copies whose source moves alike): the wave's active lane l lands at
    ``lds`` (wave uniform) + l ``size``; ``offset`` (bytes, a build-time
    0 .. 4095, the instruction's own) moves both the source and the LDS
    address, so copies at fixed distances share one ``byte`` and ``lds``
    (one M0). The
    compiler's wait insertion does not track it:
    the issuing wave waits for its copies before a barrier publishes them --
    ``rocdl.asyncmark`` groups and ``rocdl.wait_asyncmark`` (aiter's
    ``bmm_a8w8_mxscale_gfx950``) where every wave issues alike, an explicit
    vmcnt of the wave's own count (``ring_publish``; aiter's mega_moe) where
    the copies are issued under a branch, whose count the marks lose; that
    count holds in issue order, which ``close_dma_group`` fixes. A GEMV
    streaming its token rows this way is ``ring_gemv.ring_gemv``.

    A target without a DMA of ``size`` bytes (``target.has_lds_dma``)
    copies through registers instead (``_lds_copy``), landed when it
    returns: every wait and barrier above then holds as it is."""
    if not target.has_lds_dma(size):
        _lds_copy(r, byte, lds, size, aux, offset, base)
        return
    _lds_dma_issued(r, byte, lds, size, aux, offset, base)


def _lds_dma_issued(r, byte, lds, size, aux, offset, base):
    """``lds_dma``'s DMA on a target with one of ``size`` bytes: the async
    buffer load into LDS, issued."""
    rocdl.raw_ptr_buffer_load_async_lds(
        r,
        fx.to_llvm_ptr(lds),
        fx.Int32(size).ir_value(),
        fx.Int32(byte).ir_value(),
        fx.Int32(base).ir_value(),
        fx.Int32(offset).ir_value(),
        aux=ir.IntegerAttr.get(ir.IntegerType.get_signless(32), aux),
    )


def _lds_copy(r, byte, lds, size, aux, offset, base):
    """``lds_dma``'s copy through registers: the lane's ``size`` bytes (a
    multiple of 4) at byte ``base`` + ``byte`` + ``offset`` of ``r`` by a
    buffer load (``base`` its SGPR offset: the range check and the zeros
    past it are the DMA's), stored at ``lds`` + lane ``size`` + ``offset``
    and waited for (lgkmcnt, gfx12's dscnt, ordered as a barrier is): landed
    on return."""
    _lds_copy_issued(r, byte, lds, size, aux, offset, base)
    landed = "s_wait_dscnt 0" if target.has_split_counters() else "s_waitcnt lgkmcnt(0)"
    llvm.inline_asm(None, [], landed, "~{memory}", has_side_effects=True)


def _lds_copy_issued(r, byte, lds, size, aux, offset, base):
    """``_lds_copy`` up to its wait: the load and the store, issued."""
    assert size % 4 == 0, size
    words = size // 4
    v = rocdl.raw_ptr_buffer_load(
        T.i32 if words == 1 else T.vec(words, T.i32),
        r,
        as_ir_value(fx.Int32(byte) + offset),
        as_ir_value(fx.Int32(base)),
        aux=aux,
    )
    at = fx.Int32(fx.ptrtoint(lds)) + fx.Int32(gpu.lane_id()) * size + offset
    llvm.store(
        v, llvm.inttoptr(ir.Type.parse("!llvm.ptr<3>"), as_ir_value(at)), alignment=4
    )


def intrinsic_lds_dma(r, byte, lds, size, aux=0, offset=0, base=0):
    """``lds_dma`` without an asm: a target without a DMA of ``size`` bytes
    (``target.has_lds_dma``) copies through registers as ``_lds_copy`` does
    and waits for the store by the counter's intrinsic (lgkmcnt, gfx12's
    dscnt), landed on return. The intrinsic has side effects, which LLVM's IR
    passes take as touching all memory and its scheduler as a barrier to
    every memory op: ordered as a barrier is. The lossless sampling's kernels
    take it."""
    if target.has_lds_dma(size):
        _lds_dma_issued(r, byte, lds, size, aux, offset, base)
        return
    _lds_copy_issued(r, byte, lds, size, aux, offset, base)
    if target.has_split_counters():
        rocdl.s_wait_dscnt(0)
        return
    rocdl.s_waitcnt(lgkmcnt=0)


def close_dma_group():
    """End a group of this wave's async LDS copies (``lds_dma``,
    `pointers.global_lds_dma`): the scheduler moves no instruction across,
    so the group stays ahead of every vector-memory op issued after it --
    the issue order a later count of the groups still in flight holds in
    (``ring_publish``, ``lds_dma_landed``; vmcnt and gfx1250's asynccnt
    retire in order)."""
    rocdl.sched_barrier(0)


#: sched_barrier mask: the classes that may cross it -- VALU, SALU, VMEM
#: write, DS write, TRANS; not vector-memory reads, MFMAs nor DS reads (nor
#: "all ALU", which takes MFMAs in, nor "all DS", which takes the reads in):
#: the loads stay at their issue, as a B operand's read hoisted steps ahead
#: holds its VGPRs all the way
LOADS_STAY = 0x2 | 0x4 | 0x40 | 0x200 | 0x400


def vector_memory_landed(loads_after=0, stores_after=0):
    """Every vector-memory op of this wave landed but the last
    ``loads_after`` loads and ``stores_after`` stores it issued: gfx9 counts
    both in one in-order vmcnt, ``vmcnt(loads_after + stores_after)``; a
    target counting them apart (`target.has_split_counters`) waits on each
    its own."""
    if target.has_split_counters():
        rocdl.s_wait_loadcnt(loads_after)
        rocdl.s_wait_storecnt(stores_after)
        return
    rocdl.s_waitcnt(vmcnt=loads_after + stores_after)


def lds_dma_landed(copies_after=0):
    """Every async LDS copy of this wave landed but the last
    ``copies_after`` it issued (``lds_dma``'s DMA,
    `pointers.global_lds_dma`), in issue order: gfx9 counts them in its one
    vmcnt with every other vector-memory op (``vmcnt(copies_after)``: an op
    of another kind issued past them only holds the wait longer); gfx12
    apart from the loads and stores (`target.has_split_counters`), in
    gfx1250's asynccnt."""
    if target.has_split_counters():
        rocdl.s_wait_asynccnt(copies_after)
        return
    rocdl.s_waitcnt(vmcnt=copies_after)


def lds_reads_returned():
    """Every LDS read of this wave returned (gfx9's ``lgkmcnt(0)``, gfx12's
    ``dscnt(0)``, `target.has_split_counters`): an async copy issued past
    it into what they read lands under none in flight."""
    if target.has_split_counters():
        rocdl.s_wait_dscnt(0)
        return
    rocdl.s_waitcnt(lgkmcnt=0)


def ring_copies_landed(loads_after=0):
    """A copying wave's copies landed: every vector-memory op of this wave
    but its last ``loads_after`` loads (its copies of the stages the readers
    take next, or loads past them), the groups closed first so the count
    holds in issue order. The barrier is the caller's -- one after a per-wave
    branch of these, not one a branch (an ``ordered_barrier`` is opaque: LLVM
    merges no copies of it)."""
    close_dma_group()
    vector_memory_landed(loads_after)


def ring_publish(loads_after=0):
    """A copying wave's side of an LDS ring barrier: its copies landed
    (``ring_copies_landed``), then the barrier (``ordered_barrier``). Unlike
    ``gpu.barrier`` it leaves the last ``loads_after`` loads in flight."""
    ring_copies_landed(loads_after)
    ordered_barrier()


def ordered_barrier():
    """``s_barrier`` that waits for no counter but orders memory in the
    compiler: an inline asm with a memory clobber, so no load or store moves
    across it. The wave's own accesses still in flight stay so: a caller that publishes
    or releases waits for them first. gfx12's barrier is a signal and a wait
    (`target.has_split_counters`). Convergent, as the intrinsic is: no pass
    copies it into divergent branches, where a wave holding both kinds of lane
    would run it twice."""
    if target.has_split_counters():
        barrier = "s_barrier_signal -1\n\ts_barrier_wait -1"
    else:
        barrier = "s_barrier"
    llvm.inline_asm(
        None, [], barrier, "~{memory}", has_side_effects=True, convergent=True
    )


def intrinsic_ordered_barrier():
    """``ordered_barrier`` by the barrier intrinsics instead of an asm: an
    ``s_barrier`` that waits for no counter (gfx12's a signal and a wait,
    `target.has_split_counters`), so the wave's own accesses still in flight
    stay so and a caller that publishes or releases waits for them first.
    No load or store moves across it: the intrinsics have side effects, which
    LLVM's IR passes take as touching all memory and its scheduler as a
    barrier to every memory op. Convergent: no pass copies it into divergent
    branches, where a wave holding both kinds of lane would run it twice, or
    merges two of it. The lossless sampling's kernels take it."""
    if target.has_split_counters():
        rocdl.s_barrier_signal(-1)
        rocdl.s_barrier_wait(-1)
        return
    rocdl.s_barrier()


def ring_release():
    """A reading wave's side of an LDS ring barrier: this wave's LDS reads
    returned (``lds_reads_returned``), then the barrier
    (``ordered_barrier``) -- a copy issued past it into a stage it read does
    not land under a read in flight. Unlike ``gpu.barrier`` its vector loads
    (weights ahead) stay in flight."""
    lds_reads_returned()
    ordered_barrier()


def permlane_swap(off, x, y, wave_size: int | None = None):
    """v_permlane{32,16}_swap on registers (x, y): off 32 trades x's upper-half
    lanes with y's lower-half lanes; off 16 trades x's odd 16-lane rows with y's
    even rows (each within its half). -> (x', y'). Like ``xshfl``, the one
    check every cross-row offset passes: within the wave, so a wave32 has no
    32 (no v_permlane32_swap). A target without the swap
    (``target.has_permlane_swap``) moves the same lanes by shuffles
    (``_swap_by_shuffles``)."""
    wave_size = wave_of(wave_size)
    assert off in (16, 32) and off < wave_size, (off, wave_size)
    if not target.has_permlane_swap(off):
        return _swap_by_shuffles(off, x, y, wave_size)
    swap = rocdl.permlane32_swap if off == 32 else rocdl.permlane16_swap
    pr = swap(
        llvm.StructType.get_literal([T.i32, T.i32]),
        as_ir_value(fx.Int32(x)),
        as_ir_value(fx.Int32(y)),
        False,
        False,
    )
    return tuple(fx.Int32(llvm.extractvalue(T.i32, pr, [j])) for j in range(2))


def _swap_by_shuffles(off, x, y, wave_size):
    """``permlane_swap``'s (x', y') by one shuffle to the lane ^ ``off``
    partner (``xshfl``): a lane with the offset's bit clear keeps x and takes
    the partner's x as y', one with it set takes the partner's y as x' and
    keeps y, so each lane sends the one value its partner takes (x from a
    lane with the bit set, y from one without)."""
    x, y = fx.Int32(x), fx.Int32(y)
    upper = (fx.Int32(gpu.lane_id()) & off) != 0
    got = fx.Int32(xshfl(fx.Int32(upper.select(x, y)), off, wave_size))
    return fx.Int32(upper.select(got, x)), fx.Int32(upper.select(y, got))


def _signed_i32(word: int) -> int:
    return word - (1 << 32) if word >= 1 << 31 else word


def permlanex16(x, selects):
    """v_permlanex16 (gfx10+) of an Int32: lane i of a 16-lane row reads lane
    ``selects``' nibble i of the other row of its pair (the low word nibbles
    0..7, the high 8..15)."""
    x = as_ir_value(fx.Int32(x))
    lo, hi = (as_ir_value(fx.Int32(_signed_i32(s))) for s in selects)
    return fx.Int32(rocdl.permlanex16(T.i32, x, x, lo, hi, False, False))


def lane_gather(v, src_lane):
    """Lane ``src_lane``'s value of v, a source lane a lane (`bpermute_i32`
    at the lane's byte offset)."""
    return bpermute_i32(fx.Int32(src_lane) * 4, v)


def readlane(v, src_lane):
    """Lane ``src_lane``'s value of v (wave-uniform)."""
    bits = v.bitcast(fx.Int32) if isinstance(v, fx.Float32) else fx.Int32(v)
    r = fx.Int32(rocdl.readlane(T.i32, bits, fx.Int32(src_lane)))
    return r.bitcast(fx.Float32) if isinstance(v, fx.Float32) else r


def swizzle(v, and_mask, or_mask, xor_mask=0):
    """``ds_swizzle_b32`` in its bitmask mode: each lane takes v of lane
    ((lane & and_mask) | or_mask) ^ xor_mask within its 32 (5-bit masks). One
    LDS-path op, no LDS memory, a per-lane gather a ``readlane`` cannot do."""
    assert max(and_mask, or_mask, xor_mask) < 32, (and_mask, or_mask, xor_mask)
    offset = and_mask | or_mask << 5 | xor_mask << 10
    return fx.Int32(
        rocdl.ds_swizzle(T.i32, as_ir_value(fx.Int32(v)), as_ir_value(fx.Int32(offset)))
    )


def byte_perm(hi, lo, sel):
    """``v_perm_b32``: byte i of the result is byte (sel >> 8 i) & 0xFF of the
    pair (hi, lo) -- 0..3 lo's bytes, 4..7 hi's, 0x0c a zero byte. Four bytes
    picked per lane from two words in one op."""
    return fx.Int32(
        llvm.call_intrinsic(
            T.i32, "llvm.amdgcn.perm",
            [as_ir_value(fx.Int32(hi)), as_ir_value(fx.Int32(lo)), as_ir_value(fx.Int32(sel))],
            [], [],
        )
    )  # fmt: skip


def readlane64(v, src_lane):
    """Lane ``src_lane``'s 64-bit value of v (wave-uniform)."""
    return fx.Int64(rocdl.readlane(T.i64, fx.Int64(v), fx.Int32(src_lane)))


def memrealtime():
    """s_memrealtime: the 100 MHz device clock (no FlyDSL wrapper)."""
    return fx.Int64(llvm.call_intrinsic(T.i64, "llvm.amdgcn.s.memrealtime", [], [], []))


def unlikely(cond):
    """``cond`` marked cold (llvm.expect): LLVM lays the branch out of the hot
    path. A rare path's code inline among the hot stages costs them even when it
    never runs."""
    return fx.Boolean(
        llvm.call_intrinsic(
            ir.IntegerType.get_signless(1),
            "llvm.expect.i1",
            [as_ir_value(cond), as_ir_value(fx.Boolean(False))],
            [],
            [],
        )
    )


def pin_v(v):
    """``v`` (a per-lane Int32) through an opaque move, here: the lane math built
    on it is computed at its use, where LLVM would otherwise hoist it out of a task
    loop or CSE it across stages into registers held for the whole kernel (spills,
    and a kernel with scratch is refused: ``runtime.build_gate``)."""
    return fx.Int32(
        llvm.inline_asm(
            T.i32, [fx.Int32(v).ir_value()], "v_mov_b32 $0, $1", "=v,v",
            has_side_effects=True,
        )
    )  # fmt: skip


def dpp_pin_tid(tid, num_threads: int):
    """A thread index below ``num_threads`` (a power of two) through an
    identity DPP move (every lane its own value), ``pin_v``'s job without an
    asm: the DPP intrinsic is convergent, so LLVM neither hoists it out of
    the loop it is called in nor merges it with its copy in another block,
    and the lane math built on it is computed there. The move hides the
    index's range from LLVM and the mask returns it, so bounds on the index
    still fold and the lane math stays unsigned shifts and masks."""
    assert num_threads & (num_threads - 1) == 0, num_threads
    return dpp_i32(tid, _QUAD_PERM_SAME_LANE) & (num_threads - 1)


def pin_s(v):
    """``pin_v`` for a wave-uniform Int32: an SGPR LLVM cannot merge with
    another copy (an empty asm tied to its input, no instruction), so the
    scalar math built on it, an LDS row address an M0 takes, say, stays inside
    the loop that uses it instead of a register set held across the loop."""
    return fx.Int32(
        llvm.inline_asm(
            T.i32, [uniform(v).ir_value()], "; pin $0", "=s,0",
            has_side_effects=True,
        )
    )  # fmt: skip


def keep_issued():
    """The memory operations traced before here stay issued before here:
    LLVM sinks none past it -- a load into a branch that reads it, say,
    where its wait would follow every load that branch issued first -- and
    hoists none traced past it above it. Arithmetic moves across it freely,
    and so does a load of the constant address space (a kernel argument,
    say): memory LLVM knows nothing writes. A fence of one thread's scope,
    which orders memory operations for the compiler alone: no instruction,
    no wait, no cache operation."""
    fx.memory_fence(syncscope="singlethread")


def pin_s64(v):
    """``pin_s`` for a wave-uniform Int64: a base pinned at its use, so the
    buffer descriptor built on it is built there, not hoisted out of the task
    loop and held in SGPRs across it."""
    return fx.Int64(
        llvm.inline_asm(
            T.i64, [fx.Int64(v).ir_value()], "; pin $0", "=s,0",
            has_side_effects=True,
        )
    )  # fmt: skip


# ``own_kernarg_s64`` / ``own_kernarg_s32``'s asm strings: a counter restarted
# at each trace. FlyDSL traces a launcher in an MLIR context of its own every
# time and keys its cache by the traced IR: a process-wide counter gave a
# retrace (or another process) other strings, so a rebuild never hit the cache
_KERNARG_TAG = [itertools.count(), None]


def _kernarg_tag():
    """The next string of the current trace (a new MLIR context restarts
    the counter)."""
    ctx = ir.Context.current
    if ctx is not _KERNARG_TAG[1]:
        _KERNARG_TAG[0], _KERNARG_TAG[1] = itertools.count(), ctx
    return f"f{next(_KERNARG_TAG[0])}"


def own_kernarg_s64(v):
    """A wave-uniform Int64 kernel argument through an ``s_mov_b64`` of an
    asm string of its own (no side effects, so it schedules freely): a value
    LLVM cannot merge with another. A kernel argument read late (a scratch or
    peer base) taken through it at the kernel's start is a value of its own,
    not a part of a merged 4- / 8-dword kernarg load whose whole tuple is
    then held in SGPRs across the kernel."""
    return fx.Int64(
        llvm.inline_asm(
            T.i64, [fx.Int64(v).ir_value()], f"s_mov_b64 $0, $1 ; {_kernarg_tag()}",
            "=s,s",
        )
    )  # fmt: skip


def own_kernarg_s32(v):
    """``own_kernarg_s64`` for a wave-uniform Int32 (``s_mov_b32``)."""
    return fx.Int32(
        llvm.inline_asm(
            T.i32, [fx.Int32(v).ir_value()], f"s_mov_b32 $0, $1 ; {_kernarg_tag()}",
            "=s,s",
        )
    )  # fmt: skip


def uniform(v):
    """``v`` as a scalar (``v_readfirstlane``): lane 0's, so only for a ``v``
    every lane holds alike, which a branch on the copy then takes as one. A
    word read from LDS is alike only where every lane reads the one address
    past its write and a barrier: one lane writing it, then the CTA's
    barrier (`queue.take_shared`); read before, lane 0's value stands for
    lanes that may hold another."""
    return fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(v).ir_value()))


def uniform_below(v, bound):
    """``uniform(v)`` of a wave-uniform ``v`` in ``[0, bound)`` (a power of two),
    the range kept: a readfirstlane copy alone hides it, so every ``//``, ``%``
    and offset derived from the copy expands as signed arithmetic, unit by unit."""
    assert bound > 0 and bound & (bound - 1) == 0, bound
    return uniform(v) & (bound - 1)


def _hw_f32(name, x):
    return fx.Float32(
        llvm.call_intrinsic(T.f32, name, [fx.Float32(x).ir_value()], [], [])
    )


def hw_rsq(x):
    """v_rsq_f32 (~1 ulp, no libm range fixups)."""
    return _hw_f32("llvm.amdgcn.rsq.f32", x)


def hw_rcp(x):
    return _hw_f32("llvm.amdgcn.rcp.f32", x)


def hw_exp2(x):
    return _hw_f32("llvm.amdgcn.exp2.f32", x)


def hw_log2(x):
    """v_log_f32 (no libm denormal fixup: the caller keeps x normal)."""
    return _hw_f32("llvm.amdgcn.log.f32", x)


def hw_fract(x):
    """v_fract_f32: ``x - floor(x)``, exact for a finite ``x``."""
    return _hw_f32("llvm.amdgcn.fract.f32", x)


def trunc_u32(x):
    """An fp32 truncated toward zero to a u32 (Int32 bits), saturated: below
    0 and NaN give 0 (``v_cvt_u32_f32``)."""
    return fx.Int32(
        llvm.call_intrinsic(
            T.i32, "llvm.fptoui.sat.i32.f32", [fx.Float32(x).ir_value()], [], []
        )
    )


def rms_rstd(total, n: int, eps: float):
    """aiter's RMSNorm rstd (``rmsnorm2d_fwd``'s HIP kernel, built with
    -ffast-math) of a row whose squares sum to ``total`` over ``n`` columns:
    the mean as ``total`` times the reciprocal of ``n`` (its v_rcp_f32 of a
    runtime ``n``, the correctly rounded 1/n at the widths a mono norm takes,
    512 and 5120), ``eps`` added in f64, then v_rsq_f32."""
    mean = fx.Float32(total) * fx.Float32(1.0 / n)
    return hw_rsq(fx.Float32(fx.Float64(mean) + fx.Float64(eps)))


LOG2E = 1.4426950408889634


def exp_f32(x):
    """``tl.exp``: exp2(x log2(e)) through ``llvm.exp2.f32``, its denormal
    range kept (``hw_exp2`` is the bare v_exp_f32)."""
    return _hw_f32("llvm.exp2.f32", fx.Float32(x) * fx.Float32(LOG2E))


def div_rn(x, d, r):
    """``x / d`` rounded to nearest, bit-identical to the IEEE division, given
    ``r = 1.0 / d`` from one true division per divisor (Markstein: a quotient
    within 1 ulp plus its exact fma residual times RN(1/d) rounds correctly)."""
    q = x * r
    return fx.Float32(fmath.fma(fx.Float32(fmath.fma(-q, d, x)), r, q))


def xshfl(v, off, wave_size: int | None = None):
    """Value of lane ``lane ^ off`` within a wave of ``wave_size`` lanes:
    offsets past a row by ``shuffle_xor`` on a wave64, by one v_permlanex16 on
    a wave32; in-row offsets via DPP (VALU latency, not LDS), the same moves
    on both; 8 is one row_ror:8, which within a 16-lane row is lane ^ 8
    exactly. A lane whose partner is inactive keeps its own v (every in-row
    move's old operand is v). Powers of two only: any other offset would take
    the lane ^ 1 path."""
    wave_size = wave_of(wave_size)
    assert off in (1, 2, 4, 8, 16, 32) and off < wave_size, (off, wave_size)
    is_f = isinstance(v, fx.Float32)
    if off >= 16 and wave_size == WAVE32:
        y = permlanex16(v.bitcast(fx.Int32) if is_f else v, _PERMLANEX16_SAME_LANE)
        return y.bitcast(fx.Float32) if is_f else type(v)(y)
    if off >= 16:
        return v.shuffle_xor(off, wave_size)
    x = v.bitcast(fx.Int32) if is_f else fx.Int32(v)
    if off == 8:
        y = fx.Int32(update_dpp_i32(x, x, 0x128, 0xF, 0xF, False))
    elif off == 4:
        y = fx.Int32(update_dpp_i32(x, x, 0x114, 0xF, 0xA, False))
        y = fx.Int32(update_dpp_i32(y, x, 0x104, 0xF, 0x5, False))
    elif off == 2:
        y = fx.Int32(update_dpp_i32(x, x, 0x4E, 0xF, 0xF, False))
    else:
        y = fx.Int32(update_dpp_i32(x, x, 0xB1, 0xF, 0xF, False))
    return y.bitcast(fx.Float32) if is_f else y


def xred(v, off, op, wave_size: int | None = None):
    """op(v, lane ^ off) for a symmetric op; 32 / 16 take both halves of one
    swap. A target without the swap takes the partner's v by one shuffle
    (``xshfl``): a swap moved by shuffles (``permlane_swap``) costs more than
    the one value op needs."""
    if off < 16 or not target.has_permlane_swap(off):
        return op(v, xshfl(v, off, wave_size))
    is_f = isinstance(v, fx.Float32)
    x = v.bitcast(fx.Int32) if is_f else fx.Int32(v)
    a, b = permlane_swap(off, x, x, wave_size)
    if is_f:
        return op(a.bitcast(fx.Float32), b.bitcast(fx.Float32))
    return op(type(v)(a), type(v)(b))


def _add(a, b):
    return a + b


def butterfly(v, offsets, op=_add, wave_size: int | None = None):
    """Butterfly reduction over the given xor offsets, in the given order.

    The order is the numerical contract: the aiter per-head norm reduces 32
    lanes with offsets 16, 8, 4, 2, 1, and matching it keeps rstd bit-exact."""
    for off in offsets:
        v = xred(v, off, op, wave_size)
    return v


def butterflies(vs, offsets, op=_add, wave_size: int | None = None):
    """``butterfly`` of each of ``vs``, an offset of all of them before the next:
    independent reductions issued side by side, so their cross-lane latencies
    overlap instead of adding up. Each value's order is ``butterfly``'s."""
    for off in offsets:
        vs = [xred(v, off, op, wave_size) for v in vs]
    return vs


def _scatter_offsets(n, offsets):
    """The offsets ``lane_reduce_scatter`` halves over: the first log2(n)."""
    k = n.bit_length() - 1
    assert n == 1 << k and k <= len(offsets), (n, offsets)
    return offsets[:k]


def _halve(lo, hi, bit, off, wave_size):
    """One value of a halving: the half the offset bit selects plus the
    partner's same half. Its shuffle beside its add, so a halving holds a
    value's partner only up to that add."""
    if off >= 16:
        # v_permlane{16,32}_swap(x, y): the lanes with the offset's bit clear
        # get (their x, the partner's x), those with it set (the partner's y,
        # their y): the low half's sum where it is clear, the high half's
        # where it is set -- low + high both
        a, b = permlane_swap(off, lo.bitcast(fx.Int32), hi.bitcast(fx.Int32), wave_size)
        return a.bitcast(fx.Float32) + b.bitcast(fx.Float32)
    keep = fx.Float32(bit.select(hi, lo))
    send = fx.Float32(bit.select(lo, hi))
    return keep + xshfl(send, off, wave_size)


def _unhalve(x, bit, off, wave_size):
    """A value's two of an undone halving: (low half's, high half's)."""
    if off >= 16:
        # x = y: the lanes with the offset's bit clear get (their own, the
        # partner's), those with it set (the partner's, their own)
        a, b = permlane_swap(off, x.bitcast(fx.Int32), x.bitcast(fx.Int32), wave_size)
        return a.bitcast(fx.Float32), b.bitcast(fx.Float32)
    o = xshfl(x, off, wave_size)
    return fx.Float32(bit.select(o, x)), fx.Float32(bit.select(x, o))


def lane_reduce_scatter(leaf, n, offsets, lane, wave_size: int | None = None):
    """``butterflies([leaf(i) for i in range(n)], offsets)`` (n a power of two,
    f32 sums over the lanes the offsets span) when a lane needs one of the
    sums: over the first log2(n) offsets a lane keeps half of what it
    carries -- the values its offset bit selects -- adding the partner's
    same value, then reduces the one left. -> (the sum, its index i). Each
    sum adds the same pairs in the same order as ``butterflies``: the same
    bits. The halvings are traced depth first and ``leaf(i)`` where its
    first halving takes it, so a lane holds a value a halving level, not n
    of them. Every offset is within ``wave_size`` (``xshfl`` /
    ``permlane_swap``)."""
    sums, row = lane_reduce_scatters(lambda i: (leaf(i),), n, offsets, lane, wave_size)
    return sums[0], row


def lane_reduce_scatters(leaves, n, offsets, lane, wave_size: int | None = None):
    """`lane_reduce_scatter` of several sets of n values at once, ``leaves(i)``
    the i-th value of each: one halving tree, each halving the sets' values
    side by side, so a leaf's values are taken where they are made, together.
    -> (the sums, a set each, their index i)."""
    scat = _scatter_offsets(n, offsets)
    bits = [(lane & off) != 0 for off in scat]

    def values(level, i):
        """Values i after ``level`` halvings, a set each."""
        if level == 0:
            return leaves(i)
        h = n >> level
        lo, hi = values(level - 1, i), values(level - 1, i + h)
        bit, off = bits[level - 1], scat[level - 1]
        return tuple(_halve(a, b, bit, off, wave_size) for a, b in zip(lo, hi))

    vs = values(len(scat), 0)
    row = fx.Int32(0)
    for level, bit in enumerate(bits, 1):
        row = row + bit.select(fx.Int32(n >> level), fx.Int32(0))
    return butterflies(list(vs), offsets[len(scat) :], wave_size=wave_size), row


def lane_all_gather(v, n, offsets, lane, wave_size: int | None = None):
    """Every lane all n sums of ``lane_reduce_scatter(.., offsets, ..)`` from its own
    one (v), in ``vs``' order: the halving undone, the last offset first."""
    vs = [v]
    for off in reversed(_scatter_offsets(n, offsets)):
        bit = (lane & off) != 0
        pairs = [_unhalve(x, bit, off, wave_size) for x in vs]
        vs = [lo for lo, _ in pairs] + [hi for _, hi in pairs]
    return vs


def wave_offsets(wave_size: int | None = None) -> tuple[int, ...]:
    """The xor offsets spanning a wave, widest first: a whole-wave butterfly's."""
    wave_size = wave_of(wave_size)
    assert wave_size in SUPPORTED_WAVE_SIZES, wave_size
    return tuple(1 << b for b in reversed(range(wave_size.bit_length() - 1)))


def wave_sum(v, wave_size: int | None = None):
    return butterfly(v, wave_offsets(wave_size), wave_size=wave_size)


def traced(fn):
    """Apply flydsl's AST rewriting to a helper, so its ``while`` / ``if`` over
    traced values lower to scf ops. Kernels rewrite only their own body."""
    return ASTRewriter.transform(fn)


def dpp_i32(x, ctrl):
    """DPP ``ctrl`` of an i32 (every row and bank; a lane reading outside its
    row takes 0)."""
    return fx.Int32(update_dpp_i32(fx.Int32(0), x, ctrl, 0xF, 0xF, True))


def row_shr(v, lane, k):
    """DPP row_shr:k of an f32: lane - k of the same 16-lane row, else 0."""
    moved = lane_gather(v.bitcast(fx.Int32), fx.max(lane - k, 0)).bitcast(fx.Float32)
    return fx.Float32((lane % 16 >= k).select(moved, fx.Float32(0.0)))


def _xpartner(v, off, lane, wave_size: int | None = None):
    """Lane ``lane ^ off``'s v: DPP within a row, v_permlane*_swap across rows
    (``xshfl`` takes ``shuffle_xor`` there)."""
    if off < 16:
        return xshfl(v, off, wave_size)
    a, b = permlane_swap(off, v, v, wave_size)
    return ((lane & off) != 0).select(a, b)


# DPP controls (row_mask) of ``wave_prefix_dpp``: the row shifts 1, 2, 4, 8
# within every row, then on a wave64 the row broadcasts 15 (into rows 1, 3)
# and 31 (into rows 2, 3)
_ROW_SHR_STEPS = ((0x111, 0xF), (0x112, 0xF), (0x114, 0xF), (0x118, 0xF))
_ROW_BCAST_STEPS = ((0x142, 0xA), (0x143, 0xC))
_QUAD_PERM_SAME_LANE = 0xE4


def _moved_words(v, move):
    """``move`` (a lane move of an Int32) applied to each 32-bit word of a
    Float64 ``v``: its two words by the same move, joined again."""
    lo, hi = i64_words(v.bitcast(fx.Int64))
    return i64_of(move(lo), move(hi)).bitcast(fx.Float64)


def wave_prefix_dpp(v, op=_add, wave_size: int | None = None):
    """Inclusive prefix ``op`` (sum by default; ``fx.max`` of values >= 0) of an
    Int32, Float32 or Float64 over the wave's lanes in lane order: DPP row
    shifts within 16-lane rows, then the rows joined -- a wave64 by the row
    broadcasts 15 and 31 (gfx9; six DPP steps, no exchange and select a step as
    ``wave_incl_scan``), a wave32 by lane 15 through a v_permlanex16 and a DPP
    move into row 1 alone (gfx12 has no row broadcast). A Float64's two words
    take each move alike. A lane shifted in from outside its row reads 0
    (+0.0)."""
    wave_size = wave_of(wave_size)
    assert wave_size in SUPPORTED_WAVE_SIZES, wave_size
    is_f64 = isinstance(v, fx.Float64)
    is_f = isinstance(v, fx.Float32)
    v = v if is_f or is_f64 else fx.Int32(v)

    def step(v, bits_of_moved):
        if is_f64:
            return op(v, _moved_words(v, bits_of_moved))
        bits = v.bitcast(fx.Int32) if is_f else v
        moved = bits_of_moved(bits)
        return op(v, moved.bitcast(fx.Float32) if is_f else moved)

    def dpp_move(ctrl, rows):
        return lambda bits: fx.Int32(
            update_dpp_i32(fx.Int32(0), bits, ctrl, rows, 0xF, False)
        )

    for ctrl, rows in _ROW_SHR_STEPS:
        v = step(v, dpp_move(ctrl, rows))
    if wave_size == WAVE64:
        for ctrl, rows in _ROW_BCAST_STEPS:
            v = step(v, dpp_move(ctrl, rows))
        return v
    row_1 = dpp_move(_QUAD_PERM_SAME_LANE, 0x2)
    return step(v, lambda bits: row_1(permlanex16(bits, _PERMLANEX16_LANE_15)))


def wave_incl_scan(v, lane, lanes: int | None = None, wave_size: int | None = None):
    """Inclusive prefix sum of an Int32 in lane order, within each run of
    ``lanes`` (a power of two) lanes: the whole wave by default."""
    wave_size = wave_of(wave_size)
    lanes = wave_size if lanes is None else lanes
    assert lanes <= wave_size, (lanes, wave_size)
    blk = v
    for off in (1 << b for b in range((lanes - 1).bit_length())):
        o = _xpartner(blk, off, lane, wave_size)
        v = v + ((lane & off) != 0).select(o, 0)
        blk = blk + o
    return v


def _wave_incl_prefix(v, lane, wave_size: int):
    """The whole wave's inclusive prefix sum of ``v``: an Int32's by
    `wave_incl_scan`, a Float64's by `wave_prefix_dpp` (DPP moves of both
    words: no per-step lane select whose masks a loop around the scan
    would hoist and keep live)."""
    if isinstance(v, fx.Float64):
        return wave_prefix_dpp(v, wave_size=wave_size)
    return wave_incl_scan(v, lane, wave_size=wave_size)


def _additive_identity(v):
    """The 0 a sum of ``v``'s type starts from: -0.0 for a Float64 (x + -0.0
    is x for every x, +0.0 included, so an add of it folds away), else an
    Int32 0."""
    return fx.Float64(-0.0) if isinstance(v, fx.Float64) else fx.Int32(0)


def block_waves(waves: int | None = None, wave_size: int | None = None) -> int:
    """The waves a block reduction (`block_excl_scans`,
    `lane_max.block_folds`) folds over: ``waves``, or where None a mono
    CTA's (``THREADS`` threads) of ``wave_size``-lane waves, the target's by
    default."""
    return THREADS // wave_of(wave_size) if waves is None else waves


def block_excl_scan(
    v, lane, wave, buf, waves: int | None = None, wave_size: int | None = None
):
    """(exclusive prefix of v over the CTA in thread order, CTA total); ``buf``
    needs ``waves`` words of v's type, the CTA's waves (a mono CTA's by
    default, `block_waves`)."""
    return block_excl_scans([v], lane, wave, buf, waves, wave_size)[0]


@traced
def block_excl_scans(
    vs, lane, wave, buf, waves: int | None = None, wave_size: int | None = None
):
    """`block_excl_scan` of each of ``vs`` at once (Int32 or Float64, a
    wave's prefix by `_wave_incl_prefix`; the exclusive prefix is the
    inclusive one less the thread's own, exact for Float64 sums that are,
    e.g. on a fixed grid, else within their rounding), one pair of barriers
    for all: the first keeps a wave's total off ``buf`` until every wave has
    read the words a previous use left there, the second hands the totals
    over. ``buf`` needs ``len(vs) * waves`` words of their type."""
    wave_size = wave_of(wave_size)
    waves = block_waves(waves, wave_size)
    incl = [_wave_incl_prefix(v, lane, wave_size) for v in vs]
    gpu.barrier()
    if lane == wave_size - 1:
        for i in range_constexpr(len(vs)):
            fx.ptr_store(incl[i], buf + (i * waves + wave))
    gpu.barrier()
    scans = []
    for i in range_constexpr(len(vs)):
        # a wave's total masked out as +0.0, an inline constant (-0.0's high
        # word would take a register); only the start is the identity
        off = tot = _additive_identity(vs[i])
        zero = fx.Float64(0.0) if isinstance(vs[i], fx.Float64) else fx.Int32(0)
        for w in range_constexpr(waves):
            cnt = fx.ptr_load(buf + (i * waves + w))
            off = off + (w < wave).select(cnt, zero)
            tot = tot + cnt
        scans.append((incl[i] - vs[i] + off, tot))
    return scans


def global_load(addr, words=1, nt=False):
    """``words`` i32 (1, 2 or 4) at the 64-bit global address ``addr``. A pool
    past 4 GiB is reached only this way: a buffer load's offset (index x stride
    included) is 32 bits. ``nt``: nontemporal."""
    i32 = ir.IntegerType.get_signless(32)
    ty = i32 if words == 1 else ir.VectorType.get([words], i32)
    ptr = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<1>"), as_ir_value(fx.Int64(addr)))
    return llvm.LoadOp(
        ty, ptr.result, alignment=4 * words, nontemporal=nt or None
    ).result


def ld_i32(ptr, i):
    """Word ``i`` of a buffer, a plain Int32 load."""
    return fx.Int32(bo.buffer_load(rsrc(ptr), i, vec_width=1, dtype=T.i32))


def ld_f32(ptr, i, dtype=None):
    """Element ``i`` of a buffer of ``dtype`` (f32 when None, or bf16 widened)
    as f32. (``T.f32`` needs an MLIR context: not a default argument.)"""
    dtype = T.f32 if dtype is None else dtype
    return fx.Float32(bo.buffer_load(rsrc(ptr), i, vec_width=1, dtype=dtype))


def st_dev(v, ptr, i):
    """Word ``i`` of a buffer stored at device scope: past the per-XCD L2, so
    another CTA reads it after the flag that follows."""
    device = target.cache_policy(target.CachePolicy.DEVICE)
    bo.buffer_store(v, rsrc(ptr), i, cache_modifier=device)


def row_live(batch_ids, k):
    """Whether row k of the step is a request's: its ``batch_id_per_q_token``
    entry, -1 on a CUDA-graph pad row (wave-uniform for a uniform k). A pad row
    runs like any other but joins no decision another row's work depends on."""
    return uniform(ld_i32(batch_ids, k)) >= 0


def ld_dev(ptr, i, words=1):
    """``words`` i32 (1, 2 or 4) of a buffer from word ``i``, at device scope
    (past the per-XCD L2)."""
    device = target.cache_policy(target.CachePolicy.DEVICE)
    return bo.buffer_load(
        rsrc(ptr), i, vec_width=words, dtype=T.i32, cache_modifier=device
    )


LOAD_BATCH = 4  # rounds of a strided loop whose loads go out together


def first_rounds(tid, n, load, batch=LOAD_BATCH):
    """``batched_rounds``' first batch of loads, issued by a caller ahead of a
    wait the loads do not depend on (``batched_rounds(..., first=)``)."""
    rounds = -(-n // THREADS)
    return [load(fx.min(tid + THREADS * i, n - 1)) for i in range(min(batch, rounds))]


@traced
def batched_rounds(tid, n, load, use, batch=LOAD_BATCH, first=None):
    """A CTA's strided loop over elements v = tid + THREADS i < n (n a Python
    int): ``load(v)`` of ``batch`` rounds issued before any ``use(v, loaded)``.
    A round whose ``use`` stores to global memory keeps the next round's loads
    behind it (they may alias), so the rounds' loads would go out in series. A
    round past n loads element n - 1 (in range) and uses nothing. ``first``:
    the first batch's loads, already issued (``first_rounds``)."""
    rounds = -(-n // THREADS)
    assert first is None or len(first) == min(batch, rounds), (len(first), n)
    for b0 in range_constexpr(0, rounds, batch):
        idx = range(b0, min(b0 + batch, rounds))
        if const_expr(b0 == 0 and first is not None):
            got = first
        else:
            got = [load(fx.min(tid + THREADS * i, n - 1)) for i in idx]
        for i, g in zip(idx, got):
            v = tid + THREADS * i
            if v < n:
                use(v, g)


def rows_to_lds(tid, src, rows, row_words, dst, dst_row):
    """``rows`` rows of ``row_words`` words (a multiple of 4) read at device scope
    from address ``src`` -> LDS ``dst``, a row every ``dst_row`` words: 16 B a
    lane, the loads batched (``batched_rounds``)."""
    assert row_words % 4 == 0, row_words
    batched_rounds(
        tid, rows * row_words // 4,
        lambda v: fx.Vector(ld_dev(src, v * 4, 4)),
        lambda v, w: fx.ptr_store(
            w, dst + (v * 4 // row_words * dst_row + v * 4 % row_words)
        ),
    )  # fmt: skip


@dataclass(frozen=True)
class Mma16:
    """A 16-bit operand type's 16x16 tile-product instructions: the 16x16x32
    MFMA and WMMA and the targets with each, and the 16x16x16 ones a target
    without them runs a K step on in two halves, whose operand element
    ``half_elem`` is (bf16's take its bit patterns as i16)."""

    has_mfma_k32: object
    mfma_k32: object
    mfma_k16: object
    has_wmma_k32: object
    wmma_k32: object
    wmma_k16: object
    half_elem: object


BF16_MMA = Mma16(
    target.has_mfma_16x16x32_bf16,
    rocdl.mfma_f32_16x16x32_bf16,
    rocdl.mfma_f32_16x16x16bf16_1k,
    target.has_wmma_16x16x32_bf16,
    rocdl.wmma_f32_16x16x32_bf16_,
    rocdl.wmma_f32_16x16x16_bf16_,
    fx.Int16,
)
F16_MMA = Mma16(
    target.has_mfma_16x16x32_f16,
    rocdl.mfma_f32_16x16x32_f16,
    rocdl.mfma_f32_16x16x16f16,
    target.has_wmma_16x16x32_f16,
    rocdl.wmma_f32_16x16x32_f16_,
    rocdl.wmma_f32_16x16x16_f16_,
    fx.Float16,
)


def _mfma16(kind: Mma16, a, b, c):
    """``c`` plus one 16x16x32 MFMA of ``a`` and ``b`` (8 16-bit values a
    lane) of ``kind``: its 16x16x32 instruction where the target has it, else
    its two K halves -- each lane's first and last 4 of its 8, on both sides
    -- by two 16x16x16 ones: the same products, summed in another order."""
    if kind.has_mfma_k32():
        return fx.Vector(kind.mfma_k32(T.vec(4, T.f32), [a, b, c]))
    for half in range(2):
        c = fx.Vector(
            kind.mfma_k16(
                T.vec(4, T.f32),
                [_half(a, half, 2, kind), _half(b, half, 2, kind), c],
            )
        )
    return c


def mfma_bf16(a, b, c):
    """`_mfma16` of bf16 operands."""
    return _mfma16(BF16_MMA, a, b, c)


def mfma_f16(a, b, c):
    """`_mfma16` of fp16 operands."""
    return _mfma16(F16_MMA, a, b, c)


def _half(v, half: int, words: int, kind: Mma16):
    """Half ``half`` of a lane's 16-bit operand of ``2 * words`` i32 words,
    as ``kind``'s 16x16x16 instruction takes it: its ``words`` words as
    ``kind.half_elem``."""
    w = fx.Vector(v).bitcast(fx.Int32)
    part = [w[words * half + i] for i in range(words)]
    return fx.Vector.from_elements(part, fx.Int32).bitcast(kind.half_elem)


@dataclass(frozen=True)
class MmaLayout:
    """The lanes of `_mma16`'s 16x16 tile product on a wave of ``wave``
    lanes, in lane groups of 16 (``l // 16``): lane l holds A's row and B's
    column ``l % 16``, of each K step's 32 columns the `k_lane` from
    ``k_lane * (l // 16)`` (A and B alike), and C's column ``l % 16``, its
    rows ``c_rows * (l // 16)`` .. + `c_rows` - 1."""

    wave: int

    @property
    def groups(self) -> int:
        return self.wave // 16

    @property
    def k_lane(self) -> int:
        """K columns a lane holds of a step: 8 on a wave64, 16 on a wave32."""
        return 32 // self.groups

    @property
    def c_rows(self) -> int:
        """C rows a lane holds: 4 on a wave64, 8 on a wave32."""
        return 16 // self.groups


def mma_layout(wave_size: int | None = None) -> MmaLayout:
    return MmaLayout(wave_of(wave_size))


def _mma16(kind: Mma16, a, b, c, wave_size: int | None):
    """``c`` plus one K step (32 columns) of a 16x16 tile product of
    ``kind``'s operands, the lanes as `MmaLayout` lays them (``a`` / ``b``
    `k_lane` values a lane, ``c`` `c_rows` fp32): `_mfma16` on a wave64; on a
    wave32 the 16x16x32 WMMA where the target has it, else the lane's two
    halves of its 16 columns by two 16x16x16 ones (the same products, summed
    in another order)."""
    if wave_of(wave_size) == WAVE64:
        return _mfma16(kind, a, b, c)
    acc_t = T.vec(8, T.f32)
    if kind.has_wmma_k32():
        return fx.Vector(
            kind.wmma_k32(acc_t, as_ir_value(a), as_ir_value(b), as_ir_value(c))
        )
    for half in range(2):
        c = fx.Vector(
            kind.wmma_k16(
                acc_t,
                as_ir_value(_half(a, half, 4, kind)),
                as_ir_value(_half(b, half, 4, kind)),
                as_ir_value(c),
            )
        )
    return c


def mma_bf16(a, b, c, wave_size: int | None = None):
    """`_mma16` of bf16 operands."""
    return _mma16(BF16_MMA, a, b, c, wave_size)


def mma_f16(a, b, c, wave_size: int | None = None):
    """`_mma16` of fp16 operands."""
    return _mma16(F16_MMA, a, b, c, wave_size)


def row_sum(red, r, t, waves=None):
    """Row r, token t of the waves' 16x16 MFMA accumulators (wave w's at ``red``
    + (w * 64 + lane) * 4), summed in wave order from 0 (``waves``: which, in
    order; all of them by default)."""
    tot = fx.Float32(0.0)
    for w in waves if waves is not None else range(WAVES):
        tot = tot + fx.ptr_load(red + ((w * 64 + 16 * (r // 4) + t) * 4 + r % 4))
    return tot


def head_sum(terms):
    """The sum over 32 index heads of w_h relu(dot_h), in the order aiter's
    gluon ``deepgemm_fp8_paged_mqa_logits`` reduces it: ``terms[h, e]`` =
    (relu term, weight) of head 16 h + 4 (lane // 16) + e; k = 4 h + e, pairs
    (0,2)(1,3)(4,6)(5,7) as fma(w_a r_a, w_b r_b), (s0 + s2) + (s1 + s3), then
    the lane groups xor 32, then xor 16."""
    v = head_part(terms)
    for off in (32, 16):
        v = xred(v, off, lambda x, y: x + y)
    return v


def head_part(terms):
    """``head_sum``'s lane's share, before the lane groups' reduction."""
    rw = [terms[k // 4, k % 4] for k in range(8)]
    firsts = [
        fx.Float32(fmath.fma(rw[a][0], rw[a][1], rw[b][0] * rw[b][1]))
        for a, b in ((0, 2), (1, 3), (4, 6), (5, 7))
    ]
    return (firsts[0] + firsts[2]) + (firsts[1] + firsts[3])


def head_sums4(parts):
    """``head_sum`` of four ``head_part`` values at once: lane group g (lane //
    16) ends with part g's sum -- each the same additions, operands in the same
    order, as its own ``head_sum`` -- off three swaps, not eight."""
    x = [p.bitcast(fx.Int32) for p in parts]
    a, c = permlane_swap(32, x[0], x[2])
    b, d = permlane_swap(32, x[1], x[3])
    s = a.bitcast(fx.Float32) + c.bitcast(fx.Float32)
    t = b.bitcast(fx.Float32) + d.bitcast(fx.Float32)
    u, w = permlane_swap(16, s.bitcast(fx.Int32), t.bitcast(fx.Int32))
    return u.bitcast(fx.Float32) + w.bitcast(fx.Float32)


def mfma_fp8(a, b, c):
    """16x16x32 fp8 x fp8 MFMA, unscaled: ``a`` / ``b`` an i64 of 8 E4M3 each."""
    return fx.Vector(
        rocdl.mfma_f32_16x16x32_fp8_fp8(T.vec(4, T.f32), [a, b, c, 0, 0, 0])
    )


def ballot(pred):
    """The wave's lanes where ``pred`` holds, a bit a lane."""
    return fx.Int64(rocdl.ballot(T.i64, as_ir_value(pred)))


def popcount(x):
    return fx.Int32(fx.ctpop(x))


def lanes_below(bal, lane):
    """How many of the lanes in ballot ``bal`` are below ``lane``."""
    return popcount(bal & ((fx.Int64(1) << fx.Int64(lane)) - 1))


def load_ptr64(table, i):
    """Entry ``i`` of an i64 table in memory, wave-uniform (each half through
    ``uniform``): a peer's buffer base, a kernel argument block's pointer."""
    pw = fx.Vector(bo.buffer_load(rsrc(table), i * 2, vec_width=2, dtype=T.i32))
    return (fx.Int64(uniform(pw[1])) << 32) | fx.Int64(fx.Uint32(uniform(pw[0])))


def _read_lane(v, lane):
    """Lane ``lane`` (a Python int, or a wave-uniform traced Int32) of the
    per-lane Int32 ``v``. A Python int lane comes through ``pin_s``, so LLVM
    neither hoists nor merges the read: its value lives from here to its use.
    The read stays the intrinsic: as inline asm the hazard recognizer would not
    see the VALU write of the SGPR a buffer access then takes for its resource."""
    if const_expr(isinstance(lane, int)):
        lane = pin_s(lane)
    return fx.Int32(
        rocdl.readlane(T.i32, fx.Int32(v).ir_value(), fx.Int32(lane).ir_value())
    )


def lane_table_entries(wave_size: int | None = None) -> int:
    """The entries a lane table (``lane_table64``) of a wave of ``wave_size``
    lanes holds, the target's wave by default: half its lanes (32 on a
    wave64, 16 on a wave32), entry p's low word in lane p and its high word
    in lane p + `lane_table_entries`."""
    return wave_of(wave_size) // 2


@dataclass(frozen=True)
class LaneTableAddr:
    """An address in a lane table (``lane_table64``), read where it is used
    (``address``; ``rsrc`` and ``sync.Addr.read_base`` take one): its fields
    and its read off the table, ``LaneAddr``'s and ``IntrinsicLaneAddr``'s
    alike but for the lane read."""

    words: object
    lane: object
    offset: object = 0

    def __add__(self, delta):
        return replace(self, offset=self.offset + delta)

    def _address_by(self, lane, read_lane):
        """The address, its words read by ``read_lane`` off lane ``lane`` and
        lane ``lane`` + `lane_table_entries`."""
        lo = read_lane(self.words, lane)
        hi = read_lane(self.words, lane + lane_table_entries())
        a = (fx.Int64(hi) << 32) | fx.Int64(fx.Uint32(lo))
        if const_expr(isinstance(self.offset, int) and self.offset == 0):
            return a
        return a + fx.Int64(self.offset)


@dataclass(frozen=True)
class LaneAddr(LaneTableAddr):
    """A wave-uniform 64-bit address in one VGPR (``lane_table64``): entry
    ``lane``'s low word in that lane, its high word in lane ``lane`` +
    `lane_table_entries`, plus byte ``offset``. ``address()`` reads it where
    it is used (``rsrc`` takes one), so an address every stage uses holds no
    SGPRs between its uses, and no load either. ``v_readlane`` reads any lane
    whatever the exec mask, so an access inside a branch reads the table as
    well as one outside it, as long as the table is not written over under a
    partial mask there: a VGPR moved under one (an AGPR spill reloaded, a copy
    in a divergent block) keeps only its active lanes. The build gate refuses
    a build addressing scratch (``runtime.build_gate``), whose spill reloads
    are such writes; where a build wrote the table over under a branch, the
    access reads its base before the branch (``sync.Addr.read_base``: the
    mono LM head's fans)."""

    def address(self):
        return self._address_by(self.lane, _read_lane)


@dataclass(frozen=True)
class IntrinsicLaneAddr(LaneTableAddr):
    """``LaneAddr`` without an asm: a Python int ``lane`` read as a constant
    by `read_lane_i32`, no ``pin_s`` (an asm) holding it. The lossless
    sampling's peer reads take it (`ranks.IntrinsicPeerBases`)."""

    def address(self):
        return self._address_by(self.lane, read_lane_i32)


def lane_table64(table, n):
    """Entries 0 .. n - 1 (n <= `lane_table_entries`) of an i64 table in
    memory in one VGPR of the target's wave, one load a wave at full exec
    (``pin_v`` keeps it there): entry p's low word in lane p, its high word in
    lane p + `lane_table_entries` (``LaneAddr``)."""
    wave_size = wave_of(None)
    entries = lane_table_entries(wave_size)
    assert n <= entries, f"{n} entries: a lane table holds {entries}"
    lane = fx.Int32(fx.thread_idx.x) % wave_size
    entry = fx.min(lane % entries, n - 1)
    return pin_v(
        bo.buffer_load(
            rsrc(table), entry * 2 + lane // entries, vec_width=1, dtype=T.i32
        )
    )


def fp8x8_bf16_pk(words):
    """Eight fp8 of two dwords -> bf16 MFMA operand (exact) by
    v_cvt_scalef32_pk_bf16_fp8 (scale 1), two values an instruction."""
    out = []
    for w in words:
        for hi in (False, True):
            p = rocdl.cvt_scalef32_pk_bf16_fp8(
                T.bf16x2, as_ir_value(fx.Int32(w)), as_ir_value(fx.Float32(1.0)), hi
            )
            out.append(fx.Vector(p).bitcast(fx.Int32)[0])
    return fx.Vector.from_elements(out, fx.Int32).bitcast(fx.BFloat16)


def bf16_round(a):
    return fx.Float32(fx.Float32(a).to(fx.BFloat16))


def bf16_pair(a, b):
    """Two f32 -> one f32-typed word holding (bf16(a), bf16(b))."""
    return (
        fx.Vector.from_elements([a, b], fx.Float32)
        .to(fx.BFloat16)
        .bitcast(fx.Float32)[0]
    )


def bf16_words(vals):
    """Eight f32 -> four packed bf16 pair words (RNE)."""
    return fx.Vector.from_elements(
        [bf16_pair(vals[2 * e], vals[2 * e + 1]).bitcast(fx.Int32) for e in range(4)],
        fx.Int32,
    )


def i64_of(lo, hi):
    """The Int64 of words (lo, hi), joined as scalars (zero-extend, shift,
    or). A ``<2 x i32>`` bitcast would lead LLVM's SLP vectorizer to pair two
    such joins' word chains into vector ops, each pair live until its last
    lane is used (`floor_bin_counts.mass_unit`'s two keys)."""
    return (fx.Uint32(hi).to(fx.Int64) << 32) | fx.Uint32(lo).to(fx.Int64)


def i64_words(v):
    """An Int64's words (lo, hi)."""
    w = fx.Vector.from_elements([fx.Int64(v)], fx.Int64).bitcast(fx.Int32)
    return w[0], w[1]


def words4(ptr, at, cache_modifier=0):
    """Words ``at`` .. + 3 of the buffer at ``ptr``, one 16-byte load at cache
    policy ``cache_modifier`` (``CM_*``; 0, the default policy)."""
    return fx.Vector(
        bo.buffer_load(
            rsrc(ptr), at, vec_width=4, dtype=T.i32, cache_modifier=cache_modifier
        )
    )


def lds_bytes(struct) -> int:
    """The LDS an ``fx.struct`` class takes, alignment included."""
    return struct.__dsl_size_of__()


def bf_lo(w):
    """The f32 of a packed bf16 pair word's low half."""
    return (w << 16).bitcast(fx.Float32)


def bf_hi(w):
    """The f32 of a packed bf16 pair word's high half."""
    return (w & fx.Int32(-65536)).bitcast(fx.Float32)


def bf2_f32(w):
    """Packed bf16 pair word -> (f32 low, f32 high)."""
    return bf_lo(w), bf_hi(w)


def fp8_pack4(a, b, c, d):
    """Four f32 (already in range) -> one dword of four E4M3 bytes, RNE."""
    lo = fx.Int32(rocdl.cvt_pk_fp8_f32(T.i32, a, b, fx.Int32(0), False))
    return fx.Int32(rocdl.cvt_pk_fp8_f32(T.i32, c, d, lo, True))


# --- moved verbatim from GLM-5.2's second copy of this file ---


def uniform_f32(value):
    return uniform(fx.Float32(value).bitcast(fx.Int32)).bitcast(fx.Float32)


def spin_pause() -> None:
    """Keep tagged-mailbox polling loads inside the retry loop and sleep
    ``POLL_SLEEP_UNITS`` between polls (``s_nop 0`` at 1; see ``atom.mono.polling``)."""

    llvm.InlineAsmOp(None, [], SPIN_PAUSE_ASM, "", has_side_effects=True)


def read_lane_i32(value, lane):
    """Read one i32 from ``lane`` while keeping IR conversion local."""

    return fx.Int32(rocdl.readlane(T.i32, fx.Int32(value), fx.Int32(lane)))


def write_lane_i32(value, lane, vector):
    """Write one i32 into ``lane`` of a wave-distributed value."""

    return fx.Int32(
        llvm.call_intrinsic(
            T.i32,
            "llvm.amdgcn.writelane.i32",
            [as_ir_value(fx.Int32(item)) for item in (value, lane, vector)],
            [],
            [],
        )
    )


def bpermute_i32(byte_offset, value):
    """Read an i32 VGPR value from the lane selected by a byte offset."""

    return fx.Int32(rocdl.ds_bpermute(T.i32, fx.Int32(byte_offset), fx.Int32(value)))


def mem_realtime():
    """Read the device-wide 64-bit realtime counter."""

    return fx.Int64(llvm.call_intrinsic(T.i64, "llvm.amdgcn.s.memrealtime", [], [], []))


def _hardware_f32(name, value):
    return fx.Float32(
        llvm.call_intrinsic(T.f32, name, [fx.Float32(value).ir_value()], [], [])
    )


def rsq(value):
    return _hardware_f32("llvm.amdgcn.rsq.f32", value)


def rcp(value):
    return _hardware_f32("llvm.amdgcn.rcp.f32", value)


def exp(value):
    return _hardware_f32("llvm.amdgcn.exp2.f32", fx.Float32(value) * 1.4426950408889634)


def fp8_roundtrip(lhs, rhs):
    """Round an f32 pair through E4M3FN and return the f32 pair."""

    word = rocdl.cvt_pk_fp8_f32(T.i32, lhs, rhs, fx.Int32(0), False)
    pair_type = fx.Vector.make_type(2, fx.Float32)
    pair = fx.Vector(rocdl.cvt_pk_f32_fp8(res=pair_type, src=word, word_sel=False))
    return pair[0], pair[1]


def f8_word(k):
    """Map an FP8 activation index to the packed LDS word order."""

    return (k // 64) * 16 + ((k % 32) // 8) * 4 + ((k % 64) // 32) * 2 + (k % 8) // 4


def fp8_to_bf16x8(word0, word1):
    """Convert two dwords of eight FP8 values to a BF16 vector."""

    one = as_ir_value(fx.Float32(1.0))
    parts = []
    for word in (word0, word1):
        for half in range_constexpr(2):
            pair = fx.Vector(
                rocdl.cvt_scalef32_pk_bf16_fp8(
                    T.vec(2, T.bf16), as_ir_value(word), one, bool(half)
                )
            )
            parts += [pair[0], pair[1]]
    return fx.Vector.from_elements(parts, fx.BFloat16)


def mxfp8_to_bf16x8(word0, word1, scale):
    """Convert two dwords of eight FP8 values with one E8M0 block scale to BF16."""

    scale = as_ir_value(scale)
    parts = []
    for word in (word0, word1):
        for half in range_constexpr(2):
            pair = fx.Vector(
                rocdl.cvt_scalef32_pk_bf16_fp8(
                    T.vec(2, T.bf16), as_ir_value(word), scale, bool(half)
                )
            )
            parts += [pair[0], pair[1]]
    return fx.Vector.from_elements(parts, fx.BFloat16)


def mxfp4_to_bf16x8(word, scale):
    """Convert one packed dword of eight scaled E2M1 values to BF16."""

    parts = []
    for select in range_constexpr(4):
        pair = fx.Vector(
            rocdl.cvt_scalef32_pk_bf16_fp4(
                T.vec(2, T.bf16),
                as_ir_value(word),
                as_ir_value(scale),
                select,
            )
        )
        parts += [pair[0], pair[1]]
    return fx.Vector.from_elements(parts, fx.BFloat16)
