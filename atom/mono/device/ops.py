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

from atom.mono.plan.build_key import kernel_symbol  # noqa: F401
from atom.mono.plan.execution import THREADS, WAVES
from atom.mono.polling import SPIN_PAUSE_ASM

# gfx95x cache policy bits (LLVM CPol): SC0 = 1, SC1 = 16. SC1 alone is device
# scope (past the per-XCD caches); SC0 | SC1 is system scope (peers over XGMI).
CM_DEV = 16


CM_SYS = 17

# gfx12+ uses TH in bits [0:2] and scope in bits [3:4], rather than
# gfx95x's SC0/SC1. 17 therefore means device scope + non-temporal on
# gfx1250, NOT system scope. Keep the gfx950 constants/API unchanged.
CM_SYS_GFX1250 = 24  # SCOPE_SYS (3 << 3), TH_DEFAULT


# NT = 2: nontemporal. A weight a layer reads once streams past the caches it
# would only evict the step's reused data from
CM_NT = 2

# gfx12+ encodes a load's non-temporal hint as TH_LOAD_NT=1. Reusing the
# gfx95x value 2 selects TH_LOAD_HT instead. Keep the mother constant intact.
CM_NT_GFX1250 = 1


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
    if const_expr(isinstance(addr, LaneAddr)):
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
    streaming its token rows this way is ``ring_gemv.ring_gemv``."""
    rocdl.raw_ptr_buffer_load_async_lds(
        r,
        fx.to_llvm_ptr(lds),
        fx.Int32(size).ir_value(),
        fx.Int32(byte).ir_value(),
        fx.Int32(base).ir_value(),
        fx.Int32(offset).ir_value(),
        aux=ir.IntegerAttr.get(ir.IntegerType.get_signless(32), aux),
    )


def close_dma_group():
    """End a group of this wave's async LDS copies (``lds_dma``, a
    ``global_load_async_lds``): the scheduler moves no instruction across, so
    the group stays ahead of every vector-memory op issued after it -- the
    issue order a later vmcnt count of the groups still in flight holds in
    (``ring_publish``; vmcnt retires in order)."""
    rocdl.sched_barrier(0)


def ring_copies_landed(pending=0):
    """A copying wave's copies landed: every vector-memory op of this wave
    but its last ``pending`` (its copies of the stages the readers take next;
    those still in flight are later stages' copies or loads past them), the
    groups closed first so the count holds in issue order. The barrier is the
    caller's -- one after a per-wave branch of these, not one a branch (an
    ``ordered_barrier`` is opaque: LLVM merges no copies of it)."""
    close_dma_group()
    rocdl.s_waitcnt(vmcnt=pending)


def ring_publish(pending=0):
    """A copying wave's side of an LDS ring barrier: its copies landed
    (``ring_copies_landed``), then the barrier (``ordered_barrier``). Unlike
    ``gpu.barrier`` it leaves the ``pending`` loads in flight."""
    ring_copies_landed(pending)
    ordered_barrier()


def ordered_barrier():
    """``s_barrier`` that waits for no counter but orders memory in the
    compiler: an inline asm with a memory clobber, so no load or store moves
    across it (``rocdl.s_barrier`` alone is memory-free to LLVM's IR passes).
    The wave's own accesses still in flight stay so: a caller that publishes
    or releases waits for them first."""
    llvm.inline_asm(None, [], "s_barrier", "~{memory}", has_side_effects=True)


def ring_release():
    """A reading wave's side of an LDS ring barrier: this wave's LDS reads
    returned (``lgkmcnt(0)``), then the barrier (``ordered_barrier``) -- a
    copy issued past it into a stage it read does not land under a read in
    flight. Unlike ``gpu.barrier`` its vector loads (weights ahead) stay in
    flight."""
    rocdl.s_waitcnt(lgkmcnt=0)
    ordered_barrier()


def permlane_swap(off, x, y):
    """v_permlane{32,16}_swap on registers (x, y): off 32 trades x's upper-half
    lanes with y's lower-half lanes; off 16 trades x's odd 16-lane rows with y's
    even rows (each within its half). -> (x', y')."""
    swap = rocdl.permlane32_swap if off == 32 else rocdl.permlane16_swap
    pr = swap(
        llvm.StructType.get_literal([T.i32, T.i32]),
        as_ir_value(fx.Int32(x)),
        as_ir_value(fx.Int32(y)),
        False,
        False,
    )
    return tuple(fx.Int32(llvm.extractvalue(T.i32, pr, [j])) for j in range(2))


def lane_gather(v, src_lane):
    """Lane ``src_lane``'s value of v, a source lane a lane (ds_bpermute)."""
    return fx.Int32(
        rocdl.ds_bpermute(T.i32, fx.Int32(src_lane) * 4, fx.Int32(v).ir_value())
    )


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


def memrealtime(steady=False):
    """The 100 MHz wall clock; gfx1250 selects GET_REALTIME via LLVM."""
    intrinsic = "llvm.readsteadycounter" if steady else "llvm.amdgcn.s.memrealtime"
    return fx.Int64(llvm.call_intrinsic(T.i64, intrinsic, [], [], []))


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


def xshfl(v, off):
    """Value of lane ``lane ^ off``: offsets 32 / 16 via v_permlane*_swap, in-row
    offsets via DPP (VALU latency, not LDS); 8 is one row_ror:8, which within a
    16-lane row is lane ^ 8 exactly. A lane whose partner is inactive keeps its
    own v (every in-row move's old operand is v). Powers of two only: any other
    offset would take the lane ^ 1 path."""
    assert off in (1, 2, 4, 8, 16, 32), off
    if off >= 16:
        return v.shuffle_xor(off, 64)
    is_f = isinstance(v, fx.Float32)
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


def xred(v, off, op):
    """op(v, lane ^ off) for a symmetric op; 32 / 16 take both halves of one swap."""
    if off < 16:
        return op(v, xshfl(v, off))
    is_f = isinstance(v, fx.Float32)
    x = v.bitcast(fx.Int32) if is_f else fx.Int32(v)
    a, b = permlane_swap(off, x, x)
    if is_f:
        return op(a.bitcast(fx.Float32), b.bitcast(fx.Float32))
    return op(type(v)(a), type(v)(b))


def _add(a, b):
    return a + b


def butterfly(v, offsets, op=_add):
    """Butterfly reduction over the given xor offsets, in the given order.

    The order is the numerical contract: the aiter per-head norm reduces 32
    lanes with offsets 16, 8, 4, 2, 1, and matching it keeps rstd bit-exact."""
    for off in offsets:
        v = xred(v, off, op)
    return v


def butterflies(vs, offsets, op=_add):
    """``butterfly`` of each of ``vs``, an offset of all of them before the next:
    independent reductions issued side by side, so their cross-lane latencies
    overlap instead of adding up. Each value's order is ``butterfly``'s."""
    for off in offsets:
        vs = [xred(v, off, op) for v in vs]
    return vs


def _scatter_offsets(n, offsets):
    """The offsets ``lane_reduce_scatter`` halves over: the first log2(n)."""
    k = n.bit_length() - 1
    assert n == 1 << k and k <= len(offsets), (n, offsets)
    assert all(off <= 16 for off in offsets[:k]), offsets
    return offsets[:k]


def lane_reduce_scatter(vs, offsets, lane):
    """``butterflies(vs, offsets)`` (a power-of-two count of f32 sums over the
    lanes the offsets span) when a lane needs one of the sums: over the first
    log2(len(vs)) offsets a lane keeps half of what it carries -- the values
    its offset bit selects -- adding the partner's same value, then reduces
    the one left. -> (the sum, its index in ``vs``). Each sum adds the same
    pairs in the same order as ``butterflies``: the same bits."""
    scat = _scatter_offsets(len(vs), offsets)
    row = fx.Int32(0)
    for off in scat:
        h = len(vs) // 2
        bit = (lane & off) != 0
        if off == 16:
            # v_permlane16_swap(x, y): the even row gets (its x, the odd row's
            # x), the odd row (the even row's y, its y): the low half's sum on
            # the even row, the high half's on the odd -- low + high both
            pairs = [permlane_swap(16, vs[i].bitcast(fx.Int32), vs[i + h].bitcast(fx.Int32))
                     for i in range(h)]  # fmt: skip
            vs = [a.bitcast(fx.Float32) + b.bitcast(fx.Float32) for a, b in pairs]
        else:
            keep = [bit.select(vs[i + h], vs[i]) for i in range(h)]
            send = [bit.select(vs[i], vs[i + h]) for i in range(h)]
            vs = [fx.Float32(k) + xshfl(fx.Float32(s), off) for k, s in zip(keep, send)]
        row = row + bit.select(fx.Int32(h), fx.Int32(0))
    (v,) = vs
    return butterfly(v, offsets[len(scat) :]), row


def lane_all_gather(v, n, offsets, lane):
    """Every lane all n sums of ``lane_reduce_scatter(.., offsets, ..)`` from its own
    one (v), in ``vs``' order: the halving undone, the last offset first."""
    vs = [v]
    for off in reversed(_scatter_offsets(n, offsets)):
        if off == 16:
            # x = y: the even row gets (its own, the odd row's), the odd row
            # (the even row's, its own) -- (low half's, high half's) both
            pairs = [permlane_swap(16, x.bitcast(fx.Int32), x.bitcast(fx.Int32))
                     for x in vs]  # fmt: skip
            vs = [a.bitcast(fx.Float32) for a, _ in pairs] + [
                b.bitcast(fx.Float32) for _, b in pairs
            ]
        else:
            bit = (lane & off) != 0
            other = [xshfl(x, off) for x in vs]
            vs = [fx.Float32(bit.select(o, x)) for x, o in zip(vs, other)] + [
                fx.Float32(bit.select(x, o)) for x, o in zip(vs, other)
            ]
    return vs


def wave_sum(v):
    return butterfly(v, (32, 16, 8, 4, 2, 1))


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


def _xpartner(v, off, lane):
    """Lane ``lane ^ off``'s v: DPP within a row, v_permlane*_swap across rows
    (``xshfl`` takes ``shuffle_xor`` there)."""
    if off < 16:
        return xshfl(v, off)
    a, b = permlane_swap(off, v, v)
    return ((lane & off) != 0).select(a, b)


def wave_prefix_dpp(v, op=_add):
    """Inclusive prefix ``op`` (sum by default; ``fx.max`` of values >= 0) of an
    Int32 or Float32 over the wave's 64 lanes in lane order: DPP row shifts
    within 16-lane rows, then the row broadcasts 15 and 31 (gfx9; six DPP steps,
    no exchange and select a step as ``wave_incl_scan``). A lane shifted in from
    outside its row reads 0 (+0.0)."""
    is_f = isinstance(v, fx.Float32)
    v = v if is_f else fx.Int32(v)
    for ctrl, rows in ((0x111, 0xF), (0x112, 0xF), (0x114, 0xF), (0x118, 0xF),
                       (0x142, 0xA), (0x143, 0xC)):  # fmt: skip
        bits = v.bitcast(fx.Int32) if is_f else v
        moved = fx.Int32(update_dpp_i32(fx.Int32(0), bits, ctrl, rows, 0xF, False))
        v = op(v, moved.bitcast(fx.Float32) if is_f else moved)
    return v


def wave_incl_scan(v, lane, lanes=64):
    """Inclusive prefix sum of an Int32 in lane order, within each run of
    ``lanes`` (a power of two) lanes: the whole wave by default."""
    blk = v
    for off in (1, 2, 4, 8, 16, 32)[: (lanes - 1).bit_length()]:
        o = _xpartner(blk, off, lane)
        v = v + ((lane & off) != 0).select(o, 0)
        blk = blk + o
    return v


@traced
def block_excl_scan(v, lane, wave, buf):
    """(exclusive prefix of v over the CTA in thread order, CTA total); ``buf``
    needs WAVES words."""
    incl = wave_incl_scan(v, lane)
    gpu.barrier()
    if lane == 63:
        fx.ptr_store(incl, buf + wave)
    gpu.barrier()
    off = fx.Int32(0)
    tot = fx.Int32(0)
    for w in range_constexpr(WAVES):
        cnt = fx.ptr_load(buf + w)
        off = off + (w < wave).select(cnt, 0)
        tot = tot + cnt
    return incl - v + off, tot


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
    bo.buffer_store(v, rsrc(ptr), i, cache_modifier=CM_DEV)


def row_live(batch_ids, k):
    """Whether row k of the step is a request's: its ``batch_id_per_q_token``
    entry, -1 on a CUDA-graph pad row (wave-uniform for a uniform k). A pad row
    runs like any other but joins no decision another row's work depends on."""
    return uniform(ld_i32(batch_ids, k)) >= 0


def ld_dev(ptr, i, words=1):
    """``words`` i32 (1, 2 or 4) of a buffer from word ``i``, at device scope
    (past the per-XCD L2)."""
    return bo.buffer_load(
        rsrc(ptr), i, vec_width=words, dtype=T.i32, cache_modifier=CM_DEV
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


def mfma_bf16(a, b, c):
    return fx.Vector(rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [a, b, c]))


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


# a lane table's (``lane_table64``) high words from this lane on
HALF_WAVE = 32


@dataclass(frozen=True)
class LaneAddr:
    """A wave-uniform 64-bit address in one VGPR (``lane_table64``): entry
    ``lane``'s low word in that lane, its high word in lane ``lane`` + 32, plus
    byte ``offset``. ``address()`` reads it where it is used (``rsrc`` takes
    one), so an address every stage uses holds no SGPRs between its uses, and
    no load either. ``v_readlane`` reads any lane whatever the exec mask, so
    an access inside a branch reads the table as well as one outside it, as
    long as the table is not written over under a partial mask there: a VGPR
    moved under one (an AGPR spill reloaded, a copy in a divergent block)
    keeps only its active lanes. The build gate refuses a build addressing
    scratch (``runtime.build_gate``), whose spill reloads are such writes;
    where a build wrote the table over under a branch, the access reads its
    base before the branch (``sync.Addr.read_base``: the mono LM head's
    fans)."""

    words: object
    lane: object
    offset: object = 0

    def __add__(self, delta):
        return replace(self, offset=self.offset + delta)

    def address(self):
        lo = _read_lane(self.words, self.lane)
        hi = _read_lane(self.words, self.lane + HALF_WAVE)
        a = (fx.Int64(hi) << 32) | fx.Int64(fx.Uint32(lo))
        if const_expr(isinstance(self.offset, int) and self.offset == 0):
            return a
        return a + fx.Int64(self.offset)


def lane_table64(table, n):
    """Entries 0 .. n - 1 (n <= 32) of an i64 table in memory in one VGPR, one
    load a wave at full exec (``pin_v`` keeps it there): entry p's low word in
    lane p, its high word in lane p + 32 (``LaneAddr``)."""
    assert n <= HALF_WAVE, f"{n} entries: a lane table holds {HALF_WAVE}"
    lane = fx.Int32(fx.thread_idx.x) % 64
    entry = fx.min(lane % HALF_WAVE, n - 1)
    return pin_v(
        bo.buffer_load(
            rsrc(table), entry * 2 + lane // HALF_WAVE, vec_width=1, dtype=T.i32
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
    """The Int64 of words (lo, hi)."""
    return fx.Vector.from_elements([fx.Int32(lo), fx.Int32(hi)], fx.Int32).bitcast(
        fx.Int64
    )[0]


def i64_words(v):
    """An Int64's words (lo, hi)."""
    w = fx.Vector.from_elements([fx.Int64(v)], fx.Int64).bitcast(fx.Int32)
    return w[0], w[1]


def words4(ptr, at):
    """Words ``at`` .. + 3 of the buffer at ``ptr``, one 16-byte load."""
    return fx.Vector(bo.buffer_load(rsrc(ptr), at, vec_width=4, dtype=T.i32))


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
