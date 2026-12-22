# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# ruff: noqa
# fmt: off
"""Low-level helpers of the step kernel: raw 64-bit global addresses and LDS byte offsets, scoped loads / stores /
atomics, gfx1250 intrinsics (WMMA, FP8 conversions, clocks), and the bounded polls (wait_count, handoff) with their
timeout counter.

All functions are traced inside a @flyc.kernel body.
"""
from __future__ import annotations

import re as _re
from flydsl.expr import gpu, range_constexpr

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm
from flydsl.compiler.ast_rewriter import ASTRewriter as _ASTR
from flydsl.expr import gpu, rocdl
from flydsl._mlir.dialects import rocdl as _rd
from flydsl.expr.typing import T, as_ir_value

# ---------------------------------------------------------------- types
def i32():
    return ir.IntegerType.get_signless(32)


def i64():
    return ir.IntegerType.get_signless(64)


def vty(n, elem):
    return ir.VectorType.get([n], elem)


def gptr_ty():
    return ir.Type.parse("!llvm.ptr<1>")


def lptr_ty():
    return ir.Type.parse("!llvm.ptr<3>")


def _v(x):
    return as_ir_value(x) if not isinstance(x, ir.Value) else x


# ---------------------------------------------------------------- addresses
def gptr(addr):
    """Global pointer from a 64-bit byte address (fx.Int64)."""
    return llvm.IntToPtrOp(gptr_ty(), _v(fx.Int64(addr))).result


def lds_base():
    """Byte offset of the kernel's dynamic LDS (fx.Int32)."""
    p = fx.get_dyn_shared()
    return fx.Int32(fx.Int64(fx.ptrtoint(p)))


def lptr(off):
    """LDS pointer from a byte offset (fx.Int32)."""
    return llvm.IntToPtrOp(lptr_ty(), _v(fx.Int32(off))).result


# ---------------------------------------------------------------- loads / stores
_ORD = {None: None, "relaxed": llvm.AtomicOrdering.monotonic}


def _wrap(res, kind, n):
    if n == 1:
        return kind(res)
    return fx.Vector(res, (n,), kind)


def gload(addr, kind=fx.Int32, n=1, nt=False, scope=None, align=None):
    """Load n elements of `kind` at global byte address `addr`. scope='agent' -> relaxed device-scope atomic load."""
    ty = kind.ir_type if n == 1 else vty(n, kind.ir_type)
    kw = dict(alignment=align or (kind.width // 8) * n)
    if nt:
        kw["nontemporal"] = True
    if scope == "system":
        kw["ordering"] = llvm.AtomicOrdering.monotonic
    elif scope:
        kw["ordering"] = llvm.AtomicOrdering.monotonic
        kw["syncscope"] = scope
    return _wrap(llvm.LoadOp(ty, gptr(addr), **kw).result, kind, n)


_EB = {"i8": 1, "i16": 2, "i32": 4, "i64": 8, "f16": 2, "bf16": 2, "f32": 4, "f64": 8}


def tbytes(t):
    """Size in bytes of a scalar or vector<N x elem> MLIR type."""
    s = str(t)
    m = _re.fullmatch(r"vector<(\d+)x(\w+)>", s)
    return int(m[1]) * _EB[m[2]] if m else _EB[s]


def gstore(addr, val, nt=False, scope=None, align=None):
    v = _v(val)
    kw = {"alignment": align or tbytes(v.type)}
    if nt:
        kw["nontemporal"] = True
    if scope == "system":   # (v3) relaxed system-scope atomic store (SCOPE_SYS: past every non-coherent cache level)
        kw["ordering"] = llvm.AtomicOrdering.monotonic
    elif scope:
        kw["ordering"] = llvm.AtomicOrdering.monotonic
        kw["syncscope"] = scope
    llvm.StoreOp(v, gptr(addr), **kw)


def lload(off, kind=fx.Int32, n=1, align=None, scope=None):
    """scope='workgroup' -> a relaxed atomic LDS load (re-read in a poll loop, not hoisted)."""
    ty = kind.ir_type if n == 1 else vty(n, kind.ir_type)
    kw = dict(alignment=align or (kind.width // 8) * n)
    if scope:
        kw["ordering"] = llvm.AtomicOrdering.monotonic
        kw["syncscope"] = scope
    return _wrap(llvm.LoadOp(ty, lptr(off), **kw).result, kind, n)


def lstore(off, val, align=None, scope=None):
    v = _v(val)
    kw = {"alignment": align or tbytes(v.type)}
    if scope:
        kw["ordering"] = llvm.AtomicOrdering.monotonic
        kw["syncscope"] = scope
    llvm.StoreOp(v, lptr(off), **kw)


# ---------------------------------------------------------------- atomics / fences / sync
def atomic_add(addr, val, scope="agent"):
    return fx.Int32(llvm.AtomicRMWOp(llvm.AtomicBinOp.add, gptr(addr), _v(fx.Int32(val)),
                                     llvm.AtomicOrdering.monotonic, syncscope=scope, alignment=4).result)


def atomic_fadd(addr, val, scope="agent"):
    llvm.AtomicRMWOp(llvm.AtomicBinOp.fadd, gptr(addr), _v(fx.Float32(val)), llvm.AtomicOrdering.monotonic,
                     syncscope=scope, alignment=4)


def latomic_add_f32(off, val):
    llvm.AtomicRMWOp(llvm.AtomicBinOp.fadd, lptr(off), _v(fx.Float32(val)), llvm.AtomicOrdering.monotonic,
                     syncscope="workgroup", alignment=4)


def latomic_max_u32(off, val):
    llvm.AtomicRMWOp(llvm.AtomicBinOp.umax, lptr(off), _v(fx.Int32(val)), llvm.AtomicOrdering.monotonic,
                     syncscope="workgroup", alignment=4)


def fence_release(scope):
    llvm.fence(llvm.AtomicOrdering.release, syncscope=scope)


def fence_acquire(scope):
    llvm.fence(llvm.AtomicOrdering.acquire, syncscope=scope)


def intrin(res_ty, name, args):
    return llvm.call_intrinsic(res_ty, name, [_v(a) for a in args], [], [])


def s_sleep(n=1):
    rocdl.s_sleep(n)


def acquire_se():
    """Agent acquire on gfx1250 (GFX12.5 model, no MTYPE NC): global_inv scope:SCOPE_SE (drops the WGP$'s clean lines) +
    s_wait_loadcnt 0. One wave a CTA suffices: a work-group's waves run in one WGP and share its WGP$."""
    llvm.inline_asm(None, [], "global_inv scope:SCOPE_SE\ns_wait_loadcnt 0x0", "~{memory}", has_side_effects=True)


def wait_storecnt0():
    llvm.inline_asm(None, [], "s_wait_storecnt 0x0", "", has_side_effects=True)


def cluster_barrier():
    """__builtin_amdgcn_s_cluster_barrier(); in the 16-wave CTA (NB16) the main waves' barrier, then wave 0 signals the
    cluster barrier for the CTA and the main waves wait it (the builtin's -1 barrier would wait the parked helpers)."""
    if not NB16:
        intrin(None, "llvm.amdgcn.s.cluster.barrier", [])
        return
    bar()
    _cbar16(wave_s())


@_ASTR.transform
def _cbar16(wv):
    if wv == 0:
        _rd.s_barrier_signal(-3)
    _rd.s_barrier_wait(-3)


# ---------------------------------------------------------------- the 16-wave CTA (named barriers)
# The step body runs 16 waves a CTA: waves 0..7 its code as before, waves 8..15 (the helpers) parked in named barrier
# HB (s_barrier_wait: no clock polls) until wave 0 wakes them for a stage that splits its work over 16 waves (the routed
# down: dn_row). Every CTA barrier of the main waves is named barrier MB (8 members); a -1 barrier would wait the helpers.
# NB16 is a trace-time flag: set while the step body is traced (its launch is 512 threads); every other kernel that
# shares these helpers keeps gpu.barrier().
NB16 = False
NB_MAIN, NB_HELP = "mono_nb_main", "mono_nb_help"


_NBAR_ASPACE = []


def _nbar_aspace():
    """The address space the installed MLIR's rocdl.s.barrier.init verifier takes for a named barrier: 3 (LDS, FlyDSL
    0.5.3) or 15 (FlyDSL 0.5.5). Probed once by verifying a one-op module, not read off a version string."""
    if not _NBAR_ASPACE:
        found = None
        for asp in (3, 15):
            try:
                with ir.Context() as ctx, ir.Location.unknown():
                    ctx.load_all_available_dialects()
                    ir.Module.parse(
                        'module { llvm.mlir.global internal @nb() {addr_space = %d : i32} : '
                        '!llvm.target<"amdgcn.named.barrier", 0> '
                        'llvm.func @f() { %%p = llvm.mlir.addressof @nb : !llvm.ptr<%d> '
                        'rocdl.s.barrier.init %%p member_cnt = 1 : !llvm.ptr<%d> llvm.return } }' % (asp, asp, asp)
                    )
                found = asp
                break
            except Exception:  # noqa: BLE001 - the verifier rejecting this address space
                continue
        if found is None:
            raise RuntimeError("no address space accepted by rocdl.s.barrier.init for a named barrier (tried 3, 15)")
        _NBAR_ASPACE.append(found)
    return _NBAR_ASPACE[0]


def _nbar(name):
    """The named barrier `name` (an LDS global of type target("amdgcn.named.barrier", 0) in the gpu.module, created once;
    the compiler counts it in the kernel descriptor) -> its pointer."""
    asp = _nbar_aspace()
    from flydsl._mlir.dialects import llvm as _ll
    op = ir.InsertionPoint.current.block.owner
    while op is not None and op.name not in ("gpu.module", "builtin.module"):
        op = op.parent
    body = op.regions[0].blocks[0]
    if not any(o.name == "llvm.mlir.global" and ir.StringAttr(o.attributes["sym_name"]).value == name
               for o in body.operations):
        ty = ir.Type.parse('!llvm.target<"amdgcn.named.barrier", 0>')
        with ir.InsertionPoint.at_block_begin(body):
            g = _ll.GlobalOp(ty, name, ir.Attribute.parse("#llvm.linkage<internal>"), addr_space=asp)
            blk = g.initializer.blocks.append()
            with ir.InsertionPoint(blk):
                _ll.ReturnOp(arg=_ll.mlir_poison(ty))
    return _ll.mlir_addressof(ir.Type.parse("!llvm.ptr<%d>" % asp), name)


def wave_s():
    """The wave's index (scalar: readfirstlane)."""
    return fx.Int32(_rd.readfirstlane(i32(), _v(fx.Int32(fx.thread_idx.x) // 32)))


def bar():
    """The main waves' CTA barrier: gpu.barrier(); in the 16-wave CTA named barrier MB (its fences as gpu.barrier's)."""
    if not NB16:
        gpu.barrier()
        return
    fence_release("workgroup")
    _rd.s_barrier_signal_var(_nbar(NB_MAIN), 0)
    _rd.s_barrier_wait(1)
    fence_acquire("workgroup")


def bar_lds():
    """(nsw) The main waves' CTA barrier ordering LDS only: s_wait_dscnt 0 (waits for LDS / dscnt only, not for stores:
    global stores may still be in flight), then the named barrier, then a compiler-only memory clobber (no fence
    instruction, no workgroup acquire). Only where no global store of this CTA is read by its other waves past it."""
    llvm.inline_asm(None, [], "s_wait_dscnt 0x0", "~{memory}", has_side_effects=True)
    if not NB16:
        _rd.s_barrier_signal(-1)
        _rd.s_barrier_wait(-1)
    else:
        _rd.s_barrier_signal_var(_nbar(NB_MAIN), 0)
        _rd.s_barrier_wait(1)
    # (no workgroup acquire fence: the memory legalizer emits s_wait_storecnt_dscnt 0 for it; a compiler-only barrier
    # keeps the LDS reads below it -- LDS is coherent in the work-group)
    llvm.inline_asm(None, [], "", "~{memory}", has_side_effects=True)


def bar_all():
    """(16-wave CTA) a barrier of all 16 waves (-1: the main waves joined to MB, the helpers to HB, both count)."""
    fence_release("workgroup")
    _rd.s_barrier_signal(-1)
    _rd.s_barrier_wait(-1)
    fence_acquire("workgroup")


@_ASTR.transform
def nb_enter(hwoff):
    """(16-wave CTA, the body's first statement) wave 0 sets up MB (8 members) and HB (the 8 helpers + wave 0's wake
    signal), and zeroes the helpers' wake word (LDS byte hwoff past the dynamic LDS base: nb_park / nb_wake), a -1
    barrier, then each wave joins its own. Returns the wave index (scalar)."""
    wv = wave_s()
    if wv == 0:
        _rd.s_barrier_init(_nbar(NB_MAIN), 8)
        _rd.s_barrier_init(_nbar(NB_HELP), 9)
        lstore(lds_base() + hwoff, fx.Int32(0), scope="workgroup")
        lstore(lds_base() + hwoff + 4, fx.Int32(0), scope="workgroup")   # (kvh) the helpers' kv drain counter
    bar_all()
    if wv < 8:
        _rd.s_barrier_join(_nbar(NB_MAIN))
    else:
        _rd.s_barrier_join(_nbar(NB_HELP))
    return wv


@_ASTR.transform
def nb_park(hwoff, tok):
    """(a helper wave) wait until wave 0's wake word (LDS hwoff) reaches this layer's token tok (nb_wake): an LDS poll,
    bounded (POLL_TICKS), not named barrier HB -- a wave waiting in a named barrier lost its arrival across a whole-GPU
    freeze (CT11_STEPRUN §13: the helpers never left HB, the step never ended); LDS and wave state survive it."""
    rn = fx.Int32(0)
    while (lload(lds_base() + hwoff, fx.Int32, scope="workgroup") < tok) & (rn < fx.Int32(1 << 30)):   # (no clock in a helper wave's loop)
        s_sleep(1)
        rn = rn + 1
    fence_acquire("workgroup")


def nb_wake(hwoff, tok):
    """(wave 0) release the parked helpers: the layer's token into the wake word (LDS it wrote before is visible to them)."""
    fence_release("workgroup")
    lstore(lds_base() + hwoff, tok, scope="workgroup")


def clock():
    """__builtin_readsteadycounter() (100 MHz)."""
    return fx.Int64(intrin(i64(), "llvm.readsteadycounter", []))


def prefetch(addr):
    """__builtin_amdgcn_global_prefetch(p, 0)."""
    intrin(None, "llvm.amdgcn.global.prefetch", [gptr(addr), fx.Int32(0)])


def getpc():
    return fx.Int64(llvm.inline_asm(i64(), [], "s_getpc_b64 $0", "=s", has_side_effects=True))


@_ASTR.transform
def code_prefetch(t, b, endp, kb):
    """Warm L2 with this kernel's code from here up to the end PC its previous run recorded at endp (code_end; 0 on the
    first run: nothing), at most `kb` KB: one global_prefetch of a 128-byte line a thread, CTA-major. A launch's first
    pass over its layer loop otherwise fetches the code from HBM (the step's weight stream evicts it); an unbounded
    prefetch past the code object faults."""
    pc = getpc()
    end = gload(endp, fx.Int64)
    nl = fx.min(fx.max((end - pc) // 128, fx.Int64(0)), fx.Int64(kb * 8))
    i = fx.Int64(b) * 256 + fx.Int64(t)
    if i < nl:
        prefetch(pc + i * 128)


@_ASTR.transform
def code_prefetch_all(t, endp, kb):
    """Every CTA warms L2 with this kernel's code from here for `kb` KB (one 128-byte global_prefetch a line, the CTA's
    threads striding over all of it), up to the end PC the previous run recorded at endp (code_end): code is fetched
    through the L2 of the XCD a CU sits on, and every CTA covering the whole range warms every XCD whatever the CTA
    placement (a CTA-split range, as code_prefetch, leaves each XCD a part). Bounded twice: by the recorded end (inside
    .text; 0 on the first run: nothing) and by `kb` (the build's layout keeps here + kb inside .text). An implausible end
    (not 0 < end - here < 512 KB) prefetches nothing."""
    pc = getpc()
    end = gload(endp, fx.Int64)
    ok = (end > pc) & (end - pc < fx.Int64(512 * 1024))
    nl = ok.select(fx.min((end - pc) // 128, fx.Int64(kb * 8)), fx.Int64(0))
    for j in range_constexpr((kb * 8 + 255) // 256):
        i = fx.Int64(t) + fx.Int64(j * 256)
        if i < nl:
            prefetch(pc + i * 128)


@_ASTR.transform
def code_prefetch_near(t, b, endp, kb, off=0, one_in=1, pc=None):
    """Warm L2 with the code a stage is about to run, just before it (the entry's code_prefetch_all no longer holds by
    the middle of a layer: the weight stream evicts it): from here + off (bytes, a compile-time constant) for `kb` KB,
    one 128-byte global_prefetch a line, the CTA's threads striding over it; one_in > 1: only CTAs b % one_in == 0
    issue it (a cluster's L2 is shared). Bounded as code_prefetch_all: by the end PC the previous run recorded at endp
    (code_end; nothing on the first run) and nothing on an implausible end (not 0 < end - here < 512 KB). pc: "here"
    taken by the caller (getpc on its hot path) when this call sits in a cold block."""
    if fx.const_expr(pc is None):
        pc = getpc()
    end = gload(endp, fx.Int64)
    ok = (end > pc + fx.Int64(off)) & (end - pc < fx.Int64(512 * 1024))
    nl = ok.select(fx.min((end - pc - fx.Int64(off)) // 128, fx.Int64(kb * 8)), fx.Int64(0))
    if fx.const_expr(one_in > 1):
        nl = ((b % one_in) == 0).select(nl, fx.Int64(0))
    for j in range_constexpr((kb * 8 + 255) // 256):
        i = fx.Int64(t) + fx.Int64(j * 256)
        if i < nl:
            prefetch(pc + fx.Int64(off) + i * 128)


@_ASTR.transform
def code_prefetch_from(t, recp, endp, kb):
    """Warm L2 with the code from the PC a stage recorded at recp (its entry, written by its first run) for kb KB, one
    128-byte global_prefetch a line, the CTA's threads striding over it; bounded by the recorded end (endp): nothing
    before both are recorded or on an implausible range."""
    st = gload(recp, fx.Int64)
    end = gload(endp, fx.Int64)
    ok = (st > fx.Int64(0)) & (end > st) & (end - st < fx.Int64(512 * 1024))
    nl = ok.select(fx.min((end - st) // 128, fx.Int64(kb * 8)), fx.Int64(0))
    for j in range_constexpr((kb * 8 + 255) // 256):
        i = fx.Int64(t) + fx.Int64(j * 256)
        if i < nl:
            prefetch(st + i * 128)


@_ASTR.transform
def code_end(t, b, endp):
    """Record this kernel's PC near its end for the next run's code_prefetch."""
    if (b == 0) & (t == 0):
        gstore(endp, getpc())


def async_to_lds_b128(gaddr, loff, cpol=0):
    """__builtin_amdgcn_global_load_async_to_lds_b128(g, l, 0, cpol)."""
    intrin(None, "llvm.amdgcn.global.load.async.to.lds.b128", [gptr(gaddr), lptr(loff), fx.Int32(0), fx.Int32(cpol)])


def wait_asynccnt0():
    rocdl.s_wait_asynccnt(0)


def opaque_v(x):
    """asm volatile("" : "+v"(x)) on an i32."""
    return fx.Int32(llvm.inline_asm(i32(), [_v(fx.Int32(x))], "", "=v,0", has_side_effects=True))


def opaque_s(x):
    """asm volatile("" : "+s"(x)) on an i32."""
    return fx.Int32(llvm.inline_asm(i32(), [_v(fx.Int32(x))], "", "=s,0", has_side_effects=True))


# ---------------------------------------------------------------- matrix
def wmma_mx(a, sa, b, sb, c):
    """__builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(0, a, 0, b, 0, c, 0, 0, sa, 0, 0, sb, false, false):
    a, b vector<16xi32> (fp8 e4m3), c vector<8xf32>, sa/sb i32 E8M0 x4."""
    r = rocdl.wmma_scale_f32_16x16x128_f8f6f4(vty(8, T.f32), _v(a), _v(b), _v(c), _v(fx.Int32(sa)), _v(fx.Int32(sb)),
                                              fmtA=0, fmtB=0)
    return fx.Vector(r, (8,), fx.Float32)


def wmma_f4f4(a, sa, b, sb, c):
    """__builtin_amdgcn_wmma_scale_f32_16x16x128_f8f6f4(4, a, 4, b, 0, c, 0, 0, sa, 0, 0, sb): A and B FP4 E2M1
    (8 dwords used of 16), sa / sb i32 E8M0 x4 (one code a 32-wide K block)."""
    r = rocdl.wmma_scale_f32_16x16x128_f8f6f4(vty(8, T.f32), _v(a), _v(b), _v(c), _v(fx.Int32(sa)), _v(fx.Int32(sb)),
                                              fmtA=4, fmtB=4)
    return fx.Vector(r, (8,), fx.Float32)


# ---- MXFP4 (the FP4 index plane / query: aiter _mxfp4_ceil_scale_from_amax + _mxfp4_pack_bits, bit for bit)
FP4_MIN_AMAX = 6.0 * 2.0 ** -126


def mxfp4_code(amax):
    """E8M0 code of a 32-wide group: ceil_pow2(max(amax, 6 * 2^-126) * f32(1 / 6))."""
    r = (fx.max(amax, fx.Float32(FP4_MIN_AMAX)) * fx.Float32(1.0 / 6.0)).bitcast(fx.Int32)
    return (r + fx.Int32(0x7FFFFF)) >> 23


def mxfp4_mul(code):
    """2^(127 - code) (exact): the value a group is multiplied by before E2M1."""
    return ((fx.Int32(254) - code) << 23).bitcast(fx.Float32)


def e2m1(x):
    """E2M1 nibble of x (RNE, saturating at 6), the sign bit always x's (-0 and negatives rounded to 0 give 0x8)."""
    ax = abs(x)
    one, zero = fx.Int32(1), fx.Int32(0)
    n = ((ax > fx.Float32(0.25)).select(one, zero) + (ax >= fx.Float32(0.75)).select(one, zero)
         + (ax > fx.Float32(1.25)).select(one, zero) + (ax >= fx.Float32(1.75)).select(one, zero)
         + (ax > fx.Float32(2.5)).select(one, zero) + (ax >= fx.Float32(3.5)).select(one, zero)
         + (ax > fx.Float32(5.0)).select(one, zero))
    return n | (((x.bitcast(fx.Int32) >> 31) & fx.Int32(1)) << 3)


# ---- FP4 KV (the main pool's compressed rows: fused_compress "planar_fp4" = quantization.fp4_groups(E4M3_SCALE=True),
# read by packed_rows._read_plane): E2M1 values, an E4M3 scale a 16 dims
FP4_KV_MIN_AMAX = 6.0 * 2.0 ** -9   # the scale's floor: 2^-9, E4M3's smallest subnormal


def e4m3_f32(byte):
    """An E4M3 byte (the low 8 bits of an i32) -> its exact f32."""
    return fp8x2_to_f32(fx.Int32(byte) & fx.Int32(255), False)[0]


def fp4kv_scale(amax):
    """(E4M3 byte, its f32) of a 16-dim group's scale: e4m3(max(amax, 6 * 2^-9) * f32(1 / 6)), RNE (the cvt), clamped
    to 448 first (an amax past 2688 saturates)."""
    v = fx.min(fx.max(amax, fx.Float32(FP4_KV_MIN_AMAX)) * fx.Float32(1.0 / 6.0), fx.Float32(448.0))
    byte = cvt_pk_fp8(v) & fx.Int32(255)
    return byte, e4m3_f32(byte)



def e8m0_f32(code):
    """An E8M0 code -> 2^(code - 127) as packed_rows._e8m0 reads it (0: 2^-127, 255: NaN)."""
    c = fx.Int32(code)
    bits = (c == fx.Int32(0)).select(fx.Int32(0x00400000), (c == fx.Int32(255)).select(fx.Int32(0x7FC00000), c << 23))
    return bits.bitcast(fx.Float32)


def fp4x8_f32(word):
    """8 E2M1 nibbles of an i32 (nibble k = element k) -> 8 exact f32: v_cvt_scale_pk8_f32_fp4 unscaled (the E8M0 2^0 in
    every byte of the scale word: lanes 16..31 read another byte than lanes 0..15)."""
    r = rocdl.cvt_scale_pk8_f32_fp4(vty(8, T.f32), _v(fx.Int32(word)), _v(fx.Int32(0x7F7F7F7F)), 0)
    return fx.Vector(r, (8,), fx.Float32)


def fp8x8_f32(words):
    """8 E4M3 bytes (2 i32, byte k = element k) -> 8 exact f32: v_cvt_scale_pk8_f32_fp8 unscaled."""
    r = rocdl.cvt_scale_pk8_f32_fp8(vty(8, T.f32), _v(fx.Vector.from_elements(list(words), fx.Int32)),
                                    _v(fx.Int32(0x7F7F7F7F)), 0)
    return fx.Vector(r, (8,), fx.Float32)


def fp4_lane4(v, mul):
    """4 values (a lane's 4 adjacent dims, already scaled-ready) -> 16 bits: byte 0 = dims 0 (low) / 1, byte 1 = 2 / 3."""
    nb = [e2m1(v[j] * mul) for j in range(4)]
    return nb[0] | (nb[1] << 4) | (nb[2] << 8) | (nb[3] << 12)


def wmma_bf16(a, b, c):
    """__builtin_amdgcn_wmma_f32_16x16x32_bf16(false, a, false, b, 0, c, false, false): a, b vector<16xbf16>."""
    r = rocdl.wmma_f32_16x16x32_bf16_(vty(8, T.f32), _v(a), _v(b), _v(c))
    return fx.Vector(r, (8,), fx.Float32)


def ds_load_tr16(loff):
    """__builtin_amdgcn_ds_load_tr16_b128_v8bf16(lds ptr) -> vector<8xbf16>."""
    r = intrin(vty(8, T.bf16), "llvm.amdgcn.ds.load.tr16.b128.v8bf16", [lptr(loff)])
    return fx.Vector(r, (8,), fx.BFloat16)


def cvt_pk_fp8(a, b=0.0):
    """__builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false) & 0xff -> e4m3 byte in an i32."""
    r = rocdl.cvt_pk_fp8_f32(i32(), _v(fx.Float32(a)), _v(fx.Float32(b)), _v(fx.Int32(0)), False)
    return fx.Int32(r)


def stx_dev(addr, val):
    """Exchange store at device scope (scope:SCOPE_DEV): relaxed agent-scope atomic stores of <= 8 bytes each, so a
    fence-free handoff (every wave s_wait_storecnt 0 + relaxed counter) publishes them (HDEV)."""
    nb = tbytes(_v(val).type)
    if nb == 16:
        v = val.bitcast(fx.Int64)
        gstore(addr, v[0], scope="agent", align=8)
        gstore(addr + fx.Int64(8), v[1], scope="agent", align=8)
    elif nb == 8 and isinstance(val, fx.Vector):
        gstore(addr, val.bitcast(fx.Int64)[0], scope="agent", align=8)
    elif nb == 2 and not isinstance(val, fx.Vector):
        gstore(addr, val.bitcast(fx.Int16), scope="agent", align=2)
    else:
        gstore(addr, val, scope="agent", align=nb)


def sload64(addr):
    """i64 load through the constant address space (addrspace 4) at a wave-uniform address -> s_load_b64 (scalar cache;
    for read-only tables such as pointer tables)."""
    p = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<4>"), _v(fx.Int64(addr))).result
    return fx.Int64(llvm.LoadOp(fx.Int64.ir_type, p, alignment=8).result)


def llvm_wait_loads():
    """s_wait_loadcnt 0 (diagnostic)."""
    llvm.inline_asm(None, [], "s_wait_loadcnt 0x0", "", has_side_effects=True)


def cvt_pk_fp8_w(old, a, b, hi):
    """__builtin_amdgcn_cvt_pk_fp8_f32(a, b, old, hi): e4m3(a), e4m3(b) into the low (hi=False) / high 16 bits of old."""
    r = rocdl.cvt_pk_fp8_f32(i32(), _v(fx.Float32(a)), _v(fx.Float32(b)), _v(fx.Int32(old)), hi)
    return fx.Int32(r)


def vbitcast_i32x4(v):
    """8 x bf16 (16 bytes) -> 4 x i32 vector (llvm.bitcast)."""
    return _wrap(llvm.BitcastOp(vty(4, i32()), _v(v)).result, fx.Int32, 4)


def latomic_add_i32(off, val):
    llvm.AtomicRMWOp(llvm.AtomicBinOp.add, lptr(off), _v(fx.Int32(val)), llvm.AtomicOrdering.monotonic,
                     syncscope="workgroup", alignment=4)


def latomic_add_i32_rtn(off, val):
    """LDS atomic add (workgroup scope), returning the old value."""
    return fx.Int32(llvm.AtomicRMWOp(llvm.AtomicBinOp.add, lptr(off), _v(fx.Int32(val)), llvm.AtomicOrdering.monotonic,
                                     syncscope="workgroup", alignment=4).result)


def lane_gather(v, src_lane):
    """Lane src_lane's value of v (ds_bpermute)."""
    return fx.Int32(rocdl.ds_bpermute(T.i32, _v(fx.Int32(src_lane) * 4), _v(fx.Int32(v))))


def fresh(v):
    """v (per-lane Int32) through an opaque move: computed at its use, not hoisted / CSE'd across stages."""
    return fx.Int32(llvm.inline_asm(i32(), [_v(fx.Int32(v))], "v_mov_b32 $0, $1", "=v,v", has_side_effects=True))


def fp8x2_to_f32(word, hi, signed_zero=False):
    """e4m3 bytes 0,1 (hi=False) or 2,3 (hi=True) of an i32 -> two exact f32 (integer decode: the packed cvt's
    encoding is rejected on gfx1250). signed_zero: 0x80 -> -0 (the cast's value; else +0)."""
    w = fx.Int32(word)
    out = []
    for k in (2, 3) if hi else (0, 1):
        b = (w >> (8 * k)) & 255
        e = (b >> 3) & 15
        m = b & 7
        sg = (b & 128) << 24
        normal = (sg | ((e + 120) << 23) | (m << 20)).bitcast(fx.Float32)
        sub = (m.to(fx.Float32) * fx.Float32(2.0 ** -9))
        if signed_zero:   # (the magnitude's bits with the sign bit: exact, -0 kept)
            sub = (sub.bitcast(fx.Int32) | sg).bitcast(fx.Float32)
        else:
            sub = ((b & 128) != 0).select(fx.Float32(0.0) - sub, sub)
        out.append((e == 0).select(sub, normal))
    return out[0], out[1]


def unlikely(b):
    """llvm.expect(b, false): block placement moves the guarded code out of the hot path (I-cache)."""
    i1 = ir.IntegerType.get_signless(1)
    f = arith.ConstantOp(i1, ir.IntegerAttr.get(i1, 0)).result
    return fx.Boolean(llvm.call_intrinsic(i1, "llvm.expect.i1", [_v(b), f], [], []))


def likely(b):
    """llvm.expect(b, true): the guarded code stays on the fall-through path."""
    i1 = ir.IntegerType.get_signless(1)
    t = arith.ConstantOp(i1, ir.IntegerAttr.get(i1, 1)).result
    return fx.Boolean(llvm.call_intrinsic(i1, "llvm.expect.i1", [_v(b), t], [], []))


# Every bounded poll (cross-rank tag waits, device handoffs) gives up after POLL_TICKS clock ticks (20 s: the first
# launch's rank skew, module load, must not hit it) and the kernel goes on with whatever it read. The failure closure:
# the cross-rank polls (TP1 / TP2 receives, the sampling / Markov exchanges; fail_ctx) also end on the step's STOP word,
# and one that times out writes STOP on every rank, so a lost peer message costs one timeout, not one a poll; the
# in-rank waits keep their single loop (their code size is the step's cost: a STOP check in every one of them cost
# 50-150 us a step) and a timed-out one shows in its launch's GPU time (>= POLL_TICKS). The host fails the run on
# either before the step's outputs are handed out (runner.launch).
POLL_TICKS = 2000000000   # (v2 study) 20 s: the first launch's rank skew (module load) must not time out a poll (a timeout desyncs the TP receive halves for every later step)
# The plain polls (no STOP / diagnostic site) bound their loop by an iteration count, not a clock read: a GET_REALTIME
# message each loop head (and one at each wait's start, queued behind the loads in flight) was a large share of the
# waits' kmcnt stalls (ATT, 12-04). ~0.14 us an iteration => 150e6 ~ 20 s; the back-off loops (>= 15 us a round past
# BACKOFF_ROUNDS) 1.5e6. The polls that carry the STOP check (_stop_due) keep the clock.
POLL_ITERS = 150000000
BACKOFF_POLL_ITERS = 1500000
# A cross-rank poll reads the STOP word only after FAST_TICKS (the normal waits are microseconds: no extra load).
FAST_TICKS = 10000        # 100 us


# The LL flag fan-ins (FFN post F_P / attention post AP: 160 owner flags; router scores: 96 router flags; ~100+
# waiting CTAs each) back off: past BACKOFF_ROUNDS poll rounds (each >= ~1 us: a system-scope load round trip and the
# loop's clock read, so >= ~5 ms; no normal wait comes near it, a whole step is ~4 ms) every round sleeps
# 4 x s_sleep 127 more. Without it, ~120 CTAs re-polling the F_P lines with uncached (system-scope) loads every
# s_sleep(1) starved the one owner still on its way to its put: on g13-10 (gfx1250) its own memory requests did not
# complete until the pollers gave up at POLL_TICKS (20 s), and the step failed (pollhang, 11-16: the flag landed 7.5 us
# after its pollers stopped).
# The loop itself is the original one (its clock read, its order); the back-off is a round counter and a cold branch,
# at these sites only. Cheaper-looking variants cost the step 25-80 us on CT11 t3: a second clock read a round
# (s_sendmsg_rtn GET_REALTIME), a timed pause loop at every poll site (code layout: 56 sites), the loop rewritten to
# reuse its clock value.
BACKOFF_ROUNDS = 5000


import threading as _threading

_FAIL = _threading.local()


def fail_ctx(stop=None, peers=(), gen=None):
    """The traced body's failure closure: stop, a function giving this rank's STOP word's address (i64; the word zeroed
    once, at construction; evaluated only in a slow / timed-out poll: no address held live across the kernel), peers,
    the functions giving every rank's (this one's included), gen, the launch's generation (i32, never 0), the value a timeout writes
    (which step failed). fail_ctx() ends it."""
    _FAIL.c = None if stop is None else (stop, tuple(peers), gen)


def _fail():
    return getattr(_FAIL, "c", None)


# (C2 stopiter, 12-12) the STOP-carrying cross-rank polls count rounds (X1b): the STOP word past FAST_ITERS rounds
# (>= ~100 us: a round is >= ~0.1 us, a system-scope load round trip + s_sleep 0), the bound POLL_ITERS (>= 20 s).
FAST_ITERS = 1000


# (C2b, 12-12) the STOP polls' wall-clock bound, read every 256th round only: _wall_start records the clock at round 256,
# _wall_el the elapsed ticks since then (each 256th round); the loop bound is elapsed < POLL_TICKS (20 s + 256 rounds).
WALL_EVERY = 256


@_ASTR.transform
def _wall_start(ts, n):
    """(C2b) ts = the clock at the first WALL_EVERY-th round (0 before it)."""
    r = ts
    if unlikely(((n & fx.Int64(WALL_EVERY - 1)) == fx.Int64(0)) & (ts == fx.Int64(0))):
        r = clock()
    return r


@_ASTR.transform
def _wall_el(el, n, ts):
    """(C2b) el = clock - ts at every WALL_EVERY-th round (else unchanged)."""
    r = el
    if unlikely((n & fx.Int64(WALL_EVERY - 1)) == fx.Int64(0)):
        r = clock() - ts
    return r


@_ASTR.transform
def _stop_due_n(prev, n):
    """(C2 stopiter) _stop_due by round count n (i64): past FAST_ITERS rounds the STOP word; before it prev (no clock)."""
    fc = _fail()
    r = prev
    if fx.const_expr(fc is not None):
        if unlikely(n > fx.Int64(FAST_ITERS)):
            r = gload(fc[0](), fx.Int32, scope="system")
    return r


@_ASTR.transform
def _stop_due(prev, t0):
    """(one poll loop) past FAST_TICKS: the STOP word (a system-scope load; no fence: the polled tags live in uncached
    peer memory, and an agent-scope acquire every round of every slow poll stalled whole steps for 0.2-1.7 s whenever
    a step's ranks started > 100 us apart); before it, prev (no extra load on the normal path)."""
    fc = _fail()
    r = prev
    if fx.const_expr(fc is not None):
        if unlikely(clock() - t0 > fx.Int64(FAST_TICKS)):   # (c1 code size: off the hot path, never past 100 us in c1 serving)
            r = gload(fc[0](), fx.Int32, scope="system")
    return r


@_ASTR.transform
def _stop_mark(failed):
    """A poll that timed out (failed: this lane's, not because of a STOP it saw): STOP = gen on every rank."""
    fc = _fail()
    if fx.const_expr(fc is not None):
        if unlikely(failed):   # (a timeout: off the hot path)
            for a in fc[1]:
                gstore(a(), fc[2], scope="system")


@_ASTR.transform
def wait_lds_tag(off, tag):
    """Spin (this wave) until the LDS word at off holds tag: a CTA-local signal from one wave that polled a device
    counter for its CTA (one global poller a CTA, not one a wave: many pollers starve the producers' memory requests)."""
    rn = I32(0)
    while (lload(off, fx.Int32, scope="workgroup") != tag) & (rn < I32(1 << 30)):
        s_sleep(1)
        rn = rn + 1


# (ipw8) the instruction-prefetch window of the poll helpers (wait_count / wait_flags): s_prefetch_inst_pc_rel prefetches 4 KB a
# step, so 8 KB = offsets 0 and 4096 after the wait. Every site's farthest prefetched byte must stay inside the loaded code image
# (PT_LOAD vaddr + memsz, 4 KB rounded; a window past it raised GCVM faults at 16 / 24 KB): any change that
# adds wait sites near the tail or widens this must be re-checked for every rank, target and draft.
IPF_WINDOW_KB = 8   # wait_count's window
# (ipw20) wait_flags' window, per kernel part (KB; the kernel body sets IPF_FLAGS_KB at trace time, as it does NB16). Loopback, TS+novopd
# head with the 8 KB window as the base, ab2 palindrome, 4 shifted code layouts: 20 / 24 KB for the target launch (draft 16 KB) is another
# -18 +- 3 us a step; 28 KB gives ~3 of it back and 32 KB more (the lines past the next wait's own prefetch are fetched twice). The
# draft launch's code image is small: its farthest wait_flags site + window must stay inside the loaded image, so it stops at 16 KB.
IPF_FLAGS_KB_TARGET = 20
IPF_FLAGS_KB_DRAFT = 16
IPF_FLAGS_KB = IPF_FLAGS_KB_TARGET


@_ASTR.transform
def wait_count(addr, n, site, acq=True):
    """Spin until the agent-scope int32 counter at addr reaches n (bounded: POLL_TICKS, a timeout counted at site), then
    acquire (acquire_se) for the CTA.
    addr: an address, or a function giving it (evaluated in the loop, as the polls were written before this helper)."""
    for _q_off in range_constexpr(0, IPF_WINDOW_KB * 1024, 4096):   # (Q ipw2) the code after this wait -> I$
        llvm.inline_asm(None, [], f"s_prefetch_inst_pc_rel {_q_off}, null, 31", "", has_side_effects=True)
    t0 = fx.Int64(0)
    while (gload(addr() if callable(addr) else addr, fx.Int32, scope="agent") < n) & (t0 < fx.Int64(POLL_ITERS)):
        t0 = t0 + fx.Int64(1)
        s_sleep(1)
    if fx.const_expr(acq):   # (acq False: the caller's reads past the count are at agent scope themselves)
        acquire_se()   # (GFX12.5) the agent acquire of the count: the CTA's WGP$ drops lines the counted producers may have changed


@_ASTR.transform
def handoff(cnt, t, hdev, n=256, site=None, wait=None):
    """Device-wide handoff of n CTAs on counter cnt (thread t). hdev: the stages' exchange stores are device-scope ->
    every wave waits its stores, no fences; else every wave waits its stores (the agent release: gfx1250 has no MTYPE NC,
    so no global_wb) and t0 acquires for the CTA after the count (acquire_se). wait (optional, a callable returning a
    CTA-uniform bool, evaluated in t0's branch): only the CTAs where it holds wait for the count; the others arrive
    (stores drained, counted) and go on (eks)."""
    if fx.const_expr(hdev):
        wait_storecnt0()
        bar()
        if t == 0:
            atomic_add(cnt, 1)
            if fx.const_expr(wait is None):
                wait_count(cnt, n, 4 if site is None else site)
            else:
                if wait():
                    wait_count(cnt, n, 4 if site is None else site)
        bar()
    else:   # (GFX12.5) release = every wave's s_wait_storecnt 0 (no global_wb); acquire = t0's SE invalidate
        wait_storecnt0()
        bar()
        if t == 0:
            atomic_add(cnt, 1)
            if fx.const_expr(wait is None):
                wait_count(cnt, n, 5 if site is None else site)   # (its acquire inside)
            else:
                if wait():
                    wait_count(cnt, n, 5 if site is None else site)
        bar()


# ==============================================================================================================
I32, I64 = fx.Int32, fx.Int64
ASTRewriter = _ASTR
# (merged from ll.py)
# LL (data + tag) hand-off primitives for the v2 layer (TileRT-style point-to-point dependencies, no counters).
# 
# An LL word is 8 bytes: a 4-byte payload and a 4-byte tag written by ONE device-scope 8-byte store, so a reader that sees
# the tag also sees the payload (no s_wait_storecnt / counter / fence). Two formats, as TileRT's tail kernel:
#   - 32-bit tag (bf16 x2 / f32 / i32 payloads): tag = the site's 32-bit epoch;
#   - FP8 packs: tag = epoch24 | (e8m0 scale << 24), so the block scale arrives with its data.
# Epoch of a site: the step epoch (`tpep`, +1 a step), the layer and a site id -> unique over a step's sites and changes every
# step, so a stale word from an earlier step never matches and the buffers are never zeroed (a 2^32 / 2^24 wrap is far beyond
# any run: 1024 layer-site slots a step).

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.


LL_SCOPE = "system"   # (v3) the LL words' scope: agent-scope writers were not enough across XCDs (rare 20 s stalls; Codex saw the same on gfx950)
SITES = 16            # site ids a layer
LAYER_SLOTS = 64      # layers (target + draft) a step


def epoch32(tep, layer, site):
    """32-bit tag of (step epoch, layer, site)."""
    return (tep * (LAYER_SLOTS * SITES) + layer * SITES + site) | I32(-2147483648)   # bit 31 set: never equals a zeroed word



def _w64(lo, hi):
    return (I64(hi) << I64(32)) | (I64(lo) & I64(0xFFFFFFFF))


def put(addr, payload, tag):
    """One LL word: payload (i32 bits) + tag, a single relaxed device-scope 8-byte store."""
    gstore(addr, _w64(payload, tag), scope=LL_SCOPE, align=8)


def put2(addr, p0, p1, tag):
    """Two LL words (16 B): each half self-tagged, so the halves may land in any order."""
    put(addr, p0, tag)
    put(addr + I64(8), p1, tag)



def peek(addr):
    """(payload, tag) of one LL word, one relaxed device-scope 8-byte load."""
    w = gload(addr, I64, scope=LL_SCOPE, align=8)
    return I32(w), I32(w >> I64(32))


@ASTRewriter.transform
def get(addr, tag, site):
    """Spin until the LL word at addr carries tag (bounded: POLL_TICKS, a timeout counted at site); returns the payload."""
    t0 = I64(0)
    p, g = peek(addr)
    while (g != tag) & (t0 < I64(POLL_ITERS)):
        t0 = t0 + I64(1)
        s_sleep(1)
        p, g = peek(addr)
    return p



@ASTRewriter.transform
def wait_flags(base, n, tag, w, l, site, backoff=False):
    """(v3) Wave 0 waits for the n LL flags base + 8 i (lane l: flags l, l + 32, ..), every lane's peeks issued together
    and re-polled together (one round trip a poll, not one a flag); the caller's barrier follows. backoff: the owners'
    fan-in sites (a cold back-off past BACKOFF_ROUNDS rounds)."""
    for _q_off in range_constexpr(0, IPF_FLAGS_KB * 1024, 4096):   # (Q ipw2) the code after this wait -> I$
        llvm.inline_asm(None, [], f"s_prefetch_inst_pc_rel {_q_off}, null, 31", "", has_side_effects=True)
    if w == 0:
        K = (n + 31) // 32
        ad = [base + I64(fx.min(l + 32 * k, I32(n - 1))) * I64(8) for k in range(K)]
        t0 = I64(0)
        pg = [peek(ad[k]) for k in range(K)]
        bad = I32(0)
        for k in range_constexpr(K):
            bad = bad | (pg[k][1] != tag).select(I32(1), I32(0))
        if fx.const_expr(backoff):
            rn = I32(0)
            while (bad != 0) & (t0 < I64(BACKOFF_POLL_ITERS)):
                t0 = t0 + I64(1)
                s_sleep(1)
                rn = rn + 1
                if unlikely(rn > I32(BACKOFF_ROUNDS)):
                    for _ in range_constexpr(4):
                        s_sleep(127)
                pg = [peek(ad[k]) for k in range(K)]
                bad = I32(0)
                for k in range_constexpr(K):
                    bad = bad | (pg[k][1] != tag).select(I32(1), I32(0))
        else:
            while (bad != 0) & (t0 < I64(POLL_ITERS)):
                t0 = t0 + I64(1)
                s_sleep(1)
                pg = [peek(ad[k]) for k in range(K)]
                bad = I32(0)
                for k in range_constexpr(K):
                    bad = bad | (pg[k][1] != tag).select(I32(1), I32(0))



@ASTRewriter.transform
def wait_tags_r(base, stride, off, n, tag, w, l, site, backoff=False):
    """(a2) wait_flags over tags that sit stride bytes apart (+ off): the q blocks' region tags. (v3) Wave 0 waits for the n LL flags base + 8 i (lane l: flags l, l + 32, ..), every lane's peeks issued together
    and re-polled together (one round trip a poll, not one a flag); the caller's barrier follows. backoff: the owners'
    fan-in sites (a cold back-off past BACKOFF_ROUNDS rounds)."""
    for _q_off in range_constexpr(0, IPF_FLAGS_KB * 1024, 4096):   # (Q ipw2) the code after this wait -> I$
        llvm.inline_asm(None, [], f"s_prefetch_inst_pc_rel {_q_off}, null, 31", "", has_side_effects=True)
    if w == 0:
        K = (n + 31) // 32
        ad = [base + I64(fx.min(l + 32 * k, I32(n - 1))) * I64(stride) + I64(off) for k in range(K)]
        t0 = I64(0)
        pg = [peek(ad[k]) for k in range(K)]
        bad = I32(0)
        for k in range_constexpr(K):
            bad = bad | (pg[k][1] != tag).select(I32(1), I32(0))
        if fx.const_expr(backoff):
            rn = I32(0)
            while (bad != 0) & (t0 < I64(BACKOFF_POLL_ITERS)):
                t0 = t0 + I64(1)
                s_sleep(1)
                rn = rn + 1
                if unlikely(rn > I32(BACKOFF_ROUNDS)):
                    for _ in range_constexpr(4):
                        s_sleep(127)
                pg = [peek(ad[k]) for k in range(K)]
                bad = I32(0)
                for k in range_constexpr(K):
                    bad = bad | (pg[k][1] != tag).select(I32(1), I32(0))
        else:
            while (bad != 0) & (t0 < I64(POLL_ITERS)):
                t0 = t0 + I64(1)
                s_sleep(1)
                pg = [peek(ad[k]) for k in range(K)]
                bad = I32(0)
                for k in range_constexpr(K):
                    bad = bad | (pg[k][1] != tag).select(I32(1), I32(0))






def stx_sys(addr, val):
    """(a2) Exchange store at system scope (the LL words' scope), relaxed atomic stores <= 8 bytes: a region's payload next to its tag."""
    nb = tbytes(_v(val).type)
    if nb == 8 and isinstance(val, fx.Vector):
        gstore(addr, val.bitcast(fx.Int64)[0], scope="system", align=8)
    else:
        gstore(addr, val, scope="system", align=nb)


def gstore_b128_sys(addr, val):
    """(b128) One non-atomic global_store_b128 with scope:SCOPE_SYS (aiter's lamport_store_b128: cpol "" == system on gfx1250;
    inline asm: the LLVM atomic store path splits 16 B into two b64). The two tag words of the 16 B are each checked by the
    reader, so even a torn 16 B is never taken as complete."""
    llvm.inline_asm(None, [_v(fx.Int64(addr)), _v(val)], "global_store_b128 $0, $1, off scope:SCOPE_SYS", "v,v,~{memory}",
                    has_side_effects=True)


def gstore_b128_dev(addr, val):
    """One non-atomic global_store_b128 with scope:SCOPE_DEV on the instruction (inline asm: the LLVM atomic store path
    splits 16 B into two b64); visible to other CUs past the issuer's s_wait_storecnt 0, no fence / global_wb."""
    llvm.inline_asm(None, [_v(fx.Int64(addr)), _v(val)], "global_store_b128 $0, $1, off scope:SCOPE_DEV", "v,v,~{memory}",
                    has_side_effects=True)


# (rot) runtime cluster rotation of the role index: ROT[0] = the kernel's rot argument (set at the start of the traced body), None = identity
ROT = [None]


def rot_bid():
    x = fx.Int32(fx.block_idx.x)
    r = ROT[0]
    if r is None:
        return x
    return ((((x >> 4) + r) & fx.Int32(15)) * fx.Int32(16)) + (x & fx.Int32(15))


@_ASTR.transform
def lite_put(addr):
    """(C2 kt-lite) thread 0 of the CTA stores the low 32 bits of the 100 MHz steady counter at addr."""
    if fx.thread_idx.x == 0:
        gstore(addr, fx.Int32(clock()))
