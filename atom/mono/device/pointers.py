# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Raw pointer access, the counterpart of ``ops``' buffer-resource loads: an
address's LDS (address space 3) or global (1) pointer, LDS loads and stores of
4 to 16 bytes, a lane's global loads of an element, a word or a quad at its
own address and its global store of a 16-bit half or a quad, its async
global copy into LDS (gfx9's and gfx1250's), the LDS transposing read, a
volatile LDS poll of another wave's (tag, value) hand-off, the uniform
invariant and volatile scalar loads, and the pieces such code needs (a vmcnt
wait, the row broadcast of a 64-bit word)."""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels.dpp_utils import update_dpp_i32
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import arith
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ods
from flydsl.expr import rocdl as _rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from atom.mono.device import target
from atom.mono.device.ops import lds_lane_byte, traced

DPP_ROW_NEWBCAST = 0x150  # + n: lane n of each 16-lane row to the row
# the s_waitcnt vmcnt field's largest count (gfx9)
VMCNT_MAX = 63
#: gfx1250's async global copies into LDS (`global_lds_dma`), by the bytes
#: a lane.
_ASYNC_TO_LDS = {
    1: _rocdl_ods.global_load_async_to_lds_b8,
    4: _rocdl_ods.global_load_async_to_lds_b32,
    8: _rocdl_ods.global_load_async_to_lds_b64,
    16: _rocdl_ods.global_load_async_to_lds_b128,
}


def raw(v):
    return (
        v.ir_value() if (not isinstance(v, _ir.Value) and hasattr(v, "ir_value")) else v
    )


def lds_ptr(addr):
    return _llvm.inttoptr(_ir.Type.parse("!llvm.ptr<3>"), raw(fx.Int64(addr)))


def g_ptr(addr):
    return _llvm.inttoptr(_ir.Type.parse("!llvm.ptr<1>"), raw(fx.Int64(addr)))


def g_ld_words(addr, num_words: int, alignment: int):
    """A lane's global load of ``num_words`` i32 words (1 or 4) at its own
    64-bit ``addr``, ``alignment`` the bytes the caller guarantees: a word, or
    a quad of them."""
    if num_words == 1:
        return fx.Int32(_llvm.load(T.i32, g_ptr(addr), alignment=alignment))
    return Vec(_llvm.load(T.vec(num_words, T.i32), g_ptr(addr), alignment=alignment))


def g_ld(addr, dtype, alignment: int):
    """A lane's global load of one ``dtype`` element at its own 64-bit
    ``addr``, ``alignment`` the bytes the caller guarantees."""
    return _llvm.load(dtype, g_ptr(addr), alignment=alignment)


def g_st_i16(addr, word):
    """A lane's global store of the low 16 bits of the i32 ``word`` at its
    own 64-bit ``addr`` (2-byte aligned)."""
    half = arith.trunci(T.i16, raw(fx.Int32(word)))
    _llvm.store(half, g_ptr(addr), alignment=2)


def g_st_words(addr, words):
    """A lane's global store of the i32 ``words`` (a quad) at its own
    64-bit ``addr`` (16-byte aligned): one ``global_store_dwordx4``."""
    _llvm.store(
        raw(Vec.from_elements([fx.Int32(word) for word in words], fx.Int32)),
        g_ptr(addr),
        alignment=16,
    )


def global_lds_dma(addr, lds, size: int, offset: int = 0):
    """An async global load of ``size`` bytes a lane at its own 64-bit
    ``addr`` into LDS (`target.has_global_lds_dma`): lane l lands at
    ``lds`` (a wave uniform LDS pointer) + l ``size`` -- gfx9's
    ``global_load_lds`` (``lds`` its M0), gfx1250's
    ``global_load_async_to_lds_b*`` (each lane's own LDS address). Waited
    for by `ops.lds_dma_landed`, the compiler's wait insertion not tracking
    it. On gfx1250 the instruction's immediate byte offset advances both
    addresses. Other targets take a zero offset here."""
    assert target.has_global_lds_dma(size), (target.arch(), size)
    if target.has_split_counters():
        lane_lds = lds_lane_byte(lds, size)
        _ASYNC_TO_LDS[size](
            g_ptr(addr),
            _llvm.inttoptr(_ir.Type.parse("!llvm.ptr<3>"), raw(lane_lds)),
            offset,
            aux=_ir.IntegerAttr.get(_ir.IntegerType.get_signless(32), 0),
        )
        return
    assert offset == 0, offset
    _rocdl_ods.global_load_async_lds(
        g_ptr(addr),
        fx.to_llvm_ptr(lds),
        size,
        0,
        aux=_ir.IntegerAttr.get(_ir.IntegerType.get_signless(32), 0),
    )


def ld128(addr):
    return Vec(_llvm.load(T.vec(4, T.i32), lds_ptr(addr), alignment=16))


def st128(addr, v):
    _llvm.store(raw(v), lds_ptr(addr), alignment=16)


def st64(addr, v):
    _llvm.store(raw(v), lds_ptr(addr), alignment=8)


def ld64i(addr):
    return fx.Int64(_llvm.load(T.i64, lds_ptr(addr), alignment=8))


def ld_pair(addr):
    """An LDS 8-byte word as its two i32 halves."""
    return Vec(_llvm.load(T.vec(2, T.i32), lds_ptr(addr), alignment=8))


def row_bcast64(pair, n):
    """Lane ``n``'s 64-bit word (``pair``: its i32 halves) of each 16-lane row,
    to every lane of the row (DPP row_newbcast; every lane's source is valid,
    so bound_ctrl leaves no old value to keep)."""
    halves = [
        fx.Int32(update_dpp_i32(pair[i], pair[i], DPP_ROW_NEWBCAST + n, 0xF, 0xF, True))
        for i in range(2)
    ]
    return fx.Int64(_llvm.bitcast(T.i64, raw(Vec.from_elements(halves, fx.Int32))))


def ld_vol_pair(addr):
    """An LDS 8-byte word read every time (another wave's hand-off)."""
    return Vec(
        _llvm.LoadOp(T.vec(2, T.i32), lds_ptr(addr), alignment=8, volatile_=True).result
    )


@traced
def await_pair(addr, want):
    """Spin until every lane's (tag, value) word at ``addr`` carries tag ``want``."""
    v = ld_vol_pair(addr)
    while fx.Int64(_rocdl.ballot(T.i64, fx.Int32(v[0]) != want)) != fx.Int64(0):
        v = ld_vol_pair(addr)
    return v


def tr8(addr):
    """ds_read_b64_tr_b8: a 16-lane group's 8 rows x 16 bytes, lane j column j."""
    return Vec(_rocdl_ods.ds_read_tr8_b64(T.vec(2, T.i32), lds_ptr(addr)).result)


def lds_ld_i32(addr):
    return fx.Int32(_llvm.load(T.i32, lds_ptr(addr), alignment=4))


def lds_st_i32(addr, v):
    _llvm.store(raw(fx.Int32(v)), lds_ptr(addr), alignment=4)


def lds_ld_f32(addr):
    return fx.Float32(_llvm.load(T.f32, lds_ptr(addr), alignment=4))


def lds_st_f32(addr, v):
    _llvm.store(raw(fx.Float32(v)), lds_ptr(addr), alignment=4)


def ld_inv_i32(addr):
    """A uniform, read-only i32 (an ``s_load``)."""
    p = _llvm.inttoptr(_ir.Type.parse("!llvm.ptr<4>"), raw(fx.Int64(addr)))
    return fx.Int32(_llvm.LoadOp(T.i32, p, alignment=4, invariant=True).result)


#: `scalar_load`'s types: each one's LLVM type (its name in `T`, read in the
#: traced kernel's context) and alignment.
_SCALAR_TYPES = {
    fx.Int32: ("i32", 4),
    fx.Int64: ("i64", 8),
    fx.Float32: ("f32", 4),
}


def scalar_load(addr, dtype):
    """A uniform ``dtype`` (``Int32``, ``Int64`` or ``Float32``) at ``addr``
    of memory nothing writes while the kernel runs, by an ``s_load`` issued
    where it is traced (volatile: LLVM neither sinks it to its first use nor
    hoists it to the kernel's entry): counted by lgkmcnt, outside the vector
    loads' in-order vmcnt, and waited for only where it is used."""
    type_name, alignment = _SCALAR_TYPES[dtype]
    p = _llvm.inttoptr(_ir.Type.parse("!llvm.ptr<4>"), raw(fx.Int64(addr)))
    return dtype(
        _llvm.load(getattr(T, type_name), p, alignment=alignment, volatile_=True)
    )


def waitcnt_vm(loads_after, stores_after=0):
    """`ops.vector_memory_landed` as an inline asm with a memory clobber (no
    load or store moves across it): every vector-memory op of this wave
    landed but the last ``loads_after`` loads and ``stores_after`` stores it
    issued; a count past the field's `VMCNT_MAX` waits until that many (the
    counters retire in issue order: a stricter wait, the same ops landed)."""
    if target.has_split_counters():
        loads, stores = min(loads_after, VMCNT_MAX), min(stores_after, VMCNT_MAX)
        wait = f"s_wait_loadcnt {loads}\n\ts_wait_storecnt {stores}"
    else:
        wait = f"s_waitcnt vmcnt({min(loads_after + stores_after, VMCNT_MAX)})"
    _llvm.inline_asm(None, [], wait, "~{memory}", has_side_effects=True)
