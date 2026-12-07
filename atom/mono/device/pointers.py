# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Raw pointer access, the counterpart of ``ops``' buffer-resource loads: an
address's LDS (address space 3) or global (1) pointer, LDS loads and stores of
4 to 16 bytes, the LDS transposing read, a volatile LDS poll of another wave's
(tag, value) hand-off, the uniform invariant scalar load, and the pieces such
code needs (a vmcnt wait, the row broadcast of a 64-bit word, the saturating
u16-pair difference)."""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels.dpp_utils import update_dpp_i32
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ods
from flydsl.expr import rocdl as _rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from atom.mono.device.ops import traced

DPP_ROW_NEWBCAST = 0x150  # + n: lane n of each 16-lane row to the row


def raw(v):
    return (
        v.ir_value() if (not isinstance(v, _ir.Value) and hasattr(v, "ir_value")) else v
    )


def lds_ptr(addr):
    return _llvm.inttoptr(_ir.Type.parse("!llvm.ptr<3>"), raw(fx.Int64(addr)))


def g_ptr(addr):
    return _llvm.inttoptr(_ir.Type.parse("!llvm.ptr<1>"), raw(fx.Int64(addr)))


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


def waitcnt_vm(n):
    _llvm.inline_asm(
        None, [], f"s_waitcnt vmcnt({n})", "~{memory}", has_side_effects=True
    )


def sub_sat_u16x2(a, b):
    """Each 16-bit half of word ``a`` minus that of ``b``, saturated at 0
    (``v_pk_sub_u16`` clamp)."""
    v2 = T.vec(2, T.i16)
    d = _llvm.USubSat(
        _llvm.bitcast(v2, raw(fx.Int32(a))), _llvm.bitcast(v2, raw(fx.Int32(b)))
    ).result
    return fx.Int32(_llvm.bitcast(T.i32, d))
