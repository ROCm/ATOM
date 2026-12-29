# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The arithmetic of the two Gemma RMSNorms of a TP 1 MiniMax-M3 layer, operation for operation (gfx1250).

A kernel that takes a norm over (``gemma_norm.py``, and with the end of the MoE in front of it ``gather_norm.py`` and
``ep_tail_norm.py``) writes that norm's bytes only where it rounds as the norm does. The order below is the originals'
as they compile, not as their sources read. Both split the 6144 columns of a row in chunks of 16, chunk ``c`` on lane
``c % 32`` of wave ``c // 32``:

* ATOM's Triton kernel ``gemma_rmsnorm_mxfp8`` as a compiled model launches it (fp64 ``eps``, no fp contraction):
  - a chunk: its even and its odd squares each in a pair tree, then the two sums;
  - lane xor 1 (the other half of a 32-wide group), the chunk 4096 columns on, lane xor 16, 8, 4, 2, wave xor 4, 2, 1;
  - ``r = rsqrt(fp64(sum / 6144) + eps)``: ``v_rsq_f64`` and the device library's correction step;
  - the row is ``bf16(fp64(s) * r * fp64(w + 1))``.
* aiter's ``fused_qk_rmsnorm_group_quant`` (fp contraction, division by the reciprocal):
  - a chunk: fma in column order; lane xor 1, 2, 4, 8, 16, wave xor 1, 2, 4, 8;
  - ``r = v_rsq(fma(v_rcp(6144), sum, eps))``;
  - the row is ``bf16((s * r) * (w + 1))``.

Here a row takes eight waves, and a lane three packs of eight columns, ``tid + 256 j``: what a wave loads or stores at
once is 512 bytes in a row. So a chunk is on two neighbouring lanes and a 32-wide group on four, and the sums cross
lanes, and once waves, to keep their order. The kernels share what surrounds the norm too: the weight, the residual
add, and the stores of the MX codes.
"""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels.buffer_ops import buffer_load, buffer_store
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import math as fmath
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from atom.mono.device.ops import traced

from .lanes import (
    BLOCK,
    WAVE,
    _add_bf16x2,
    _bf16x2,
    _bf_hi,
    _bf_lo,
    _fabs,
    _fp4_scale,
    _fp8_scale,
    _group_tops,
    _lds_barrier,
    _pair,
    _scaled,
    _sum_f32x2,
    _top,
)

HIDDEN = 6144
PACKS = HIDDEN // 8 // BLOCK
GROUPS = HIDDEN // 32  # of a row, each with an E8M0 byte
#: fp32 words of LDS a workgroup keeps its partial sums in: the Triton norm's 192 group sums, or aiter's 24.
LDS_WORDS = GROUPS

# The Triton norm's fp64 products, without fp64 (which gfx1250 runs at a small fraction of its fp32 rate). An fp32
# product decides the bf16 unless it lies within 4 ulp of the midpoint of two bf16 (its three roundings are off by at
# most 3); ``(bits + 4) << 16`` is below _NEAR for exactly those, about one value in 7000. A pair of fp32, within 2^-44
# of the fp64 value, decides these unless it lies within _UNSURE of the midpoint, about one value in 2^31; fp64 has the
# rest.
_NEAR = -((0x8000 - 9) << 16)
_UNSURE = 2.0**-40
# 1 / 6144 as an fp32 rounded down and what that lacks: ``fma(x, _PART, x * _REST)`` is the fp32 ``x / 6144`` of every
# ``x`` from 2^-100 up, infinity and NaN too. A smaller sum is nothing next to ``eps``.
_PART, _REST = float.fromhex("0x1.555554p-13"), float.fromhex("0x1.555556p-37")


def _f32(name, *args):
    return fx.Float32(
        _llvm.call_intrinsic(
            T.f32, name, [fx.Float32(a).ir_value() for a in args], [], []
        )
    )


def _f64(name, *args):
    return fx.Float64(
        _llvm.call_intrinsic(
            T.f64, name, [fx.Float64(a).ir_value() for a in args], [], []
        )
    )


def _fma(a, b, c):
    return fx.Float32(fmath.fma(a, b, c))


def _here(v):
    """``v`` through an empty instruction, which keeps what is made of it in this block: hoisted out of the row loop,
    the fp64 weights of the rarest path would hold 48 registers on the common one."""
    return fx.Float32(
        _llvm.inline_asm(T.f32, [v.ir_value()], "", "=v,0", has_side_effects=True)
    )


def _first(v):
    """``v``, which all lanes of the wave hold, in a scalar register: what is made of it takes scalar instructions."""
    return _f32("llvm.amdgcn.readfirstlane.f32", v)


def _xor(v, k):
    return v.shuffle_xor(fx.Int32(k), fx.Int32(WAVE))


def _bit(lane, k):
    return (lane & fx.Int32(k)) != fx.Int32(0)


# ---- the Triton norm's square sum


def triton_groups(s):
    """The square sums of the lane's three groups (each on the group's four lanes)."""
    out = []
    for pack in s:
        p = [v * v for v in pack]
        even = (p[0] + p[2]) + (p[4] + p[6])
        odd = (p[1] + p[3]) + (p[5] + p[7])
        chunk = (even + _xor(even, 1)) + (odd + _xor(odd, 1))
        out.append(chunk + _xor(chunk, 2))
    return out


def triton_slot(lane, wave, j):
    """The LDS word of the lane's ``j``-th group sum: group ``g`` at ``12 (g % 16) + g // 16``."""
    a = (wave & fx.Int32(1)) * fx.Int32(8) + (lane >> fx.Int32(2))
    return a * fx.Int32(12) + (wave >> fx.Int32(1)) + fx.Int32(4 * j)


def triton_first(lane):
    """The first of the four LDS words a lane reads (and, on lanes below 16, of four more 8 words on): groups
    ``lane % 16 + 16 k``, ``k`` 0..3 (and 8..11) or, from lane 16, 4..7."""
    return (lane & fx.Int32(15)) * fx.Int32(12) + (lane >> fx.Int32(4)) * fx.Int32(4)


def triton_total(near, far, lane):
    """The row's square sum of the words ``triton_first`` names: ``near`` the four, ``far`` the four 8 words on. A
    step of the tree leaves pairs of lanes with the same sums, so each lane goes on with half of them.
    """
    low = lane < fx.Int32(16)
    v = [n + low.select(f, fx.Float32(0.0)) for n, f in zip(near, far, strict=True)]
    for k in (8, 4):
        up, half = _bit(lane, k), len(v) // 2
        keep = [up.select(v[half + i], v[i]) for i in range(half)]
        send = [up.select(v[i], v[half + i]) for i in range(half)]
        v = [a + _xor(b, k) for a, b in zip(keep, send, strict=True)]
    out = v[0]
    for k in (2, 1, 16, 8, 4):
        out = out + _xor(out, k)
    return out


# ---- aiter's


def aiter_partial(s, lane):
    """The square sum of the wave's 256 columns of one pack ``j``: of ``j`` 0 on lane 1, 1 on lane 3, 2 on lane 0
    (``aiter_slot``; the lanes ``xor 4, 8, 16`` hold the same)."""
    t = []
    for pack in s:
        # columns 0..7 of a chunk are on the even lane, 8..15 on the odd one, which goes on with its neighbour's sum
        first = pack[0] * pack[0]
        for v in pack[1:]:
            first = _fma(v, v, first)
        chunk = _xor(first, 1)
        for v in pack:
            chunk = _fma(v, v, chunk)
        t.append(chunk + _xor(chunk, 2))
    out = _bit(lane, 1).select(_bit(lane, 2).select(t[1], t[0]), _xor(t[2], 1))
    for k in (4, 8, 16):
        out = out + _xor(out, k)
    return out


def aiter_slot(lane, wave):
    """The LDS word lane 0..3 writes its ``aiter_partial`` to: ``8 j + wave``."""
    j = _bit(lane, 1).select(lane >> fx.Int32(1), fx.Int32(2))
    return j * fx.Int32(8) + wave


def aiter_total(v, lane):
    """The row's square sum; ``v`` the four LDS words from ``4 (lane % 8)`` on, of which there are 24."""
    out = (v[0] + v[1]) + (v[2] + v[3])
    out = ((lane & fx.Int32(7)) < fx.Int32(6)).select(out, fx.Float32(0.0))
    for k in (1, 2, 4):
        out = out + _xor(out, k)
    return out


# ---- the root and the row


def _mean(sq):
    """``sq / 6144``, rounded once."""
    return _fma(sq, fx.Float32(_PART), sq * fx.Float32(_REST))


def split(eps):
    """The fp64 ``eps`` with its two fp32 halves: what ``normed`` takes for the Triton norm."""
    hi = eps.to(fx.Float32)
    return eps, hi, (eps - fx.Float64(hi)).to(fx.Float32)


def root_pair(sq, eps):
    """``1 / sqrt(sq / 6144 + eps)`` as two fp32 whose sum is within 2^-45 of it, the first the nearest fp32: a Newton
    step in pairs behind ``v_rsq_f32``."""
    _, e_hi, e_lo = eps
    mean = _mean(sq)
    v = mean + e_hi
    b = v - mean
    v_lo = ((mean - (v - b)) + (e_hi - b)) + e_lo
    y = _f32("llvm.amdgcn.rsq.f32", v)
    p = y * y
    p_lo = _fma(y, y, -p)
    u = v * p
    u_lo = _fma(v, p, -u) + _fma(v, p_lo, v_lo * p)
    e = (fx.Float32(1.0) - u) - u_lo
    step = y * (e * _fma(e, fx.Float32(0.375), fx.Float32(0.5)))
    hi = y + step
    ok = y > fx.Float32(0.0)  # not of an infinite sum, whose root is 0
    return ok.select(hi, y), ok.select(step - (hi - y), fx.Float32(0.0))


def root_fp64(sq, eps):
    """The Triton norm's reciprocal root of the square sum ``sq``, instruction for instruction."""
    v = fx.Float64(_mean(sq)) + eps
    y = _f64("llvm.amdgcn.rsq.f64", v)
    e = _f64("llvm.fma.f64", y * (-v), y, fx.Float64(1.0))
    r = _f64(
        "llvm.fma.f64",
        y * e,
        _f64("llvm.fma.f64", e, fx.Float64(0.375), fx.Float64(0.5)),
        y,
    )
    finite = (y > fx.Float64(0.0)) & (y < fx.Float64(float("inf")))
    return fx.Float64(finite.select(r, y))


def root_fp32(sq, eps, columns):
    """aiter's reciprocal root of the square sum ``sq``. ``columns`` is the fp32 6144 of a kernel argument: the
    compiler folds the ``v_rcp`` of a constant to the nearest fp32, which the instruction's need not be.
    """
    return _f32(
        "llvm.amdgcn.rsq.f32", _fma(_f32("llvm.amdgcn.rcp.f32", columns), sq, eps)
    )


def _pack(lo, hi):
    """Two bf16 in the upper halves of ``lo`` and ``hi``, as one dword."""
    return ((lo >> fx.Int32(16)) & fx.Int32(0xFFFF)) | (hi & fx.Int32(-65536))


def _up(kept, d, q):
    """bf16 bits ``kept`` (a truncation, in the upper half) or the next ones out: ``d`` is the value less the midpoint
    between them, ``q`` has its sign. A tie goes to even."""
    zero = type(d)(0.0)
    tie = (d == zero) & ((kept & fx.Int32(0x10000)) != fx.Int32(0))
    out = (d * q > zero) | tie
    return kept + out.select(fx.Int32(0x10000), fx.Int32(0))


def _half(q):
    """``q``'s truncation to bf16 (its bits), and the midpoint above it."""
    kept = q.bitcast(fx.Int32) & fx.Int32(-65536)
    return kept, (kept | fx.Int32(0x8000)).bitcast(fx.Float32)


def _bf16_pair(s, gain, r, r_lo):
    """``bf16(s * (r + r_lo) * gain)`` in the upper half of an i32, from the product as a pair of fp32; and whether the
    pair does not decide it."""
    p = s * r
    p_lo = _fma(s, r, -p) + s * r_lo
    q = p * gain
    q_lo = _fma(p, gain, -q) + p_lo * gain
    kept, mid = _half(q)
    d = (q - mid) + q_lo
    size = _fabs(q)
    sure = (_fabs(d) > size * fx.Float32(_UNSURE)) & (size > fx.Float32(2.0**-80))
    return _up(kept, d, q), ~sure


def _bf16_fp64(s, gain, r, q):
    """``bf16(fp64(s) * r * fp64(gain))`` in the upper half of an i32; ``q``: the product in fp32."""
    kept, mid = _half(q)
    exact = (fx.Float64(s) * r) * fx.Float64(gain)
    return _up(kept, exact - fx.Float64(mid), fx.Float64(q))


@traced  # its ``if`` lowers to scf.if as in a kernel body
def _where(rare, common, value):
    out = common
    if rare:
        out = value()
    return out


def _row(words, values):
    """Eight bf16 (four dwords) and, as a fifth, the largest magnitude of ``values``: their fp32, rounded or not."""
    top = _top(values).bitcast(fx.Int32)
    return Vec.from_elements([*(fx.Int32(words[c]) for c in range(4)), top], fx.Int32)


def scaled_fp64(s, gain, r, r_lo, root):
    """``bf16(fp64(s) * R * fp64(gain))`` of the eight columns ``s``: ``_row``. ``r + r_lo`` is ``root_pair``;
    ``root()`` makes the fp64 ``R``."""
    q = [(a * r) * g for a, g in zip(s, gain, strict=True)]
    near = [(v.bitcast(fx.Int32) + fx.Int32(4)) << fx.Int32(16) for v in q]
    lowest = near[0]
    for n in near[1:]:
        lowest = (n < lowest).select(n, lowest)
    common = _row(_round(q), q)

    def dwords(b):
        words = [_pack(b[2 * c], b[2 * c + 1]) for c in range(4)]
        return _row(words, [_bf_hi(v) for v in b])

    def by_pair():
        b, unsure = [], fx.Int32(0)
        for i in range(8):
            bits, open_ = _bf16_pair(s[i], gain[i], r, r_lo)
            here = near[i] < fx.Int32(_NEAR)
            word = fx.Int32(common[i // 2])
            word = word if i % 2 else word << fx.Int32(16)
            b.append(here.select(bits, word))
            unsure = unsure | (here & open_).select(fx.Int32(1), fx.Int32(0))

        def by_fp64():
            exact = root()
            return dwords(
                [_bf16_fp64(s[i], _here(gain[i]), exact, q[i]) for i in range(8)]
            )

        return _where(unsure != fx.Int32(0), dwords(b), by_fp64)

    return _where(lowest < fx.Int32(_NEAR), common, by_pair)


def _round(q):
    """The bf16 of eight fp32, nearest even: four dwords."""
    return [_bf16x2(_pair(q[2 * c], q[2 * c + 1])) for c in range(4)]


def scaled_fp32(s, gain, r):
    """``bf16((s * r) * gain)`` of the eight columns ``s``: ``_row``."""
    q = [(a * r) * g for a, g in zip(s, gain, strict=True)]
    return _row(_round(q), q)


@traced  # its ``if`` over the lane lowers to scf.if as in a kernel body
def normed(s, gain, lane, wave, lds, *, aiter, eps, columns=None, before=None):
    """The normalised bf16 of the lane's packs, each a ``_row``. ``s``: their fp32 sums ``x + residual``, ``gain``: their
    ``w + 1``. aiter's norm (``eps`` fp32, ``columns`` as of ``root_fp32``) or the Triton one (``eps`` of ``split``).
    ``lds``: the workgroup's ``LDS_WORDS`` fp32, free again when it returns. ``before`` runs between its two barriers:
    what every wave put into LDS behind the last call is there, and none has begun to put anything behind this one.
    """
    out = []
    if const_expr(aiter):
        part = aiter_partial(s, lane)
        if lane < 4:
            fx.ptr_store(part, lds + aiter_slot(lane, wave))
        _lds_barrier()
        if const_expr(before is not None):
            before()
        at = (lane & fx.Int32(7)) * fx.Int32(4)
        at = (at < fx.Int32(24)).select(at, fx.Int32(0))
        words = [fx.Float32(lds[at + fx.Int32(i)]) for i in range_constexpr(4)]
        sq = _first(aiter_total(words, lane))
        _lds_barrier()  # every wave has read the sums before the next row writes them
        root = root_fp32(sq, eps, columns)
        for j in range_constexpr(PACKS):
            out.append(scaled_fp32(s[j], gain[j], root))
    else:
        group = triton_groups(s)
        if (lane & fx.Int32(3)) == fx.Int32(0):
            for j in range_constexpr(PACKS):
                fx.ptr_store(group[j], lds + triton_slot(lane, wave, j))
        _lds_barrier()
        if const_expr(before is not None):
            before()
        at = triton_first(lane)
        near = [fx.Float32(lds[at + fx.Int32(i)]) for i in range_constexpr(4)]
        far = (lane < fx.Int32(16)).select(at + fx.Int32(8), fx.Int32(8))
        far = [fx.Float32(lds[far + fx.Int32(i)]) for i in range_constexpr(4)]
        sq = _first(triton_total(near, far, lane))
        _lds_barrier()
        r, r_lo = root_pair(sq, eps)

        def root():
            return root_fp64(sq, eps[0])

        for j in range_constexpr(PACKS):
            out.append(scaled_fp64(s[j], gain[j], r, r_lo, root))
    return out


# ---- what surrounds it, a lane's packs ``tid + 256 j`` of a row at a time


def place(tid):
    """Where lane ``tid`` works in a row: (lane, wave, packs). A 32-wide MX group is four neighbouring lanes."""
    packs = [tid + fx.Int32(j * BLOCK) for j in range(PACKS)]
    return tid % fx.Int32(WAVE), tid // fx.Int32(WAVE), packs


def _shared(ptr, ty, size):
    """An LDS pointer as one to ``ty``, of ``size`` bytes."""
    to = fx.PointerType.get(
        elem_ty=ty.ir_type, address_space=fx.AddressSpace.Shared, alignment=size
    )
    return fx.recast_iter(to, ptr)


def words(formats=0):
    """The ``lds`` of ``normed``. ``formats``: in how many MX formats ``store_mx`` leaves a row's scales in it, behind
    the sums, ``GROUPS`` bytes each and a word nobody reads."""
    size = LDS_WORDS * 4 + formats * (GROUPS + 4)
    return _shared(fx.SharedAllocator(static=True).allocate(size)._ptr, fx.Float32, 4)


def gains(rs_w, packs):
    """``w + 1`` of the lane's columns, eight a pack."""
    out = []
    for p in packs:
        w = Vec(buffer_load(rs_w, p * fx.Int32(4), vec_width=4, dtype=T.i32))
        g = []
        for c in range(4):
            g += [_bf_lo(fx.Int32(w[c])), _bf_hi(fx.Int32(w[c]))]
        out.append([v + fx.Float32(1.0) for v in g])
    return out


def load_row(rs, at, packs):
    """The lane's packs (four dwords each) of the row ``at`` bytes into a buffer."""
    return [
        Vec(
            buffer_load(rs, p * fx.Int32(4), vec_width=4, dtype=T.i32, soffset_bytes=at)
        )
        for p in packs
    ]


def store_pack(rs, at, pack, words):
    buffer_store(words.ir_value(), rs, pack * fx.Int32(4), soffset_bytes=at)


def add_residual(x, r):
    """``fp32(x) + fp32(r)`` of eight bf16 (four dwords each): the eight sums, and their bf16 (four dwords)."""
    s, out = [], []
    for c in range(4):
        a, b = fx.Int32(x[c]), fx.Int32(r[c])
        s += _sum_f32x2(a, b)
        out.append(_add_bf16x2(a, b))
    return s, Vec.from_elements(out, fx.Int32)


def store_mx(rs_data, rs_scale, t, tid, rows, tops, to, lds=None, place=0):
    """Row ``t``, the lane's packs of it ``normed``'s ``rows``, as group-32 MX codes (``to``: "fp8", "fp4") with their
    E8M0 scales. ``tops``: ``group_tops``. A lane has its three groups' scales and stores one: lane ``j`` of the four
    lanes of a group that of pack ``j``. With ``lds`` they stay there, the ``place``-th format, until ``store_scales``.
    """
    fp8 = to == "fp8"
    width = 8 if fp8 else 4  # bytes a pack
    scales = [(_fp8_scale if fp8 else _fp4_scale)(top) for top in tops]
    for j in range(PACKS):
        buffer_store(
            _scaled([fx.Int32(rows[j][c]) for c in range(4)], scales[j], to).ir_value(),
            rs_data,
            (tid + fx.Int32(j * BLOCK)) * fx.Int32(width),
            soffset_bytes=t * fx.Int32(HIDDEN // 8 * width),
            offset_is_bytes=True,
        )
    j = tid & fx.Int32(3)
    mine = (j == fx.Int32(1)).select(scales[1], scales[0])
    mine = (j == fx.Int32(2)).select(scales[2], mine)
    mine = (mine >> fx.Int32(23)).to(fx.Int8)
    at = (tid >> fx.Int32(2)) + j * fx.Int32(BLOCK // 4)
    if lds is not None:
        at = (j < fx.Int32(PACKS)).select(at, fx.Int32(GROUPS))
        at = at + fx.Int32(LDS_WORDS * 4 + place * (GROUPS + 4))
        fx.ptr_store(mine, _shared(lds, fx.Int8, 1) + at)
        return
    buffer_store(
        mine.ir_value(),
        rs_scale,
        (j < fx.Int32(PACKS)).select(at, fx.Int32(0x7FFFFFFF)),
        soffset_bytes=t * fx.Int32(GROUPS),
        offset_is_bytes=True,
    )


@traced  # its ``if`` over the lane lowers to scf.if as in a kernel body
def store_scales(formats, lds, t, lane, wave):
    """The scales ``store_mx`` left in LDS for row ``t``, in one store by one wave: from the eight waves they would be
    24 stores of 8 bytes, each as dear to memory as one of 256. ``formats``: each format's buffer. Nothing for ``t``
    below 0."""
    if (wave == fx.Int32(0)) & (lane < fx.Int32(GROUPS // 16)) & (t >= fx.Int32(0)):
        for place in range_constexpr(len(formats)):
            at = lane * fx.Int32(4) + fx.Int32(LDS_WORDS + place * (GROUPS // 4 + 1))
            v = [fx.Float32(lds[at + fx.Int32(i)]) for i in range(4)]
            buffer_store(
                Vec.from_elements(v, fx.Float32).ir_value(),
                formats[place],
                lane * fx.Int32(16),
                soffset_bytes=t * fx.Int32(GROUPS),
                offset_is_bytes=True,
            )


def group_tops(rows, high):
    """The largest magnitude of each pack's MX group, from ``normed``'s ``rows``; ``high``: ``_high_mask``."""
    return _group_tops([fx.Int32(r[4]).bitcast(fx.Float32) for r in rows], high)
