# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""MiniMax-M3's q / k / index norm + RoPE + NVFP4 K / V / index-key insert at any step size (gfx1250; host side:
``../qk_norm_insert.py``).

The bytes of aiter's ``fused_qknorm_idxrqknorm`` in its NVFP4 row layout. That kernel gives a wave one (token, head)
row and a lane 8 bytes of it. Here a workgroup is one wave, which holds eight heads at once: eight q heads of a token,
or one of the other heads (k, v, index q, index k) of eight tokens in a row, whose cache rows mostly lie in a row too.
No wave reads another's data.

A head is on four lanes, and lane ``c`` of them has its pieces ``c``, ``c + 4``, ``c + 8`` and ``c + 12`` of eight
elements: the two halves of the rotary dim, and the first two steps of the square sum, are on one lane. Memory wants it
otherwise: a store of 256 bytes in a row costs no more than one of 64. So a wave loads whole lines and stores whole
heads, and its lanes trade pieces in between (``_trade``, ``_whole_heads``, ``_in_order``).

Per 128-wide head ``x``:

* the squares are summed in the order of the 32-lane kernel: four elements in sequence, then its lane butterfly
  16, 8, 4, 2, 1. Half a piece is a lane of that kernel's, so 16 and 8 are pieces of a lane here, 4 and 2 its
  neighbours xor 2 and xor 1, and 1 the two halves of a piece;
* ``r = v_rsq(fma(sum, 1 / 128, eps))``, ``y = (x * r) * (1 + w)``; NeoX RoPE on the first ``rot`` elements,
  ``fma(y, cos, -+ partner * sin)``; rounded to bf16;
* q goes out as bf16, index q as bf16 or E4M3 (saturating); K, V (the raw row) and the index key as NVFP4 rows: a scale
  ``e4m3(min(amax / 6, 448))`` per 16 elements and E2M1 codes of ``x * (1 / scale)``, whose sign is that of ``x``
  (K, V) or of the scaled value (index key). A group with a NaN gets the scale NaN.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels.buffer_ops import (
    buffer_load,
    buffer_store,
    create_buffer_resource_from_addr,
)

try:
    from aiter.ops.flydsl.kernels.mxfp8_qkv_rope_nvfp4_gfx1250 import _gptr, _rsq
except ImportError:  # not in this aiter; an extension provides it (take_aiter below)
    pass
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from atom.model_ops import ext_kernels

from .lanes import WAVE, _f2bf2, _fp8x4, _high_mask, _pair, _top

# names an extension's aiter modules provide (ext_kernels.take_aiter)
ext_kernels.take_aiter(
    globals(),
    "ops.flydsl.kernels.mxfp8_qkv_rope_nvfp4_gfx1250",
    "_gptr",
    "_rsq",
)

HEAD = 128  # head dim
UNIT = 8  # heads a wave holds at once
LANES = WAVE // UNIT  # a head is on
PIECES = HEAD // 8 // LANES  # of eight elements, a lane has of its head
#: Waves of a launch at most, for the q heads and for the others: what an MI455X holds at once, and shared so that both
#: end together. 16384 tokens of the TP 1 row take 54 us; with 1664 for the others 57, with 7168 for the q heads 58.
MAX_WAVES = (5120, 3328)
_HEAD_BYTES = 2 * HEAD  # of a bf16 head row
_HEAD_DW = HEAD // 2


def _result(op):
    """The value of an operation whose binding gives the op or its result."""
    return getattr(op, "result", op)


def _xor(v, k):
    return v.shuffle_xor(fx.Int32(k), fx.Int32(WAVE))


def _packed(x):
    """The lane's pieces, four dwords each, as one vector."""
    return Vec.from_elements([w for piece in x for w in piece], fx.Int32)


def _pieces(x):
    return [[fx.Int32(x[4 * j + i]) for i in range(4)] for j in range(PIECES)]


# ---- pieces between lanes: a piece is four dwords (two of E4M3)


def _trade(a, b):
    """Two pieces after lanes 16 to 31 of ``a`` and 0 to 15 of ``b`` changed places (``v_permlane16_swap_b32``)."""
    pair = ir.Type.parse("!llvm.struct<(i32, i32)>")
    new = [], []
    for x, y in zip(a, b, strict=True):
        r = _result(
            fx.rocdl.permlane16_swap(pair, x.ir_value(), y.ir_value(), False, False)
        )
        for k in (0, 1):
            new[k].append(fx.Int32(_result(_llvm.extractvalue(T.i32, r, [k]))))
    return new


def _whole_heads(x, even):
    """The lane's four pieces of its head ``h`` traded for pieces of heads ``h & 2``, that + 4, + 1 and + 5: on lanes of
    an ``even`` head piece ``c + 4 (h // 4)`` of each, on the others the one eight on. So the wave has two whole heads
    in every place."""
    x = [*_trade(x[0], x[1]), *_trade(x[2], x[3])]
    out = [[], [], [], []]
    for j in (0, 1):
        for low, high in zip(x[j], x[j + 2], strict=True):
            there = _xor(even.select(high, low), LANES)
            out[j].append(even.select(low, there))
            out[j + 2].append(even.select(there, high))
    return out


def _in_order(x, c):
    """The lane's dwords ``c + 4 p`` of its head's sixteen traded for ``4 c + p``."""
    x = list(x)
    for k in (1, 2):
        up = (c & fx.Int32(k)) != fx.Int32(0)
        for p in [p for p in range(LANES) if not p & k]:
            there = _xor(up.select(x[p], x[p + k]), k)
            x[p], x[p + k] = up.select(there, x[p]), up.select(x[p + k], there)
    return x


# ---- the arithmetic, on a piece as the pairs of fp32 its two sums take: ``(x[i], x[i + 4])``


def _split(words, high):
    """A piece's eight bf16 (four dwords) as fp32 pairs."""
    lo = [(w << fx.Int32(16)).bitcast(fx.Float32) for w in words]
    hi = [(w & high).bitcast(fx.Float32) for w in words]
    return [_pair(h[c], h[c + 2]) for c in (0, 1) for h in (lo, hi)]


def _joined(x):
    """The pairs rounded to bf16: four dwords."""
    return [fx.Int32(_f2bf2(x[c][k], x[c + 1][k])) for k in (0, 1) for c in (0, 2)]


def _normed(x, gain, eps):
    """``(x * r) * gain`` of the lane's pieces, ``r`` the reciprocal root of its head's mean square."""
    s = []
    for piece in x:
        q = piece[0] * piece[0]
        for v in piece[1:]:
            q = fx.math.fma(v, v, q)
        s.append(q)
    q = (s[0] + s[2]) + (s[1] + s[3])
    for k in (2, 1):
        q = q + _pair(_xor(q[0], k), _xor(q[1], k))
    r = _rsq(fx.math.fma(q[0] + q[1], fx.Float32(1.0 / HEAD), eps))
    r = _pair(r, r)
    return [[(v * r) * g for v, g in zip(p, by)] for p, by in zip(x, gain)]


def _rotated(y, half, first, cos, sin):
    """NeoX RoPE of the lane's pieces; ``half`` pieces are half the rotary dim. ``cos``, ``sin``: a piece for each two
    that turn together. Where these are on two lanes, ``first`` is the one with the first half's.
    """

    def turn(a, b, c, s):
        return [fx.math.fma(u, k, v * w) for u, v, k, w in zip(a, b, c, s)]

    y = list(y)
    if half < LANES:
        there = [_pair(_xor(v[0], half), _xor(v[1], half)) for v in y[0]]
        signed = [_pair(*(first.select(-s[i], s[i]) for i in (0, 1))) for s in sin[0]]
        y[0] = turn(y[0], there, cos[0], signed)
        return y
    for j in range(half // LANES):
        k = j + half // LANES
        a, b = y[j], y[k]
        y[j] = turn(a, b, cos[j], [-s for s in sin[j]])
        y[k] = turn(b, a, cos[j], sin[j])
    return y


def _e4m3(words, high):
    """A piece's bf16 as E4M3, saturating: two dwords."""
    x = _split(words, high)
    x = [x[i][k] for k in (0, 1) for i in range(4)]
    return [_fp8x4(x[k : k + 4], fx.Float32(1.0)) for k in (0, 4)]


def _nvfp4(x, unscaled):
    """The lane's pieces as E2M1 codes, a dword each, element 0 in the lowest nibble, and the E4M3 scales of their
    groups (a piece of lane ``c`` and one of ``c ^ 1``), a byte each. The conversions round to nearest even; the one to
    E2M1 saturates at 6. ``unscaled``: the factor in a group whose scale is 0."""
    one = fx.Float32(1.0)
    tops = []
    for piece in x:
        top = _top([v[k] for v in piece for k in (0, 1)])
        top = top.maximumf(_xor(top, 1))
        # times fp32(1 / 6): for every bf16 the E4M3 of the quotient
        tops.append((top * fx.Float32(1.0 / 6.0)).minimumf(fx.Float32(448.0)))
    scales = fx.Int32(0)
    for j in (0, 1):
        a, b = (v.ir_value() for v in tops[2 * j : 2 * j + 2])
        scales = fx.Int32(fx.rocdl.cvt_pk_fp8_f32(T.i32, a, b, scales.ir_value(), j))
    codes = []
    for j, piece in enumerate(x):
        scale = fx.Float32(_result(fx.rocdl.cvt_f32_fp8(T.f32, scales.ir_value(), j)))
        # v_rcp_f32 and a Newton step: for every E4M3 the fp32 nearest to 1 / scale
        inv = fx.Float32(
            _llvm.call_intrinsic(
                T.f32, "llvm.amdgcn.rcp.f32", [scale.ir_value()], [], []
            )
        )
        inv = fx.math.fma(fx.math.fma(-scale, inv, one), inv, inv)
        inv = (scale > fx.Float32(0.0)).select(inv, unscaled)
        # + 0: a zero has no sign in the codes
        zero = Vec.filled(2, 0.0, fx.Float32)
        y = [fx.math.fma(v, _pair(inv, inv), zero) for v in piece]
        y = Vec.from_elements([y[i][k] for k in (0, 1) for i in range(4)], fx.Float32)
        r = fx.rocdl.cvt_scalef32_pk8_fp4_f32(T.i32, fx.as_ir_value(y), one.ir_value())
        codes.append(fx.Int32(_result(r)))
    return codes, scales


def check_heads(nq: int, nkv: int, niq: int, rot: int) -> str | None:
    """Why the kernel cannot be built for these heads, or None."""
    if nq % UNIT or not nq:
        return f"{nq} q heads are not a multiple of {UNIT}"
    if rot not in (32, 64, 128):
        return f"rotary dim {rot}"
    return None


def blocks(n: int, nq: int, nkv: int, niq: int) -> tuple[int, int]:
    """What a launch for ``n`` tokens works on at once: tokens, for their q heads, and blocks of ``UNIT`` tokens, for
    their other heads."""
    q, other = MAX_WAVES[0] // (nq // UNIT), MAX_WAVES[1] // (2 * nkv + niq + 1)
    return min(n, q), min(-(-n // UNIT), other)


def make_qk_norm_insert(*, nq: int, nkv: int, niq: int, rot: int, iq_fp8: bool):
    """Build the launch for ``nq`` q, ``nkv`` k and v and ``niq`` index-q heads of 128 and a rotary dim ``rot``;
    ``iq_fp8``: index q as E4M3, else bf16. Returns a ``flyc.jit`` ``run``. A step holds fewer than 2 GiB of packed
    qkv (the host checks)."""
    why = check_heads(nq, nkv, niq, rot)
    if why is not None:
        raise ValueError(why)
    n_other = 2 * nkv + niq + 1  # heads past the q heads
    row_bytes = (nq + n_other) * _HEAD_BYTES
    q_units = nq // UNIT
    half = rot // 16  # pieces of half the rotary dim
    turns = max(1, half // LANES)  # pairs of pieces a lane turns
    iq_bytes = HEAD if iq_fp8 else _HEAD_BYTES  # an index-q head row
    kname = f"qk_norm_rope_nvfp4_insert_q{nq}_kv{nkv}_iq{niq}_rot{rot}{'_iqfp8' if iq_fp8 else ''}"

    @flyc.kernel(name=kname, known_block_size=[WAVE, 1, 1])
    def qk_norm_insert(
        addr_qkv: fx.Int64,
        addr_q: fx.Int64,
        addr_iq: fx.Int64,
        addr_pos: fx.Int64,
        addr_cos_sin: fx.Int64,
        addr_qw: fx.Int64,
        addr_kw: fx.Int64,
        addr_iqw: fx.Int64,
        addr_ikw: fx.Int64,
        addr_slot: fx.Int64,
        addr_islot: fx.Int64,
        addr_k: fx.Int64,
        addr_ks: fx.Int64,
        addr_v: fx.Int64,
        addr_vs: fx.Int64,
        addr_ik: fx.Int64,
        addr_iks: fx.Int64,
        k_page: fx.Int64,
        k_head: fx.Int64,
        v_page: fx.Int64,
        v_head: fx.Int64,
        s_page: fx.Int64,
        s_head: fx.Int64,
        ik_page: fx.Int64,
        iks_page: fx.Int64,
        cos_sin_bytes: fx.Int64,
        n_rows: fx.Int32,
        q_blocks: fx.Int32,
        o_blocks: fx.Int32,
        f32_eps: fx.Float32,
    ):
        lane, bid = fx.Int32(fx.thread_idx.x), fx.Int32(fx.block_idx.x)
        c, h = lane % fx.Int32(LANES), lane // fx.Int32(LANES)  # its head of the wave's
        n64 = fx.Int64(n_rows)
        rs_qkv = create_buffer_resource_from_addr(
            addr_qkv, num_records_bytes=n64 * fx.Int64(row_bytes)
        )
        rs_cs = create_buffer_resource_from_addr(
            addr_cos_sin, num_records_bytes=cos_sin_bytes
        )
        # int64 tables, read by their low dwords
        rs_pos = create_buffer_resource_from_addr(
            addr_pos, num_records_bytes=n64 * fx.Int64(8)
        )
        high = _high_mask()
        first = c < fx.Int32(half)
        even = (h & fx.Int32(1)) == fx.Int32(0)
        line_piece = c + (h // fx.Int32(4)) * fx.Int32(LANES)

        def load(rs, dw, at=None):
            v = Vec(buffer_load(rs, dw, vec_width=4, dtype=T.i32, soffset_bytes=at))
            return [fx.Int32(v[i]) for i in range(4)]

        def load_heads(stride, dw, at=None):
            """The lane's pieces of its head, of eight heads ``stride`` dwords apart from dword ``dw``, byte ``at`` on.
            What one load of the wave covers is half a head, a line, of four of them."""
            dw = dw + (h & fx.Int32(3)) * fx.Int32(stride) + line_piece * fx.Int32(4)
            x = []
            for j in range_constexpr(PIECES):
                off = (j % 2) * 4 * stride + (j // 2) * (HEAD // 4)
                x.append(load(rs_qkv, dw + fx.Int32(off), at))
            return _packed([*_trade(x[0], x[1]), *_trade(x[2], x[3])])

        def store_heads(rs, x, stride, off, at=None):
            """The reverse, two whole heads a store: bf16 or E4M3, ``stride`` and ``off`` in bytes."""
            width = 4 * len(x[0])  # bytes a piece
            x = _whole_heads(x, even)
            piece = line_piece + even.select(fx.Int32(0), fx.Int32(8))
            off = off + (h & fx.Int32(2)) * fx.Int32(stride) + piece * fx.Int32(width)
            for j in range_constexpr(PIECES):
                buffer_store(
                    Vec.from_elements(x[j], fx.Int32).ir_value(),
                    rs,
                    off + fx.Int32(((j % 2) * 4 + j // 2) * stride),
                    soffset_bytes=at,
                    offset_is_bytes=True,
                )

        def halves(row):
            return [_split(p, high) for p in _pieces(row)]

        def angles(dw, at=None):
            """cos and sin of the position whose row of the table starts at dword ``dw``, byte ``at``."""
            dw = dw + (c % fx.Int32(half)) * fx.Int32(4)
            out = []
            for part in range_constexpr(2):
                for j in range_constexpr(turns):
                    off = fx.Int32(4 * LANES * j + part * (rot // 4))
                    out.append(_split(load(rs_cs, dw + off, at), high))
            return out[:turns], out[turns:]

        def load_gain(addr):
            """``1 + w`` of the lane's pieces."""
            rs = create_buffer_resource_from_addr(addr, num_records_bytes=_HEAD_BYTES)
            out = []
            for j in range_constexpr(PIECES):
                w = load(rs, c * fx.Int32(4) + fx.Int32(4 * LANES * j))
                w = _split(w, high)
                out.append([v + Vec.filled(2, 1.0, fx.Float32) for v in w])
            return out

        zero = fx.Int32(0)
        first_other = q_blocks * fx.Int32(q_units)
        if bid < first_other:
            # eight q heads of token t, the row of the wave's next token already in flight
            rs_q = create_buffer_resource_from_addr(
                addr_q, num_records_bytes=n64 * fx.Int64(nq * _HEAD_BYTES)
            )
            gain = load_gain(addr_qw)
            t = bid // fx.Int32(q_units)
            unit = (bid - t * fx.Int32(q_units)) * fx.Int32(UNIT * _HEAD_BYTES)

            def fetch(t):
                pos = buffer_load(
                    rs_pos, t * fx.Int32(2), vec_width=1, dtype=T.i32, is_scalar=True
                )
                at = t * fx.Int32(row_bytes) + unit
                return load_heads(_HEAD_DW, zero, at), fx.Int32(pos)

            row, pos = fetch((t < n_rows).select(t, zero))
            while t < n_rows:
                t_next = t + q_blocks
                row_next, pos_next = fetch((t_next < n_rows).select(t_next, t))
                cos, sin = angles(zero, pos * fx.Int32(2 * rot))
                y = _normed(halves(row), gain, f32_eps)
                y = [_joined(p) for p in _rotated(y, half, first, cos, sin)]
                store_heads(
                    rs_q, y, _HEAD_BYTES, zero, t * fx.Int32(nq * _HEAD_BYTES) + unit
                )
                t = t_next
                row = row_next
                pos = pos_next
        else:
            # head u past the q heads, [k | v | index q | index k], of tokens 8 t to 8 t + 7
            t = (bid - first_other) // fx.Int32(n_other)
            u = bid - first_other - t * fx.Int32(n_other)
            is_v = (u >= fx.Int32(nkv)) & (u < fx.Int32(2 * nkv))
            is_iq = (u >= fx.Int32(2 * nkv)) & (u < fx.Int32(2 * nkv + niq))
            is_ik = u == fx.Int32(2 * nkv + niq)
            rs_iq = create_buffer_resource_from_addr(
                addr_iq, num_records_bytes=n64 * fx.Int64(niq * iq_bytes)
            )
            rs_slot = create_buffer_resource_from_addr(
                is_ik.select(addr_islot, addr_slot),
                num_records_bytes=n64 * fx.Int64(8),
            )
            gain = load_gain(is_ik.select(addr_ikw, is_iq.select(addr_iqw, addr_kw)))
            kh = fx.Int64(is_v.select(u - fx.Int32(nkv), u))
            kv_data = is_v.select(addr_v + kh * v_head, addr_k + kh * k_head)
            kv_scale = is_v.select(addr_vs, addr_ks) + kh * s_head
            data0 = is_ik.select(addr_ik, kv_data)
            scale0 = is_ik.select(addr_iks, kv_scale)
            data_page = is_ik.select(ik_page, is_v.select(v_page, k_page))
            scale_page = is_ik.select(iks_page, s_page)
            # In a group whose scale is 0 a code still has the sign of x (K, V), or none (index key).
            unscaled = is_ik.select(fx.Float32(0.0), fx.Float32(2.0**-100))
            # Lanes 0 and 2 of a head have its groups' bytes in turn; the first four go out from lane 0.
            order = (c == zero).select(fx.Int32(0x05010400), fx.Int32(0x03070206))
            while t * fx.Int32(UNIT) < n_rows:
                token = t * fx.Int32(UNIT) + h
                # Past the last token a load reads zeros and a store is dropped: the token is in the offset the buffer
                # resource is checked with.
                row = load_heads(
                    row_bytes // 4,
                    t * fx.Int32(UNIT * row_bytes // 4)
                    + (fx.Int32(nq) + u) * fx.Int32(_HEAD_DW),
                )
                out = row
                if ~is_v:
                    pos = buffer_load(
                        rs_pos, token * fx.Int32(2), vec_width=1, dtype=T.i32
                    )
                    cos, sin = angles(fx.Int32(pos) * fx.Int32(rot // 2))
                    y = _normed(halves(row), gain, f32_eps)
                    y = _rotated(y, half, first, cos, sin)
                    out = _packed([_joined(p) for p in y])
                if is_iq:
                    x = _pieces(out)
                    if const_expr(iq_fp8):
                        x = [_e4m3(p, high) for p in x]
                    store_heads(
                        rs_iq,
                        x,
                        niq * iq_bytes,
                        t * fx.Int32(UNIT * niq * iq_bytes)
                        + (u - fx.Int32(2 * nkv)) * fx.Int32(iq_bytes),
                    )
                else:
                    codes, scales = _nvfp4(halves(out), unscaled)
                    codes = _in_order(codes, c)
                    scales = fx.Int32(
                        _llvm.call_intrinsic(
                            T.i32,
                            "llvm.amdgcn.perm",
                            [v.ir_value() for v in (_xor(scales, 2), scales, order)],
                            [],
                            [],
                        )
                    )
                    slot = fx.Int32(
                        buffer_load(
                            rs_slot, token * fx.Int32(2), vec_width=1, dtype=T.i32
                        )
                    )
                    if (slot >= zero) & (token < n_rows):
                        page, off = fx.Int64(slot >> 7), fx.Int64(slot & 127)
                        at = data0 + page * data_page + off * fx.Int64(HEAD // 2)
                        at = at + fx.Int64(c * fx.Int32(16))
                        for i in range_constexpr(4):
                            _gptr(at + fx.Int64(4 * i), T.i32, 4)[0] = codes[i]
                        if c % fx.Int32(2) == zero:
                            at = scale0 + page * scale_page + off * fx.Int64(HEAD // 16)
                            _gptr(at + fx.Int64(c * fx.Int32(2)), T.i32, 4)[0] = scales
                t = t + o_blocks

    @flyc.jit
    def run(
        addr_qkv: fx.Int64,
        addr_q: fx.Int64,
        addr_iq: fx.Int64,
        addr_pos: fx.Int64,
        addr_cos_sin: fx.Int64,
        addr_qw: fx.Int64,
        addr_kw: fx.Int64,
        addr_iqw: fx.Int64,
        addr_ikw: fx.Int64,
        addr_slot: fx.Int64,
        addr_islot: fx.Int64,
        addr_k: fx.Int64,
        addr_ks: fx.Int64,
        addr_v: fx.Int64,
        addr_vs: fx.Int64,
        addr_ik: fx.Int64,
        addr_iks: fx.Int64,
        k_page: fx.Int64,
        k_head: fx.Int64,
        v_page: fx.Int64,
        v_head: fx.Int64,
        s_page: fx.Int64,
        s_head: fx.Int64,
        ik_page: fx.Int64,
        iks_page: fx.Int64,
        cos_sin_bytes: fx.Int64,
        n_rows: fx.Int32,
        q_blocks: fx.Int32,
        o_blocks: fx.Int32,
        f32_eps: fx.Float32,
        stream: fx.Stream,
    ):
        qk_norm_insert(
            addr_qkv,
            addr_q,
            addr_iq,
            addr_pos,
            addr_cos_sin,
            addr_qw,
            addr_kw,
            addr_iqw,
            addr_ikw,
            addr_slot,
            addr_islot,
            addr_k,
            addr_ks,
            addr_v,
            addr_vs,
            addr_ik,
            addr_iks,
            k_page,
            k_head,
            v_page,
            v_head,
            s_page,
            s_head,
            ik_page,
            iks_page,
            cos_sin_bytes,
            n_rows,
            q_blocks,
            o_blocks,
            f32_eps,
        ).launch(
            grid=(q_blocks * fx.Int32(q_units) + o_blocks * fx.Int32(n_other), 1, 1),
            block=[WAVE, 1, 1],
            stream=stream,
        )

    return run
