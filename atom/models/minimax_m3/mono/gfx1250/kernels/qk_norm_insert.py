# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""MiniMax-M3's q / k / index norm + RoPE + NVFP4 K / V / index-key insert at any step size (gfx1250; host side:
``../qk_norm_insert.py``).

The bytes of aiter's ``fused_qknorm_idxrqknorm`` in its NVFP4 row layout. That kernel gives a
wave one (token, head) row and a lane 8 bytes of it. Here a wave holds two heads of a token, 16 bytes a lane, and
a workgroup of eight waves takes a token's whole row [q | k | v | index q | index k] at a time, walking the tokens
``blocks`` apart with the next token's row already in flight. No wave reads another's data.

Per 128-wide head ``x``:

* the squares are summed in the order of the 32-lane kernel (four elements in sequence, then its lane butterfly
  16, 8, 4, 2, 1: here two sums a lane, their butterflies 8, 4, 2, 1, then the pair);
* ``r = v_rsq(fma(sum, 1 / 128, eps))``, ``y = (x * r) * (1 + w)``; NeoX RoPE on the first ``rot`` elements,
  ``fma(y, cos, -+ partner * sin)``; rounded to bf16;
* q goes out as bf16, index q as bf16 or E4M3 (saturating); K, V (the raw row) and the index key as NVFP4 rows: a scale
  ``e4m3(min(amax / 6, 448))`` per 16 elements and E2M1 codes of ``x * (1 / scale)``, whose sign is that of ``x``
  (K, V) or of the scaled value (index key).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels.buffer_ops import (
    buffer_load,
    buffer_store,
    create_buffer_resource_from_addr,
)
from aiter.ops.flydsl.kernels.mxfp8_qkv_rope_nvfp4_gfx1250 import (
    _e4m3_byte,
    _e4m3_value,
    _gptr,
    _rsq,
)
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .lanes import BLOCK, WAVE, _bf_hi, _bf_lo, _f2bf2, _fp8x4

HEAD = 128  # head dim
NWAVES = BLOCK // WAVE
STEP_HEADS = 2 * NWAVES  # heads a workgroup works on at once
#: Grid cap: every compute unit of an MI455X holds its waves; more workgroups run no faster.
MAX_BLOCKS = 1024
_HEAD_DW = HEAD // 2  # dwords of a bf16 head row


def _unpack(v):
    """The eight fp32 of a lane's four dwords of bf16 (low half first)."""
    out = []
    for c in range(4):
        out += [_bf_lo(fx.Int32(v[c])), _bf_hi(fx.Int32(v[c]))]
    return out


def _xor(v, m):
    return fx.Float32(v).shuffle_xor(fx.Int32(m), fx.Int32(WAVE))


def _norm_rope(e, gain, cos, sin, eps, in_rope, half_lanes):
    """The normalised, rotated head rows of a wave as packed bf16 (four dwords a lane). ``gain`` is ``1 + w``;
    ``sin`` carries the rotation's sign."""
    sums = []
    for h in range(2):
        s = e[4 * h] * e[4 * h]
        for i in range(1, 4):
            s = fx.math.fma(e[4 * h + i], e[4 * h + i], s)
        for m in (8, 4, 2, 1):
            s = s + _xor(s, m)
        sums.append(s)
    r = _rsq(fx.math.fma(sums[0] + sums[1], fx.Float32(1.0 / HEAD), eps))
    y = []
    for i in range(8):
        n = (e[i] * r) * gain[i]
        rotated = fx.math.fma(n, cos[i], _xor(n, half_lanes) * sin[i])
        y.append(in_rope.select(rotated, n))
    return [_f2bf2(y[2 * c], y[2 * c + 1]) for c in range(4)]


def _nvfp4(v, sign_of_scaled):
    """A lane's eight values (bf16-rounded) as E2M1 codes, ``v[0]`` in the lowest nibble, and the E4M3 scale byte
    of their group (lanes l and l ^ 1)."""
    amax = fx.math.absf(v[0])
    for i in range(1, 8):
        amax = amax.maximumf(fx.math.absf(v[i]))
    amax = amax.maximumf(_xor(amax, 1))
    byte = _e4m3_byte((amax / fx.Float32(6.0)).minimumf(fx.Float32(448.0)))
    scale = _e4m3_value(byte)
    inv = (scale > fx.Float32(0.0)).select(fx.Float32(1.0) / scale, fx.Float32(0.0))
    codes = fx.Int32(0)
    for i in range(8):
        y = v[i] * inv
        a = fx.math.absf(y)
        code = fx.Int32(0)
        # the E2M1 grid 0, .5, 1, 1.5, 2, 3, 4, 6: ties to the even code
        for thr, tie_up in (
            (0.25, False),
            (0.75, True),
            (1.25, False),
            (1.75, True),
            (2.5, False),
            (3.5, True),
            (5.0, False),
        ):
            hit = (a >= fx.Float32(thr)) if tie_up else (a > fx.Float32(thr))
            code = code + hit.select(fx.Int32(1), fx.Int32(0))
        neg = sign_of_scaled.select(y < fx.Float32(0.0), v[i] < fx.Float32(0.0))
        code = code | neg.select(fx.Int32(8), fx.Int32(0))
        codes = codes | (code << fx.Int32(4 * i))
    return codes, byte


def check_heads(nq: int, nkv: int, niq: int, rot: int) -> str | None:
    """Why the kernel cannot be built for these heads, or None."""
    if nq % STEP_HEADS or not nq:
        return f"{nq} q heads are not a multiple of {STEP_HEADS}"
    if 2 * nkv + niq + 1 > STEP_HEADS:
        return f"{2 * nkv + niq + 1} k / v / index heads > {STEP_HEADS}"
    if rot not in (32, 64, 128):
        return f"rotary dim {rot}"
    return None


def make_qk_norm_insert(*, nq: int, nkv: int, niq: int, rot: int, iq_fp8: bool):
    """Build the launch for ``nq`` q, ``nkv`` k and v and ``niq`` index-q heads of 128 and a rotary dim ``rot``;
    ``iq_fp8``: index q as E4M3, else bf16. Returns a ``flyc.jit`` ``run``. A step holds fewer than 2 GiB of packed
    qkv (the host checks)."""
    why = check_heads(nq, nkv, niq, rot)
    if why is not None:
        raise ValueError(why)
    n_other = 2 * nkv + niq + 1  # heads past the q heads
    row_dw = (nq + n_other) * _HEAD_DW
    steps = nq // STEP_HEADS
    half_lanes = rot // 16  # lanes that hold half of the rotary dim
    iq_bytes = HEAD if iq_fp8 else 2 * HEAD  # an index-q head row
    kname = f"qk_norm_rope_nvfp4_insert_q{nq}_kv{nkv}_iq{niq}_rot{rot}{'_iqfp8' if iq_fp8 else ''}"

    @flyc.kernel(name=kname, known_block_size=[BLOCK, 1, 1])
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
        n_blocks: fx.Int32,
        f32_eps: fx.Float32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        lane = tid % fx.Int32(WAVE)
        hl = lane % fx.Int32(16)  # the lane inside its head row
        # the lane's head among the workgroup's STEP_HEADS
        u = (tid // fx.Int32(WAVE)) * fx.Int32(2) + lane // fx.Int32(16)
        n64 = fx.Int64(n_rows)
        rs_qkv = create_buffer_resource_from_addr(
            addr_qkv, num_records_bytes=n64 * fx.Int64(row_dw * 4)
        )
        rs_q = create_buffer_resource_from_addr(
            addr_q, num_records_bytes=n64 * fx.Int64(nq * HEAD * 2)
        )
        rs_iq = create_buffer_resource_from_addr(
            addr_iq, num_records_bytes=n64 * fx.Int64(niq * iq_bytes)
        )
        # int64 tables, read by their low dwords
        rs_pos = create_buffer_resource_from_addr(
            addr_pos, num_records_bytes=n64 * fx.Int64(8)
        )
        rs_slot = create_buffer_resource_from_addr(
            addr_slot, num_records_bytes=n64 * fx.Int64(8)
        )
        rs_islot = create_buffer_resource_from_addr(
            addr_islot, num_records_bytes=n64 * fx.Int64(8)
        )
        # the lanes past the rotary dim read on into the next position's row: past the last one, zeros
        rs_cs = create_buffer_resource_from_addr(
            addr_cos_sin, num_records_bytes=cos_sin_bytes
        )

        # past the q heads: k, v, index q, index k
        is_k = u < fx.Int32(nkv)
        is_v = (u >= fx.Int32(nkv)) & (u < fx.Int32(2 * nkv))
        is_iq = (u >= fx.Int32(2 * nkv)) & (u < fx.Int32(2 * nkv + niq))
        is_ik = u == fx.Int32(2 * nkv + niq)
        other = u < fx.Int32(n_other)
        first = hl < fx.Int32(half_lanes)
        in_rope = hl < fx.Int32(2 * half_lanes)
        cs_dw = first.select(hl, hl - fx.Int32(half_lanes)) * fx.Int32(4)

        def load_gain(addr):
            rs_w = create_buffer_resource_from_addr(addr, num_records_bytes=HEAD * 2)
            wt = Vec(buffer_load(rs_w, hl * fx.Int32(4), vec_width=4, dtype=T.i32))
            return [w + fx.Float32(1.0) for w in _unpack(wt)]

        gain_q, gain_k = load_gain(addr_qw), load_gain(addr_kw)
        gain_iq, gain_ik = load_gain(addr_iqw), load_gain(addr_ikw)
        gain_o = [
            is_ik.select(gain_ik[i], is_iq.select(gain_iq[i], gain_k[i]))
            for i in range(8)
        ]

        masks = [None] * steps + [other]  # a wave past the other heads loads nothing

        def load_row(t):
            """The lane's packs of token t's row: one per q step, then the other heads'."""
            base = t * fx.Int32(row_dw) + u * fx.Int32(_HEAD_DW) + hl * fx.Int32(4)
            dw = []
            for j in range_constexpr(steps + 1):
                v = Vec(
                    buffer_load(
                        rs_qkv,
                        base + fx.Int32(j * STEP_HEADS * _HEAD_DW),
                        vec_width=4,
                        dtype=T.i32,
                        mask=masks[j],
                    )
                )
                dw += [fx.Int32(v[c]) for c in range(4)]
            return Vec.from_elements(dw, fx.Int32)

        def load_low(rs, t):
            return fx.Int32(buffer_load(rs, t * fx.Int32(2), vec_width=1, dtype=T.i32))

        t = fx.Int32(fx.block_idx.x)
        t0 = (t < n_rows).select(t, fx.Int32(0))
        row = load_row(t0)
        pos = load_low(rs_pos, t0)
        while t < n_rows:
            t_next = t + n_blocks
            tn = (t_next < n_rows).select(t_next, t)
            row_next = load_row(tn)
            pos_next = load_low(rs_pos, tn)
            cs = pos * fx.Int32(rot // 2) + cs_dw
            cv = Vec(buffer_load(rs_cs, cs, vec_width=4, dtype=T.i32))
            sv = Vec(
                buffer_load(rs_cs, cs + fx.Int32(rot // 4), vec_width=4, dtype=T.i32)
            )
            slot = load_low(rs_slot, t)
            islot = load_low(rs_islot, t)
            cos = _unpack(cv)
            sin = [first.select(-s, s) for s in _unpack(sv)]
            for j in range_constexpr(steps):
                y = _norm_rope(
                    _unpack([row[4 * j + c] for c in range(4)]),
                    gain_q,
                    cos,
                    sin,
                    f32_eps,
                    in_rope,
                    half_lanes,
                )
                q_dw = (
                    t * fx.Int32(nq * _HEAD_DW)
                    + (fx.Int32(j * STEP_HEADS) + u) * fx.Int32(_HEAD_DW)
                    + hl * fx.Int32(4)
                )
                buffer_store(Vec.from_elements(y, fx.Int32).ir_value(), rs_q, q_dw)
            if other:
                raw = _unpack([row[4 * steps + c] for c in range(4)])
                y = _norm_rope(raw, gain_o, cos, sin, f32_eps, in_rope, half_lanes)
                yb = _unpack(y)
                if is_iq:
                    iq = y
                    if const_expr(iq_fp8):
                        iq = [
                            _fp8x4(yb[0:4], fx.Float32(1.0)),
                            _fp8x4(yb[4:8], fx.Float32(1.0)),
                        ]
                    buffer_store(
                        Vec.from_elements(iq, fx.Int32).ir_value(),
                        rs_iq,
                        t * fx.Int32(niq * iq_bytes)
                        + (u - fx.Int32(2 * nkv)) * fx.Int32(iq_bytes)
                        + hl * fx.Int32(iq_bytes // 16),
                        offset_is_bytes=True,
                    )
                else:
                    codes, byte = _nvfp4(
                        [is_v.select(raw[i], yb[i]) for i in range(8)], is_ik
                    )
                    sl = is_ik.select(islot, slot)
                    if sl >= fx.Int32(0):
                        page = fx.Int64(sl >> 7)
                        off = fx.Int64(sl & 127)
                        h = fx.Int64(is_v.select(u - fx.Int32(nkv), u))
                        data = is_ik.select(
                            addr_ik + page * ik_page,
                            is_k.select(
                                addr_k + page * k_page + h * k_head,
                                addr_v + page * v_page + h * v_head,
                            ),
                        )
                        scales = is_ik.select(
                            addr_iks + page * iks_page,
                            is_k.select(addr_ks, addr_vs) + page * s_page + h * s_head,
                        )
                        data = data + off * fx.Int64(HEAD // 2)
                        scales = scales + off * fx.Int64(HEAD // 16)
                        _gptr(data + fx.Int64(hl * fx.Int32(4)), T.i32, 4)[0] = codes
                        if hl % fx.Int32(2) == fx.Int32(0):
                            _gptr(scales + fx.Int64(hl // fx.Int32(2)), T.i8, 1)[0] = (
                                byte.to(fx.Int8)
                            )
            t = t_next
            row = row_next
            pos = pos_next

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
        n_blocks: fx.Int32,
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
            n_blocks,
            f32_eps,
        ).launch(grid=(n_blocks, 1, 1), block=[BLOCK, 1, 1], stream=stream)

    return run
