# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Fixed M1 version of the gfx942 AITER preshuffled FP8 query GEMM, with ring write."""
from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import T, range_constexpr
from aiter.jit.utils.torch_guard import torch_compile_guard
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled, current_stream_arg
import torch


@cache
def _build_query_window():
    def tiles(t, elems):
        return fx.logical_divide(
            fx.rocdl.make_buffer_tensor(t), fx.make_layout(elems, 1)
        )

    def read(t, idx, elem, atom, elems=1):
        frag = fx.make_rmem_tensor(fx.make_layout(elems, 1), elem)
        fx.copy(atom, fx.slice(tiles(t, elems), (None, idx)), frag)
        return fx.memref_load_vec(frag)

    @flyc.kernel(known_block_size=(256, 1, 1))
    def wq_b_q_kv_lane(
        out: fx.Tensor,
        q: fx.Tensor,
        weight: fx.Tensor,
        qscale: fx.Tensor,
        wscale: fx.Tensor,
        cos: fx.Tensor,
        sin: fx.Tensor,
        pos: fx.Tensor,
        kv: fx.Tensor,
        pool: fx.Tensor,
        batches: fx.Tensor,
        cu: fx.Tensor,
        slots: fx.Tensor,
        ring_start: fx.Int32,
        slot_rows: fx.Int32,
    ):
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        bf = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), fx.BFloat16)
        i32 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32)
        i64 = fx.make_copy_atom(fx.rocdl.BufferCopy64b(), fx.Int64)
        f32 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
        pos32 = fx.Int32(read(pos, 0, fx.Int64, i64)[0])
        if bid < 128:
            wave = tid // 64
            lane = tid % 64
            nlane = lane % 16
            klane = lane // 16
            n16 = bid * 4 + wave
            n = n16 * 16 + nlane
            pack = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Int64)
            acc = fx.Vector.filled(4, 0.0, fx.Float32)
            # Each K64 is four K16 lane groups. The two 8-byte elements in
            # a lane's pack feed consecutive MFMA instructions in AITER's order.
            for block64 in range_constexpr(20):
                k16 = block64 * 4 + klane
                a = read(q, k16, fx.Int64, pack, 2)
                b = read(weight, n16 * 1280 + k16 * 16 + nlane, fx.Int64, pack, 2)
                acc = fx.rocdl.mfma_f32_16x16x32_fp8_fp8(
                    T.f32x4, [a[0], b[0], acc, 0, 0, 0]
                )
                acc = fx.rocdl.mfma_f32_16x16x32_fp8_fp8(
                    T.f32x4, [a[1], b[1], acc, 0, 0, 0]
                )
            # Only row zero of the MFMA result is needed. Its 16 lanes own
            # consecutive columns in each wave.
            if klane == 0:
                x = (
                    fx.Vector(acc)[0]
                    * read(qscale, 0, fx.Float32, f32)[0]
                    * read(wscale, n, fx.Float32, f32)[0]
                )
                rounded = x.to(fx.BFloat16)
                outrow = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.BFloat16)
                # One 64-column tile per CTA. The last tile of each group
                # of eight is a query head's entire rotary tail.
                if bid % 8 == 7:
                    pair = (wave * 16 + nlane) // 2
                    c = read(cos, pos32 * 32 + pair, fx.BFloat16, bf)[0].to(fx.Float32)
                    s = read(sin, pos32 * 32 + pair, fx.BFloat16, bf)[0].to(fx.Float32)
                    x = rounded.to(fx.Float32)
                    y = x.shuffle_xor(1, 64)
                    rotated = (nlane % 2 == 0).select(x * c - y * s, y * s + x * c)
                    fx.memref_store_vec(
                        fx.Vector.from_elements(
                            [fx.Float32(rotated).to(fx.BFloat16)], fx.BFloat16
                        ),
                        outrow,
                    )
                else:
                    fx.memref_store_vec(
                        fx.Vector.from_elements([rounded], fx.BFloat16), outrow
                    )
                fx.copy(bf, outrow, fx.slice(tiles(out, 1), (None, n)))
        else:
            # The only live Decode row cannot have scrolled out of a
            # 128-slot window. An idle graph row has a negative batch id.
            batch = read(batches, 0, fx.Int32, i32)[0]
            live = batch >= 0
            if live:
                live = read(cu, batch + 1, fx.Int32, i32)[0] <= 128
            if live:
                slot = fx.Int64(read(slots, batch, fx.Int32, i32)[0])
                row = (
                    slot * fx.Int64(slot_rows)
                    + fx.Int64(ring_start)
                    + fx.Int64(pos32 % 128)
                )
                pair_layout = fx.make_layout(2, 1)
                pair_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(0), fx.BFloat16)
                kv_reg = fx.make_rmem_tensor(pair_layout, fx.BFloat16)
                kv_pairs = fx.logical_divide(
                    fx.rocdl.make_buffer_tensor(kv), pair_layout
                )
                fx.copy(pair_atom, fx.slice(kv_pairs, (None, tid)), kv_reg)
                if tid >= 224:
                    pair = tid - 224
                    cos_atom = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), fx.BFloat16)
                    cos_v = read(cos, pos32 * 32 + pair, fx.BFloat16, cos_atom)[0].to(
                        fx.Float32
                    )
                    sin_v = read(sin, pos32 * 32 + pair, fx.BFloat16, cos_atom)[0].to(
                        fx.Float32
                    )
                    x = fx.memref_load_vec(kv_reg).to(fx.Float32)
                    re = x[0] * cos_v - x[1] * sin_v
                    im = x[0] * sin_v + x[1] * cos_v
                    rounded = fx.Vector.from_elements([re, im], fx.Float32).to(
                        fx.BFloat16
                    )
                    fx.memref_store_vec(rounded, kv_reg)

                x = fx.memref_load_vec(kv_reg).to(fx.Float32)
                zero = fx.Float32(0.0)
                max_re = fx.maximumf(x[0], zero - x[0])
                max_im = fx.maximumf(x[1], zero - x[1])
                # One BF16 pair per lane; 16 lanes share a 32-value E8M0
                # scale. Match ATOM's BF16 -> E4M3FNUZ -> BF16 ring payload.
                amax = fx.maximumf(max_re, max_im)
                for offset in range_constexpr(4):
                    amax = fx.maximumf(amax, amax.shuffle_xor(1 << offset, 64))
                amax = fx.maximumf(amax, fx.Float32(1.0e-10))
                bits = (amax * fx.Float32(1.0 / 240.0)).bitcast(fx.Int32)
                has_mantissa = (bits & 0x7FFFFF) != 0
                code = (bits >> 23) + fx.Int32(
                    has_mantissa.select(fx.Int32(1), fx.Int32(0))
                )
                exponent = fx.Int32(254) - code
                inv_exponent = fx.Int32((exponent >= 0).select(exponent, fx.Int32(0)))
                inv_scale = (inv_exponent << 23).bitcast(fx.Float32)
                scale = (code << 23).bitcast(fx.Float32)
                scaled = []
                for i in range_constexpr(2):
                    cvt = (
                        (x[i] * inv_scale)
                        .maximumf(fx.Float32(-240.0))
                        .minimumf(fx.Float32(240.0))
                    )
                    # The packed CDNA conversion can emit FNUZ's 0x80
                    # NaN for a negative value rounding to zero.
                    underflow = (cvt >= fx.Float32(-(2.0**-11))) & (cvt <= zero)
                    scaled.append(fx.Float32(underflow.select(zero, cvt)))
                packed = fx.rocdl.cvt_pk_fp8_f32(
                    T.i32, scaled[0], scaled[1], fx.Int32(0), False
                )
                decoded = fx.Vector(fx.rocdl.cvt_pk_f32_fp8(T.f32x2, packed, False))
                result = (decoded * scale).to(fx.BFloat16)
                fx.memref_store_vec(result, kv_reg)
                # The physical cache allocation may exceed 4 GiB. Rebase the
                # descriptor to this row with 64-bit element arithmetic.
                row_view = fx.Tensor(
                    fx.make_view(
                        fx.add_offset(fx.get_iter(pool), row * fx.Int64(512)),
                        fx.make_layout(512, 1),
                    )
                )
                pairs = fx.logical_divide(
                    fx.rocdl.make_buffer_tensor(
                        row_view, max_size=False, num_records_bytes=1024
                    ),
                    pair_layout,
                )
                fx.copy(pair_atom, kv_reg, fx.slice(pairs, (None, tid)))

    @flyc.jit
    def launch(
        out: fx.Tensor,
        q: fx.Tensor,
        weight: fx.Tensor,
        qscale: fx.Tensor,
        wscale: fx.Tensor,
        cos: fx.Tensor,
        sin: fx.Tensor,
        pos: fx.Tensor,
        kv: fx.Tensor,
        pool: fx.Tensor,
        batches: fx.Tensor,
        cu: fx.Tensor,
        slots: fx.Tensor,
        ring_start: fx.Int32,
        slot_rows: fx.Int32,
        stream: fx.Stream,
    ):
        wq_b_q_kv_lane(
            out,
            q,
            weight,
            qscale,
            wscale,
            cos,
            sin,
            pos,
            kv,
            pool,
            batches,
            cu,
            slots,
            ring_start,
            slot_rows,
            value_attrs={"rocdl.waves_per_eu": 4},
        ).launch(grid=(129, 1, 1), block=(256, 1, 1), stream=stream)

    return launch


def _query_output(q, *args, **kwargs):
    return torch.empty((*q.shape[:-1], 16, 512), dtype=torch.bfloat16, device=q.device)


@torch_compile_guard(mutates_args=["pool"], gen_fake=_query_output)
def decode_query_window(
    q: torch.Tensor,
    weight: torch.Tensor,
    q_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    kv: torch.Tensor,
    pool: torch.Tensor,
    batches: torch.Tensor,
    cu: torch.Tensor,
    slots: torch.Tensor,
    ring_start: int,
    slot_rows: int,
) -> torch.Tensor:
    out = _query_output(q)
    _run_compiled(
        _build_query_window(),
        out.view(-1),
        q.view(torch.int64).view(-1),
        weight.view(torch.int64).view(-1),
        q_scale.view(-1),
        weight_scale.view(-1),
        cos.view(-1),
        sin.view(-1),
        positions.view(-1),
        kv.view(-1),
        pool.view(-1)[:1],
        batches.view(-1),
        cu.view(-1),
        slots.view(-1),
        ring_start,
        slot_rows,
        current_stream_arg(),
    )
    return out
