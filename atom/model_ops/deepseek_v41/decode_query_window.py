# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Fuse dual RMSNorm, per-token quantization and the M1 query/window path."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.jit.utils.torch_guard import torch_compile_guard
from aiter.ops.flydsl.kernels.dpp_utils import update_dpp_i32
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled, current_stream_arg
from flydsl._mlir import ir
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import T, gpu, range_constexpr
from flydsl.expr import math as fmath

_Q_LATENT_DIM = 1280
_HEAD_DIM = 512
_LOCAL_HEADS = 16
_ROPE_PAIRS = 32
_THREADS = 256
_QUERY_CTAS = _LOCAL_HEADS * _HEAD_DIM // 64

# RMSNorm and amax each store four FP32 wave partials before the latent row.
_WAVE_PARTIAL_BYTES = 4 * 4
_LATENT_LDS_OFFSET = 2 * _WAVE_PARTIAL_BYTES


def _lds_ptr(base, offset, dtype, alignment):
    if isinstance(dtype, ir.VectorType):
        dtype = dtype.element_type
    raw_offset = fx.as_ir_value(offset)
    if isinstance(raw_offset.type, ir.IndexType):
        offset = fx.index_cast(T.i32, raw_offset)
    pointer_type = fx.PointerType.get(dtype, fx.AddressSpace.Shared, alignment)
    return fx.inttoptr(pointer_type, base + fx.Int32(offset))


def _lds_load(base, offset, dtype, alignment=4):
    return fx.ptr_load(_lds_ptr(base, offset, dtype, alignment), result_type=dtype)


def _lds_store(base, offset, value, alignment=4):
    raw = fx.as_ir_value(value)
    fx.ptr_store(raw, _lds_ptr(base, offset, raw.type, alignment))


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

    @ASTRewriter.transform
    def reduce_four_waves(x, tid, lds, offset, maximum):
        # The 256-thread AITER reduction combines 8 adjacent BF16 values per
        # thread, then 64 lanes and finally four wave partials in that order.
        for ctrl in (0xB1, 0x4E, 0x124, 0x128, 0x142, 0x143):
            bits = update_dpp_i32(
                fx.Int32(0), x.bitcast(fx.Int32), ctrl, 0xF, 0xF, True
            )
            other = fx.Int32(bits).bitcast(fx.Float32)
            if maximum:
                x = fx.maximumf(x, other)
            else:
                x = x + other
        if tid % 64 == 63:
            _lds_store(lds, offset + (tid // 64) * 4, x)
        gpu.barrier()
        x = fx.Float32(_lds_load(lds, offset + (tid % 4) * 4, T.f32))
        for i in range_constexpr(2):
            other = x.shuffle_xor(1 << i, 64)
            if maximum:
                x = fx.maximumf(x, other)
            else:
                x = x + other
        return x

    def norm(row, gamma, width, tid, lds):
        atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.BFloat16)
        live = tid < width // 8
        idx = live.select(tid, fx.Int32(0))
        x = read(row, idx, fx.BFloat16, atom, 8).to(fx.Float32)
        w = read(gamma, idx, fx.BFloat16, atom, 8).to(fx.Float32)
        ss = fx.Float32(0.0)
        for i in range(8):
            ss = fx.Float32(fmath.fma(x[i], x[i], ss))
        ss = reduce_four_waves(
            fx.Float32(live.select(ss, fx.Float32(0.0))), tid, lds, 0, False
        )
        mean = fx.Float32(fmath.fma(ss, fx.Float32(1.0 / width), fx.Float32(1.0e-20)))
        inv = fx.Float32(fx.rocdl.rsq(T.f32, fx.as_ir_value(mean)))
        return (x * inv) * w

    @flyc.kernel(known_block_size=(_THREADS, 1, 1))
    def qknr_kernel(
        out: fx.Tensor,
        q: fx.Tensor,
        weight: fx.Tensor,
        qnorm: fx.Tensor,
        kvnorm: fx.Tensor,
        qr: fx.Tensor,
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
        # A workgroup needs space for one quantized Q row or one BF16 KV row.
        shared = (
            fx.SharedAllocator(static=False)
            .allocate(_LATENT_LDS_OFFSET + _Q_LATENT_DIM)
            ._ptr
        )
        lds = fx.Int32(fx.ptrtoint(shared))
        if bid < _QUERY_CTAS:
            # A CTA owns 64 output channels. Replicate the short input
            # reduction to keep the MFMA independent of other workgroups.
            values = norm(q, qnorm, _Q_LATENT_DIM, tid, lds)
            amax_q = fx.Float32(1.0e-10)
            for i in range_constexpr(8):
                amax_q = fx.maximumf(
                    amax_q, fx.maximumf(values[i], fx.Float32(0.0) - values[i])
                )
            amax_q = reduce_four_waves(amax_q, tid, lds, _WAVE_PARTIAL_BYTES, True)
            scale_q = amax_q * fx.Float32(1.0 / 240.0)
            if tid < _Q_LATENT_DIM // 8:
                vals = values * fx.Float32(fx.rocdl.rcp(T.f32, fx.as_ir_value(scale_q)))
                clipped = [
                    vals[i].maximumf(fx.Float32(-240.0)).minimumf(fx.Float32(240.0))
                    for i in range_constexpr(8)
                ]
                words = []
                for i in range_constexpr(2):
                    lo = fx.rocdl.cvt_pk_fp8_f32(
                        T.i32, clipped[i * 4], clipped[i * 4 + 1], fx.Int32(0), False
                    )
                    hi = fx.rocdl.cvt_pk_fp8_f32(
                        T.i32, clipped[i * 4 + 2], clipped[i * 4 + 3], lo, True
                    )
                    words.append(fx.Int32(hi))
                packed_q = fx.Vector.from_elements(words, fx.Int32)
                _lds_store(lds, _LATENT_LDS_OFFSET + tid * 8, packed_q, 8)
                # Only CTA zero publishes the shared Indexer input.
                if bid == 0:
                    frag = fx.make_rmem_tensor(fx.make_layout(2, 1), fx.Int32)
                    fx.memref_store_vec(packed_q, frag)
                    dst = fx.make_copy_atom(fx.rocdl.BufferCopy64b(), fx.Int32)
                    fx.copy(dst, frag, fx.slice(tiles(qr, 2), (None, tid)))
                    if tid == 0:
                        scl = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Float32)
                        fx.memref_store_vec(
                            fx.Vector.from_elements([scale_q], fx.Float32), scl
                        )
                        fx.copy(f32, scl, fx.slice(tiles(qscale, 1), (None, 0)))
            gpu.barrier()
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
            for block64 in range_constexpr(_Q_LATENT_DIM // 64):
                k16 = block64 * 4 + klane
                a = fx.Vector(
                    _lds_load(lds, _LATENT_LDS_OFFSET + k16 * 16, T.vec(2, T.i64), 16)
                )
                b = read(
                    weight, n16 * _Q_LATENT_DIM + k16 * 16 + nlane, fx.Int64, pack, 2
                )
                acc = fx.rocdl.mfma_f32_16x16x32_fp8_fp8(
                    T.f32x4, [a[0], b[0], acc, 0, 0, 0]
                )
                acc = fx.rocdl.mfma_f32_16x16x32_fp8_fp8(
                    T.f32x4, [a[1], b[1], acc, 0, 0, 0]
                )
            # Only row zero of the MFMA result is needed. Its 16 lanes own
            # consecutive columns in each wave.
            if klane == 0:
                x = fx.Vector(acc)[0] * scale_q * read(wscale, n, fx.Float32, f32)[0]
                rounded = x.to(fx.BFloat16)
                outrow = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.BFloat16)
                # One 64-column tile per CTA. The last tile of each group
                # of eight is a query head's entire rotary tail.
                if bid % 8 == 7:
                    pair = (wave * 16 + nlane) // 2
                    table_offset = pos32 * _ROPE_PAIRS + pair
                    c = read(cos, table_offset, fx.BFloat16, bf)[0].to(fx.Float32)
                    s = read(sin, table_offset, fx.BFloat16, bf)[0].to(fx.Float32)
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
            # One CTA normalizes KV. Round to BF16 at the same point as
            # the unfused dual norm before applying RoPE and cache QAT.
            normed = norm(kv, kvnorm, _HEAD_DIM, tid, lds)
            if tid < _HEAD_DIM // 8:
                _lds_store(
                    lds,
                    _LATENT_LDS_OFFSET + tid * 16,
                    normed.to(fx.BFloat16).bitcast(fx.Int32),
                    16,
                )
            gpu.barrier()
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
                pair_bits = fx.Int32(
                    _lds_load(lds, _LATENT_LDS_OFFSET + tid * 4, T.i32)
                )
                kv_pair = fx.Vector.from_elements([pair_bits], fx.Int32).bitcast(
                    fx.BFloat16
                )
                fx.memref_store_vec(kv_pair, kv_reg)
                if tid >= 224:
                    pair = tid - 224
                    cos_atom = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), fx.BFloat16)
                    table_offset = pos32 * _ROPE_PAIRS + pair
                    cos_v = read(cos, table_offset, fx.BFloat16, cos_atom)[0].to(
                        fx.Float32
                    )
                    sin_v = read(sin, table_offset, fx.BFloat16, cos_atom)[0].to(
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
                        fx.add_offset(fx.get_iter(pool), row * fx.Int64(_HEAD_DIM)),
                        fx.make_layout(_HEAD_DIM, 1),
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
        qnorm: fx.Tensor,
        kvnorm: fx.Tensor,
        qr: fx.Tensor,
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
        qknr_kernel(
            out,
            q,
            weight,
            qnorm,
            kvnorm,
            qr,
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
        ).launch(grid=(_QUERY_CTAS + 1, 1, 1), block=(_THREADS, 1, 1), stream=stream)

    return launch


def _allocate_query_outputs(q, *args, **kwargs):
    leading_shape = q.shape[:-1]
    return (
        torch.empty(
            (*leading_shape, _LOCAL_HEADS, _HEAD_DIM),
            dtype=torch.bfloat16,
            device=q.device,
        ),
        torch.empty_like(q, dtype=torch.float8_e4m3fnuz),
        torch.empty((*leading_shape, 1), dtype=torch.float32, device=q.device),
    )


@torch_compile_guard(mutates_args=["pool"], gen_fake=_allocate_query_outputs)
def decode_query_window(
    q: torch.Tensor,
    weight: torch.Tensor,
    q_norm_weight: torch.Tensor,
    kv_norm_weight: torch.Tensor,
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the rotated BF16 query, FP8 query latent and FP32 latent scale.

    The caller checks the MI308X single-row layout. The kernel takes BF16
    Q and KV latents, applies their RMSNorm weights, and updates the BF16 KV
    ring in place for a live row. The Indexer consumes the latent and scale.
    """
    query, q_fp8, q_scale = _allocate_query_outputs(q)
    _run_compiled(
        _build_query_window(),
        query.view(-1),
        q.view(-1),
        weight.view(torch.int64).view(-1),
        q_norm_weight.view(-1),
        kv_norm_weight.view(-1),
        q_fp8.view(torch.int32).view(-1),
        q_scale.view(-1),
        weight_scale.view(-1),
        cos.view(-1),
        sin.view(-1),
        positions.view(-1),
        kv.view(-1),
        # The kernel adds a 64-bit row offset to the pool's base pointer.
        pool.view(-1)[:1],
        batches.view(-1),
        cu.view(-1),
        slots.view(-1),
        ring_start,
        slot_rows,
        current_stream_arg(),
    )
    return query, q_fp8, q_scale
