# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Prefill big step for Muse Spark TP4 + EP4: MXFP4 expert input gather and a masked combine.

The row-sharded prefill step of ``sp_prefill`` used to

    gather the bf16 pre-expert projection [rows,4096] -> [tokens,4096]     (bf16 all-gather)
    pre-expert RMSNorm + top_k-fold row expansion -> slots [8t,4096] bf16  (fused norm + expand, 1.6 GB written)
    FusedMoE (top-1 over the 8t slots): quantize all 8t rows to MXFP4, sort, GEMM1, quantize, GEMM2 (zeroed 8t rows out)
    combine (read all 8t rows, 3/4 of them zero because the experts are on other ranks).

Here, per layer:

    norm + MXFP4 quantize the rank's own rows (the quantizer is the one FusedMoE runs on the same rows),
    ONE all-gather of [fp4 row | e8m0 scales | expert ids | routing scores] (2240 B/row instead of 8192 B + 64 B),
    aiter's ``fused_moe_prepare_stage2`` / ``fused_moe_run_stage2(per_slot=True)`` (prequantized A, top-8 routes over the
    tokens gathered rows: no expansion, no 8x-row quantization, kernels and tuned config of the top-1 call via ``config_shape``),
    a combine that skips the slots whose expert lives on another rank (OOB buffer loads return 0, no HBM traffic).

Numerics: bit-identical to the previous path (same quantizer, same kernels; the skipped slots were exact zeros).
No environment variable is read.  A layer whose experts are not the MXFP4 EP4 ones (the BF16 first / last layers) keeps the
previous path (``supported``).
"""

import functools
import logging
from typing import ClassVar

import torch

_flydsl_ready = False


def _ensure_flydsl():
    """Import FlyDSL and its AITER helpers on first kernel build.

    Returns ``(_run_compiled, fx)`` so callers bind their launcher and stream
    helper locally instead of reading lazily bound module globals.
    """
    global _flydsl_ready, flyc, fx, bld, bst, lds_ld, lds_st, rsrc, _run_compiled
    global const_expr, gpu, range_constexpr, fmath, Int32, Int64, T
    if _flydsl_ready:
        return _run_compiled, fx
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels.mega_moe_tp.common import (
        bld,
        bst,
        lds_ld,
        lds_st,
        rsrc,
    )
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
    from flydsl.expr import const_expr, gpu, range_constexpr
    from flydsl.expr import math as fmath
    from flydsl.expr.typing import Int32, Int64, T

    _flydsl_ready = True
    return _run_compiled, fx


logger = logging.getLogger("atom")

_WAVE = 64
_VEC = 8
HIDDEN = 4096
TOP_K = 8
FP4_BYTES = HIDDEN // 2  # 2048
SCALE_BYTES = HIDDEN // 32  # 128
ID_BYTES = TOP_K * 4  # 32
SCORE_BYTES = TOP_K * 4  # 32
ROW_BYTES = FP4_BYTES + SCALE_BYTES + ID_BYTES + SCORE_BYTES  # 2240
ROW_I32 = ROW_BYTES // 4  # 560
ROW_BF16 = ROW_BYTES // 2  # 1120 (the gather moves bf16 elements)
_OFF_SC = FP4_BYTES
_OFF_ID = FP4_BYTES + SCALE_BYTES
_OFF_SCORE = _OFF_ID + ID_BYTES
LOCAL_EXPERTS = 64  # experts per rank (256 / EP 4), rank r owns [64 r, 64 r + 64)
MAX_ROWS = 24576

# ── masked combine ─────────────────────────────────────────────────────────────────


@functools.cache
def build_combine_masked(
    hidden: int = HIDDEN, topk: int = TOP_K, local: int = LOCAL_EXPERTS
):
    """``muse_post_expert_combine`` (per-slot input-scaled RMSNorm + routing-weighted sum) that does not read
    the slots whose expert id is outside [lo, lo + local): their rows read as zeros through an out-of-range buffer
    load, exactly the zero rows the previous (zero-filled) path had."""
    _ensure_flydsl()
    assert hidden % _VEC == 0 and topk == 8
    vectors = hidden // _VEC
    assert vectors % _WAVE == 0
    threads = vectors
    waves = threads // _WAVE
    row_bytes = hidden * 2
    oob = 0x40000000

    @flyc.kernel(
        name=f"muse_l3_combine_masked_h{hidden}_k{topk}_l{local}",
        known_block_size=[threads, 1, 1],
    )
    def kernel(
        y_addr: Int64,
        scores_addr: Int64,
        ids_addr: Int64,
        w_addr: Int64,
        out_addr: Int64,
        lo: Int32,
        eps: fx.Float32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid % fx.Int32(_WAVE)
        wave = tid // fx.Int32(_WAVE)
        row = fx.Int64(gpu.block_id("x"))

        y_rs = rsrc(y_addr + row * fx.Int64(topk * row_bytes), topk * row_bytes)
        o_rs = rsrc(out_addr + row * fx.Int64(row_bytes), row_bytes)
        s_rs = rsrc(scores_addr + row * fx.Int64(topk * 4), topk * 4)
        i_rs = rsrc(ids_addr + row * fx.Int64(topk * 4), topk * 4)
        w_rs = rsrc(w_addr, row_bytes)

        shared = fx.SharedAllocator(static=False).allocate(waves * topk * 4)._ptr
        lds = fx.Int32(fx.ptrtoint(shared))

        byte = tid * fx.Int32(_VEC * 2)
        w = (
            fx.Vector(bld(w_rs, byte, 0, T.vec(4, T.i32)))
            .bitcast(fx.BFloat16)
            .to(fx.Float32)
        )
        sc_a = fx.Vector(bld(s_rs, fx.Int32(0), 0, T.vec(4, T.f32)))
        sc_b = fx.Vector(bld(s_rs, fx.Int32(16), 0, T.vec(4, T.f32)))
        scs = [sc_a[i] for i in range(4)] + [sc_b[i] for i in range(4)]
        id_a = fx.Vector(bld(i_rs, fx.Int32(0), 0, T.vec(4, T.i32)))
        id_b = fx.Vector(bld(i_rs, fx.Int32(16), 0, T.vec(4, T.i32)))
        ids = [id_a[i] for i in range(4)] + [id_b[i] for i in range(4)]

        scaled = []
        for s in range_constexpr(topk):
            rel = ids[s] - lo
            ok = (rel & fx.Int32(~(local - 1))) == fx.Int32(
                0
            )  # 0 <= rel < local (local is a power of two)
            off = ok.select(byte + fx.Int32(s * row_bytes), fx.Int32(oob))
            yv = (
                fx.Vector(bld(y_rs, off, 0, T.vec(4, T.i32)))
                .bitcast(fx.BFloat16)
                .to(fx.Float32)
            )
            scaled.append(yv * w)

        from flydsl.expr.typing import ReductionOp

        sq = []
        for s in range_constexpr(topk):
            sq.append((scaled[s] * scaled[s]).reduce(ReductionOp.ADD, fx.Float32(0.0)))
        vals = sq
        for off in (32, 16, 8):
            cond = (lane & fx.Int32(off)) != fx.Int32(0)
            n = len(vals) // 2
            vals = [
                cond.select(vals[j + n], vals[j])
                + cond.select(vals[j], vals[j + n]).shuffle_xor(off, _WAVE)
                for j in range(n)
            ]
        yy = vals[0]
        for off in (4, 2, 1):
            yy = yy + yy.shuffle_xor(off, _WAVE)
        if (lane & fx.Int32(7)) == fx.Int32(0):
            lds_st(
                lds, (wave * fx.Int32(topk) + (lane >> fx.Int32(3))) * fx.Int32(4), yy
            )
        gpu.barrier()

        acc = None
        for s in range_constexpr(topk):
            tot = fx.Float32(lds_ld(lds, fx.Int32(s * 4), T.f32))
            for wv in range_constexpr(1, waves):
                tot = tot + fx.Float32(
                    lds_ld(lds, fx.Int32((wv * topk + s) * 4), T.f32)
                )
            inv = fmath.rsqrt(tot * fx.Float32(1.0 / hidden) + eps)
            term = (scaled[s] * scs[s]) * inv
            acc = term if acc is None else acc + term
        out = acc.to(fx.BFloat16).bitcast(fx.Int32)
        bst(out, o_rs, byte, 0, 0)

    @flyc.jit
    def launch(
        y_addr: Int64,
        scores_addr: Int64,
        ids_addr: Int64,
        w_addr: Int64,
        out_addr: Int64,
        num_rows: Int32,
        lo: Int32,
        eps: fx.Float32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kernel(y_addr, scores_addr, ids_addr, w_addr, out_addr, lo, eps).launch(
            grid=(fx.Int64(num_rows), 1, 1), block=(threads, 1, 1), stream=stream
        )

    return launch


def combine_masked(y, scores, ids, lo, weight, eps, out):
    """y [M,8,4096] bf16 (rows of slots whose expert is not in [lo, lo+64) are NOT read), scores fp32 [M,8],
    ids int32 [M,8] -> out [M,4096] bf16 (the contiguous leading rows of a larger buffer are fine).
    """
    M = scores.shape[0]
    assert (
        y.dtype == torch.bfloat16
        and scores.dtype == torch.float32
        and ids.dtype == torch.int32
    )
    assert weight.dtype == torch.bfloat16 and out.dtype == torch.bfloat16
    assert (
        y.is_contiguous()
        and scores.is_contiguous()
        and ids.is_contiguous()
        and weight.is_contiguous()
    )
    assert (
        out.is_contiguous()
        and tuple(y.shape[1:]) == (TOP_K, HIDDEN)
        and y.shape[0] >= M
        and out.shape[0] >= M
    )
    assert ids.shape == scores.shape == (M, TOP_K) and weight.shape == (HIDDEN,)
    if M == 0:
        return out
    run, fx = _ensure_flydsl()
    fn = build_combine_masked(HIDDEN, TOP_K, LOCAL_EXPERTS)
    run(
        fn,
        y.data_ptr(),
        scores.data_ptr(),
        ids.data_ptr(),
        weight.data_ptr(),
        out.data_ptr(),
        M,
        int(lo),
        float(eps),
        fx.Stream(torch.cuda.current_stream()),
    )
    return out


# Fused pack / unpack of the gathered rows: one 2240 B row = 140 x 16 B chunks
# (a1 [0,2048), sc [2048,2176), ids [2176,2208), score [2208,2240)); 128 threads
# per row, one launch per layer, layout/dtype identical to the old copies.

_VEC_BYTES = 16
_ROW_VECS = ROW_BYTES // _VEC_BYTES  # 140
_PACK_THREADS = 128
_SC_VECS = SCALE_BYTES // _VEC_BYTES  # 8
_ID_VECS = ID_BYTES // _VEC_BYTES  # 2
_SCORE_VECS = SCORE_BYTES // _VEC_BYTES  # 2


@functools.cache
def _build_pack_kernel(pack: bool):
    """Single-launch pack / unpack of ``[a1 | sc | ids | scores]`` and the packed ``[num_rows, ROW_BF16]`` rows."""
    _ensure_flydsl()
    threads = _PACK_THREADS

    def ptr(addr):
        return fx.inttoptr(
            fx.PointerType.get(T.i32, fx.AddressSpace.Global, 16), fx.Int64(addr)
        )

    def move16(src, dst):
        fx.ptr_store(
            fx.ptr_load(ptr(src), result_type=T.vec(4, T.i32)),
            ptr(dst),
        )

    @flyc.kernel(
        name="muse_l3_pack" if pack else "muse_l3_unpack",
        known_block_size=[threads, 1, 1],
    )
    def kernel(
        a1_addr: Int64,
        sc_addr: Int64,
        ids_addr: Int64,
        scores_addr: Int64,
        packed_addr: Int64,
    ):
        tid = fx.Int64(gpu.thread_id("x"))
        row = fx.Int64(gpu.block_id("x"))
        byte = tid * fx.Int64(_VEC_BYTES)
        packed_row = packed_addr + row * fx.Int64(ROW_BYTES)
        # threads 0..127: the 128 a1 chunks that open every packed row
        if const_expr(pack):
            move16(a1_addr + row * fx.Int64(FP4_BYTES) + byte, packed_row + byte)
        else:
            move16(packed_row + byte, a1_addr + row * fx.Int64(FP4_BYTES) + byte)
        # threads 0..11: the 12 tail chunks (sc 0..7, ids 8..9, scores 10..11)
        if tid < fx.Int64(_SC_VECS + _ID_VECS + _SCORE_VECS):
            is_sc = tid < fx.Int64(_SC_VECS)
            is_scores = tid >= fx.Int64(_SC_VECS + _ID_VECS)
            off = is_sc.select(
                byte,
                is_scores.select(
                    byte - fx.Int64((_SC_VECS + _ID_VECS) * _VEC_BYTES),
                    byte - fx.Int64(_SC_VECS * _VEC_BYTES),
                ),
            )
            arr = is_sc.select(
                sc_addr + row * fx.Int64(SCALE_BYTES),
                ids_addr + row * fx.Int64(ID_BYTES),
            )
            arr = is_scores.select(scores_addr + row * fx.Int64(SCORE_BYTES), arr)
            dst = is_sc.select(
                packed_row + fx.Int64(_OFF_SC),
                packed_row + fx.Int64(_OFF_ID),
            )
            dst = is_scores.select(packed_row + fx.Int64(_OFF_SCORE), dst)
            if const_expr(pack):
                move16(arr + off, dst + off)
            else:
                move16(dst + off, arr + off)

    default_stream = fx.Stream(None)

    @flyc.jit
    def launch(
        a1_addr: Int64,
        sc_addr: Int64,
        ids_addr: Int64,
        scores_addr: Int64,
        packed_addr: Int64,
        num_rows: Int32,
        stream: fx.Stream = default_stream,
    ):
        kernel(a1_addr, sc_addr, ids_addr, scores_addr, packed_addr).launch(
            grid=(fx.Int64(num_rows), 1, 1), block=(threads, 1, 1), stream=stream
        )

    return launch


def _pack_ref(a1, sc, ids, scores, packed) -> None:
    """The original four strided PyTorch copies into ``packed``: the fallback for
    CPU / refused inputs and the GPU tests' reference."""
    a1 = a1 if a1.is_contiguous() else a1.contiguous()
    sc = sc if sc.is_contiguous() else sc.contiguous()
    u8 = packed.view(torch.uint8)
    u8[:, :_OFF_SC].copy_(a1.view(torch.uint8))
    u8[:, _OFF_SC:_OFF_ID].copy_(sc.view(torch.uint8))
    i32 = packed.view(torch.int32)
    i32[:, _OFF_ID // 4 : _OFF_SCORE // 4].copy_(ids.to(torch.int32))
    i32[:, _OFF_SCORE // 4 :].copy_(scores.float().view(torch.int32))


_ARRAY_SPEC = (
    (torch.uint8, FP4_BYTES),
    (torch.uint8, SCALE_BYTES),
    (torch.int32, TOP_K),
    (torch.float32, TOP_K),
)
_PK_SPEC = ((torch.bfloat16, ROW_BF16),)


def _row_arrays_ok(objs, spec, num_rows: int, dev, exact: bool) -> bool:
    """CUDA / device / contiguous / dtype / shape / 16-B alignment of one row array set."""
    if num_rows <= 0:
        return False
    for o, (dt, col) in zip(objs, spec):
        if not (
            o.is_cuda
            and o.device == dev
            and o.is_contiguous()
            and o.dtype == dt
            and o.dim() == 2
            and o.shape[1] == col
            and (o.shape[0] == num_rows if exact else o.shape[0] >= num_rows)
            and o.data_ptr() % 16 == 0
        ):
            return False
    return True


def _pack_kernel_ok(a1, sc, ids, scores, num_rows: int, packed=None) -> bool:
    """Whether the single-launch pack covers these arguments."""
    dev = a1.device
    if not _row_arrays_ok(
        (a1, sc, ids, scores), _ARRAY_SPEC, num_rows, dev, exact=True
    ):
        return False
    return packed is None or _row_arrays_ok(
        (packed,), _PK_SPEC, num_rows, dev, exact=True
    )


def _pack_launch(a1, sc, ids, scores, packed) -> None:
    run, fx = _ensure_flydsl()
    fn = _build_pack_kernel(True)
    run(
        fn,
        a1.data_ptr(),
        sc.data_ptr(),
        ids.data_ptr(),
        scores.data_ptr(),
        packed.data_ptr(),
        int(a1.shape[0]),
        fx.Stream(torch.cuda.current_stream()),
    )


def pack_arrays(a1, sc, ids, scores, packed=None):
    """Pack ``a1/sc/ids/scores`` (one row each) into ``packed [num_rows, ROW_BF16]`` bf16 bytes.

    Bit-identical to the original copies: ``ids`` is converted with
    ``to(torch.int32)`` and ``scores`` with ``float()`` first, then their 4-byte
    words are moved byte for byte.  A non-CUDA host, empty rows, a non-contiguous
    or non-standard-dtype input fall back to the PyTorch copies.
    """
    num_rows = a1.shape[0]
    ids32 = ids if ids.dtype == torch.int32 else ids.to(torch.int32)
    scores32 = scores if scores.dtype == torch.float32 else scores.float()
    if packed is None:
        packed = torch.empty(
            (num_rows, ROW_BF16), dtype=torch.bfloat16, device=a1.device
        )
    if _pack_kernel_ok(a1, sc, ids32, scores32, num_rows, packed):
        _pack_launch(a1, sc, ids32, scores32, packed)
        return packed
    _pack_ref(a1, sc, ids, scores, packed)
    return packed


def _unpack_ref_into(packed_all, num_rows: int, a1_b, sc_b, ids_b, scores_b) -> None:
    """The original four strided PyTorch copies out of ``packed_all[:num_rows]`` (fallback)."""
    packed = packed_all if packed_all.is_contiguous() else packed_all.contiguous()
    u8 = packed.view(torch.uint8)
    i32 = packed.view(torch.int32)
    a1_b[:num_rows].copy_(u8[:num_rows, :_OFF_SC])
    sc_b[:num_rows].copy_(u8[:num_rows, _OFF_SC:_OFF_ID])
    ids_b[:num_rows].copy_(i32[:num_rows, _OFF_ID // 4 : _OFF_SCORE // 4])
    scores_b.view(torch.int32)[:num_rows].copy_(i32[:num_rows, _OFF_SCORE // 4 :])


def _unpack_kernel_ok(packed_all, num_rows: int, out=None) -> bool:
    """Whether the single-launch unpack covers these arguments."""
    dev = packed_all.device
    if not _row_arrays_ok((packed_all,), _PK_SPEC, num_rows, dev, exact=False):
        return False
    return out is None or _row_arrays_ok(out, _ARRAY_SPEC, num_rows, dev, exact=False)


def _unpack_launch(packed_all, num_rows: int, a1_b, sc_b, ids_b, scores_b) -> None:
    run, fx = _ensure_flydsl()
    fn = _build_pack_kernel(False)
    run(
        fn,
        a1_b.data_ptr(),
        sc_b.data_ptr(),
        ids_b.data_ptr(),
        scores_b.data_ptr(),
        packed_all.data_ptr(),
        int(num_rows),
        fx.Stream(torch.cuda.current_stream()),
    )


def unpack_packed(packed_all, num_rows: int, out=None):
    """Unpack ``packed_all[:num_rows]`` into 4 contiguous raw arrays ``(a1_u8, sc_u8, ids_i32, scores_f32)``.

    ``out`` is an optional tuple of preallocated ``[>=num_rows, ...]`` buffers (the
    ``_State`` static workspace, so ``run`` saves the four allocations too);
    returns ``out_buf[:num_rows]`` views.  Non-CUDA / empty / non-contiguous inputs use
    the PyTorch copies.
    """
    if out is None:
        a1_b = torch.empty(
            (num_rows, FP4_BYTES), dtype=torch.uint8, device=packed_all.device
        )
        sc_b = torch.empty(
            (num_rows, SCALE_BYTES), dtype=torch.uint8, device=packed_all.device
        )
        ids_b = torch.empty(
            (num_rows, TOP_K), dtype=torch.int32, device=packed_all.device
        )
        scores_b = torch.empty(
            (num_rows, TOP_K), dtype=torch.float32, device=packed_all.device
        )
    else:
        a1_b, sc_b, ids_b, scores_b = out
    if num_rows:
        if _unpack_kernel_ok(packed_all, num_rows, (a1_b, sc_b, ids_b, scores_b)):
            _unpack_launch(packed_all, num_rows, a1_b, sc_b, ids_b, scores_b)
            return (
                a1_b[:num_rows],
                sc_b[:num_rows],
                ids_b[:num_rows],
                scores_b[:num_rows],
            )
        _unpack_ref_into(packed_all, num_rows, a1_b, sc_b, ids_b, scores_b)
    return a1_b[:num_rows], sc_b[:num_rows], ids_b[:num_rows], scores_b[:num_rows]


# ── experts on the prequantized, gathered rows ─────────────────────────────────────────


class _State:
    ybuf = None
    ones = None
    a1_buf = None
    sc_buf = None
    ids_buf = None
    scores_buf = None
    quant = None
    supported: ClassVar[dict] = {}
    logged = False
    seen: ClassVar[dict] = {}


def supported(mlp, world: int, rank: int) -> bool:
    """Whether this layer's experts are the MXFP4 EP4 ones the prequantized route is validated for (cached per layer)."""
    key = id(mlp)
    got = _State.supported.get(key)
    if got is not None:
        return got
    ok = False
    try:
        from aiter import dtypes

        from atom.model_ops.moe import Mxfp4MoEMethod

        ex = mlp.experts
        em = ex.expert_mask
        local = torch.nonzero(
            em[:256] > 0
        ).flatten()  # entry 256 is the sentinel of the dropped (-1) routes
        ok = (
            isinstance(ex.quant_method, Mxfp4MoEMethod)
            and ex.w13_weight.dtype == dtypes.fp4x2
            and ex.w2_weight.dtype == dtypes.fp4x2
            and ex.use_ep
            and ex.tp_size == 1
            and ex.dp_size == 1
            and ex.ep_size == world == 4
            and mlp.top_k == TOP_K
            and mlp.expert_dim == HIDDEN
            and em.numel() == 257
            and int(em[256]) == 0
            and local.numel() == LOCAL_EXPERTS
            and int(local[0]) == rank * LOCAL_EXPERTS
            and int(local[-1]) == rank * LOCAL_EXPERTS + LOCAL_EXPERTS - 1
            and not ex.has_bias
            and not getattr(ex.quant_method, "fp8_activations", False)
        )
    except Exception:  # noqa: BLE001 - reported by the caller's one-time log
        ok = False
    _State.supported[key] = ok
    _State.seen[ok] = _State.seen.get(ok, 0) + 1
    if ok and not _State.logged:
        _State.logged = True
        from aiter.dist.parallel_state import get_tp_group

        if get_tp_group().rank_in_group == 0:
            print(
                "[muse-moe] MXFP4 expert-input gather + prequantized top-8 experts + masked combine ENABLED "
                "(layers whose experts are not MXFP4 EP4 keep the bf16-gather path)",
                flush=True,
            )
    return ok


def pack(mlp, proj, ids, scores):
    """Norm + MXFP4 quantize this rank's rows and pack [fp4 | scales | ids | scores] into ``[num_rows, ROW_BF16]`` bf16."""
    from aiter import QuantType, dtypes
    from aiter.fused_moe import get_quant

    num_rows = proj.shape[0]
    pre_norm = mlp.pre_expert_norm
    h = torch.ops.muse_k1.pre_expert_norm_expand(
        proj, pre_norm.effective_weight, pre_norm.eps, 1
    )
    if _State.quant is None:
        _State.quant = get_quant(QuantType.per_1x32)
    a1, sc = _State.quant(h, quant_dtype=dtypes.fp4x2)
    assert tuple(a1.shape) == (num_rows, FP4_BYTES) and tuple(sc.shape) == (
        num_rows,
        SCALE_BYTES,
    ), (
        a1.shape,
        sc.shape,
    )
    return pack_arrays(a1, sc, ids, scores)


def run(mlp, packed_all, num_rows):
    """The experts of this rank on the gathered packed rows ``packed_all`` [>=num_rows, ROW_BF16].
    Returns ``(y [num_rows,8,4096] bf16, scores [num_rows,8] fp32, ids [num_rows,8] int32)``; y rows of slots whose expert is not local are
    NOT written (stale), ``combine_masked`` does not read them.  ``scores`` and
    ``ids`` (like ``y``) are views of the static ``_State`` workspace and stay
    valid until the next ``run`` call."""
    import aiter.fused_moe as fm
    from aiter import ActivationType, QuantType, dtypes
    from aiter.fused_moe import GateMode

    dev = packed_all.device
    if _State.ones is None or _State.ones.device != dev or _State.a1_buf is None:
        _State.ones = torch.ones((MAX_ROWS, TOP_K), dtype=torch.float32, device=dev)
        _State.ybuf = torch.empty(
            (MAX_ROWS, TOP_K, HIDDEN), dtype=torch.bfloat16, device=dev
        )
        _State.a1_buf = torch.empty(
            (MAX_ROWS, FP4_BYTES), dtype=torch.uint8, device=dev
        )
        _State.sc_buf = torch.empty(
            (MAX_ROWS, SCALE_BYTES), dtype=torch.uint8, device=dev
        )
        _State.ids_buf = torch.empty((MAX_ROWS, TOP_K), dtype=torch.int32, device=dev)
        _State.scores_buf = torch.empty(
            (MAX_ROWS, TOP_K), dtype=torch.float32, device=dev
        )
    assert num_rows <= MAX_ROWS, f"prefill experts: {num_rows} rows > {MAX_ROWS}"
    a1_u8, sc_u8, ids, scores = unpack_packed(
        packed_all,
        num_rows,
        out=(
            _State.a1_buf,
            _State.sc_buf,
            _State.ids_buf,
            _State.scores_buf,
        ),
    )
    a1 = a1_u8.view(dtypes.fp4x2)
    sc = sc_u8.view(dtypes.fp8_e8m0)
    ex = mlp.experts
    gate_mode = (
        GateMode.INTERLEAVE.value
        if getattr(ex.quant_method, "is_guinterleave", False)
        else GateMode.SEPARATED.value
    )
    inp = fm.fused_moe_prepare_stage2(
        a1,
        ex.w13_weight,
        ex.w2_weight,
        _State.ones[:num_rows],
        ids,
        expert_mask=ex.expert_mask,
        activation=ActivationType.Silu,
        quant_type=QuantType.per_1x32,
        w1_scale=ex.w13_weight_scale,
        w2_scale=ex.w2_weight_scale,
        a1_scale=sc,
        dtype=torch.bfloat16,
        gate_mode=gate_mode,
        swiglu_limit=getattr(ex, "swiglu_limit", 0.0) or 0.0,
        config_shape=(num_rows * TOP_K, 1),
    )
    y = fm.fused_moe_run_stage2(inp, per_slot=True, out=_State.ybuf[:num_rows])
    return y, scores, ids
