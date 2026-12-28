# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Prefill big step for Muse Spark TP4 + EP4: MXFP4 expert input gather and a masked combine.

The row-sharded prefill step of ``sp_prefill`` used to

    gather the bf16 pre-expert projection [S,4096] -> [t,4096]            (bf16 all-gather)
    pre-expert RMSNorm + top_k-fold row expansion -> slots [8t,4096] bf16  (fused norm + expand, 1.6 GB written)
    FusedMoE (top-1 over the 8t slots): quantize all 8t rows to MXFP4, sort, GEMM1, quantize, GEMM2 (zeroed 8t rows out)
    combine (read all 8t rows, 3/4 of them zero because the experts are on other ranks).

Here, per layer:

    norm + MXFP4 quantize the rank's own S rows (the quantizer is the one FusedMoE runs on the same rows),
    ONE all-gather of [fp4 row | e8m0 scales | expert ids | routing scores] (2240 B/row instead of 8192 B + 64 B),
    aiter's ``fused_moe_prepare_stage2`` / ``fused_moe_run_stage2(per_slot=True)`` (prequantized A, top-8 routes over the
    t gathered rows: no expansion, no 8t-row quantization, kernels and tuned config of the top-1 call via ``config_shape``),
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
    global gpu, range_constexpr, fmath, Int32, Int64, T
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
    from flydsl.expr import gpu, range_constexpr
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
        rows: Int32,
        lo: Int32,
        eps: fx.Float32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kernel(y_addr, scores_addr, ids_addr, w_addr, out_addr, lo, eps).launch(
            grid=(fx.Int64(rows), 1, 1), block=(threads, 1, 1), stream=stream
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


# ── experts on the prequantized, gathered rows ─────────────────────────────────────────


class _State:
    ybuf = None
    ones = None
    quant = None
    supported: ClassVar[dict] = {}
    logged = False
    seen: ClassVar[dict] = {}


_untuned_flydsl_reported: set = set()


def _silence_dead_lookup_warning() -> None:
    """``fused_moe_prepare_stage2`` selects the kernels from the top-1 shape (``config_shape``), but
    ``fused_moe_2stages`` still looks up the real (rows, top-8) shape once and discards the result
    (``_metadata_transform``); with no tuned row for it aiter logs "no tuned FlyDSL config ... heuristic"
    once per process.  The experts do run the tuned / heuristic top-1 rows.  Track the shape in a
    module-local set instead of writing aiter's private state; best effort.
    """
    try:
        from aiter import ActivationType, QuantType
        from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime

        keys = (
            get_gfx_runtime(),
            get_cu_num(),
            0,
            HIDDEN,
            HIDDEN,
            LOCAL_EXPERTS,
            TOP_K,
            ActivationType.Silu,
            "torch.bfloat16",
            "torch.float4_e2m1fn_x2",
            "torch.float4_e2m1fn_x2",
            str(QuantType.per_1x32),
            True,
            False,
        )
        _untuned_flydsl_reported.add(keys[:2] + keys[3:])
    except Exception:
        logger.debug("dead-lookup warning left as is", exc_info=True)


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
        _silence_dead_lookup_warning()
        from aiter.dist.parallel_state import get_tp_group

        if get_tp_group().rank_in_group == 0:
            print(
                "[muse-moe] MXFP4 expert-input gather + prequantized top-8 experts + masked combine ENABLED "
                "(layers whose experts are not MXFP4 EP4 keep the bf16-gather path)",
                flush=True,
            )
    return ok


def pack(mlp, proj, ids, scores):
    """Norm + MXFP4 quantize this rank's rows and pack [fp4 | scales | ids | scores] into ``[S, ROW_BF16]`` bf16."""
    from aiter import QuantType, dtypes
    from aiter.fused_moe import get_quant

    S = proj.shape[0]
    pre_norm = mlp.pre_expert_norm
    h = torch.ops.muse_k1.pre_expert_norm_expand(
        proj, pre_norm.effective_weight, pre_norm.eps, 1
    )
    if _State.quant is None:
        _State.quant = get_quant(QuantType.per_1x32)
    a1, sc = _State.quant(h, quant_dtype=dtypes.fp4x2)
    assert tuple(a1.shape) == (S, FP4_BYTES) and tuple(sc.shape) == (S, SCALE_BYTES), (
        a1.shape,
        sc.shape,
    )
    pk = torch.empty((S, ROW_BF16), dtype=torch.bfloat16, device=proj.device)
    u8 = pk.view(torch.uint8)
    u8[:, :_OFF_SC].copy_(a1.view(torch.uint8))
    u8[:, _OFF_SC:_OFF_ID].copy_(sc.view(torch.uint8))
    i32 = pk.view(torch.int32)
    i32[:, _OFF_ID // 4 : _OFF_SCORE // 4].copy_(ids.to(torch.int32))
    i32[:, _OFF_SCORE // 4 :].copy_(scores.float().view(torch.int32))
    return pk


def run(mlp, pk_all, t):
    """The experts of this rank on the gathered packed rows ``pk_all`` [>=t, ROW_BF16].
    Returns ``(y [t,8,4096] bf16, scores [t,8] fp32, ids [t,8] int32)``; y rows of slots whose expert is not local are
    NOT written (stale), ``combine_masked`` does not read them."""
    import aiter.fused_moe as fm
    from aiter import ActivationType, QuantType, dtypes
    from aiter.fused_moe import GateMode

    dev = pk_all.device
    u8 = pk_all.view(torch.uint8)
    i32 = pk_all.view(torch.int32)
    a1 = u8[:t, :_OFF_SC].contiguous().view(dtypes.fp4x2)
    sc = u8[:t, _OFF_SC:_OFF_ID].contiguous().view(dtypes.fp8_e8m0)
    ids = i32[:t, _OFF_ID // 4 : _OFF_SCORE // 4].contiguous()
    scores = i32[:t, _OFF_SCORE // 4 :].contiguous().view(torch.float32)
    if _State.ones is None or _State.ones.device != dev:
        _State.ones = torch.ones((MAX_ROWS, TOP_K), dtype=torch.float32, device=dev)
        _State.ybuf = torch.empty(
            (MAX_ROWS, TOP_K, HIDDEN), dtype=torch.bfloat16, device=dev
        )
    assert t <= MAX_ROWS, f"prefill experts: {t} rows > {MAX_ROWS}"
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
        _State.ones[:t],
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
        config_shape=(t * TOP_K, 1),
    )
    y = fm.fused_moe_run_stage2(inp, per_slot=True, out=_State.ybuf[:t])
    return y, scores, ids
