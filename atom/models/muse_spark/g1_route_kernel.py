# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Route kernel with the router GEMM's split-K reduction folded in (gfx950, 256 experts, top-8).

Input is not the finished logits but the deterministic split-K partials of the router GEMM over the hi/lo bf16 split of the fp32 router weight:
``p fp32 [KS, rows, 512]`` where columns 0..255 are  x . hi(w)  and 256..511 are  x . lo(w)  for one K slice each (plain stores, no atomics).
    logit[e] = (sum_{k<KS} p[k, row, e]) + (sum_{k<KS} p[k, row, 256 + e])      (fixed order, identical on every rank and every run)
The rest matches the reference route kernel (sigmoid(logit * multiplier), top-8 of score + bias with lowest-expert tie break, normalised weights), see
k2_route_kernel.py for the arithmetic notes.  One wave a row; the row count is a launch argument (one binary per KS serves every graph size).
"""

from functools import cache

_flydsl_ready = False


def _ensure_flydsl() -> None:
    """Import FlyDSL and its AITER helpers on first kernel build."""
    global _flydsl_ready, flyc, fx, kernel_signature
    global bld, rsrc, ptr_buf_tensor, llvm
    global Float32, Int32, Int64, const_expr, range_constexpr, T
    if _flydsl_ready:
        return
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels.kernels_common import kernel_signature
    from aiter.ops.flydsl.kernels.mega_moe_tp.common import bld, rsrc
    from aiter.ops.flydsl.kernels.tensor_shim import ptr_buf_tensor
    from flydsl._mlir.dialects import llvm
    from flydsl.expr import Float32, Int32, Int64, const_expr, range_constexpr
    from flydsl.expr.typing import T

    _flydsl_ready = True


WAVE = 64
EXPERTS = 256
TOPK = 8
PER_LANE = EXPERTS // WAVE  # 4: lane l owns experts 4l .. 4l+3
WAVES_PER_BLOCK = 4
# Merged [pre_expert_proj | router hi | router lo] FP32 GEMM output layout (Muse Spark 4096-wide expert space).
MERGED_HIDDEN = 4096
MERGED_COLS = MERGED_HIDDEN + 2 * EXPERTS  # 4608
MERGED_ROW_BYTES = MERGED_COLS * 4  # 18432 bytes
_MERGED_HI_OFF = MERGED_HIDDEN * 4  # 16384 bytes; lo at +EXPERTS*4
MULT = 0.17677669529663687  # output_multiplier (architecture constant of Muse-Spark)
_NEG_MULT = -MULT
_LOG2E = 1.4426950216293335  # fp32(log2 e), the constant Triton folds in
_ROUTE_EPS = 1e-15
_NEG_INF = float("-inf")
# sorting network for 4 items; pairs (p, q) p < q put the larger key at p
_SORT4 = ((0, 1), (2, 3), (0, 2), (1, 3), (1, 2))


def _hw(x, name):
    # Raw intrinsic (see the aiter template): fx math ops expand to IEEE sequences.
    return Float32(llvm.call_intrinsic(T.f32, name, [x.ir_value()], [], []))


def _dpp_reduce_max(value):
    # Wave max via the six v_max_f32 DPP controls of the aiter sqrtsoftplus_topk
    # kernel (multithread_reduce_max_dpp<64>).  Keep the `s_nop 1`: without it a
    # DPP read can see the previous instruction's stale lane.  Raw asm because fx
    # has no DPP max with row_bcast.
    for control in ("quad_perm:[1,0,3,2]", "quad_perm:[2,3,0,1]",
                    "row_half_mirror", "row_mirror", "row_bcast:15", "row_bcast:31"):  # fmt: skip
        value = Float32(llvm.inline_asm(
            T.f32, [value.ir_value()],
            "s_nop 1\nv_max_f32 $0, $1, $1 " + control + " row_mask:0xf bank_mask:0xf bound_ctrl:1",
            "=v,v", has_side_effects=False, is_align_stack=False))  # fmt: skip
    return Int32(
        fx.rocdl.readlane(T.i32, value.bitcast(Int32).ir_value(), Int32(63).ir_value())
    ).bitcast(Float32)


def _readlane_f32(x, lane):
    return Int32(
        fx.rocdl.readlane(T.i32, x.bitcast(Int32).ir_value(), lane.ir_value())
    ).bitcast(Float32)


def _scalar_sigmoid(xv):
    # == Inductor's tl.sigmoid(x * 0.17677669529663687): (x * -c) * log2e, v_exp_f32,
    # 1 + e, exact 1/(1+e).  Exhaustively checked against Inductor.
    t = xv * Float32(_NEG_MULT)
    t = t * Float32(_LOG2E)
    e = _hw(t, "llvm.amdgcn.exp2.f32")
    return Float32(1.0) / (e + Float32(1.0))


@cache
def build_g1_route_module(ks: int, wpb: int = WAVES_PER_BLOCK, merged: bool = False):
    """``wpb`` rows a workgroup (one wave a row): the launch geometry, a tuning knob only.

    ``merged=True`` reads the single-row-strided FP32 merged GEMM output ``[rows, 4608]``
    (hi at columns 4096..4351, lo at 4352..4607) instead of the split-K partials
    ``[ks, rows, 512]``: one 16-byte load of hi and one of lo per lane, added directly in
    place of the fixed-order split-K reduction (``ks`` is ignored; pass 1).
    """
    _ensure_flydsl()
    eff_ks = 1 if merged else ks
    name = (
        f"muse_g1_route_merged_w{wpb}_" if merged else f"muse_g1_route_ks{ks}_w{wpb}_"
    ) + kernel_signature(e=EXPERTS, k=TOPK)

    @flyc.kernel(name=name, known_block_size=[WAVE * wpb, 1, 1])
    def route_kernel(
        x: Int64,
        bias: Int64,
        out_w: Int64,
        out_i: Int64,
        rows: Int32,
    ):
        p_rs = rsrc(x, 1 << 30)
        bias_buf = ptr_buf_tensor(bias, elem=Float32)
        w_buf = ptr_buf_tensor(out_w, elem=Float32)
        i_buf = ptr_buf_tensor(out_i, elem=Int32)
        tid = fx.thread_idx.x
        lane = tid & Int32(WAVE - 1)
        row = fx.block_idx.x * Int32(wpb) + (tid >> Int32(6))
        if row < rows:
            if const_expr(merged):
                # this lane's 4 experts in the merged row: hi columns 4096..4351, lo 4352..4607
                base = (
                    row * Int32(MERGED_ROW_BYTES)
                    + Int32(_MERGED_HI_OFF)
                    + lane * Int32(PER_LANE * 4)
                )
                his = [fx.Vector(bld(p_rs, base, 0, T.vec(4, T.f32)))]
                los = [
                    fx.Vector(bld(p_rs, base + Int32(EXPERTS * 4), 0, T.vec(4, T.f32)))
                ]
            else:
                # the split-K partials of this lane's 4 experts: one 16-byte load per (K slice, hi|lo), all independent, summed in a fixed order
                his, los = [], []
                for k_ in range_constexpr(ks):
                    base = (
                        (Int32(k_) * rows + row) * Int32(2 * EXPERTS)
                        + lane * Int32(PER_LANE)
                    ) * Int32(4)
                    his.append(fx.Vector(bld(p_rs, base, 0, T.vec(4, T.f32))))
                    los.append(
                        fx.Vector(
                            bld(p_rs, base + Int32(EXPERTS * 4), 0, T.vec(4, T.f32))
                        )
                    )
            vals, scs, ids = [], [], []
            for j in range_constexpr(PER_LANE):
                e = lane * Int32(PER_LANE) + Int32(j)
                hi = his[0][j]
                lo = los[0][j]
                for k_ in range_constexpr(1, eff_ks):
                    hi = hi + his[k_][j]
                    lo = lo + los[k_][j]
                s = _scalar_sigmoid(hi + lo)
                key = s + bias_buf[e]
                # NaN never wins (padding rows may hold garbage); torch ranks NaN first.
                key = fx.isnan(key).select(Float32(_NEG_INF), key)
                vals.append(key)
                scs.append(s)
                ids.append(e)
            # per-lane sort, larger key first, lower expert first among equal keys
            for p, q in _SORT4:
                swap = (vals[q] > vals[p]) | ((vals[q] == vals[p]) & (ids[q] < ids[p]))
                vp, vq = swap.select(vals[q], vals[p]), swap.select(vals[p], vals[q])
                sp, sq = swap.select(scs[q], scs[p]), swap.select(scs[p], scs[q])
                ip, iq = swap.select(ids[q], ids[p]), swap.select(ids[p], ids[q])
                vals[p], vals[q], scs[p], scs[q], ids[p], ids[q] = (
                    vp,
                    vq,
                    sp,
                    sq,
                    ip,
                    iq,
                )
            win_s, win_i = [], []
            for k in range_constexpr(TOPK):
                best = _dpp_reduce_max(vals[0])
                # lowest lane among those whose head equals the max (= lowest expert)
                mask = Int64(fx.rocdl.ballot(T.i64, (vals[0] == best).ir_value()))
                win = Int32(fx.cttz(mask))
                win = (mask == Int64(0)).select(Int32(0), win)
                win_i.append(
                    Int32(fx.rocdl.readlane(T.i32, ids[0].ir_value(), win.ir_value()))
                )
                win_s.append(_readlane_f32(scs[0], win))
                won = lane == win
                for j in range_constexpr(PER_LANE - 1):
                    vals[j] = won.select(vals[j + 1], vals[j])
                    scs[j] = won.select(scs[j + 1], scs[j])
                    ids[j] = won.select(ids[j + 1], ids[j])
                vals[PER_LANE - 1] = won.select(Float32(_NEG_INF), vals[PER_LANE - 1])
            p = win_s
            total = ((p[0] + p[4]) + (p[2] + p[6])) + ((p[1] + p[5]) + (p[3] + p[7]))
            den = total + Float32(_ROUTE_EPS)
            if lane < TOPK:
                my_i = win_i[7]
                my_s = win_s[7]
                for k in range_constexpr(TOPK - 1):
                    my_i = (lane == k).select(win_i[k], my_i)
                    my_s = (lane == k).select(win_s[k], my_s)
                out_at = row * Int32(TOPK) + lane
                w_buf[out_at] = my_s / den
                i_buf[out_at] = my_i

    @flyc.jit
    def launch(
        x: Int64,
        bias: Int64,
        out_w: Int64,
        out_i: Int64,
        rows: Int32,
        stream: fx.Stream,
    ):
        blocks = (rows + Int32(wpb - 1)) // Int32(wpb)
        route_kernel(x, bias, out_w, out_i, rows).launch(
            grid=(blocks, 1, 1), block=(WAVE * wpb, 1, 1), stream=stream
        )

    launch.func.__name__ = f"launch_{name}"
    return launch
