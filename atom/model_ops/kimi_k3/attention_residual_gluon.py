# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""gfx1250 Gluon: Kimi-K3's AttnRes mix with its consumer's per-1x128 FP8 quant
(E8M0 scales) folded into the store.

On decode an attention-side AttnRes site feeds a block-FP8 GEMM (the KDA
``in_proj``, the MLA ``fused_qkv_a_proj`` and ``g_proj``): aiter's
``attn_res_gate`` stores the normed row in bf16 and ``per_1x128_e8m0_quant``
then reads it back and quantizes it, one launch more per layer. This is aiter's
``attn_res_gate_chunk_kernel_gfx1250`` (one program per token, the block rows
in flight through TDM) with its ``_finish`` replaced: the mix and its output
RMSNorm as aiter computes them (aiter's own helpers, at aiter's num_warps, so
the same FP32 operations in the same order), the row rounded to the
activation dtype -- the bf16 the unfused kernel stores -- then each 128-column
group quantized as ``per_1x128_e8m0_quant`` does: an E8M0 scale rounded up
from ``amax / 448``, the power-of-two multiply, the FP8 cast. The fp8 bytes and
the scale bytes are the unfused pair's.

Only the chunk kernel: rows past what one program a CU holds keep the unfused
pair (``serves``), where aiter switches to its persistent stream kernel.
"""

from __future__ import annotations

import functools

import torch
from aiter.ops.triton._gluon_kernels.gfx1250.fusions.attn_res import (
    _chunks_add,
    _chunks_f32,
    _chunks_global,
    _chunks_lds,
    _score,
    _step,
)
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.language import PropagateNan

_PROPAGATE_NAN = gl.constexpr(PropagateNan.ALL)  # keep NaN through the FP8 clamp
GROUP_SIZE = 128  # per_1x128: one E8M0 scale per 128 columns of a row
_GROUP = gl.constexpr(GROUP_SIZE)


@gluon.jit
def _group_quant_store(
    y,
    t,
    o,
    o_scale,
    offs,
    c,
    stride_s_t,
    stride_s_g,
    D: gl.constexpr,
    FP8_MAX: gl.constexpr,
    CW: gl.constexpr,
):
    """Quantize chunk ``c`` of row ``t`` (``y``: FP32 values already rounded to
    the activation dtype, layout ``offs``'s) per 128 columns and store it with
    its E8M0 codes. ``triton_e8m0_quant.fp8_e8m0_group_scale`` (Gluon cannot
    call a Triton helper)."""
    gl.static_assert(CW % _GROUP == 0)
    # [groups, lanes of a group, elements of a lane]: the row layout puts 8
    # consecutive elements in a lane and 16 lanes on a group.
    g = gl.reshape(gl.abs(y), [CW // _GROUP, _GROUP // 8, 8])
    amax = gl.max(gl.max(g, axis=2), axis=1)
    amax = gl.minimum(gl.maximum(amax, 1e-10), 448.0 * 2.0**119)
    bits = (amax * (1.0 / FP8_MAX)).to(gl.uint32, bitcast=True)
    code = (bits >> 23) & 0xFF
    code += ((code < 0xFF) & ((bits & 0x7FFFFF) != 0)).to(gl.uint32)
    multiplier = ((254 - code) << 23).to(gl.float32, bitcast=True)
    # each group's multiplier and code back on its elements, in the row layout
    m = gl.expand_dims(gl.expand_dims(multiplier, 1), 2)
    m = gl.reshape(gl.broadcast(m, g)[0], [CW])
    m = gl.convert_layout(m, y.type.layout, assert_trivial=True)
    k = gl.expand_dims(gl.expand_dims(code, 1), 2)
    k = gl.reshape(gl.broadcast(k, g)[0], [CW])
    k = gl.convert_layout(k, y.type.layout, assert_trivial=True)
    q = y * m
    q = gl.maximum(q, -FP8_MAX, propagate_nan=_PROPAGATE_NAN)
    q = gl.minimum(q, FP8_MAX, propagate_nan=_PROPAGATE_NAN)
    gl.amd.cdna5.buffer_store(q.to(o.dtype.element_ty), o + t * D, offs + c * CW)
    # the group's first lane stores its code
    col = offs + c * CW
    gl.store(
        o_scale + t * stride_s_t + (col // _GROUP) * stride_s_g,
        k.to(gl.uint8),
        mask=(col % _GROUP) == 0,
    )


@gluon.jit
def _finish_e8m0(
    b_o,
    b_acc,
    b_ow,
    t,
    o,
    o_scale,
    offs,
    stride_s_t,
    stride_s_g,
    ACT_DTYPE: gl.constexpr,
    D: gl.constexpr,
    out_eps,
    FP8_MAX: gl.constexpr,
    NCH: gl.constexpr,
    CW: gl.constexpr,
):
    """aiter's ``_finish`` with HAS_ONORM up to its store, then the row rounded
    to ``ACT_DTYPE`` (what that store writes) and quantized per 128 columns."""
    inv_acc = 1.0 / b_acc
    z = (b_o[0] * inv_acc,)
    for c in gl.static_range(1, NCH):
        z = z + (b_o[c] * inv_acc,)
    b_o = z
    sq = b_o[0] * b_o[0]
    for c in gl.static_range(1, NCH):
        sq = gl.fma(b_o[c], b_o[c], sq)
    rstd = gl.rsqrt(gl.fma(gl.sum(sq, axis=0), 1.0 / D, out_eps))
    for c in gl.static_range(NCH):
        y = (b_o[c] * rstd * b_ow[c]).to(ACT_DTYPE).to(gl.float32)
        _group_quant_store(
            y, t, o, o_scale, offs, c, stride_s_t, stride_s_g, D, FP8_MAX, CW
        )


def _attn_res_gate_e8m0_chunk_kernel(
    res_packed,
    prefix,
    w,
    ow,
    o,
    o_scale,
    add_hidden,
    add_hidden2,
    prefix_out,
    B,
    stride_res_n,
    stride_res_l,
    stride_s_t,
    stride_s_g,
    eps,
    out_eps,
    scale,
    FP8_MAX: gl.constexpr,
    D: gl.constexpr,
    BD: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    PREFETCH: gl.constexpr,
    DO_ADD: gl.constexpr,
    DO_ADD2: gl.constexpr,
    WRITE_PREF: gl.constexpr,
):
    """aiter's ``_attn_res_gate_chunk_kernel_gfx1250`` with HAS_ONORM, its
    store replaced by ``_finish_e8m0``; ``o`` is FP8 and ``o_scale`` the E8M0
    bytes (group ``g`` of row ``t`` at ``t * stride_s_t + g * stride_s_g``)."""
    CW: gl.constexpr = 256 * NUM_WARPS
    NCH: gl.constexpr = D // CW
    gl.static_assert(NCH * CW == D)
    gl.static_assert(D <= BD)
    layout: gl.constexpr = gl.BlockedLayout([8], [32], [NUM_WARPS], [0])
    t = gl.program_id(0).to(gl.int64)
    offs = gl.arange(0, CW, layout=layout)
    b_qw = _chunks_f32(_chunks_global(w, offs, NCH, CW), NCH)
    ps_raw = _chunks_global(prefix + t * D, offs, NCH, CW)
    if DO_ADD:
        hs_raw = _chunks_global(add_hidden + t * D, offs, NCH, CW)
    if DO_ADD2:
        hs2_raw = _chunks_global(add_hidden2 + t * D, offs, NCH, CW)

    shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=res_packed + t * stride_res_n,
        shape=(B, D),
        strides=(stride_res_l, 1),
        block_shape=(1, BD),
        layout=shared,
    )
    rows = gl.allocate_shared_memory(
        res_packed.dtype.element_ty, [PREFETCH + 1, 1, BD], shared
    )
    for j in gl.static_range(PREFETCH):
        gl.amd.cdna5.tdm.async_load(desc, [j, 0], rows.index(j), pred=j < B)

    ps = _chunks_f32(ps_raw, NCH)
    if DO_ADD:
        ps = _chunks_add(ps, _chunks_f32(hs_raw, NCH), NCH)
    if DO_ADD2:
        ps = _chunks_add(ps, _chunks_f32(hs2_raw, NCH), NCH)
    if WRITE_PREF:
        for c in gl.static_range(NCH):
            gl.amd.cdna5.buffer_store(
                ps[c].to(prefix_out.dtype.element_ty), prefix_out + t * D, offs + c * CW
            )
    # The prefix is the first softmax term.
    b_m = _score(ps, b_qw, D, eps, scale, NCH)
    b_acc = gl.full([], 1.0, dtype=gl.float32)
    b_o = ps
    for i_l in range(B):
        gl.amd.cdna5.tdm.async_wait(PREFETCH - 1)
        gl.amd.cdna5.tdm.async_load(
            desc,
            [i_l + PREFETCH, 0],
            rows.index((i_l + PREFETCH) % (PREFETCH + 1)),
            pred=i_l + PREFETCH < B,
        )
        v = _chunks_lds(rows.index(i_l % (PREFETCH + 1)), layout, NCH, CW, BD)
        b_m, b_acc, b_o = _step(b_m, b_acc, b_o, v, b_qw, D, eps, scale, NCH)
    # one row for all tokens (an L2 hit), so it needs no early load
    b_ow = _chunks_f32(_chunks_global(ow, offs, NCH, CW), NCH)
    _finish_e8m0(
        b_o,
        b_acc,
        b_ow,
        t,
        o,
        o_scale,
        offs,
        stride_s_t,
        stride_s_g,
        prefix.dtype.element_ty,
        D,
        out_eps,
        FP8_MAX,
        NCH,
        CW,
    )


# As aiter's pair: B specialized (decode, up to two programs a CU), and B as a
# runtime value (fewer VGPRs, more programs a CU).
attn_res_gate_e8m0_chunk_kernel = gluon.jit(_attn_res_gate_e8m0_chunk_kernel)
attn_res_gate_e8m0_chunk_rt_kernel = gluon.jit(do_not_specialize=["B"])(
    _attn_res_gate_e8m0_chunk_kernel
)


@functools.cache
def _aiter_gate():
    """aiter's chunk-kernel choices, so this kernel runs where and as aiter's
    unfused one does: (num_warps, supports(bank, D), device counts, prefetch).
    None where this aiter build does not have them (the caller then keeps the
    unfused pair)."""
    try:
        from aiter.ops.triton.fusions import attn_res as gate
    except ImportError:
        return None
    names = (
        "_GATE_TDM_NUM_WARPS",
        "_gate_tdm_supports",
        "_device_counts",
        "_gate_chunk_prefetch",
    )
    if not all(getattr(gate, name, None) is not None for name in names):
        return None
    return tuple(getattr(gate, name) for name in names)


def serves(
    prefix: torch.Tensor,
    bank: torch.Tensor,
    add_hidden: torch.Tensor | None,
    add_hidden2: torch.Tensor | None,
) -> bool:
    """Whether ``attn_res_gate_e8m0`` takes this mix: what aiter's chunk kernel
    takes (a bf16 / fp16 bank of B >= 1 aligned rows, D a multiple of its
    layout width), at fewer rows than two programs a CU -- where aiter runs
    the chunk kernel rather than its stream kernel."""
    aiter_gate = _aiter_gate()
    if aiter_gate is None:
        return False
    num_warps, supports, device_counts, _ = aiter_gate
    n, d = prefix.shape
    if bank.dim() != 3 or bank.shape[0] != n or bank.shape[2] != d:
        return False
    if d % (256 * num_warps) or d % GROUP_SIZE or not supports(bank, d):
        return False
    if any(
        t is not None and (t.shape != prefix.shape or t.dtype != bank.dtype)
        for t in (prefix, add_hidden, add_hidden2)
    ):
        return False
    cus, _ = device_counts(bank.device.index)
    return 0 < n < 2 * cus


def attn_res_gate_e8m0(
    prefix: torch.Tensor,
    bank: torch.Tensor,
    score_weight: torch.Tensor,
    eps: float,
    add_hidden: torch.Tensor | None,
    add_hidden2: torch.Tensor | None,
    out_norm_weight: torch.Tensor,
    out_eps: float,
    quant_dtype: torch.dtype,
    col_major: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(fp8 [N, D], E8M0 scale [N, D / 128], prefix_out)``: aiter's
    ``attn_res_gate(..., backend="arch")`` followed by
    ``per_1x128_e8m0_quant`` in one launch. ``col_major`` stores the scale
    transposed, as the preshuffle GEMM reads it (a ``[D / 128, N]`` buffer
    viewed as ``[N, D / 128]``, like aiter's). ``prefix_out`` is the summed
    prefix with ``add_hidden``, else ``prefix``. ``serves`` must hold."""
    num_warps, _, device_counts, chunk_prefetch = _aiter_gate()
    n, d = prefix.shape
    b = bank.shape[1]
    groups = d // GROUP_SIZE
    prefix = prefix.contiguous()
    do_add = add_hidden is not None
    do_add2 = add_hidden2 is not None
    hs = add_hidden.contiguous() if do_add else prefix
    hs2 = add_hidden2.contiguous() if do_add2 else prefix
    prefix_out = torch.empty_like(prefix) if do_add else prefix
    y = torch.empty((n, d), dtype=quant_dtype, device=prefix.device)
    scale = torch.empty(
        (groups, n) if col_major else (n, groups),
        dtype=torch.uint8,
        device=prefix.device,
    )
    bd = max(256 * num_warps, 1 << (d - 1).bit_length())
    cus, lds = device_counts(bank.device.index)
    prefetch = chunk_prefetch(n, cus, lds, bd * bank.element_size())
    kernel = (
        attn_res_gate_e8m0_chunk_kernel
        if prefetch > 2
        else attn_res_gate_e8m0_chunk_rt_kernel
    )
    res_stride_n, res_stride_l, _ = bank.stride()
    kernel[(n,)](
        bank,
        prefix,
        score_weight,
        out_norm_weight,
        y,
        scale,
        hs,
        hs2,
        prefix_out,
        b,
        res_stride_n,
        res_stride_l,
        1 if col_major else groups,
        n if col_major else 1,
        float(eps),
        float(out_eps),
        1.0,
        FP8_MAX=float(torch.finfo(quant_dtype).max),
        D=d,
        BD=bd,
        NUM_WARPS=num_warps,
        PREFETCH=prefetch,
        DO_ADD=do_add,
        DO_ADD2=do_add2,
        WRITE_PREF=do_add,
        num_warps=num_warps,
    )
    return y, scale.view(n, groups).view(torch.float8_e8m0fnu), prefix_out
