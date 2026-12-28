# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Work-balanced split-KV verify attention for the Muse full-attention layers (gfx950, gluon kernel, fp8 KV).

Verify batches (q_len 8, one 64-row query block per sequence and KV head) over long, very uneven contexts (1k-335k tokens).
aiter cuts every sequence into the same number of KV segments, so the segment of the longest sequence decides the kernel time.
Here the segment length is the same for every sequence and is computed on the device from the whole batch KV tiles
(plan kernel, one program):  T = max(ceil(total_tiles * kv_heads / TARGET_PROGRAMS), MIN_TILES)  tiles per segment.
A sequence of t tiles gets ceil(t / T) slots; the slots of all sequences are laid out flat (prefix table) and the main kernel
(gluon BALANCED mode) runs a static grid (kv_heads, SLOTS) whose spare slots exit at once, so a CUDA graph keeps one grid for
every length distribution.  Partials are compact [slot, kv_head, BLOCK_M, head_size]; the reduce (one program per token and query
head) merges the live slots of its sequence.  The result equals aiter's split attention up to the fp32 merge order.
"""

import torch
import triton
import triton.language as tl

# Provenance: ATOM's in-repo Triton fork.  Its `_head_rms_gate` is the
# Triton epilogue kernel (head RMSNorm x sigmoid); the development-arm
# balanced verify imports it locally so it does not depend on aiter's
# Triton gate hooks.  This module is a development/comparison arm only; the
# FlyDSL router owns the production balanced verify path.
from atom.models.muse_spark.triton import _head_rms_gate

D1_TARGET_PROGRAMS = (
    896  # programs (slots x kv heads) the plan aims at with >= 6 live sequences
)
D1_TARGET_MID = 1024  # with 2..5 live sequences
D1_TARGET_ONE = 512  # with 1 live sequence   (measured optima of the real decode-time KV sets, B=1..13)
D1_MID_MAX_SEQS = 5
D1_MIN_TILES = (
    8  # a segment is never shorter than this many tiles (fixed per-program cost)
)
D1_REDUCE_SEG_BLOCK = 32
D1_REDUCE_WARPS = 1
D1_Q_LEN = 8

_logged = False
D1_CFG_OVERRIDE = {}  # attn_3d config keys to override (empty by default)


@triton.jit
def _d1_reduce_kernel(
    out_ptr,
    pacc_ptr,
    pm_ptr,
    pl_ptr,
    seq_lens_ptr,
    num_seqs,
    out_stride_0,
    out_stride_1,
    gate_ptr,
    gate_stride_0,
    Q_LEN: tl.constexpr,
    NQ: tl.constexpr,
    KVH: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HEAD: tl.constexpr,
    SEG_BLOCK: tl.constexpr,
    TILE: tl.constexpr,
    TARGET: tl.constexpr,
    TARGET_MID: tl.constexpr,
    TARGET_ONE: tl.constexpr,
    MID_MAX_SEQS: tl.constexpr,
    MIN_TILES: tl.constexpr,
    GATE_EPS: tl.constexpr,
):
    t = tl.program_id(0)
    h = tl.program_id(1)
    seq = t // Q_LEN
    qi = t % Q_LEN
    kvh = h // NQ
    m = qi * NQ + (h % NQ)
    # same plan as the main kernel: tiles per segment from the whole batch, slots of the earlier sequences, slots of this one
    total = 0
    nlive = 0
    for i in range(num_seqs):
        ln = tl.load(seq_lens_ptr + i).to(tl.int32)
        total += (ln + TILE - 1) // TILE
        nlive += (ln > 0).to(tl.int32)
    one = (nlive <= 1).to(tl.int32)
    mid = ((nlive > 1) & (nlive <= MID_MAX_SEQS)).to(tl.int32)
    prog = one * TARGET_ONE + mid * TARGET_MID + (1 - one - mid) * TARGET
    seg = tl.maximum((total * KVH + prog - 1) // prog, MIN_TILES)
    s0 = 0
    for i in range(seq):
        s0 += (
            (tl.load(seq_lens_ptr + i).to(tl.int32) + TILE - 1) // TILE + seg - 1
        ) // seg
    n = ((tl.load(seq_lens_ptr + seq).to(tl.int32) + TILE - 1) // TILE + seg - 1) // seg
    offs_s = tl.arange(0, SEG_BLOCK)
    offs_d = tl.arange(0, HEAD)
    gmax = float("-inf")
    for c in range(0, n, SEG_BLOCK):
        sl = c + offs_s
        row = ((s0 + sl) * KVH + kvh) * BLOCK_M + m
        mv = tl.load(pm_ptr + row, mask=sl < n, other=float("-inf"))
        gmax = tl.maximum(gmax, tl.max(mv, axis=0))
    gexp = 0.0
    acc = tl.zeros([HEAD], dtype=tl.float32)
    for c in range(0, n, SEG_BLOCK):
        sl = c + offs_s
        live = sl < n
        row = ((s0 + sl) * KVH + kvh) * BLOCK_M + m
        mv = tl.load(pm_ptr + row, mask=live, other=float("-inf"))
        w = tl.math.exp2(mv - gmax)
        lv = tl.load(pl_ptr + row, mask=live, other=0.0)
        gexp += tl.sum(lv * w, axis=0)
        av = tl.load(
            pacc_ptr + row[:, None].to(tl.int64) * HEAD + offs_d[None, :],
            mask=live[:, None],
            other=0.0,
        )
        acc += tl.sum(av * w[:, None], axis=0)
    res = tl.where(gexp == 0.0, 0.0, acc / gexp)
    res = res.to(out_ptr.type.element_ty)
    if (
        GATE_EPS > 0.0
    ):  # Muse's attention-output epilogue (head RMSNorm x sigmoid(gate)) in the same launch
        g = tl.load(gate_ptr + t.to(tl.int64) * gate_stride_0 + h * HEAD + offs_d).to(
            tl.float32
        )
        res = _head_rms_gate(res.to(tl.float32), g, GATE_EPS, HEAD).to(
            out_ptr.type.element_ty
        )
    tl.store(out_ptr + t.to(tl.int64) * out_stride_0 + h * out_stride_1 + offs_d, res)


def _applicable(ua, q, k, v, out, seqused_k, max_seqlen_q, window_size):
    if max_seqlen_q != D1_Q_LEN or window_size[0] >= 0:
        return False
    num_seqs = seqused_k.shape[0]
    return (
        num_seqs >= 1
        and q.shape[0] == num_seqs * D1_Q_LEN
        and q.shape[1] == 32
        and q.shape[2] == 64
        and k.shape[1] == 4
        and out.dtype == torch.bfloat16
        and q.dtype == torch.float8_e4m3fn
        and k.dtype == torch.float8_e4m3fn
        and ua.DEVICE_ARCH == "gfx950"
        and num_seqs <= 128
    )


def balanced_verify_attention(
    q,
    k,
    v,
    out,
    cu_seqlens_q,
    seqused_k,
    max_seqlen_q,
    max_seqlen_k,
    softmax_scale,
    window_size,
    block_table,
    k_descale,
    v_descale,
    sinks,
    target_programs=None,
    min_tiles=None,
    gate=None,
    gate_norm_eps=None,
):
    """True when it ran (out filled); False when the batch is not a q_len-8 verify of full-attention layers (caller falls back)."""
    from aiter.ops.triton.attention import unified_attention as ua

    import atom.models.muse_spark.gluon as muse_gluon

    if not _applicable(ua, q, k, v, out, seqused_k, max_seqlen_q, window_size):
        return False
    gl_ = ua.unified_attention.__globals__
    target = target_programs or D1_TARGET_PROGRAMS
    mint = min_tiles or D1_MIN_TILES
    num_tokens, num_query_heads, head_size = q.shape
    num_seqs = seqused_k.shape[0]
    num_blocks, num_kv_heads, _, block_size, K_WIDTH = k.shape
    nq = num_query_heads // num_kv_heads
    get_cfg = gl_["get_unified_attention_config"]
    cu_count = ua.get_num_sms()
    block_m0 = 16 if nq <= 16 else triton.next_power_of_2(nq)
    block_q0 = block_m0 // nq
    total_q_blocks = num_tokens // block_q0 + num_seqs
    params = ua._UAParams(
        q=q,
        k=k,
        v=v,
        out=out,
        cu_seqlens_q=cu_seqlens_q,
        seqused_k=seqused_k,
        block_table=block_table,
        softmax_scale=softmax_scale,
        softcap=0,
        causal=True,
        sliding_window=1 + window_size[0],
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        num_tokens=num_tokens,
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
        num_queries_per_kv=nq,
        head_size=head_size,
        head_size_v=head_size,
        num_seqs=num_seqs,
        total_num_q_blocks=total_q_blocks,
        num_2d_prgms=total_q_blocks * num_kv_heads,
        num_blocks=num_blocks,
        block_size=block_size,
        k_width=K_WIDTH,
        scale_k_width=4,
        block_scales_size=16,
        q_dtype=q.dtype,
        kv_cache_dtype=k.dtype,
        v_cache_dtype=v.dtype,
        all_decode=False,
        spec_decode=True,
        shuffled_kv_cache=True,
        use_alibi_slopes=False,
        use_qq_bias=False,
        bidirectional_query_block=False,
        num_sms=cu_count,
        target_num_prgms=cu_count * 4,
        sinks=sinks,
        alibi_slopes=None,
        qq_bias=None,
        q_scales=None,
        q_descale=None,
        k_descale=k_descale,
        v_descale=v_descale,
        output_scale=None,
        skip_reduce=False,
    )
    if not gl_["_gfx950_gluon_supported"](params):
        return False
    split_cfg = get_cfg(
        "kv_split", gl_["_gfx950_split_params"](params), backend="gluon"
    )
    TILE_SIZE = int(split_cfg["TILE_SIZE"])
    config = get_cfg("attn_3d", params, backend="gluon")
    config["USE_EXPLICIT_FMA"] = (
        True  # explicit fma in the softmax update, same results to fp32 rounding
    )
    config.update(D1_CFG_OVERRIDE)
    TILE_SIZE = int(D1_CFG_OVERRIDE.get("TILE_SIZE", TILE_SIZE))
    MFMA_DIM = config["MFMA_DIM"]
    BLOCK_M = max(config["BLOCK_M"], triton.next_power_of_2(nq))
    BLOCK_M = max(BLOCK_M, triton.next_power_of_2(max_seqlen_q * nq))
    BLOCK_Q = BLOCK_M // nq
    if BLOCK_Q != D1_Q_LEN:
        return False  # one query block must cover the 8 verify queries
    num_warps = BLOCK_M // MFMA_DIM
    dev = q.device
    target_mid, target_one = D1_TARGET_MID, D1_TARGET_ONE
    if target_programs:  # override: one fixed target for every batch width
        target_mid = target_one = target_programs
    slots_grid = max(target, target_mid, target_one) // num_kv_heads + num_seqs
    p_acc = torch.empty(
        slots_grid * num_kv_heads * BLOCK_M * head_size, dtype=torch.float32, device=dev
    )
    p_m = torch.empty(
        slots_grid * num_kv_heads * BLOCK_M, dtype=torch.float32, device=dev
    )
    p_l = torch.empty_like(p_m)
    NUM_BUFFERS = config["NUM_BUFFERS"]
    if 4 * TILE_SIZE * head_size * k.element_size() > ua._GFX950_LDS_BUDGET:
        NUM_BUFFERS = 1
    MAX_INT32 = 2**31 - 1
    max_addr = ua.max_addressable_bytes
    USE_LOAD_BUFFER_OP = max(max_addr(k), max_addr(v)) <= MAX_INT32
    USE_STORE_BUFFER_OP = out.nelement() * out.element_size() <= MAX_INT32
    global _logged
    if not _logged:
        _logged = True
        import logging

        logging.getLogger("atom").info(
            "Muse balanced verify attention on: page=%d tile=%d BLOCK_M=%d warps=%d waves_per_eu=%s target_programs=%d min_tiles=%d (mid %d, one %d) grid=(%d,%d) load_buffer_op=%s store_buffer_op=%s cfg=%s",
            block_size,
            TILE_SIZE,
            BLOCK_M,
            num_warps,
            config.get("waves_per_eu"),
            target,
            mint,
            target_mid,
            target_one,
            num_kv_heads,
            slots_grid,
            USE_LOAD_BUFFER_OP,
            USE_STORE_BUFFER_OP,
            dict(config),
        )
    muse_gluon._unified_attention_gluon_kernel[(num_kv_heads, slots_grid)](
        query_ptr=q,
        key_cache_ptr=k,
        value_cache_ptr=v,
        sink_ptr=sinks,
        output_ptr=out,
        block_tables_ptr=block_table,
        seq_lens_ptr=seqused_k,
        query_start_len_ptr=cu_seqlens_q,
        query_stride_0=q.stride(0),
        query_stride_1=q.stride(1),
        output_stride_0=out.stride(0),
        output_stride_1=out.stride(1),
        k_descale_ptr=k_descale,
        v_descale_ptr=v_descale,
        q_descale_ptr=None,
        out_scale_ptr=None,
        USE_SINKS=(sinks is not None),
        SLIDING_WINDOW=params.sliding_window,
        BIDIRECTIONAL_QUERY_BLOCK=False,
        num_blocks=num_blocks,
        stride_k_cache_0=k.stride(0),
        stride_k_cache_1=k.stride(1),
        stride_k_cache_2=k.stride(2),
        stride_k_cache_3=k.stride(3),
        stride_v_cache_0=v.stride(0),
        stride_v_cache_1=v.stride(1),
        stride_v_cache_2=v.stride(2),
        stride_v_cache_3=v.stride(3),
        block_table_stride=block_table.stride(0),
        PRELOAD_PAGES=config.get("PRELOAD_PAGES", 0),
        PRELOAD_TABLE_STRIDE=(
            int(block_table.stride(0)) if config.get("PRELOAD_PAGES", 0) else 0
        ),
        USE_EXPLICIT_FMA=config.get("USE_EXPLICIT_FMA", False),
        num_seqs=num_seqs,
        SCALE=softmax_scale,
        SOFTCAP=0,
        USE_SOFTCAP=False,
        NUM_QUERY_HEADS=num_query_heads,
        NUM_KV_HEADS=num_kv_heads,
        BLOCK_SIZE=block_size,
        TILE_SIZE=TILE_SIZE,
        HEAD_SIZE=head_size,
        BLOCK_Q=BLOCK_Q,
        BLOCK_M=BLOCK_M,
        MFMA_DIM=MFMA_DIM,
        ARCH_NAME=ua.DEVICE_ARCH,
        waves_per_eu=config["waves_per_eu"],
        USE_LOAD_BUFFER_OP=USE_LOAD_BUFFER_OP,
        USE_STORE_BUFFER_OP=USE_STORE_BUFFER_OP,
        num_warps=num_warps,
        ALL_DECODE=False,
        CAUSAL=True,
        REMOVE_INDIRECT_ACCESS=False,
        NUM_BUFFERS=NUM_BUFFERS,
        SHUFFLED_KV_CACHE=True,
        KV_SHUFFLE_WIDTH=K_WIDTH,
        NUM_SPLITS=2,
        partial_m_ptr=p_m,
        partial_l_ptr=p_l,
        partial_acc_ptr=p_acc,
        BAL_TARGET=target,
        BAL_TARGET_MID=target_mid,
        BAL_TARGET_ONE=target_one,
        BAL_MID_MAX_SEQS=D1_MID_MAX_SEQS,
        BAL_MIN_TILES=mint,
        BALANCED=True,
        enable_fp_fusion=True,
    )
    _d1_reduce_kernel[(num_tokens, num_query_heads)](
        out,
        p_acc,
        p_m,
        p_l,
        seqused_k,
        num_seqs,
        out.stride(0),
        out.stride(1),
        gate if gate is not None else out,
        gate.stride(0) if gate is not None else 0,
        Q_LEN=D1_Q_LEN,
        NQ=nq,
        KVH=num_kv_heads,
        BLOCK_M=BLOCK_M,
        HEAD=head_size,
        SEG_BLOCK=D1_REDUCE_SEG_BLOCK,
        TILE=TILE_SIZE,
        TARGET=target,
        TARGET_MID=target_mid,
        TARGET_ONE=target_one,
        MID_MAX_SEQS=D1_MID_MAX_SEQS,
        MIN_TILES=mint,
        GATE_EPS=float(gate_norm_eps) if gate is not None else 0.0,
        num_warps=D1_REDUCE_WARPS,
    )
    return True
