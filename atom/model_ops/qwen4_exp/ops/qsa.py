# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""QSA operators for cache preparation, index selection and sparse paged GQA.

Cache writes skip negative slots. Only complete groups are pooled and scored;
selection expands those groups and appends each query's incomplete causal tail.
mRoPE preserves intermediate dtype roundings and the group's first-token position.

Source provenance:
- Scoring and sparse attention: ROCm/aiter PR #4882 ("[Triton/Gluon] [QSA]
  Add paged sparse attention kernels"), branch
  `haic0:qsa-paged-sparse-attention`,
  `aiter/ops/triton/_triton_kernels/attention/qsa_*.py`; MIT licensed,
  Copyright (C) 2026 Advanced Micro Devices, Inc.
  The portable Triton implementation is vendored because that PR is absent
  from the dependency build used for this adaptation. Its gfx950 Gluon
  specializations target head_dim 128 / GQA group 5 / 8 index heads, rather
  than this checkpoint's 256 / 12 / 4.
- Cache writes and pooling: `_store_qsa_rows_kernel` and
  `_compress_qsa_groups_kernel` from the reference
  `qwen3_8_flash_next/nvidia/ops/qsa.py`.
- Index expansion: adapted from the GLM pooled-index algorithm, kept local
  without changing the other model's implementation.
"""

import torch
import triton
import triton.language as tl
from aiter import dtypes
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from aiter.ops.flydsl.kernels.mqa_logits import qsa_flydsl_layout
from aiter.ops.topk import top_k_per_row_prefill
from aiter.ops.triton.utils.fast_launch import fast_launch

from atom.model_ops.qwen4_exp.ops.qsa_gfx1250 import (
    qsa_gfx1250_supports,
    qsa_sparse_paged_gqa_gfx1250,
)
from atom.model_ops.qwen4_exp.ops.qsa_split_k import reduce_split_k, split_k_buffers
from atom.utils import envs

# Quantized cache rows. FP8 rows carry one FP32 scale (row amax / FP8 max), so
# any magnitude is representable and nothing saturates. FP4 rows are MXFP4:
# two E2M1 values a byte (dim 2j in the low nibble, 2j + 1 in the high one) and
# one E8M0 exponent per FP4_GROUP dims, rounded up so a group never clips.
FP8_DTYPE = dtypes.fp8
FP8_MAX = float(torch.finfo(FP8_DTYPE).max)
FP4_GROUP = 32
_FMT_BF16, _FMT_FP8, _FMT_FP4 = 0, 1, 2


def qsa_cache_row_layout(fmt: str, head_dim: int):
    """`(value dim, value dtype, scale tail, scale dtype)` of one cached row.

    The scale tail is the per-row scale shape after the row's own axes, None
    when the row is stored unquantized.
    """
    if fmt == "bf16":
        return head_dim, torch.bfloat16, None, None
    if fmt == "fp8":
        return head_dim, FP8_DTYPE, (), torch.float32
    if fmt == "fp4":
        if head_dim % FP4_GROUP:
            raise ValueError(f"FP4 rows need head_dim divisible by {FP4_GROUP}")
        return head_dim // 2, torch.uint8, (head_dim // FP4_GROUP,), torch.uint8
    raise ValueError(f"unsupported QSA cache format {fmt!r}")


def _cache_format(cache: torch.Tensor, scale: torch.Tensor | None) -> int:
    if cache.dtype == torch.bfloat16 and scale is None:
        return _FMT_BF16
    if scale is None:
        raise ValueError("a quantized QSA cache needs its scale plane")
    if cache.dtype == FP8_DTYPE:
        return _FMT_FP8
    if cache.dtype == torch.uint8:
        return _FMT_FP4
    raise ValueError(f"unsupported QSA cache dtype {cache.dtype}")


@triton.jit
def _e2m1_code(y):
    """Nearest E2M1 code (sign in bit 3) of `y`, already scaled into [-6, 6]."""
    a = tl.abs(y)
    code = (
        (a >= 0.25).to(tl.int32)
        + (a >= 0.75).to(tl.int32)
        + (a >= 1.25).to(tl.int32)
        + (a >= 1.75).to(tl.int32)
        + (a >= 2.5).to(tl.int32)
        + (a >= 3.5).to(tl.int32)
        + (a >= 5.0).to(tl.int32)
    )
    return code | tl.where(y < 0, 8, 0)


@triton.jit
def _e2m1_value_lo(code):
    """FP32 value of E2M1 `code` (int32, 0..15) times 2^-14.

    The code's bits go straight into an FP16 -- exponent bits at 10..11,
    mantissa at 9, sign at 15 -- where its e=0 codes land as subnormals, so
    no select is needed. Pair with `_e8m0_value_hi`, which carries the 2^14.
    """
    bits = ((code & 7) << 9) | ((code & 8) << 12)
    return bits.to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)


@triton.jit
def _e8m0_value_hi(e):
    """2^(e - 127) times 2^14; exact while e <= 240, which the writer keeps."""
    return ((e.to(tl.int32) + 14) << 23).to(tl.float32, bitcast=True)


@triton.jit
def _qsa_store_rows_fp8_kernel(
    cache_ptr,
    scale_ptr,
    slots_ptr,
    values_ptr,
    stride_cache_slot,
    stride_cache_head,
    stride_scale_slot,
    stride_scale_head,
    stride_value_row,
    stride_value_head,
    second_cache_ptr,
    second_scale_ptr,
    second_values_ptr,
    stride_second_value_row,
    stride_second_value_head,
    num_rows,
    num_slots,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    FP8_MAX_C: tl.constexpr,
    HAS_SECOND: tl.constexpr,
) -> None:
    """Per-(row, head) FP8 rows with an FP32 scale; optionally a second tensor
    (V beside K) under the same slots, cache strides and scale strides."""
    row = tl.program_id(0)
    head = tl.program_id(1)
    dims = tl.arange(0, BLOCK_D)
    slot = tl.load(slots_ptr + row)
    valid = (row < num_rows) & (slot >= 0) & (slot < num_slots)
    if not valid:
        return
    slot = slot.to(tl.int64)
    cache_offset = slot * stride_cache_slot + head * stride_cache_head + dims
    scale_offset = slot * stride_scale_slot + head * stride_scale_head
    x = tl.load(
        values_ptr + row * stride_value_row + head * stride_value_head + dims,
        mask=dims < HEAD_DIM,
        other=0.0,
    ).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), axis=0), 1.0e-12)
    y = tl.clamp(x * (FP8_MAX_C / amax), -FP8_MAX_C, FP8_MAX_C)
    tl.store(
        cache_ptr + cache_offset,
        y.to(cache_ptr.dtype.element_ty),
        mask=dims < HEAD_DIM,
    )
    tl.store(scale_ptr + scale_offset, amax / FP8_MAX_C)
    if HAS_SECOND:
        x = tl.load(
            second_values_ptr
            + row * stride_second_value_row
            + head * stride_second_value_head
            + dims,
            mask=dims < HEAD_DIM,
            other=0.0,
        ).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(x), axis=0), 1.0e-12)
        y = tl.clamp(x * (FP8_MAX_C / amax), -FP8_MAX_C, FP8_MAX_C)
        tl.store(
            second_cache_ptr + cache_offset,
            y.to(second_cache_ptr.dtype.element_ty),
            mask=dims < HEAD_DIM,
        )
        tl.store(second_scale_ptr + scale_offset, amax / FP8_MAX_C)


@triton.jit
def _qsa_store_rows_fp4_kernel(
    cache_ptr,
    scale_ptr,
    slots_ptr,
    values_ptr,
    stride_cache_slot,
    stride_cache_head,
    stride_scale_slot,
    stride_scale_head,
    stride_value_row,
    stride_value_head,
    num_rows,
    num_slots,
    HEAD_DIM: tl.constexpr,
    GROUP: tl.constexpr,
) -> None:
    """MXFP4 rows: packed E2M1 pairs plus one E8M0 exponent per GROUP dims."""
    row = tl.program_id(0)
    head = tl.program_id(1)
    slot = tl.load(slots_ptr + row)
    valid = (row < num_rows) & (slot >= 0) & (slot < num_slots)
    if not valid:
        return
    slot = slot.to(tl.int64)
    HALF: tl.constexpr = HEAD_DIM // 2
    GROUPS: tl.constexpr = HEAD_DIM // GROUP
    pairs = tl.arange(0, HALF)
    source = values_ptr + row * stride_value_row + head * stride_value_head
    even = tl.load(source + 2 * pairs).to(tl.float32)
    odd = tl.load(source + 2 * pairs + 1).to(tl.float32)
    pair_max = tl.maximum(tl.abs(even), tl.abs(odd))
    group_max = tl.max(tl.reshape(pair_max, (GROUPS, GROUP // 2)), axis=1)
    # Round the exponent up so the group maximum lands at or below 6. The cap
    # keeps E8M0 <= 240, which the readers' FP16 decode needs; it only binds
    # for |x| > 6 * 2^113.
    exponent = tl.ceil(tl.log2(tl.maximum(group_max, 1.0e-30) / 6.0))
    exponent = tl.clamp(exponent, -127.0, 113.0)
    inverse = tl.reshape(
        tl.broadcast_to(tl.exp2(-exponent)[:, None], (GROUPS, GROUP // 2)), (HALF,)
    )
    packed = _e2m1_code(even * inverse) | (_e2m1_code(odd * inverse) << 4)
    tl.store(
        cache_ptr + slot * stride_cache_slot + head * stride_cache_head + pairs,
        packed.to(tl.uint8),
    )
    tl.store(
        scale_ptr
        + slot * stride_scale_slot
        + head * stride_scale_head
        + tl.arange(0, GROUPS),
        (exponent + 127.0).to(tl.int32).to(tl.uint8),
    )


def qsa_store_quantized_rows(
    cache: torch.Tensor,
    scale: torch.Tensor,
    slots: torch.Tensor,
    values: torch.Tensor,
    second_cache: torch.Tensor | None = None,
    second_scale: torch.Tensor | None = None,
    second_values: torch.Tensor | None = None,
) -> None:
    """`qsa_store_rows` into an FP8 or FP4 cache plus its scale plane.

    `cache` is `[pages, page_size, heads, stored dim]`, `scale` `[pages,
    page_size, heads(, groups)]`. FP8 may take a second tensor (V beside K)
    that shares the slots and both planes' strides, written in the same launch.
    """
    fmt = _cache_format(cache, scale)
    if cache.ndim != 4 or values.ndim != 3:
        raise ValueError("cache must be [pages, page, heads, dim], values 3-D")
    rows, heads, head_dim = values.shape
    if rows == 0:
        return
    if slots.shape[0] < rows or heads != cache.shape[2]:
        raise ValueError("slots or heads disagree with the cache")
    if values.stride(-1) != 1 or cache.stride(-1) != 1:
        raise ValueError("quantized QSA rows must be contiguous in the head dim")
    flat = cache.view(cache.shape[0] * cache.shape[1], heads, cache.shape[3])
    flat_scale = scale.view(scale.shape[0] * scale.shape[1], *scale.shape[2:])
    if fmt == _FMT_FP8:
        if cache.shape[3] != head_dim:
            raise ValueError("values and FP8 cache disagree on head_dim")
        second = second_cache is not None
        if second and (
            second_cache.stride() != cache.stride()
            or second_scale.stride() != scale.stride()
            or second_values.shape != values.shape
            or second_values.stride(-1) != 1
        ):
            raise ValueError("the second FP8 tensor must mirror the first")
        _qsa_store_rows_fp8_kernel[(rows, heads)](
            flat,
            flat_scale,
            slots,
            values,
            flat.stride(0),
            flat.stride(1),
            flat_scale.stride(0),
            flat_scale.stride(1),
            values.stride(0),
            values.stride(1),
            second_cache if second else flat,
            second_scale if second else flat_scale,
            second_values if second else values,
            second_values.stride(0) if second else 0,
            second_values.stride(1) if second else 0,
            rows,
            flat.shape[0],
            HEAD_DIM=head_dim,
            BLOCK_D=triton.next_power_of_2(head_dim),
            FP8_MAX_C=FP8_MAX,
            HAS_SECOND=second,
            num_warps=4,
        )
        return
    if second_cache is not None:
        raise ValueError("only the FP8 writer takes a second tensor")
    if cache.shape[3] * 2 != head_dim or head_dim % FP4_GROUP:
        raise ValueError("values and FP4 cache disagree on head_dim")
    if head_dim & (head_dim - 1):
        raise ValueError("FP4 rows need a power-of-two head_dim")
    _qsa_store_rows_fp4_kernel[(rows, heads)](
        flat,
        flat_scale,
        slots,
        values,
        flat.stride(0),
        flat.stride(1),
        flat_scale.stride(0),
        flat_scale.stride(1),
        values.stride(0),
        values.stride(1),
        rows,
        flat.shape[0],
        HEAD_DIM=head_dim,
        GROUP=FP4_GROUP,
        num_warps=1,
    )


def _is_gfx1250() -> bool:
    return get_gfx_runtime() == "gfx1250"


def _prev_pow2(n: int) -> int:
    if n < 1:
        return 1
    return 1 << (n.bit_length() - 1)


def _table_width_bucket(width: int) -> int:
    """Page-table width as seen by the kernels, rounded up to a power of two.

    The width is a constexpr, and eager prefill passes the batch's exact
    table, so every new maximum length would otherwise recompile. Rounding up
    is safe: every column a kernel reads through the table maps to a page
    below the real width, and loads past it are masked off.
    """
    return 1 << (max(int(width), 1) - 1).bit_length()


def _kv_splits_heuristic(
    T: int,
    kv_heads: int,
    topk: int,
    num_cu: int | None = None,
    target_wg_per_cu: float = 4.0,
    max_kv_splits: int = 64,
) -> int:
    if topk < 512:
        return 1
    if num_cu is None:
        num_cu = get_cu_num()
    target_wg = max(1, int(target_wg_per_cu * num_cu))
    base_ctas = max(1, T * kv_heads)
    if base_ctas >= target_wg:
        return 1
    return _prev_pow2(min(target_wg // base_ctas, max_kv_splits))


def _kernel_config(
    T: int,
    kv_heads: int,
    kv_splits: int,
    group_size: int,
    num_cu: int | None = None,
) -> tuple[int, int, int, int, int]:
    """Pick (BLOCK_N, num_warps, num_stages, waves_per_eu, sub_group).

    When ``group_size`` exceeds 16, large grids split Q heads into
    sub-groups of 8 to shrink the per-CTA accumulator.  Small grids keep
    the full group for maximum per-CTA throughput.

    ``waves_per_eu`` hints the register allocator to keep VGPR usage low
    enough for the target occupancy.
    """
    if num_cu is None:
        num_cu = get_cu_num()
    sub_group = group_size
    if group_size > 16:
        sub_group = 8
    num_head_groups = (group_size + sub_group - 1) // sub_group
    grid_size = T * kv_heads * num_head_groups * kv_splits
    if grid_size <= num_cu:
        return 64, 4, 1, 0, group_size
    if grid_size >= num_cu * 8:
        return 32, 2, 1, 0, sub_group
    return 32, 4, 1, 3, sub_group


@triton.jit(do_not_specialize=["N", "REAL"])
def _draft_decode_metadata(
    Lengths,
    Tables,
    Reject,
    Slots,
    Positions,
    Requests,
    Compressed,
    N,
    REAL,
    TS: tl.constexpr,
    PAGE: tl.constexpr,
    RATIO: tl.constexpr,
    HAS_REJECT: tl.constexpr,
    B: tl.constexpr,
):
    req = tl.program_id(0) * B + tl.arange(0, B)
    live = req < REAL
    length = tl.load(Lengths + req, req < N, 0)
    if HAS_REJECT:
        length -= tl.load(Reject + req, live, 0)
    length = tl.where(live, length, 0)
    pos = length - 1
    valid = live & (pos >= 0)
    page = tl.load(Tables + req * TS + pos // PAGE, valid, 0)
    slot = tl.where(valid, page.to(tl.int64) * PAGE + pos % PAGE, -1)
    tl.store(Lengths + req, length, req < N)
    tl.store(Positions + req, pos, req < N)
    tl.store(Requests + req, tl.where(live, req, -1), req < N)
    tl.store(Slots + req, slot, req < N)
    tl.store(
        Compressed + req,
        tl.where(valid & (length % RATIO == 0), slot // RATIO, -1),
        req < N,
    )


def qsa_draft_decode_metadata(
    lengths: torch.Tensor,
    tables: torch.Tensor,
    rejected: torch.Tensor | None,
    slots: torch.Tensor,
    positions: torch.Tensor,
    requests: torch.Tensor,
    compressed: torch.Tensor,
    real_requests: int,
    block_size: int,
    compress_ratio: int,
) -> None:
    """Update draft lengths and physical write slots after verification."""
    _draft_decode_metadata[(triton.cdiv(lengths.numel(), 128),)](
        lengths,
        tables,
        rejected,
        slots,
        positions,
        requests,
        compressed,
        lengths.numel(),
        real_requests,
        tables.stride(0),
        block_size,
        compress_ratio,
        rejected is not None,
        128,
    )


@triton.jit
def _qsa_compressed_slots_kernel(
    slots_ptr,
    positions_ptr,
    out_ptr,
    num_tokens,
    stride_slots,
    stride_positions,
    RATIO: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tokens = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = tokens < num_tokens
    slot = tl.load(slots_ptr + tokens * stride_slots, mask, -1).to(tl.int64)
    position = tl.load(positions_ptr + tokens * stride_positions, mask, -1)
    closes_group = (position >= 0) & ((position + 1) % RATIO == 0) & (slot >= 0)
    tl.store(out_ptr + tokens, tl.where(closes_group, slot // RATIO, -1), mask)


_qsa_compressed_slots = fast_launch(
    _qsa_compressed_slots_kernel, by_specialization=True
)


def qsa_compressed_slots(
    slot_mapping: torch.Tensor,
    logical_positions: torch.Tensor,
    compress_ratio: int,
    out: torch.Tensor,
) -> None:
    """Map complete groups into the existing persistent compressed-slot buffer.

    QSA shares the scheduler's physical pages and block_size is divisible by
    compress_ratio. Therefore floor(physical_slot / ratio) is exactly
    physical_page * (block_size / ratio) + compressed_offset; no second block
    table lookup, cast, or temporary token-sized tensor is needed.
    """
    tokens = slot_mapping.numel()
    if (
        compress_ratio <= 0
        or logical_positions.numel() != tokens
        or out.numel() != tokens
    ):
        raise ValueError(
            "QSA compressed slots require equal token lengths and a positive ratio"
        )
    if out.ndim != 1 or out.stride(0) != 1:
        raise ValueError("QSA compressed slots output must be contiguous")
    if tokens:
        _qsa_compressed_slots[(triton.cdiv(tokens, 256),)](
            slot_mapping,
            logical_positions,
            out,
            tokens,
            slot_mapping.stride(0),
            logical_positions.stride(0),
            RATIO=compress_ratio,
            BLOCK=256,
            num_warps=4,
        )


@triton.jit
def _qsa_mrope_kernel(
    q_ptr,
    k_ptr,
    out_q_ptr,
    out_k_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    q_token_stride,
    q_head_stride,
    k_token_stride,
    k_head_stride,
    pos_axis_stride,
    pos_token_stride,
    Q_HEADS: tl.constexpr,
    K_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    SECTION_T: tl.constexpr,
    SECTION_H: tl.constexpr,
    SECTION_W: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    token = row // (Q_HEADS + K_HEADS)
    head = row % (Q_HEADS + K_HEADS)
    dims = tl.arange(0, BLOCK_D)
    if head < Q_HEADS:
        src = q_ptr + token * q_token_stride + head * q_head_stride
        dst = out_q_ptr + (token * Q_HEADS + head) * HEAD_DIM
    else:
        src = k_ptr + token * k_token_stride + (head - Q_HEADS) * k_head_stride
        dst = out_k_ptr + (token * K_HEADS + head - Q_HEADS) * HEAD_DIM
    x = tl.load(src + dims, dims < HEAD_DIM, other=0)
    half = ROTARY_DIM // 2
    freq = dims % half
    if INTERLEAVED:
        axis = tl.where((freq % 3 == 1) & (freq < 3 * SECTION_H), 1, 0)
        axis = tl.where((freq % 3 == 2) & (freq < 3 * SECTION_W), 2, axis)
    else:
        axis = tl.where(
            freq < SECTION_T, 0, tl.where(freq < SECTION_T + SECTION_H, 1, 2)
        )
    position = tl.load(pos_ptr + axis * pos_axis_stride + token * pos_token_stride)
    # MRotaryEmbedding/HF cast frequencies and EACH product to the activation
    # dtype. Keeping those roundings is important near cancellation in BF16.
    cos = tl.load(cos_ptr + position * half + freq).to(x.dtype).to(tl.float32)
    sin = tl.load(sin_ptr + position * half + freq).to(x.dtype).to(tl.float32)
    paired = tl.where(dims < half, dims + half, dims - half)
    y = tl.load(src + paired, dims < ROTARY_DIM, other=0).to(tl.float32)
    y = tl.where(dims < half, -y, y)
    xc = (x.to(tl.float32) * cos).to(x.dtype).to(tl.float32)
    ys = (y * sin).to(x.dtype).to(tl.float32)
    result = tl.where(dims < ROTARY_DIM, (xc + ys).to(x.dtype), x)
    tl.store(dst + dims, result, dims < HEAD_DIM)


_qsa_mrope = fast_launch(_qsa_mrope_kernel, by_specialization=True)


def qsa_apply_mrope(
    rotary_emb,
    positions: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Partial NeoX mRoPE for [tokens, heads, dim], without dummy indexer K.

    Reuses `rotary_emb`'s cached frequencies and preserves intermediate dtype
    roundings. Strided token/head and position inputs need no contiguous copy.
    Normalization and KV cache writes are handled separately.
    """
    tokens, heads, dim = q.shape
    if q.stride(-1) != 1 or not rotary_emb.is_neox_style:
        raise ValueError(
            "QSA mRoPE requires contiguous head dimensions and NeoX layout"
        )
    if k is not None and (
        k.shape[0] != tokens or k.shape[2] != dim or k.stride(-1) != 1
    ):
        raise ValueError("QSA mRoPE Q/K shapes or strides disagree")
    out_q = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    out_k = (
        torch.empty(k.shape, dtype=k.dtype, device=k.device) if k is not None else None
    )
    if tokens == 0:
        return out_q, out_k
    rotary_dim = rotary_emb.rotary_dim
    sections = getattr(rotary_emb, "mrope_section", None) or [rotary_dim // 2, 0, 0]
    if positions.ndim not in (1, 2) or (
        positions.ndim == 2 and positions.shape[0] not in (1, 3)
    ):
        raise ValueError("QSA positions must be [tokens], [1, tokens] or [3, tokens]")
    if positions.shape[-1] < tokens:
        raise ValueError("QSA positions are shorter than Q/K")
    axis_stride = (
        positions.stride(0) if positions.ndim == 2 and positions.shape[0] == 3 else 0
    )
    kv_heads = k.shape[1] if k is not None else 0
    _qsa_mrope[(tokens * (heads + kv_heads),)](
        q,
        k if k is not None else q,
        out_q,
        out_k if k is not None else out_q,
        rotary_emb.cos_cache,
        rotary_emb.sin_cache,
        positions,
        q.stride(0),
        q.stride(1),
        k.stride(0) if k is not None else 0,
        k.stride(1) if k is not None else 0,
        axis_stride,
        positions.stride(-1),
        Q_HEADS=heads,
        K_HEADS=kv_heads,
        HEAD_DIM=dim,
        ROTARY_DIM=rotary_dim,
        SECTION_T=sections[0],
        SECTION_H=sections[1],
        SECTION_W=sections[2],
        INTERLEAVED=getattr(rotary_emb, "mrope_interleaved", False),
        BLOCK_D=triton.next_power_of_2(dim),
        num_warps=1,
        enable_fp_fusion=False,
    )
    return out_q, out_k


# The attention prologue of a decode step in one launch (norm + RoPE + cache
# write): Gemma RMSNorm of the Q/K heads (`fused_qk_norm`), partial mRoPE
# (`qsa_apply_mrope`) and the per-(row, head) FP8 K/V cache write
# (`qsa_store_quantized_rows`). Every element follows the same arithmetic as
# those three kernels; the RoPE partner of a channel is normalized from its
# own load rather than gathered. One program a (token, Q or K head).
@triton.jit
def _qsa_gqa_prologue_fp8_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    out_q_ptr,
    q_weight_ptr,
    k_weight_ptr,
    eps,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    slots_ptr,
    k_cache_ptr,
    k_scale_ptr,
    v_cache_ptr,
    v_scale_ptr,
    q_token_stride,
    k_token_stride,
    v_token_stride,
    v_head_stride,
    pos_axis_stride,
    pos_token_stride,
    stride_cache_slot,
    stride_cache_head,
    stride_scale_slot,
    stride_scale_head,
    num_slots,
    Q_HEADS: tl.constexpr,
    K_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    SECTION_H: tl.constexpr,
    SECTION_W: tl.constexpr,
    ADD_UNIT_OFFSET: tl.constexpr,
    FP8_MAX_C: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    dims = tl.arange(0, BLOCK_D)
    dmask = dims < HEAD_DIM
    is_q = head < Q_HEADS
    if is_q:
        src = q_ptr + token * q_token_stride + head * HEAD_DIM
        w_ptr = q_weight_ptr
    else:
        src = k_ptr + token * k_token_stride + (head - Q_HEADS) * HEAD_DIM
        w_ptr = k_weight_ptr
    half = ROTARY_DIM // 2
    paired = tl.where(dims < half, dims + half, dims - half)
    w = tl.load(w_ptr + dims, mask=dmask, other=0.0).to(tl.float32)
    wp = tl.load(w_ptr + paired, mask=dims < ROTARY_DIM, other=0.0).to(tl.float32)
    if ADD_UNIT_OFFSET:
        w = w + 1.0
        wp = wp + 1.0
    x = tl.load(src + dims, mask=dmask, other=0.0).to(tl.float32)
    xp = tl.load(src + paired, mask=dims < ROTARY_DIM, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, 0) / HEAD_DIM + eps)
    xn = (x * rstd * w).to(out_q_ptr.dtype.element_ty)
    yn = (xp * rstd * wp).to(out_q_ptr.dtype.element_ty)

    freq = dims % half
    axis = tl.where((freq % 3 == 1) & (freq < 3 * SECTION_H), 1, 0)
    axis = tl.where((freq % 3 == 2) & (freq < 3 * SECTION_W), 2, axis)
    position = tl.load(pos_ptr + axis * pos_axis_stride + token * pos_token_stride)
    cos = tl.load(cos_ptr + position * half + freq).to(xn.dtype).to(tl.float32)
    sin = tl.load(sin_ptr + position * half + freq).to(xn.dtype).to(tl.float32)
    y = yn.to(tl.float32)
    y = tl.where(dims < half, -y, y)
    xc = (xn.to(tl.float32) * cos).to(xn.dtype).to(tl.float32)
    ys = (y * sin).to(xn.dtype).to(tl.float32)
    result = tl.where(dims < ROTARY_DIM, (xc + ys).to(xn.dtype), xn)

    if is_q:
        tl.store(
            out_q_ptr + (token * Q_HEADS + head) * HEAD_DIM + dims, result, mask=dmask
        )
    else:
        kv_head = head - Q_HEADS
        slot32 = tl.load(slots_ptr + token)
        if (slot32 >= 0) & (slot32 < num_slots):
            slot = slot32.to(tl.int64)
            cache_offset = slot * stride_cache_slot + kv_head * stride_cache_head + dims
            scale_offset = slot * stride_scale_slot + kv_head * stride_scale_head
            r = result.to(tl.float32)
            amax = tl.maximum(tl.max(tl.where(dmask, tl.abs(r), 0.0), axis=0), 1.0e-12)
            qv = tl.clamp(r * (FP8_MAX_C / amax), -FP8_MAX_C, FP8_MAX_C)
            tl.store(
                k_cache_ptr + cache_offset,
                qv.to(k_cache_ptr.dtype.element_ty),
                mask=dmask,
            )
            tl.store(k_scale_ptr + scale_offset, amax / FP8_MAX_C)
            vx = tl.load(
                v_ptr + token * v_token_stride + kv_head * v_head_stride + dims,
                mask=dmask,
                other=0.0,
            ).to(tl.float32)
            amax = tl.maximum(tl.max(tl.abs(vx), axis=0), 1.0e-12)
            qv = tl.clamp(vx * (FP8_MAX_C / amax), -FP8_MAX_C, FP8_MAX_C)
            tl.store(
                v_cache_ptr + cache_offset,
                qv.to(v_cache_ptr.dtype.element_ty),
                mask=dmask,
            )
            tl.store(v_scale_ptr + scale_offset, amax / FP8_MAX_C)


_qsa_gqa_prologue_fp8 = fast_launch(
    _qsa_gqa_prologue_fp8_kernel, by_specialization=True
)


@triton.jit
def _qsa_norm_rope_kernel(
    x_ptr,
    w_ptr,
    eps,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    dst_ptr,
    slots_ptr,
    x_row_stride,
    x_head_stride,
    pos_axis_stride,
    pos_token_stride,
    dst_slot_stride,
    dst_head_stride,
    num_rows,
    num_slots,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    SECTION_H: tl.constexpr,
    SECTION_W: tl.constexpr,
    ADD_UNIT_OFFSET: tl.constexpr,
    STORE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Gemma RMSNorm + partial interleaved mRoPE of one (row, head); the result
    goes to row ``row`` of a dense output, or (STORE) to cache slot
    ``slots[row]`` (skipping negative / out-of-range slots)."""
    row = tl.program_id(0)
    head = tl.program_id(1)
    if row >= num_rows:
        return
    if STORE:
        slot32 = tl.load(slots_ptr + row)
        if (slot32 < 0) | (slot32 >= num_slots):
            return
        dst = dst_ptr + slot32.to(tl.int64) * dst_slot_stride + head * dst_head_stride
    else:
        dst = dst_ptr + (row * HEADS + head) * HEAD_DIM
    dims = tl.arange(0, BLOCK_D)
    dmask = dims < HEAD_DIM
    half = ROTARY_DIM // 2
    paired = tl.where(dims < half, dims + half, dims - half)
    src = x_ptr + row * x_row_stride + head * x_head_stride
    w = tl.load(w_ptr + dims, mask=dmask, other=0.0).to(tl.float32)
    wp = tl.load(w_ptr + paired, mask=dims < ROTARY_DIM, other=0.0).to(tl.float32)
    if ADD_UNIT_OFFSET:
        w = 1.0 + w
        wp = 1.0 + wp
    x = tl.load(src + dims, mask=dmask, other=0.0).to(tl.float32)
    xp = tl.load(src + paired, mask=dims < ROTARY_DIM, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, 0) / HEAD_DIM + eps)
    # The norm and RoPE round to the input's dtype (as the separate kernels
    # do); only the final write casts to the destination's.
    xn = (x * rstd * w).to(x_ptr.dtype.element_ty)
    yn = (xp * rstd * wp).to(x_ptr.dtype.element_ty)
    freq = dims % half
    axis = tl.where((freq % 3 == 1) & (freq < 3 * SECTION_H), 1, 0)
    axis = tl.where((freq % 3 == 2) & (freq < 3 * SECTION_W), 2, axis)
    position = tl.load(pos_ptr + axis * pos_axis_stride + row * pos_token_stride)
    cos = tl.load(cos_ptr + position * half + freq).to(xn.dtype).to(tl.float32)
    sin = tl.load(sin_ptr + position * half + freq).to(xn.dtype).to(tl.float32)
    y = yn.to(tl.float32)
    y = tl.where(dims < half, -y, y)
    xc = (xn.to(tl.float32) * cos).to(xn.dtype).to(tl.float32)
    ys = (y * sin).to(xn.dtype).to(tl.float32)
    result = tl.where(dims < ROTARY_DIM, (xc + ys).to(xn.dtype), xn)
    tl.store(dst + dims, result.to(dst_ptr.dtype.element_ty), mask=dmask)


_qsa_norm_rope = fast_launch(_qsa_norm_rope_kernel, by_specialization=True)


def _check_rope_positions(positions: torch.Tensor, tokens: int) -> None:
    """The positions `qsa_apply_mrope` accepts, for the fused launches."""
    if positions.ndim not in (1, 2) or (
        positions.ndim == 2 and positions.shape[0] not in (1, 3)
    ):
        raise ValueError("QSA positions must be [tokens], [1, tokens] or [3, tokens]")
    if positions.shape[-1] < tokens:
        raise ValueError("QSA positions are shorter than the rows")


def qsa_norm_rope(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    rotary_emb,
    positions: torch.Tensor,
    cache: torch.Tensor | None = None,
    slots: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Gemma RMSNorm (``1 + weight``) + interleaved mRoPE of ``x [rows, heads,
    dim]`` (unit inner stride) in one launch, the arithmetic of
    `GemmaRMSNorm` + `qsa_apply_mrope`: the dense result, or with a BF16
    ``cache`` ``[pages, page, heads, dim]`` and ``slots`` the rows written
    straight into the cache (as `qsa_store_rows`, skipping negative slots) and
    None returned. An FP8 cache keeps per-row scales this store does not
    write (`qsa_store_quantized_rows`), so it is refused."""
    if x.ndim != 3:
        raise ValueError("x must be [rows, heads, dim]")
    rows, heads, dim = x.shape
    store = cache is not None
    if x.stride(-1) != 1:
        raise ValueError("x must have a unit inner stride")
    if weight.shape != (dim,):
        raise ValueError("the norm weight must be [dim]")
    _check_rope_positions(positions, rows)
    if store and (slots is None or slots.shape[0] < rows):
        raise ValueError("a cache store needs a slot for every row")
    if store and (
        cache.ndim != 4
        or cache.shape[2] != heads
        or cache.shape[3] != dim
        or cache.stride(-1) != 1
    ):
        raise ValueError(
            "cache must be [pages, page, heads, dim] like x, contiguous in dim"
        )
    if store and cache.dtype != torch.bfloat16:
        raise ValueError("cache must be BF16: an FP8 cache needs its row scales")
    if store:
        flat = cache.view(
            cache.shape[0] * cache.shape[1], cache.shape[2], cache.shape[3]
        )
        dst = flat
    else:
        dst = torch.empty(rows, heads, dim, dtype=x.dtype, device=x.device)
    if rows == 0:
        return None if store else dst
    sections = rotary_emb.mrope_section
    axis_stride = (
        positions.stride(0) if positions.ndim == 2 and positions.shape[0] == 3 else 0
    )
    _qsa_norm_rope[(rows, heads)](
        x,
        weight,
        eps,
        rotary_emb.cos_cache,
        rotary_emb.sin_cache,
        positions,
        dst,
        slots if store else dst,
        x.stride(0),
        x.stride(1),
        axis_stride,
        positions.stride(-1),
        flat.stride(0) if store else 0,
        flat.stride(1) if store else 0,
        rows,
        flat.shape[0] if store else 0,
        HEADS=heads,
        HEAD_DIM=dim,
        ROTARY_DIM=rotary_emb.rotary_dim,
        SECTION_H=sections[1],
        SECTION_W=sections[2],
        ADD_UNIT_OFFSET=True,
        STORE=store,
        BLOCK_D=triton.next_power_of_2(dim),
        # One (row, head) a program, launched as `qsa_apply_mrope` is.
        num_warps=1,
        enable_fp_fusion=False,
    )
    return None if store else dst


def qsa_prologue_arch_supported() -> bool:
    """Whether this GPU takes the fused prologues (`qsa_norm_rope`,
    `qsa_gqa_prologue_fp8`): gfx950, the arch they are tested and measured
    on. Elsewhere (gfx1250's QSA ops among them) the separate kernels run,
    whatever the switches say."""
    return get_gfx_runtime() == "gfx950"


def qsa_norm_rope_supported(rotary_emb) -> bool:
    """Whether `qsa_norm_rope` serves this RoPE on this GPU: NeoX-style
    interleaved mRoPE, on gfx950 (`qsa_prologue_arch_supported`)."""
    return (
        qsa_prologue_arch_supported()
        and rotary_emb.is_neox_style
        and getattr(rotary_emb, "mrope_interleaved", False)
        and bool(getattr(rotary_emb, "mrope_section", None))
    )


def qsa_gqa_prologue_supported(rotary_emb, k_cache, k_scale, q_norm) -> bool:
    """Whether `qsa_gqa_prologue_fp8` serves this layer: an FP8 K/V cache
    with row scales, NeoX-style interleaved mRoPE, and a weighted Q norm, on
    gfx950 (`qsa_prologue_arch_supported`)."""
    return (
        qsa_prologue_arch_supported()
        and k_scale is not None
        and _cache_format(k_cache, k_scale) == _FMT_FP8
        and rotary_emb.is_neox_style
        and getattr(rotary_emb, "mrope_interleaved", False)
        and bool(getattr(rotary_emb, "mrope_section", None))
        and getattr(q_norm, "weight", None) is not None
    )


def qsa_gqa_prologue_fp8(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    add_unit_offset: bool,
    rotary_emb,
    positions: torch.Tensor,
    slots: torch.Tensor,
    k_cache: torch.Tensor,
    k_scale: torch.Tensor,
    v_cache: torch.Tensor,
    v_scale: torch.Tensor,
) -> torch.Tensor:
    """Normed + rotated Q ``[tokens, q_heads, dim]``; K/V go to the FP8 cache.

    q ``[tokens, q_heads * dim]`` and k ``[tokens, kv_heads * dim]`` with unit
    inner strides (packed token strides allowed); v ``[tokens, kv_heads, dim]``.
    """
    if q.ndim != 2 or k.ndim != 2 or v.ndim != 3:
        raise ValueError("q / k must be [tokens, heads * dim], v [tokens, heads, dim]")
    tokens = q.shape[0]
    kv_heads, dim = v.shape[1], v.shape[2]
    heads = q.shape[1] // dim
    if (
        q.shape[1] != heads * dim
        or tuple(k.shape) != (tokens, kv_heads * dim)
        or v.shape[0] != tokens
    ):
        raise ValueError("q, k and v disagree on tokens, heads or head_dim")
    if q.stride(-1) != 1 or k.stride(-1) != 1 or v.stride(-1) != 1:
        raise ValueError("q, k and v must be contiguous in the head dim")
    if q_weight.shape != (dim,) or k_weight.shape != (dim,):
        raise ValueError("the Q / K norm weights must be [head_dim]")
    if (
        _cache_format(k_cache, k_scale) != _FMT_FP8
        or _cache_format(v_cache, v_scale) != _FMT_FP8
    ):
        raise ValueError("the fused prologue writes an FP8 K/V cache")
    if (
        k_cache.ndim != 4
        or tuple(k_cache.shape[2:]) != (kv_heads, dim)
        or k_cache.stride(-1) != 1
        or v_cache.shape != k_cache.shape
    ):
        raise ValueError(
            "K/V caches must be [pages, page, kv_heads, dim], dim-contiguous"
        )
    if k_scale.shape != k_cache.shape[:3] or v_scale.shape != k_scale.shape:
        raise ValueError("K/V scales must be [pages, page, kv_heads]")
    _check_rope_positions(positions, tokens)
    out_q = torch.empty(tokens, heads, dim, dtype=q.dtype, device=q.device)
    if tokens == 0:
        return out_q
    flat = k_cache.view(k_cache.shape[0] * k_cache.shape[1], kv_heads, k_cache.shape[3])
    vflat = v_cache.view(flat.shape)
    flat_scale = k_scale.view(k_scale.shape[0] * k_scale.shape[1], *k_scale.shape[2:])
    vflat_scale = v_scale.view(flat_scale.shape)
    if vflat.stride() != flat.stride() or vflat_scale.stride() != flat_scale.stride():
        raise ValueError("the K and V caches (and scales) must share a layout")
    if slots.shape[0] < tokens:
        raise ValueError("slot mapping is shorter than the tokens")
    sections = rotary_emb.mrope_section
    axis_stride = (
        positions.stride(0) if positions.ndim == 2 and positions.shape[0] == 3 else 0
    )
    _qsa_gqa_prologue_fp8[(tokens, heads + kv_heads)](
        q,
        k,
        v,
        out_q,
        q_weight,
        k_weight,
        eps,
        rotary_emb.cos_cache,
        rotary_emb.sin_cache,
        positions,
        slots,
        flat,
        flat_scale,
        vflat,
        vflat_scale,
        q.stride(0),
        k.stride(0),
        v.stride(0),
        v.stride(1),
        axis_stride,
        positions.stride(-1),
        flat.stride(0),
        flat.stride(1),
        flat_scale.stride(0),
        flat_scale.stride(1),
        flat.shape[0],
        Q_HEADS=heads,
        K_HEADS=kv_heads,
        HEAD_DIM=dim,
        ROTARY_DIM=rotary_emb.rotary_dim,
        SECTION_H=sections[1],
        SECTION_W=sections[2],
        ADD_UNIT_OFFSET=add_unit_offset,
        FP8_MAX_C=FP8_MAX,
        BLOCK_D=triton.next_power_of_2(dim),
        # One (token, head) a program, launched as `qsa_apply_mrope` is.
        num_warps=1,
        enable_fp_fusion=False,
    )
    return out_q


@triton.jit
def _qsa_store_rows_kernel(
    cache_ptr,
    slots_ptr,
    values_ptr,
    stride_cache_slot,
    stride_cache_head,
    stride_cache_dim,
    stride_value_row,
    stride_value_head,
    stride_value_dim,
    num_rows,
    num_slots,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    head = tl.program_id(1)
    dims = tl.arange(0, BLOCK_D)

    slot = tl.load(slots_ptr + row)
    valid = (row < num_rows) & (slot >= 0) & (slot < num_slots)
    if not valid:
        return

    values = tl.load(
        values_ptr
        + row * stride_value_row
        + head * stride_value_head
        + dims * stride_value_dim,
        mask=dims < HEAD_DIM,
        other=0,
    )
    tl.store(
        cache_ptr
        # A physical slot times the per-slot stride overflows int32 well
        # inside a normal pool size, so widen before multiplying.
        + slot.to(tl.int64) * stride_cache_slot
        + head * stride_cache_head
        + dims * stride_cache_dim,
        values,
        mask=dims < HEAD_DIM,
    )


_qsa_store_rows = fast_launch(_qsa_store_rows_kernel, by_specialization=True)


@triton.jit
def _qsa_store_window_rows_kernel(
    cache_ptr,
    slot_mapping_ptr,
    token_to_request_ptr,
    positions_ptr,
    values_ptr,
    stride_cache_slot,
    stride_cache_head,
    stride_cache_dim,
    stride_value_row,
    stride_value_head,
    stride_value_dim,
    num_rows,
    num_slots,
    rows_per_page,
    page_size,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    """`_qsa_store_rows_kernel` for a windowed raw cache, the row's window
    slot computed in place. A row is kept when its slot is valid and the row
    `rows_per_page` later belongs to another request (or is past the step), so
    each request keeps its newest `rows_per_page` rows of the step (a
    request's rows are contiguous). Its slot is `(slot // page_size) *
    rows_per_page + position % rows_per_page`."""
    row = tl.program_id(0)
    head = tl.program_id(1)
    dims = tl.arange(0, BLOCK_D)

    slot = tl.load(slot_mapping_ptr + row).to(tl.int64)
    request = tl.load(token_to_request_ptr + row)
    later_row = row + rows_per_page
    later_request = tl.load(
        token_to_request_ptr + later_row, mask=later_row < num_rows, other=-2
    )
    if (slot < 0) | (later_request == request):
        return
    position = tl.load(positions_ptr + row).to(tl.int64)
    window_slot = (slot // page_size) * rows_per_page + position % rows_per_page
    if window_slot >= num_slots:
        return

    values = tl.load(
        values_ptr
        + row * stride_value_row
        + head * stride_value_head
        + dims * stride_value_dim,
        mask=dims < HEAD_DIM,
        other=0,
    )
    tl.store(
        cache_ptr
        + window_slot * stride_cache_slot
        + head * stride_cache_head
        + dims * stride_cache_dim,
        values,
        mask=dims < HEAD_DIM,
    )


_qsa_store_window_rows = fast_launch(
    _qsa_store_window_rows_kernel, by_specialization=True
)


def qsa_store_window_rows(
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    token_to_request: torch.Tensor,
    positions: torch.Tensor,
    page_size: int,
    values: torch.Tensor,
) -> None:
    """Store this step's raw index keys `values [rows, heads, dim]` into a
    windowed raw cache `[pages, rows_per_page, heads, dim]`
    (`qsa_cache_rules.qsa_raw_rows_per_page`) in one launch: token `t` of page `p`
    (`slot_mapping`, on `page_size`-token pages) goes to row `t %
    rows_per_page` of page `p`, and of a request's rows in the step only its
    newest `rows_per_page` are written (rows of a request are contiguous)."""
    if cache.ndim != 4 or values.ndim != 3:
        raise ValueError(
            "cache must be [pages, rows_per_page, heads, dim], values [rows, heads, dim]"
        )
    if values.shape[1] != cache.shape[2] or values.shape[2] != cache.shape[3]:
        raise ValueError("values and cache disagree on heads/dim")
    rows = values.shape[0]
    if rows == 0:
        return
    if (
        slot_mapping.shape[0] < rows
        or token_to_request.shape[0] < rows
        or positions.shape[-1] < rows
    ):
        raise ValueError("slot mapping is shorter than the value rows")
    rows_per_page = cache.shape[1]
    if page_size % rows_per_page:
        raise ValueError("the cache's rows a page must divide page_size")
    flat = cache.view(cache.shape[0] * rows_per_page, cache.shape[2], cache.shape[3])
    head_dim = values.shape[2]
    # The grid and warps of `qsa_store_rows`, which this replaces for a
    # windowed cache: one (row, head) a program.
    _qsa_store_window_rows[(rows, values.shape[1])](
        flat,
        slot_mapping,
        token_to_request,
        positions,
        values,
        flat.stride(0),
        flat.stride(1),
        flat.stride(2),
        values.stride(0),
        values.stride(1),
        values.stride(2),
        rows,
        flat.shape[0],
        rows_per_page,
        page_size,
        NUM_HEADS=values.shape[1],
        HEAD_DIM=head_dim,
        BLOCK_D=triton.next_power_of_2(head_dim),
        num_warps=4,
    )


def qsa_store_rows(
    cache: torch.Tensor,
    slots: torch.Tensor,
    values: torch.Tensor,
) -> None:
    """Scatter `values [rows, heads, dim]` into `cache` at `slots`, skipping -1.

    `cache` is a paged tensor `[pages, page_size, heads, dim]`; the slot index
    addresses it flattened over its first two axes, exactly as ATOM's
    `slot_mapping` already does for the main KV pool.
    """
    if cache.ndim != 4:
        raise ValueError("cache must be [pages, page_size, heads, dim]")
    if values.ndim != 3:
        raise ValueError("values must be [rows, heads, dim]")
    if values.shape[1] != cache.shape[2] or values.shape[2] != cache.shape[3]:
        raise ValueError("values and cache disagree on heads/dim")
    rows = values.shape[0]
    if rows == 0:
        return
    if slots.shape[0] < rows:
        raise ValueError("slot mapping is shorter than the value rows")

    flat = cache.view(cache.shape[0] * cache.shape[1], cache.shape[2], cache.shape[3])
    head_dim = values.shape[2]
    _qsa_store_rows[(rows, values.shape[1])](
        flat,
        slots,
        values,
        flat.stride(0),
        flat.stride(1),
        flat.stride(2),
        values.stride(0),
        values.stride(1),
        values.stride(2),
        rows,
        flat.shape[0],
        NUM_HEADS=values.shape[1],
        HEAD_DIM=head_dim,
        BLOCK_D=triton.next_power_of_2(head_dim),
        num_warps=4,
    )


@triton.jit
def _qsa_compress_groups_kernel(
    raw_cache_ptr,
    step_raw_key_ptr,
    position_cache_ptr,
    page_table_ptr,
    token_to_request_ptr,
    logical_positions_ptr,
    compressed_slots_ptr,
    pooled_ptr,
    first_positions_ptr,
    stride_raw_page,
    stride_raw_token,
    stride_raw_dim,
    stride_step_row,
    stride_step_dim,
    stride_position_page,
    stride_position_token,
    stride_position_axis,
    stride_table_request,
    stride_table_page,
    stride_pooled_row,
    stride_pooled_dim,
    stride_first_row,
    stride_first_axis,
    num_rows,
    num_pages,
    num_requests,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    LOAD_POSITIONS: tl.constexpr,
    ROPE_POSITION_OFFSET: tl.constexpr,
    RAW_ROWS_PER_PAGE: tl.constexpr,
    HAS_STEP_RAW_KEY: tl.constexpr,
) -> None:
    """Mean-pool the group that ends at each token, reading the paged raw cache
    (``RAW_ROWS_PER_PAGE`` rows a page: token ``t`` in row ``t %
    RAW_ROWS_PER_PAGE``) and, with ``HAS_STEP_RAW_KEY``, the group's rows that
    this step itself carries from ``step_raw_key`` (the row ``k`` rows before
    this one, when it is the same request's position ``k`` earlier)."""
    row = tl.program_id(0)
    dims = tl.arange(0, BLOCK_D)

    request = tl.load(token_to_request_ptr + row)
    end_position = tl.load(logical_positions_ptr + row)
    compressed_slot = tl.load(compressed_slots_ptr + row)
    # A row is only pooled when it closes a complete group -- which the
    # compressed slot mapping already encodes by leaving every other row at -1.
    valid_row = (
        (row < num_rows)
        & (request >= 0)
        & (request < num_requests)
        & (end_position >= COMPRESS_RATIO - 1)
        & (compressed_slot >= 0)
    )
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)

    accumulator = tl.zeros((BLOCK_D,), dtype=tl.float32)
    if valid_row:
        for offset in tl.range(0, COMPRESS_RATIO):
            position = end_position - (COMPRESS_RATIO - 1 - offset)
            logical_page = position // PAGE_SIZE
            valid = logical_page < PAGE_TABLE_WIDTH
            physical_page = tl.load(
                page_table_ptr
                + safe_request * stride_table_request
                + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1) * stride_table_page,
                mask=valid,
                other=-1,
            )
            valid &= (physical_page >= 0) & (physical_page < num_pages)
            if HAS_STEP_RAW_KEY:
                step_row = tl.maximum(row - (COMPRESS_RATIO - 1 - offset), 0)
                in_step = (
                    (row >= COMPRESS_RATIO - 1 - offset)
                    & (tl.load(token_to_request_ptr + step_row) == request)
                    & (tl.load(logical_positions_ptr + step_row) == position)
                )
                cached = tl.load(
                    raw_cache_ptr
                    + tl.maximum(physical_page, 0).to(tl.int64) * stride_raw_page
                    + (position % RAW_ROWS_PER_PAGE) * stride_raw_token
                    + dims * stride_raw_dim,
                    mask=valid & (in_step == 0) & (dims < HEAD_DIM),
                    other=0.0,
                ).to(tl.float32)
                stepped = tl.load(
                    step_raw_key_ptr
                    + step_row.to(tl.int64) * stride_step_row
                    + dims * stride_step_dim,
                    mask=in_step & (dims < HEAD_DIM),
                    other=0.0,
                ).to(tl.float32)
                accumulator += tl.where(in_step, stepped, cached)
            else:
                accumulator += tl.load(
                    raw_cache_ptr
                    + tl.maximum(physical_page, 0).to(tl.int64) * stride_raw_page
                    + (position % RAW_ROWS_PER_PAGE) * stride_raw_token
                    + dims * stride_raw_dim,
                    mask=valid & (dims < HEAD_DIM),
                    other=0.0,
                ).to(tl.float32)

    tl.store(
        pooled_ptr + row * stride_pooled_row + dims * stride_pooled_dim,
        accumulator / COMPRESS_RATIO,
        mask=(row < num_rows) & (dims < HEAD_DIM),
    )

    axes = tl.arange(0, 4)
    first_position = end_position - COMPRESS_RATIO + 1
    if LOAD_POSITIONS:
        # mRoPE: the group's first token carries three independent axes that
        # cannot be recovered from the current token, so read them back.
        logical_page = first_position // PAGE_SIZE
        page_offset = first_position % PAGE_SIZE
        valid = valid_row & (logical_page < PAGE_TABLE_WIDTH)
        physical_page = tl.load(
            page_table_ptr
            + safe_request * stride_table_request
            + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1) * stride_table_page,
            mask=valid,
            other=-1,
        )
        valid &= (physical_page >= 0) & (physical_page < num_pages)
        values = tl.load(
            position_cache_ptr
            + tl.maximum(physical_page, 0).to(tl.int64) * stride_position_page
            + page_offset * stride_position_token
            + axes * stride_position_axis,
            mask=valid & (axes < 3),
            other=0,
        )
        tl.store(
            first_positions_ptr + row * stride_first_row + axes * stride_first_axis,
            values,
            mask=(row < num_rows) & (axes < 3),
        )
    else:
        first_position = tl.where(valid_row, first_position + ROPE_POSITION_OFFSET, 0)
        tl.store(
            first_positions_ptr + row * stride_first_row + axes * stride_first_axis,
            first_position,
            mask=(row < num_rows) & (axes < 3),
        )


_qsa_compress_groups = fast_launch(_qsa_compress_groups_kernel, by_specialization=True)


def qsa_compress_groups(
    raw_key_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_request: torch.Tensor,
    logical_positions: torch.Tensor,
    compressed_slots: torch.Tensor,
    compress_ratio: int,
    position_cache: torch.Tensor | None = None,
    rope_position_offset: int = 0,
    page_size: int | None = None,
    step_raw_key: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pool the group closed by each token; return `(pooled, first_positions)`.

    `page_size` is the tokens a page of the block table holds; it defaults to
    the raw cache's rows a page. A windowed raw cache (fewer rows a page,
    `qsa_cache_rules.qsa_raw_rows_per_page`) keeps token `t` in row `t %
    rows_per_page` and has not yet received this step's rows, so those are
    read from `step_raw_key` `[rows, 1, head_dim]` (the step's raw keys, row
    for row), the earlier steps' from the cache.

    `pooled` is `[rows, 1, head_dim]` in the raw cache's dtype and is only
    meaningful where `compressed_slots >= 0`; the caller stores it back under
    the same mapping, so junk rows are never written. `first_positions` is
    `[rows, 3]` int64 -- three identical linear positions for a text model, the
    cached mRoPE axes when `position_cache` is supplied.
    Without that cache, `rope_position_offset` shifts only RoPE coordinates,
    not the logical positions used to address and group keys.
    """
    if raw_key_cache.ndim != 4 or raw_key_cache.shape[2] != 1:
        raise ValueError("raw_key_cache must be [pages, rows_per_page, 1, head_dim]")
    if compress_ratio <= 0:
        raise ValueError("compress_ratio must be positive")
    rows = int(token_to_request.shape[0])
    head_dim = raw_key_cache.shape[3]
    device = raw_key_cache.device
    # Both outputs are fully written, including the invalid/padded rows.
    pooled = torch.empty((rows, 1, head_dim), dtype=raw_key_cache.dtype, device=device)
    first_positions = torch.empty((rows, 3), dtype=torch.int64, device=device)
    if rows == 0:
        return pooled, first_positions

    load_positions = position_cache is not None
    if load_positions:
        if position_cache.ndim != 4 or position_cache.shape[3] < 3:
            raise ValueError("position_cache must be [pages, page_size, 1, >=3]")
        position_strides = (
            position_cache.stride(0),
            position_cache.stride(1),
            position_cache.stride(3),
        )
    else:
        position_cache = raw_key_cache
        position_strides = (0, 0, 0)

    page_size = page_size or raw_key_cache.shape[1]
    rows_per_page = raw_key_cache.shape[1]
    if page_size % rows_per_page:
        raise ValueError("the raw cache's rows a page must divide page_size")
    has_step_raw_key = step_raw_key is not None
    if has_step_raw_key and step_raw_key.shape[0] < rows:
        raise ValueError("step_raw_key has fewer rows than token_to_request")
    step_source = step_raw_key if has_step_raw_key else raw_key_cache
    _qsa_compress_groups[(rows,)](
        raw_key_cache,
        step_source,
        position_cache,
        page_table,
        token_to_request,
        logical_positions,
        compressed_slots,
        pooled,
        first_positions,
        raw_key_cache.stride(0),
        raw_key_cache.stride(1),
        raw_key_cache.stride(3),
        step_source.stride(0) if has_step_raw_key else 0,
        step_source.stride(-1) if has_step_raw_key else 0,
        *position_strides,
        page_table.stride(0),
        page_table.stride(1),
        pooled.stride(0),
        pooled.stride(2),
        first_positions.stride(0),
        first_positions.stride(1),
        rows,
        raw_key_cache.shape[0],
        page_table.shape[0],
        PAGE_SIZE=page_size,
        PAGE_TABLE_WIDTH=_table_width_bucket(page_table.shape[1]),
        COMPRESS_RATIO=compress_ratio,
        HEAD_DIM=head_dim,
        BLOCK_D=triton.next_power_of_2(head_dim),
        LOAD_POSITIONS=load_positions,
        ROPE_POSITION_OFFSET=0 if load_positions else rope_position_offset,
        RAW_ROWS_PER_PAGE=rows_per_page,
        HAS_STEP_RAW_KEY=has_step_raw_key,
        num_warps=4,
    )
    return pooled, first_positions


@triton.jit
def _load_q_row(q_ptr, token, head, stride_q_token, stride_q_head, dims, mask):
    return tl.load(
        q_ptr + token * stride_q_token + head * stride_q_head + dims,
        mask=mask,
        other=0.0,
    ).to(tl.float32)


@triton.jit
def _qsa_paged_mqa_logits_fp4_kernel(
    q_ptr,
    k_cache_ptr,
    k_scale_ptr,
    page_table_ptr,
    token_to_request_ptr,
    query_positions_ptr,
    context_lens_ptr,
    visible_groups_ptr,
    row_starts_ptr,
    logits_ptr,
    stride_q_token,
    stride_q_head,
    stride_cache_page,
    stride_cache_token,
    stride_scale_page,
    stride_scale_token,
    stride_table_request,
    stride_table_page,
    stride_logits_token,
    num_tokens,
    num_columns,
    num_cache_pages,
    num_requests,
    score_divisor,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCK_N: tl.constexpr,
) -> None:
    """`_qsa_paged_mqa_logits_kernel` over MXFP4 keys.

    Q is read as its even and odd dims, which multiply a key byte's low and
    high nibbles, so the packed row is never interleaved back.
    """
    token = tl.program_id(0)
    HALF: tl.constexpr = HEAD_DIM // 2
    pairs = tl.arange(0, HALF)

    request = tl.load(token_to_request_ptr + token)
    request_valid = (request >= 0) & (request < num_requests)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    query_position = tl.load(query_positions_ptr + token)
    context_len = tl.load(
        context_lens_ptr + safe_request,
        mask=request_valid,
        other=0,
    )
    visible_groups = tl.maximum(
        0,
        tl.minimum(
            (query_position + 1) // COMPRESS_RATIO,
            context_len // COMPRESS_RATIO,
        ),
    )
    if tl.program_id(1) == 0:
        tl.store(visible_groups_ptr + token, visible_groups)
        if row_starts_ptr is not None:
            tl.store(row_starts_ptr + token, 0)
    even = 2 * pairs
    m1 = NUM_HEADS > 1
    m2 = NUM_HEADS > 2
    m3 = NUM_HEADS > 3
    q0e = _load_q_row(q_ptr, token, 0, stride_q_token, stride_q_head, even, True)
    q0o = _load_q_row(q_ptr, token, 0, stride_q_token, stride_q_head, even + 1, True)
    q1e = _load_q_row(q_ptr, token, 1, stride_q_token, stride_q_head, even, m1)
    q1o = _load_q_row(q_ptr, token, 1, stride_q_token, stride_q_head, even + 1, m1)
    q2e = _load_q_row(q_ptr, token, 2, stride_q_token, stride_q_head, even, m2)
    q2o = _load_q_row(q_ptr, token, 2, stride_q_token, stride_q_head, even + 1, m2)
    q3e = _load_q_row(q_ptr, token, 3, stride_q_token, stride_q_head, even, m3)
    q3o = _load_q_row(q_ptr, token, 3, stride_q_token, stride_q_head, even + 1, m3)
    tl.static_assert(NUM_HEADS <= 4)
    num_tiles = tl.cdiv(tl.minimum(visible_groups, num_columns), BLOCK_N)
    for tile in range(tl.program_id(1), num_tiles, tl.num_programs(1)):
        columns = tile * BLOCK_N + tl.arange(0, BLOCK_N)
        logical_page = columns // PAGE_SIZE
        page_offset = columns % PAGE_SIZE
        valid = (
            (token < num_tokens)
            & (columns < num_columns)
            & (columns < visible_groups)
            & request_valid
            & (logical_page < PAGE_TABLE_WIDTH)
        )
        safe_logical_page = tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1)
        physical_page = tl.load(
            page_table_ptr
            + safe_request * stride_table_request
            + safe_logical_page * stride_table_page,
            mask=valid,
            other=-1,
        )
        valid &= (physical_page >= 0) & (physical_page < num_cache_pages)
        safe_physical_page = tl.maximum(physical_page, 0).to(tl.int64)
        packed = tl.load(
            k_cache_ptr
            + safe_physical_page[:, None] * stride_cache_page
            + page_offset[:, None] * stride_cache_token
            + pairs[None, :],
            mask=valid[:, None],
            other=0,
        ).to(tl.int32)
        exponent = tl.load(
            k_scale_ptr
            + safe_physical_page[:, None] * stride_scale_page
            + page_offset[:, None] * stride_scale_token
            + (pairs // (GROUP // 2))[None, :],
            mask=valid[:, None],
            other=127,
        )
        group_scale = _e8m0_value_hi(exponent)
        low = _e2m1_value_lo(packed & 15) * group_scale
        high = _e2m1_value_lo(packed >> 4) * group_scale
        score = tl.maximum(
            tl.sum(low * q0e[None, :] + high * q0o[None, :], axis=1), 0.0
        )
        if NUM_HEADS > 1:
            score += tl.maximum(
                tl.sum(low * q1e[None, :] + high * q1o[None, :], axis=1), 0.0
            )
        if NUM_HEADS > 2:
            score += tl.maximum(
                tl.sum(low * q2e[None, :] + high * q2o[None, :], axis=1), 0.0
            )
        if NUM_HEADS > 3:
            score += tl.maximum(
                tl.sum(low * q3e[None, :] + high * q3o[None, :], axis=1), 0.0
            )
        score /= score_divisor
        tl.store(
            logits_ptr + token * stride_logits_token + columns,
            tl.where(valid, score, -float("inf")),
            mask=(token < num_tokens) & (columns < num_columns),
        )


@triton.jit
def _qsa_paged_mqa_logits_kernel(
    q_ptr,
    k_cache_ptr,
    k_scale_ptr,
    page_table_ptr,
    token_to_request_ptr,
    query_positions_ptr,
    context_lens_ptr,
    visible_groups_ptr,
    row_starts_ptr,
    logits_ptr,
    stride_q_token,
    stride_q_head,
    stride_q_dim,
    stride_cache_page,
    stride_cache_token,
    stride_cache_dim,
    stride_scale_page,
    stride_scale_token,
    stride_table_request,
    stride_table_page,
    stride_logits_token,
    num_tokens,
    num_columns,
    num_cache_pages,
    num_requests,
    score_divisor,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    KEY_FP8: tl.constexpr = False,
) -> None:
    """Score BF16 (or per-row-scaled FP8) compressed QSA keys from a paged cache.

    Program (token, j) scores column tiles j, j + G, j + 2G, ... below the
    row's visible count, G = the grid's second dimension. Top-k reads a row
    only up to that count, so tiles past it are never written: the decode
    graph pins the table width to the engine context, and the grid no longer
    grows with it.
    """
    token = tl.program_id(0)
    dims = tl.arange(0, BLOCK_D)

    request = tl.load(token_to_request_ptr + token)
    request_valid = (request >= 0) & (request < num_requests)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    query_position = tl.load(query_positions_ptr + token)
    context_len = tl.load(
        context_lens_ptr + safe_request,
        mask=request_valid,
        other=0,
    )
    visible_groups = tl.maximum(
        0,
        tl.minimum(
            (query_position + 1) // COMPRESS_RATIO,
            context_len // COMPRESS_RATIO,
        ),
    )
    if tl.program_id(1) == 0:
        tl.store(visible_groups_ptr + token, visible_groups)
        if row_starts_ptr is not None:
            tl.store(row_starts_ptr + token, 0)
    q0 = tl.load(
        q_ptr + token * stride_q_token + dims * stride_q_dim,
        mask=dims < HEAD_DIM,
        other=0.0,
    ).to(tl.float32)
    q1 = tl.load(
        q_ptr + token * stride_q_token + stride_q_head + dims * stride_q_dim,
        mask=(dims < HEAD_DIM) & (NUM_HEADS > 1),
        other=0.0,
    ).to(tl.float32)
    q2 = tl.load(
        q_ptr + token * stride_q_token + 2 * stride_q_head + dims * stride_q_dim,
        mask=(dims < HEAD_DIM) & (NUM_HEADS > 2),
        other=0.0,
    ).to(tl.float32)
    q3 = tl.load(
        q_ptr + token * stride_q_token + 3 * stride_q_head + dims * stride_q_dim,
        mask=(dims < HEAD_DIM) & (NUM_HEADS > 3),
        other=0.0,
    ).to(tl.float32)
    tl.static_assert(NUM_HEADS <= 4)
    num_tiles = tl.cdiv(tl.minimum(visible_groups, num_columns), BLOCK_N)
    for tile in range(tl.program_id(1), num_tiles, tl.num_programs(1)):
        columns = tile * BLOCK_N + tl.arange(0, BLOCK_N)
        logical_page = columns // PAGE_SIZE
        page_offset = columns % PAGE_SIZE
        valid = (
            (token < num_tokens)
            & (columns < num_columns)
            & (columns < visible_groups)
            & request_valid
            & (logical_page < PAGE_TABLE_WIDTH)
        )
        safe_logical_page = tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1)
        physical_page = tl.load(
            page_table_ptr
            + safe_request * stride_table_request
            + safe_logical_page * stride_table_page,
            mask=valid,
            other=-1,
        )
        valid &= (physical_page >= 0) & (physical_page < num_cache_pages)
        safe_physical_page = tl.maximum(physical_page, 0).to(tl.int64)
        keys = tl.load(
            k_cache_ptr
            + safe_physical_page[:, None] * stride_cache_page
            + page_offset[:, None] * stride_cache_token
            + dims[None, :] * stride_cache_dim,
            mask=valid[:, None] & (dims[None, :] < HEAD_DIM),
            other=0.0,
        ).to(tl.float32)
        score = tl.maximum(tl.sum(keys * q0[None, :], axis=1), 0.0)
        if NUM_HEADS > 1:
            score += tl.maximum(tl.sum(keys * q1[None, :], axis=1), 0.0)
        if NUM_HEADS > 2:
            score += tl.maximum(tl.sum(keys * q2[None, :], axis=1), 0.0)
        if NUM_HEADS > 3:
            score += tl.maximum(tl.sum(keys * q3[None, :], axis=1), 0.0)
        if KEY_FP8:
            # The row scale is positive, so it commutes with every head's ReLU.
            score *= tl.load(
                k_scale_ptr
                + safe_physical_page * stride_scale_page
                + page_offset * stride_scale_token,
                mask=valid,
                other=0.0,
            )
        score /= score_divisor
        tl.store(
            logits_ptr + token * stride_logits_token + columns,
            tl.where(valid, score, -float("inf")),
            mask=(token < num_tokens) & (columns < num_columns),
        )


@triton.jit
def _expand_selected_groups(
    Groups,
    Context,
    Positions,
    Requests,
    Out,
    num_requests,
    n_groups,
    out_cols,
    group_s0,
    group_s1,
    out_s0,
    out_s1,
    RATIO: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    req = tl.load(Requests + row)
    valid_req = (req >= 0) & (req < num_requests)
    context = tl.load(Context + req, valid_req, 0)
    pos = tl.load(Positions + row)
    length = tl.where(valid_req & (pos >= 0) & (pos < context), pos + 1, 0)
    full_groups = length // RATIO
    tail_start = full_groups * RATIO
    # Append the incomplete group immediately after the selected groups, not
    # at the fixed budget: short requests must retain their newest tokens.
    history_end = tl.minimum(full_groups, n_groups) * RATIO
    is_history = cols < history_end
    group = tl.load(
        Groups + row * group_s0 + (cols // RATIO) * group_s1,
        (cols < out_cols) & is_history,
        -1,
    )
    history = tl.where(
        (group >= 0) & (group < full_groups), group * RATIO + cols % RATIO, -1
    )
    tail_offset = cols - history_end
    tail = tl.where(
        (tail_offset >= 0) & (tail_offset < length - tail_start),
        tail_start + tail_offset,
        -1,
    )
    tl.store(
        Out + row * out_s0 + cols * out_s1,
        tl.where(is_history, history, tail).to(tl.int32),
        cols < out_cols,
    )


_expand_selected = fast_launch(_expand_selected_groups, by_specialization=True)


@triton.jit
def _qsa_paged_mqa_logits_mfma_kernel(
    q_ptr,
    k_cache_ptr,
    k_scale_ptr,
    page_table_ptr,
    token_to_request_ptr,
    query_positions_ptr,
    context_lens_ptr,
    visible_groups_ptr,
    row_starts_ptr,
    logits_ptr,
    stride_q_token,
    stride_q_head,
    stride_cache_page,
    stride_cache_token,
    stride_scale_page,
    stride_scale_token,
    stride_table_request,
    stride_logits_token,
    num_tokens,
    num_columns,
    num_cache_pages,
    num_requests,
    score_divisor,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    BMT: tl.constexpr,
    BN: tl.constexpr,
    KEY_FMT: tl.constexpr = 0,
    GROUP: tl.constexpr = 32,
) -> None:
    """`_qsa_paged_mqa_logits_kernel` on matrix cores.

    A program scores BMT consecutive query tokens against BN compressed keys;
    each key tile is loaded once and reused by every head and token. Tokens of one request are
    contiguous and requests ascend, so the program walks the few requests its
    rows touch. Column tiles past every row's causal horizon exit early: top-k
    reads each row only up to its visible count, so they are never read.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BMT + tl.arange(0, BMT)
    rvalid = rows < num_tokens
    request = tl.load(token_to_request_ptr + rows, mask=rvalid, other=-1)
    request_ok = rvalid & (request >= 0) & (request < num_requests)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    position = tl.load(query_positions_ptr + rows, mask=rvalid, other=-1)
    context = tl.load(context_lens_ptr + safe_request, mask=request_ok, other=0)
    visible = tl.maximum(
        0,
        tl.minimum((position + 1) // COMPRESS_RATIO, context // COMPRESS_RATIO),
    )
    visible = tl.where(request_ok, visible, 0)
    if pid_n == 0:
        tl.store(visible_groups_ptr + rows, visible, mask=rvalid)
        if row_starts_ptr is not None:
            tl.store(row_starts_ptr + rows, 0, mask=rvalid)
    col0 = pid_n * BN
    if col0 >= tl.max(visible, axis=0):
        return

    dims = tl.arange(0, HEAD_DIM)
    q_rows = q_ptr + rows[:, None].to(tl.int64) * stride_q_token + dims[None, :]
    columns = col0 + tl.arange(0, BN)
    logical_page = columns // PAGE_SIZE
    page_offset = columns % PAGE_SIZE
    # PAGE_TABLE_WIDTH is bucketed; mask the tail using the real score width.
    page_ok = (columns < num_columns) & (logical_page < PAGE_TABLE_WIDTH)
    safe_page = tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1)
    active = visible > 0
    req_lo = tl.min(tl.where(active, safe_request, num_requests), axis=0)
    req_hi = tl.max(tl.where(active, safe_request, -1), axis=0)
    score = tl.zeros((BMT, BN), dtype=tl.float32)
    HALF: tl.constexpr = HEAD_DIM // 2
    pairs = tl.arange(0, HALF)
    q_even = q_ptr + rows[:, None].to(tl.int64) * stride_q_token + 2 * pairs[None, :]
    for req in range(req_lo, req_hi + 1):
        physical = tl.load(
            page_table_ptr + req.to(tl.int64) * stride_table_request + safe_page,
            mask=page_ok,
            other=-1,
        )
        key_ok = page_ok & (physical >= 0) & (physical < num_cache_pages)
        safe_physical = tl.maximum(physical, 0).to(tl.int64)
        s = tl.zeros((BMT, BN), dtype=tl.float32)
        if KEY_FMT == 2:
            # MXFP4: decode each nibble plane to bf16 (exact), and let Q's even
            # and odd dims meet the low and high nibbles in two dots.
            packed = tl.load(
                k_cache_ptr
                + safe_physical[None, :] * stride_cache_page
                + page_offset[None, :] * stride_cache_token
                + pairs[:, None],
                mask=key_ok[None, :],
                other=0,
            ).to(tl.int32)
            exponent = tl.load(
                k_scale_ptr
                + safe_physical[None, :] * stride_scale_page
                + page_offset[None, :] * stride_scale_token
                + (pairs // (GROUP // 2))[:, None],
                mask=key_ok[None, :],
                other=127,
            )
            group_scale = _e8m0_value_hi(exponent)
            low_t = (_e2m1_value_lo(packed & 15) * group_scale).to(
                q_ptr.dtype.element_ty
            )
            high_t = (_e2m1_value_lo(packed >> 4) * group_scale).to(
                q_ptr.dtype.element_ty
            )
            for head in tl.static_range(NUM_HEADS):
                qe = tl.load(
                    q_even + head * stride_q_head, mask=rvalid[:, None], other=0.0
                )
                qo = tl.load(
                    q_even + head * stride_q_head + 1, mask=rvalid[:, None], other=0.0
                )
                s += tl.maximum(tl.dot(qo, high_t, acc=tl.dot(qe, low_t)), 0.0)
        else:
            keys_t = tl.load(
                k_cache_ptr
                + safe_physical[None, :] * stride_cache_page
                + page_offset[None, :] * stride_cache_token
                + dims[:, None],
                mask=key_ok[None, :],
                other=0.0,
            ).to(q_ptr.dtype.element_ty)
            for head in tl.static_range(NUM_HEADS):
                qh = tl.load(
                    q_rows + head * stride_q_head, mask=rvalid[:, None], other=0.0
                )
                s += tl.maximum(tl.dot(qh, keys_t), 0.0)
            if KEY_FMT == 1:
                # The row scale is positive, so it commutes with every ReLU.
                s *= tl.load(
                    k_scale_ptr
                    + safe_physical * stride_scale_page
                    + page_offset * stride_scale_token,
                    mask=key_ok,
                    other=0.0,
                )[None, :]
        score = tl.where((safe_request == req)[:, None], s, score)
    score = score / score_divisor
    tl.store(
        logits_ptr
        + rows[:, None].to(tl.int64) * stride_logits_token
        + columns[None, :],
        tl.where(columns[None, :] < visible[:, None], score, -float("inf")),
        mask=rvalid[:, None] & (columns < num_columns)[None, :],
    )


@triton.jit
def _qsa_paged_mqa_logits_stacked_kernel(
    q_ptr,
    k_cache_ptr,
    k_scale_ptr,
    page_table_ptr,
    token_to_request_ptr,
    query_positions_ptr,
    context_lens_ptr,
    visible_groups_ptr,
    row_starts_ptr,
    logits_ptr,
    stride_q_token,
    stride_q_head,
    stride_cache_page,
    stride_cache_token,
    stride_scale_page,
    stride_scale_token,
    stride_table_request,
    stride_logits_token,
    num_tokens,
    num_columns,
    num_cache_pages,
    num_requests,
    score_divisor,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    BMT: tl.constexpr,
    BN: tl.constexpr,
    KEY_FMT: tl.constexpr,
    GROUP: tl.constexpr,
) -> None:
    """`_qsa_paged_mqa_logits_mfma_kernel` with the heads stacked into M.

    A program's BMT query rows times NUM_HEADS heads form one M = BMT * heads
    operand, so a key tile is read once and meets every head of every row in
    a single dot; the per-head ReLU is applied before the heads are summed
    back out of M. BMT = 4 with 4 heads is one MFMA tile and, in decode, one
    request's verification rows -- each request's keys are read once rather
    than once per row. BF16, FP8 (row scale) and MXFP4 keys.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BMT + tl.arange(0, BMT)
    rvalid = rows < num_tokens
    request = tl.load(token_to_request_ptr + rows, mask=rvalid, other=-1)
    request_ok = rvalid & (request >= 0) & (request < num_requests)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    position = tl.load(query_positions_ptr + rows, mask=rvalid, other=-1)
    context = tl.load(context_lens_ptr + safe_request, mask=request_ok, other=0)
    visible = tl.maximum(
        0,
        tl.minimum((position + 1) // COMPRESS_RATIO, context // COMPRESS_RATIO),
    )
    visible = tl.where(request_ok, visible, 0)
    if pid_n == 0:
        tl.store(visible_groups_ptr + rows, visible, mask=rvalid)
        if row_starts_ptr is not None:
            tl.store(row_starts_ptr + rows, 0, mask=rvalid)
    # A program walks column tiles pid_n, pid_n + G, ... below the block's
    # widest visible count, G = the grid's second dimension.
    num_tiles = tl.cdiv(tl.minimum(tl.max(visible, axis=0), num_columns), BN)
    if pid_n >= num_tiles:
        return

    M: tl.constexpr = BMT * NUM_HEADS
    stacked = tl.arange(0, M)
    stacked_row = pid_m * BMT + stacked // NUM_HEADS
    q_base = (
        q_ptr
        + stacked_row.to(tl.int64) * stride_q_token
        + (stacked % NUM_HEADS) * stride_q_head
    )
    q_ok = (stacked_row < num_tokens)[:, None]
    HALF: tl.constexpr = HEAD_DIM // 2
    pairs = tl.arange(0, HALF)
    dims = tl.arange(0, HEAD_DIM)
    if KEY_FMT == 2:
        q_lo = tl.load(q_base[:, None] + 2 * pairs[None, :], mask=q_ok, other=0.0)
        q_hi = tl.load(q_base[:, None] + 2 * pairs[None, :] + 1, mask=q_ok, other=0.0)
    else:
        q_all = tl.load(q_base[:, None] + dims[None, :], mask=q_ok, other=0.0)

    active = visible > 0
    req_lo = tl.min(tl.where(active, safe_request, num_requests), axis=0)
    req_hi = tl.max(tl.where(active, safe_request, -1), axis=0)
    for tile in range(pid_n, num_tiles, tl.num_programs(1)):
        columns = tile * BN + tl.arange(0, BN)
        logical_page = columns // PAGE_SIZE
        page_offset = columns % PAGE_SIZE
        # PAGE_TABLE_WIDTH is bucketed; mask the tail using the real score width.
        page_ok = (columns < num_columns) & (logical_page < PAGE_TABLE_WIDTH)
        safe_page = tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1)
        score = tl.zeros((BMT, BN), dtype=tl.float32)
        for req in range(req_lo, req_hi + 1):
            physical = tl.load(
                page_table_ptr + req.to(tl.int64) * stride_table_request + safe_page,
                mask=page_ok,
                other=-1,
            )
            key_ok = page_ok & (physical >= 0) & (physical < num_cache_pages)
            safe_physical = tl.maximum(physical, 0).to(tl.int64)
            if KEY_FMT == 2:
                packed = tl.load(
                    k_cache_ptr
                    + safe_physical[None, :] * stride_cache_page
                    + page_offset[None, :] * stride_cache_token
                    + pairs[:, None],
                    mask=key_ok[None, :],
                    other=0,
                ).to(tl.int32)
                exponent = tl.load(
                    k_scale_ptr
                    + safe_physical[None, :] * stride_scale_page
                    + page_offset[None, :] * stride_scale_token
                    + (pairs // (GROUP // 2))[:, None],
                    mask=key_ok[None, :],
                    other=127,
                )
                group_scale = _e8m0_value_hi(exponent)
                low_t = (_e2m1_value_lo(packed & 15) * group_scale).to(
                    q_ptr.dtype.element_ty
                )
                high_t = (_e2m1_value_lo(packed >> 4) * group_scale).to(
                    q_ptr.dtype.element_ty
                )
                s = tl.dot(q_hi, high_t, acc=tl.dot(q_lo, low_t))
            else:
                keys_t = tl.load(
                    k_cache_ptr
                    + safe_physical[None, :] * stride_cache_page
                    + page_offset[None, :] * stride_cache_token
                    + dims[:, None],
                    mask=key_ok[None, :],
                    other=0.0,
                ).to(q_ptr.dtype.element_ty)
                s = tl.dot(q_all, keys_t)
            s = tl.sum(tl.reshape(tl.maximum(s, 0.0), (BMT, NUM_HEADS, BN)), axis=1)
            if KEY_FMT == 1:
                # The row scale is positive, so it commutes with every ReLU.
                s *= tl.load(
                    k_scale_ptr
                    + safe_physical * stride_scale_page
                    + page_offset * stride_scale_token,
                    mask=key_ok,
                    other=0.0,
                )[None, :]
            score = tl.where((safe_request == req)[:, None], s, score)
        score = score / score_divisor
        tl.store(
            logits_ptr
            + rows[:, None].to(tl.int64) * stride_logits_token
            + columns[None, :],
            tl.where(columns[None, :] < visible[:, None], score, -float("inf")),
            mask=rvalid[:, None] & (columns < num_columns)[None, :],
        )


# (BMT, BN, num_warps, column programs) of the stacked decode scorer per key
# format. Measured at 36 rows over 9 requests (MTP 3 verify) with L2 flushed
# between calls.
_STACKED_DECODE_TILES = {
    _FMT_BF16: (4, 32, 2, 256),
    _FMT_FP8: (4, 64, 4, 256),
    _FMT_FP4: (4, 64, 4, 256),
}
# gfx1250 BF16 keys: 64-column tiles and about 8 programs per CU split over the
# row programs (None). Qwen3.8 MTP verify, ~98K-token context, 12 caches
# rotated in one CUDA graph, us per call: bs1 4.73 -> 3.25, bs4 7.17 -> 5.09,
# bs16 14.85 -> 11.66, bs64 45.82 -> 38.86.
_STACKED_DECODE_TILES_GFX1250 = {_FMT_BF16: (4, 64, 2, None)}
_STACKED_DECODE_PROGRAMS_PER_CU = 8


_scorer_mfma = fast_launch(_qsa_paged_mqa_logits_mfma_kernel, by_specialization=True)
_scorer_stacked = fast_launch(
    _qsa_paged_mqa_logits_stacked_kernel, by_specialization=True
)


def _stacked_decode_tiles(key_fmt: int) -> tuple[int, int, int, int | None]:
    """(rows per program, column tile, warps, column programs or None)."""
    if _is_gfx1250() and key_fmt in _STACKED_DECODE_TILES_GFX1250:
        return _STACKED_DECODE_TILES_GFX1250[key_fmt]
    return _STACKED_DECODE_TILES[key_fmt]


# Cap on the FP32 logits buffer; scoring is chunked over query rows to respect
# it, because `columns` grows with the paged-cache capacity.
DEFAULT_LOGITS_WORKSPACE_BYTES = 128 * 1024 * 1024

_SCORING_BLOCK_N = 32
_SCORING_COLUMN_PROGRAMS = 64


def _check_vector(name: str, tensor: torch.Tensor, length: int | None = None) -> None:
    if tensor.ndim != 1 or tensor.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{name} must be a one-dimensional int32/int64 tensor")
    if length is not None and tensor.shape[0] != length:
        raise ValueError(f"{name} must contain {length} entries")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def qsa_paged_mqa_logits(
    q: torch.Tensor,
    compressed_k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_request: torch.Tensor,
    query_positions: torch.Tensor,
    context_lens: torch.Tensor,
    compress_ratio: int = 4,
    score_divisor: float | None = None,
    max_columns: int | None = None,
    row_starts: torch.Tensor | None = None,
    allow_flydsl: bool = False,
    compressed_k_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score compressed key groups.

    `q` is `[tokens, index_heads, head_dim]` and `compressed_k_cache` is
    `[pages, page_size, 1, head_dim]`. Returns FP32 logits `[tokens, columns]`
    and the per-row count of causally visible groups.

    A quantized cache comes with `compressed_k_scale`: FP8 (`head_dim` E4M3,
    scale `[pages, page_size, 1]` FP32) or MXFP4 (`head_dim / 2` bytes, scale
    `[pages, page_size, 1, head_dim / 32]` E8M0). Q stays in its own dtype.

    If supplied, `row_starts` is filled with zeros so top-k selection starts
    at column zero in each row, avoiding a separate initialization kernel.

    `allow_flydsl` lets the FlyDSL MFMA scorer take prefill calls. It tiles
    64 rows and makes one pass per request in the tile, so decode-shaped
    batches (a few rows per request) must not set it.

    `max_columns` caps how many compressed groups are scored. Column `c`
    addresses group `c` through the page table, so dropping the tail simply
    stops at a group no row can see -- the scores of the ones that remain are
    unchanged. Without it the width is the whole block table, and a 1k-token
    request on a 16k-token engine pays for 16k tokens of scoring and top-k on
    every one of the 12 QSA layers.
    """
    if q.ndim != 3 or q.shape[1] <= 0 or q.shape[2] <= 0:
        raise ValueError("q must have shape [tokens, heads, head_dim]")
    key_fmt = _cache_format(compressed_k_cache, compressed_k_scale)
    stored_dim = q.shape[2] // 2 if key_fmt == _FMT_FP4 else q.shape[2]
    if (
        compressed_k_cache.ndim != 4
        or compressed_k_cache.shape[2] != 1
        or compressed_k_cache.shape[3] != stored_dim
    ):
        raise ValueError(
            "compressed_k_cache must have shape [pages, page_size, 1, head_dim]"
        )
    if key_fmt == _FMT_BF16 and q.dtype != compressed_k_cache.dtype:
        raise ValueError("q and compressed_k_cache must have the same dtype")
    if key_fmt != _FMT_BF16 and (
        compressed_k_scale.shape[:3] != compressed_k_cache.shape[:3]
        or compressed_k_scale.stride(-1) != 1
        or q.stride(2) != 1
        or compressed_k_cache.stride(3) != 1
    ):
        raise ValueError("compressed_k_scale must page like compressed_k_cache")
    scale = compressed_k_cache if compressed_k_scale is None else compressed_k_scale
    scale_strides = (
        (0, 0) if compressed_k_scale is None else (scale.stride(0), scale.stride(1))
    )
    if page_table.ndim != 2 or page_table.dtype not in (torch.int32, torch.int64):
        raise ValueError("page_table must be a two-dimensional integer tensor")
    _check_vector("token_to_request", token_to_request, q.shape[0])
    _check_vector("query_positions", query_positions, q.shape[0])
    _check_vector("context_lens", context_lens, page_table.shape[0])
    if row_starts is not None:
        _check_vector("row_starts", row_starts, q.shape[0])

    divisor = q.shape[2] ** 0.5 if score_divisor is None else score_divisor
    if divisor <= 0:
        raise ValueError("score_divisor must be positive")
    columns = page_table.shape[1] * compressed_k_cache.shape[1]
    if max_columns is not None:
        columns = max(1, min(columns, int(max_columns)))
    logits = torch.empty((q.shape[0], columns), dtype=torch.float32, device=q.device)
    # The scorer writes every row's count; no separate zero-fill launch.
    visible_groups = torch.empty(q.shape[0], dtype=torch.int32, device=q.device)
    if q.shape[0] == 0 or columns == 0:
        visible_groups.zero_()
        if row_starts is not None:
            row_starts.zero_()
        return logits, visible_groups

    contiguous = (
        q.stride(2) == 1
        and compressed_k_cache.stride(3) == 1
        and page_table.stride(1) == 1
    )
    heads, head_dim = q.shape[1], q.shape[2]
    bmt, bn, warps, column_programs = _stacked_decode_tiles(key_fmt)
    row_programs = triton.cdiv(q.shape[0], bmt)
    if column_programs is None:
        column_programs = max(
            1, _STACKED_DECODE_PROGRAMS_PER_CU * get_cu_num() // row_programs
        )
    # Decode-sized batches stack each row's heads into the MFMA M dimension,
    # so a few rows per request still fill it and a request's keys are read
    # once rather than once per row. With gfx1250 tiles an MTP verify batch
    # (bmt rows per request) stays stacked past 256 rows.
    if (
        (
            q.shape[0] <= 256
            or (
                key_fmt in _STACKED_DECODE_TILES_GFX1250
                and _is_gfx1250()
                and q.shape[0] == bmt * page_table.shape[0]
            )
        )
        and envs.ATOM_QSA_STACKED_DECODE_SCORER
        and contiguous
        and heads & (heads - 1) == 0
        and bmt * heads >= 16
        and head_dim & (head_dim - 1) == 0
        and head_dim >= 16
    ):
        _scorer_stacked[(row_programs, min(triton.cdiv(columns, bn), column_programs))](
            q,
            compressed_k_cache,
            scale,
            page_table,
            token_to_request,
            query_positions,
            context_lens,
            visible_groups,
            row_starts,
            logits,
            q.stride(0),
            q.stride(1),
            compressed_k_cache.stride(0),
            compressed_k_cache.stride(1),
            *scale_strides,
            page_table.stride(0),
            logits.stride(0),
            q.shape[0],
            columns,
            compressed_k_cache.shape[0],
            page_table.shape[0],
            float(divisor),
            PAGE_SIZE=compressed_k_cache.shape[1],
            PAGE_TABLE_WIDTH=_table_width_bucket(page_table.shape[1]),
            NUM_HEADS=heads,
            HEAD_DIM=head_dim,
            COMPRESS_RATIO=compress_ratio,
            BMT=bmt,
            BN=bn,
            KEY_FMT=key_fmt,
            GROUP=FP4_GROUP,
            num_warps=warps,
        )
        return logits, visible_groups
    # Otherwise decode-sized batches keep the CUDA-core kernel: one row per
    # request leaves the MFMA M dimension mostly empty and cuts the grid 16x.
    if (
        q.shape[0] > 256
        and q.stride(2) == 1
        and compressed_k_cache.stride(3) == 1
        and page_table.stride(1) == 1
        and q.shape[2] >= 16
    ):
        # The FlyDSL kernel tiles 64 rows and makes one pass per request in
        # the tile, so it only pays off for prefill; it is built for 16
        # compressed rows per page (KV block size 64, as SGLang serving uses)
        # and BF16 keys.
        if (
            allow_flydsl
            and key_fmt == _FMT_BF16
            and compressed_k_cache.shape[1] == qsa_flydsl_layout.PAGE_SIZE
        ):
            qsa_flydsl_layout.qsa_paged_mqa_logits_flydsl(
                q,
                compressed_k_cache,
                page_table,
                token_to_request,
                query_positions,
                context_lens,
                compress_ratio,
                float(divisor),
                logits,
                visible_groups,
                row_starts,
            )
            return logits, visible_groups
        bmt, bn = 16, 128
        _scorer_mfma[(triton.cdiv(q.shape[0], bmt), triton.cdiv(columns, bn))](
            q,
            compressed_k_cache,
            scale,
            page_table,
            token_to_request,
            query_positions,
            context_lens,
            visible_groups,
            row_starts,
            logits,
            q.stride(0),
            q.stride(1),
            compressed_k_cache.stride(0),
            compressed_k_cache.stride(1),
            *scale_strides,
            page_table.stride(0),
            logits.stride(0),
            q.shape[0],
            columns,
            compressed_k_cache.shape[0],
            page_table.shape[0],
            float(divisor),
            PAGE_SIZE=compressed_k_cache.shape[1],
            PAGE_TABLE_WIDTH=_table_width_bucket(page_table.shape[1]),
            NUM_HEADS=q.shape[1],
            HEAD_DIM=q.shape[2],
            COMPRESS_RATIO=compress_ratio,
            BMT=bmt,
            BN=bn,
            KEY_FMT=key_fmt,
            GROUP=FP4_GROUP,
            num_warps=4,
        )
        return logits, visible_groups
    column_programs = min(
        triton.cdiv(columns, _SCORING_BLOCK_N), _SCORING_COLUMN_PROGRAMS
    )
    if key_fmt == _FMT_FP4:
        _qsa_paged_mqa_logits_fp4_kernel[(q.shape[0], column_programs)](
            q,
            compressed_k_cache,
            scale,
            page_table,
            token_to_request,
            query_positions,
            context_lens,
            visible_groups,
            row_starts,
            logits,
            q.stride(0),
            q.stride(1),
            compressed_k_cache.stride(0),
            compressed_k_cache.stride(1),
            *scale_strides,
            page_table.stride(0),
            page_table.stride(1),
            logits.stride(0),
            q.shape[0],
            columns,
            compressed_k_cache.shape[0],
            page_table.shape[0],
            float(divisor),
            PAGE_SIZE=compressed_k_cache.shape[1],
            PAGE_TABLE_WIDTH=_table_width_bucket(page_table.shape[1]),
            NUM_HEADS=q.shape[1],
            HEAD_DIM=q.shape[2],
            COMPRESS_RATIO=compress_ratio,
            GROUP=FP4_GROUP,
            BLOCK_N=_SCORING_BLOCK_N,
            num_warps=4,
        )
        return logits, visible_groups
    _qsa_paged_mqa_logits_kernel[(q.shape[0], column_programs)](
        q,
        compressed_k_cache,
        scale,
        page_table,
        token_to_request,
        query_positions,
        context_lens,
        visible_groups,
        row_starts,
        logits,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        compressed_k_cache.stride(0),
        compressed_k_cache.stride(1),
        compressed_k_cache.stride(3),
        *scale_strides,
        page_table.stride(0),
        page_table.stride(1),
        logits.stride(0),
        q.shape[0],
        columns,
        compressed_k_cache.shape[0],
        page_table.shape[0],
        float(divisor),
        PAGE_SIZE=compressed_k_cache.shape[1],
        PAGE_TABLE_WIDTH=_table_width_bucket(page_table.shape[1]),
        NUM_HEADS=q.shape[1],
        HEAD_DIM=q.shape[2],
        COMPRESS_RATIO=compress_ratio,
        BLOCK_N=_SCORING_BLOCK_N,
        BLOCK_D=triton.next_power_of_2(q.shape[2]),
        KEY_FP8=key_fmt == _FMT_FP8,
        num_warps=4,
    )
    return logits, visible_groups


def qsa_expand_block_indices(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    context_lens: torch.Tensor,
    token_to_request: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
    out: torch.Tensor | None = None,
    output_width: int | None = None,
) -> torch.Tensor:
    """Expand selected groups to token ids and append the causal tail.

    `output_width` may be narrower than the full `token_topk + ratio - 1` when
    the caller knows the context cannot fill it: column `c` of the result
    depends only on `c` and the row's own counts, so truncating drops columns
    that would have been `-1` padding anyway.
    """
    if compress_ratio <= 0 or token_topk <= 0:
        raise ValueError("compress_ratio and token_topk must be positive")
    if block_indices.ndim != 2 or block_indices.dtype != torch.int32:
        raise ValueError("block_indices must be a two-dimensional int32 tensor")
    if token_topk % compress_ratio:
        raise ValueError("token_topk must be divisible by compress_ratio")
    _check_vector("query_positions", query_positions, block_indices.shape[0])
    _check_vector("token_to_request", token_to_request, block_indices.shape[0])
    _check_vector("context_lens", context_lens)

    block_topk = block_indices.shape[1]
    if block_topk > token_topk // compress_ratio:
        raise ValueError(
            f"block_indices must have at most {token_topk // compress_ratio} columns"
        )
    if output_width is None:
        output_width = token_topk + compress_ratio - 1
    if out is None:
        out = torch.empty(
            (block_indices.shape[0], output_width),
            dtype=torch.int32,
            device=block_indices.device,
        )
    elif out.dtype != torch.int32 or out.shape != (
        block_indices.shape[0],
        output_width,
    ):
        raise ValueError("out has an invalid shape")
    if block_indices.shape[0] == 0:
        return out

    _expand_selected[(block_indices.shape[0], triton.cdiv(output_width, 128))](
        block_indices,
        context_lens,
        query_positions,
        token_to_request,
        out,
        context_lens.numel(),
        block_topk,
        output_width,
        block_indices.stride(0),
        block_indices.stride(1),
        out.stride(0),
        out.stride(1),
        RATIO=compress_ratio,
        BLOCK=128,
    )
    return out


def qsa_selection_widths(
    compressed_k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
    max_seq_len: int | None,
) -> tuple[int, int, int]:
    """(scored columns, selected groups per row, emitted token width).

    Width is `budget + ratio - 1` unless `max_seq_len` -- the longest
    sequence in the batch -- shows the context cannot fill it, in which case
    both the scored width and the emitted width shrink to what the context can
    actually reach. Everything dropped would have been `-1` padding, so the
    result is identical column for column, but a 1k-token request on a
    16k-token engine stops paying 16k-token scoring and top-k costs on each of
    the 12 QSA layers.
    """
    if compress_ratio <= 0 or token_topk <= 0 or token_topk % compress_ratio:
        raise ValueError("token_topk must be positive and divisible by compress_ratio")
    columns = page_table.shape[1] * compressed_k_cache.shape[1]
    if columns < 1:
        raise ValueError("compressed paged-cache capacity must be positive")
    block_topk = min(token_topk // compress_ratio, columns)
    if max_seq_len is not None:
        reachable = (int(max_seq_len) + compress_ratio - 1) // compress_ratio
        # Round the bucket up to a power of two. `BLOCK_TOPK`, `OUTPUT_WIDTH`
        # and `TOPK` are Triton constexprs, so an exact width would recompile
        # the expand and GQA kernels every few decoded tokens -- which costs
        # far more than the work it saves. Rounding up is always safe: a
        # top-k wider than the visible groups just returns -1 for the extras.
        bucket = 1 << (max(reachable, 1) - 1).bit_length()
        columns = max(1, min(columns, bucket))
        block_topk = max(1, min(block_topk, bucket))
    return columns, block_topk, block_topk * compress_ratio + compress_ratio - 1


def qsa_select_paged_groups(
    q: torch.Tensor,
    compressed_k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_request: torch.Tensor,
    query_positions: torch.Tensor,
    context_lens: torch.Tensor,
    token_topk: int,
    compress_ratio: int = 4,
    logits_workspace_bytes: int = DEFAULT_LOGITS_WORKSPACE_BYTES,
    max_seq_len: int | None = None,
    allow_flydsl: bool = False,
    compressed_k_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int]:
    """Score and select: `[tokens, block_topk]` group ids, and the token width
    `qsa_expand_block_indices` must emit for them.

    Every row depends only on its own query, request and position, so callers
    may select a row range and assemble the rows elsewhere; the widths depend
    only on the batch-wide `page_table` and `max_seq_len`.
    """
    columns, block_topk, output_width = qsa_selection_widths(
        compressed_k_cache, page_table, token_topk, compress_ratio, max_seq_len
    )
    rows = q.shape[0]
    groups = torch.empty((rows, block_topk), dtype=torch.int32, device=q.device)
    # Chunk over query rows so the FP32 logits buffer stays within budget.
    rows_per_chunk = max(1, logits_workspace_bytes // max(columns * 4, 1))
    for row_start in range(0, rows, rows_per_chunk):
        row_end = min(row_start + rows_per_chunk, rows)
        row_slice = slice(row_start, row_end)
        row_starts = torch.empty(
            row_end - row_start, dtype=torch.int32, device=q.device
        )
        logits, visible_groups = qsa_paged_mqa_logits(
            q[row_slice],
            compressed_k_cache,
            page_table,
            token_to_request[row_slice],
            query_positions[row_slice],
            context_lens,
            compress_ratio,
            max_columns=columns,
            row_starts=row_starts,
            allow_flydsl=allow_flydsl,
            compressed_k_scale=compressed_k_scale,
        )
        top_k_per_row_prefill(
            logits,
            row_starts,
            visible_groups,
            groups[row_slice],
            None,
            logits.shape[0],
            logits.stride(0),
            logits.stride(1),
            block_topk,
            # Equal index scores must choose the same keys and ordering in
            # single-token decode and multi-token verification.
            stable=True,
        )
    return groups, output_width


def qsa_select_paged_tokens(
    q: torch.Tensor,
    compressed_k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_request: torch.Tensor,
    query_positions: torch.Tensor,
    context_lens: torch.Tensor,
    token_topk: int,
    compress_ratio: int = 4,
    out: torch.Tensor | None = None,
    logits_workspace_bytes: int = DEFAULT_LOGITS_WORKSPACE_BYTES,
    max_seq_len: int | None = None,
    allow_flydsl: bool = False,
    compressed_k_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Score, select and expand in one call: `[tokens, width]` token ids
    (see `qsa_selection_widths` for the width)."""
    rows = q.shape[0]
    _, _, output_width = qsa_selection_widths(
        compressed_k_cache, page_table, token_topk, compress_ratio, max_seq_len
    )
    if out is None:
        out = torch.empty((rows, output_width), dtype=torch.int32, device=q.device)
    elif out.shape[0] != rows or out.shape[1] < output_width:
        raise ValueError("out has an invalid shape")
    else:
        out = out[:, :output_width]
    if rows == 0:
        return out
    groups, _ = qsa_select_paged_groups(
        q,
        compressed_k_cache,
        page_table,
        token_to_request,
        query_positions,
        context_lens,
        token_topk,
        compress_ratio,
        logits_workspace_bytes=logits_workspace_bytes,
        max_seq_len=max_seq_len,
        allow_flydsl=allow_flydsl,
        compressed_k_scale=compressed_k_scale,
    )
    return qsa_expand_block_indices(
        groups,
        query_positions,
        context_lens,
        token_to_request,
        compress_ratio,
        token_topk,
        out,
        output_width=output_width,
    )


@triton.jit
def _qsa_sparse_paged_gqa_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    k_scale_ptr,
    v_scale_ptr,
    logical_indices_ptr,
    block_table_ptr,
    token_to_request_ptr,
    output_ptr,
    partial_max_ptr,
    partial_sum_ptr,
    widths_ptr,
    stride_q_token,
    stride_q_head,
    stride_q_dim,
    stride_k_page,
    stride_k_token,
    stride_k_head,
    stride_k_dim,
    stride_v_page,
    stride_v_token,
    stride_v_head,
    stride_v_dim,
    stride_scale_page,
    stride_scale_token,
    stride_scale_head,
    stride_indices_token,
    stride_indices_column,
    stride_table_request,
    stride_table_page,
    stride_output_token,
    stride_output_head,
    stride_output_dim,
    num_tokens,
    num_cache_pages,
    num_requests,
    softmax_scale,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    KV_SPLITS: tl.constexpr = 1,
    SUB_GROUP: tl.constexpr = 0,
    KV_FP8: tl.constexpr = False,
) -> None:
    """Apply GQA over arbitrary logical tokens in separate paged BF16 K/V.

    FP8 K/V carry one FP32 scale per (token, KV head): the key's multiplies
    its score column, the value's folds into that column's probability before
    the PV product, and the running sum stays over unscaled probabilities.
    """
    token = tl.program_id(0)
    part = tl.program_id(2)
    ACTIVE_SUB: tl.constexpr = SUB_GROUP if SUB_GROUP > 0 else GROUP_SIZE
    NUM_HEAD_GROUPS: tl.constexpr = (GROUP_SIZE + ACTIVE_SUB - 1) // ACTIVE_SUB
    kv_head = tl.program_id(1) // NUM_HEAD_GROUPS
    head_group = tl.program_id(1) % NUM_HEAD_GROUPS
    if KV_SPLITS > 1:  # noqa: SIM102 -- compile-time guard for widths_ptr=None
        if tl.program_id(1) == 0 and part == 0:
            tl.store(widths_ptr + token, TOPK)
    request = tl.load(token_to_request_ptr + token)
    request_valid = (request >= 0) & (request < num_requests)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)

    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, BLOCK_D)
    first_q_head = kv_head * GROUP_SIZE + head_group * ACTIVE_SUB
    query = tl.load(
        q_ptr
        + token * stride_q_token
        + (first_q_head + head_offsets[:, None]) * stride_q_head
        + dim_offsets[None, :] * stride_q_dim,
        mask=(head_offsets[:, None] < ACTIVE_SUB) & (dim_offsets[None, :] < HEAD_DIM),
        other=0.0,
    )
    query = (query * softmax_scale * 1.4426950408889634).to(query.dtype)

    running_max = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    running_sum = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    column_offsets = tl.arange(0, BLOCK_N)

    partition_size = tl.cdiv(TOPK, KV_SPLITS * BLOCK_N) * BLOCK_N
    if part * partition_size >= TOPK:
        return
    for start in tl.range(
        part * partition_size, tl.minimum((part + 1) * partition_size, TOPK), BLOCK_N
    ):
        columns = start + column_offsets
        logical_token = tl.load(
            logical_indices_ptr
            + token * stride_indices_token
            + columns * stride_indices_column,
            mask=columns < TOPK,
            other=-1,
        )
        safe_logical_token = tl.maximum(logical_token, 0)
        logical_page = safe_logical_token // PAGE_SIZE
        page_offset = safe_logical_token % PAGE_SIZE
        valid = (
            (token < num_tokens)
            & request_valid
            & (logical_token >= 0)
            & (logical_page < PAGE_TABLE_WIDTH)
        )
        physical_page = tl.load(
            block_table_ptr
            + safe_request * stride_table_request
            + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1) * stride_table_page,
            mask=valid,
            other=-1,
        )
        valid &= (physical_page >= 0) & (physical_page < num_cache_pages)
        safe_physical_page = tl.maximum(physical_page, 0).to(tl.int64)

        keys = tl.load(
            k_cache_ptr
            + safe_physical_page[None, :] * stride_k_page
            + page_offset[None, :] * stride_k_token
            + kv_head * stride_k_head
            + dim_offsets[:, None] * stride_k_dim,
            mask=(dim_offsets[:, None] < HEAD_DIM) & valid[None, :],
            other=0.0,
            cache_modifier=".cg",
        )
        values = tl.load(
            v_cache_ptr
            + safe_physical_page[:, None] * stride_v_page
            + page_offset[:, None] * stride_v_token
            + kv_head * stride_v_head
            + dim_offsets[None, :] * stride_v_dim,
            mask=valid[:, None] & (dim_offsets[None, :] < HEAD_DIM),
            other=0.0,
            cache_modifier=".cg",
        )

        if KV_FP8:
            scale_offset = (
                safe_physical_page * stride_scale_page
                + page_offset * stride_scale_token
                + kv_head * stride_scale_head
            )
            key_scale = tl.load(k_scale_ptr + scale_offset, mask=valid, other=0.0)
            value_scale = tl.load(v_scale_ptr + scale_offset, mask=valid, other=0.0)
            qk = tl.dot(query, keys.to(query.dtype))
            scores = tl.where(valid[None, :], qk * key_scale[None, :], -1.0e20)
        else:
            scores = tl.where(valid[None, :], tl.dot(query, keys), -1.0e20)
        next_max = tl.maximum(running_max, tl.max(scores, axis=1))
        alpha = tl.math.exp2(running_max - next_max)
        probabilities = tl.where(
            valid[None, :],
            tl.math.exp2(scores - next_max[:, None]),
            0.0,
        )
        if KV_FP8:
            accumulator = tl.dot(
                (probabilities * value_scale[None, :]).to(query.dtype),
                values.to(query.dtype),
                acc=accumulator * alpha[:, None],
            )
        else:
            accumulator = tl.dot(
                probabilities.to(values.dtype),
                values,
                acc=accumulator * alpha[:, None],
            )
        running_sum = running_sum * alpha + tl.sum(probabilities, axis=1)
        running_max = next_max

    if KV_SPLITS > 1:
        # Reduction consumes unnormalized [token, head, split, dim] partials
        # with each split's running maximum and sum for base-2 softmax.
        partial_offset = (
            token * NUM_KV_HEADS * GROUP_SIZE + first_q_head + head_offsets
        ) * KV_SPLITS + part
        tl.store(
            partial_max_ptr + partial_offset, running_max, head_offsets < ACTIVE_SUB
        )
        tl.store(
            partial_sum_ptr + partial_offset, running_sum, head_offsets < ACTIVE_SUB
        )
        output_ptr += part * HEAD_DIM
        output = accumulator
    else:
        output = tl.where(
            running_sum[:, None] > 0,
            accumulator / tl.maximum(running_sum[:, None], 1.0e-20),
            0.0,
        )
    tl.store(
        output_ptr
        + token * stride_output_token
        + (first_q_head + head_offsets[:, None]) * stride_output_head
        + dim_offsets[None, :] * stride_output_dim,
        output,
        mask=(token < num_tokens)
        & (head_offsets[:, None] < ACTIVE_SUB)
        & (dim_offsets[None, :] < HEAD_DIM),
    )


# (BLOCK_N, num_warps, num_stages, waves_per_eu) per (FP8 K/V, prefill) in
# place of `_kernel_config`'s pick; absent keys keep it. Measured at the
# issue's points (36 decode rows over 9 requests; one 16384-row prefill at
# 98304 context).
_GQA_TILES = {(True, False): (32, 4, 2, 0), (True, True): (32, 2, 2, 0)}


_sparse_paged_gqa = fast_launch(_qsa_sparse_paged_gqa_kernel, by_specialization=True)


def qsa_sparse_paged_gqa(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_request: torch.Tensor,
    softmax_scale: float | None = None,
    kv_splits: int | None = None,
    num_decode_requests: int | None = None,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Grouped-query attention restricted to `logical_indices` (-1 = padding).

    FP8 K/V come with `k_scale` / `v_scale`, FP32 `[pages, page, heads]`.
    """
    if q.ndim != 3:
        raise ValueError("q must be [tokens, query_heads, head_dim]")
    if k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("K/V caches must have matching [pages, page, heads, dim]")
    kv_fp8 = _cache_format(k_cache, k_scale) == _FMT_FP8
    if kv_fp8:
        if (
            v_cache.dtype != k_cache.dtype
            or v_scale is None
            or k_scale.shape != k_cache.shape[:3]
            or v_scale.stride() != k_scale.stride()
        ):
            raise ValueError("FP8 K/V need matching [pages, page, heads] scales")
    elif q.dtype != k_cache.dtype or q.dtype != v_cache.dtype:
        raise ValueError("q, k_cache and v_cache must have the same dtype")
    if q.shape[2] != k_cache.shape[3] or q.shape[1] % k_cache.shape[2]:
        raise ValueError("query heads must form equal groups over KV heads")
    if (
        logical_indices.ndim != 2
        or logical_indices.shape[0] != q.shape[0]
        or logical_indices.dtype != torch.int32
    ):
        raise ValueError("logical_indices must be int32 [tokens, selection_width]")
    if block_table.ndim != 2:
        raise ValueError("block_table must be a two-dimensional integer tensor")
    if (
        token_to_request.shape != (q.shape[0],)
        or token_to_request.dtype not in (torch.int32, torch.int64)
        or not token_to_request.is_contiguous()
    ):
        raise ValueError("token_to_request must be contiguous int32/int64 [tokens]")

    scale = q.shape[2] ** -0.5 if softmax_scale is None else softmax_scale
    if (
        kv_splits is None
        and q.shape[0] > 0
        and logical_indices.shape[1] > 0
        and logical_indices.stride(1) == 1
        and block_table.stride(1) == 1
        and _is_gfx1250()
        and qsa_gfx1250_supports(q, k_cache, v_cache, k_scale, v_scale)
    ):
        return qsa_sparse_paged_gqa_gfx1250(
            q,
            k_cache,
            v_cache,
            logical_indices,
            block_table,
            token_to_request,
            scale,
            _table_width_bucket(block_table.shape[1]),
            get_cu_num(),
            k_scale=k_scale,
            v_scale=v_scale,
        )
    # Split-K reduction requires contiguous output head dimensions.
    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    if q.shape[0] == 0:
        return out

    group_size = q.shape[1] // k_cache.shape[2]
    block_d = max(16, triton.next_power_of_2(q.shape[2]))
    if kv_splits is None:
        split_rows = q.shape[0]
        if split_rows <= 0:
            raise ValueError("num_decode_requests must be positive")
        kv_splits = _kv_splits_heuristic(
            split_rows, k_cache.shape[2], logical_indices.shape[1]
        )
    if kv_splits < 1 or kv_splits & (kv_splits - 1):
        raise ValueError("kv_splits must be a positive power of two")
    block_n, num_warps, num_stages, waves_per_eu, sub_group = _kernel_config(
        q.shape[0], k_cache.shape[2], kv_splits, group_size
    )
    override = _GQA_TILES.get((kv_fp8, num_decode_requests is None))
    if override is not None:
        block_n, num_warps, num_stages, waves_per_eu = override
    num_head_groups = (group_size + sub_group - 1) // sub_group
    block_m = max(16, triton.next_power_of_2(sub_group))
    if logical_indices.shape[1] == 0:
        # Empty selections produce zero attention output; skip split reduction.
        return out.zero_()
    target, partial_max, partial_sum, widths = split_k_buffers(out, kv_splits)
    grid_y = k_cache.shape[2] * num_head_groups
    _sparse_paged_gqa[(q.shape[0], grid_y, kv_splits)](
        q,
        k_cache,
        v_cache,
        k_scale if kv_fp8 else k_cache,
        v_scale if kv_fp8 else v_cache,
        logical_indices,
        block_table,
        token_to_request,
        target,
        partial_max,
        partial_sum,
        widths,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        k_cache.stride(3),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        v_cache.stride(3),
        *(k_scale.stride() if kv_fp8 else (0, 0, 0)),
        logical_indices.stride(0),
        logical_indices.stride(1),
        block_table.stride(0),
        block_table.stride(1),
        target.stride(0),
        target.stride(1),
        target.stride(-1),
        q.shape[0],
        k_cache.shape[0],
        block_table.shape[0],
        float(scale),
        TOPK=logical_indices.shape[1],
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=_table_width_bucket(block_table.shape[1]),
        NUM_KV_HEADS=k_cache.shape[2],
        GROUP_SIZE=group_size,
        HEAD_DIM=q.shape[2],
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        KV_SPLITS=kv_splits,
        SUB_GROUP=sub_group if sub_group < group_size else 0,
        KV_FP8=kv_fp8,
        num_warps=num_warps,
        num_stages=num_stages,
        waves_per_eu=waves_per_eu,
    )
    reduce_split_k(out, target, partial_max, partial_sum, widths, kv_splits, block_n)
    return out
