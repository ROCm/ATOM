# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax M3 lightning-indexer block scoring + top-k.

Index queries score each 128-token block of index keys (max over the block),
then the top-k blocks (plus forced init/local blocks) are selected per query
token. The KV page size is forced to equal the sparse block size (128), so one
sparse block maps to exactly one page.

The two phases score differently -- prefill over whole query tiles, decode over
one request's rows at a time -- and then share a selector. A bf16 / fp8 index cache
is scored by the Triton kernels here; an FP4 one (``--index-cache-dtype fp4`` for MXFP4,
``nvfp4`` for NVFP4) by aiter's FlyDSL scorers, which write the same fp32 block scores
(see :func:`minimax_m3_index_topk_decode` for their layout). The selector after either
is this module's Triton one, or aiter's per-row one where it is cheaper.

Index-K cache layout: ``(num_blocks, 128, idx_head_dim)`` for bf16 / fp8, uint8
``(num_blocks, 8704)`` MXFP4 pages or ``(num_blocks, 9216)`` NVFP4 pages otherwise. The
indexer is MQA: index_q carries num_idx_heads heads, index_k one, shared by all of them.

Only the paths MiniMax M3 uses are implemented: score_type="max", index value
disabled (score-only indexer). The selected block ids feed the block-sparse
attention kernels in ``sparse_attn``.
"""

import functools

import torch

# Adapted for ATOM: the vLLM original took these from `vllm.triton_utils`,
# which couples to vLLM internals. ATOM imports triton directly everywhere else.
import triton
import triton.language as tl
from aiter.jit.utils.chip_info import get_gfx_runtime

from atom.model_ops import ext_kernels
from atom.utils import envs

from . import prefill_policy as _prefill_policy
from .decode_score_policy import (
    decode_score_num_warps,
    use_transposed_decode_score,
)

SCORE_BLOCK_SIZE_Q = _prefill_policy.SCORE_BLOCK_SIZE_Q
_prefill_score_config = _prefill_policy.prefill_score_config
_parallel_prefill_selector_wins = _prefill_policy.parallel_prefill_selector_wins
PREFILL_TOPK_MIN_BLOCK_SIZE_K = _prefill_policy.PREFILL_TOPK_MIN_BLOCK_SIZE_K
PREFILL_TOPK_MAX_BLOCK_SIZE_K = _prefill_policy.PREFILL_TOPK_MAX_BLOCK_SIZE_K
PREFILL_TOPK_NUM_WARPS = _prefill_policy.PREFILL_TOPK_NUM_WARPS

from atom.model_ops.minimax_m3.geometry import SPARSE_BLOCK_SIZE
from atom.model_ops.minimax_m3.mxfp4_pages import page_views
from atom.model_ops.minimax_m3.nvfp4_kernels.nvfp4 import (
    NVFP4_SCALED_DOT,
    NVFP4_WHOLE_ROWS,
    nvfp4_block_max,
    nvfp4_load_even_odd,
    nvfp4_load_packed,
    nvfp4_load_rows,
    nvfp4_query_e4m3,
    nvfp4_scaled_dot,
    nvfp4_split_query,
)
from atom.model_ops.minimax_m3.nvfp4_pages import index_page_views as nvfp4_page_views


@functools.cache
def flydsl_ops():
    """aiter's FlyDSL module (FP4 index scorers, work map), imported on first use:
    every bf16 / fp8 deployment imports this module and must not need FlyDSL."""
    from aiter.ops import flydsl

    return flydsl


def _fp4_index_ops(index_scorer):
    """The page views, prefill scorer and decode scorer of the FP4 index cache an
    `IndexScoreBuffers` record is for: MXFP4, or NVFP4 when ``index_scorer.nvfp4``."""
    ops = flydsl_ops()
    if index_scorer.nvfp4:
        return (
            nvfp4_page_views,
            ops.minimax_m3_index_score_prefill_nvfp4_flydsl,
            ops.minimax_m3_index_score_nvfp4_flydsl,
        )
    return (
        page_views,
        ops.minimax_m3_index_score_prefill_fp4_flydsl,
        ops.minimax_m3_index_score_fp4_flydsl,
    )


@functools.cache
def _small_k_selector():
    """aiter's per-row selector and its support predicate: the Triton selector's pins
    in one pass, though it breaks exact score ties by its own chunk order, not toward
    the higher block id as Triton does (7us against 36us at a 1M context;
    `_aiter_selector_wins` says where). Imported on first use, like `flydsl_ops`; no
    fallback: an aiter without it (minimum #7014, see the configuration guide) fails here.
    """
    from aiter.ops.flydsl.topk.topk_per_row_small_k import (
        topk_per_row_small_k,
        topk_per_row_small_k_supported,
    )

    return topk_per_row_small_k, topk_per_row_small_k_supported


DECODE_SCORE_NUM_STAGES = 3
DECODE_SCORE_FP4_NUM_STAGES = 1
# gfx1250 FP4 (scaled-WMMA read) decode warps, every batch and query length.
# MI455X b64 / 300K, transposed, one stage: q1 99.7 us at 1 warp, 104 at 2, 139
# at 4; q8 102.8 at 1, 108 at 2, 141 at 4 (the shared FP8 policy gives q8 four).
# 138 VGPRs at one warp, none spilled.
DECODE_SCORE_FP4_NUM_WARPS = 1
_FP8_DTYPES = tuple(
    dtype
    for dtype in (
        getattr(torch, "float8_e4m3fn", None),
        getattr(torch, "float8_e4m3fnuz", None),
        getattr(torch, "float8_e5m2", None),
        getattr(torch, "float8_e5m2fnuz", None),
    )
    if dtype is not None
)


def _check_fp4_index(payload: torch.Tensor, scale: torch.Tensor, head_dim: int):
    """The FP4 index planes the scorers read: rows contiguous (their strides are
    compile-time constants there), head_dim 128, pages 16 B aligned."""
    if not (
        head_dim == 128
        and payload.dtype == torch.uint8
        and scale.dtype == torch.uint8
        and payload.shape[1:] == (SPARSE_BLOCK_SIZE, head_dim // 2)
        and scale.shape == (payload.shape[0], SPARSE_BLOCK_SIZE, head_dim // 16)
        and payload.stride()[1:] == (head_dim // 2, 1)
        and scale.stride()[1:] == (head_dim // 16, 1)
        and payload.stride(0) % 16 == 0
        and scale.stride(0) % 16 == 0
    ):
        raise ValueError(
            "FP4 index cache must be uint8 [pages, 128, 64] + [pages, 128, 8] "
            "with contiguous rows and 16 B aligned pages"
        )


# Bounds on the decode score split, one per end of the batch range. MIN_BLOCKS
# floors the blocks a chunk walks -- the query tile is loaded once outside the
# block loop, so at one block per chunk that fixed cost is the whole cost.
# TARGET_GRID caps total workgroups, which MIN_BLOCKS alone cannot: it ignores
# batch, so the grid grows without limit (275 us at batch 128 vs 202 capped).
# Both are fits, not derivations -- the best (batch x chunks) runs 8k-44k over
# batch 16-128, and 1<<14 stays within 5% of the per-batch optimum there.
DECODE_SCORE_TARGET_GRID = 1 << 14
DECODE_SCORE_MIN_BLOCKS = 3
# Physical 16-pages per logical 128-block for the page-16 SHUFFLE ASM/gluon cache.
# Used by the fused block-table emission in the topk kernels.
#
# Deliberately a literal rather than an import: `sparse_attn` imports this
# module (`build_n_valid_column_per_row`), so importing its
# `PAGES_PER_SPARSE_BLOCK` back would close a cycle. The value is therefore
# duplicated and must stay equal to `sparse_attn.PAGES_PER_SPARSE_BLOCK`
# (`SPARSE_BLOCK_SIZE // ASM_PAGE_SIZE`); `tests/test_minimax_m3_page_geometry.py`
# asserts that rather than leaving it to a comment.
PAGES_PER_SPARSE_BLOCK = 8
# Pages per logical 128-block of the NVFP4 sparse KV pool (page 128): the
# emitted table is then the FlyDSL paged decode's page-128 table.
NVFP4_PAGES_PER_BLOCK = 1

# Packed candidate keys occupy bits 0..48: 16 block-id bits, 32 ordered-score
# bits and one real-candidate bit. Mailbox users put their tag above this.
SCORE_KEY_BITS = 49
_SCORE_KEY_REAL_BIT = tl.constexpr(SCORE_KEY_BITS - 1)
assert (
    (1 << 48) | (0xFFFFFFFF << 16) | 0xFFFF
) < 1 << SCORE_KEY_BITS, "packed score keys overlap the mailbox tag"


# ---------------------------------------------------------------------------
# Fused sparse block-table emission, shared by the prefill and decode
# selectors. Mirrors _build_sparse_block_table_kernel over an in-register
# selection, avoiding a second kernel launch + a topk_idx HBM round-trip.
#
# EVERY kv-head emits its own row: the ASM/gluon path collapses (token, kv_head)
# into the row dim so it can run with num_kv_heads_view == 1. The physical page
# id is encoded as (phys16_page)*NUM_KV_HEADS + kv_head, matching the collapsed
# KV cache view [num_phys16*NUM_KV_HEADS, 1, ...], which is also why the 8 pages
# of one 128-block are NUM_KV_HEADS apart rather than adjacent. NUM_KV_HEADS ==
# 1 reduces to the original per-token emit.
#
# pages_per_block == block_page_stride == 1 emits the page-128 table of the
# NVFP4 sparse KV pool instead (one page a block, `NVFP4_PAGES_PER_BLOCK`):
# exactly `sparse_attn_nvfp4.nvfp4_page_table`, a row at or below length 0
# included (length 0, no page).
# ---------------------------------------------------------------------------
@triton.jit
def _emit_sparse_block_table_row(
    topk_idx,  # [BLOCK_SIZE_T] selected 128-block ids, -1 for the pads
    bt_row,  # block_table_ptr already offset to this request
    sbt_row,  # sparse_bt_ptr already offset to this (token, kv-head) row
    sctx_ptr,  # sparse_ctx_ptr already offset to that same row
    causal_len,  # keys this query token may attend (its position + 1)
    topk,
    pid_h,
    block_size: tl.constexpr,
    pages_per_block: tl.constexpr,  # pages per sparse block (8 of 16 tokens; 1 for page-128)
    block_page_stride: tl.constexpr,  # pages between logical blocks (>= pages_per_block)
    NUM_KV_HEADS: tl.constexpr,
    BLOCK_SIZE_T: tl.constexpr,
):
    off_t = tl.arange(0, BLOCK_SIZE_T)
    # A pad row (seq_len 0) has causal_len = seq_len - MAX_Q + tok + 1 <= 0: it has
    # no key. Clamp it here, where it enters, so nothing below is computed from a
    # negative length, and give it no tail block so no selected id can be valid.
    causal_len = tl.maximum(causal_len, 0)
    # Tail block: the 128-block holding this token's last causal key. It is the
    # only selected block that can be partial, so it has to land last -- ctx
    # counts the leading full blocks and then however much of it is real.
    self_blk = tl.where(causal_len > 0, (causal_len - 1) // block_size, -1)
    bt_blk = tl.where(off_t < topk, topk_idx, -1)
    # The selector already caps selection at self_blk; the upper bound is
    # defensive, and keeps an out-of-range id from indexing the block table.
    bt_valid = (bt_blk >= 0) & (bt_blk <= self_blk)
    if pages_per_block == 1:
        # The NVFP4 table: a row before its request's first token (a graph pad
        # request shorter than the verify window) selects nothing, whatever
        # its list holds.
        bt_valid = bt_valid & (causal_len > 0)
    bt_is_tail = bt_valid & (bt_blk == self_blk)
    bt_is_full = bt_valid & (bt_blk < self_blk)
    bt_n_full = tl.sum(bt_is_full.to(tl.int32), axis=0)
    bt_n_valid = tl.sum(bt_valid.to(tl.int32), axis=0)
    bt_earlier_full = tl.cumsum(bt_is_full.to(tl.int32), axis=0) - bt_is_full.to(
        tl.int32
    )
    bt_slot = tl.where(bt_is_full, bt_earlier_full, bt_n_full)  # tail -> n_full

    bt_logical_page = tl.load(bt_row + bt_blk, mask=bt_valid, other=0).to(tl.int32)
    # block_page_stride > pages_per_block only for the vLLM plugin's fused-K/V cache
    # (16 > 8: the K and V planes overlap half a block); 8 / 8 page-16 SHUFFLE, 1 / 1 MXFP4.
    bt_base_phys = bt_logical_page * block_page_stride * NUM_KV_HEADS + pid_h
    bt_dst_base = bt_slot * pages_per_block

    # Write valid slots -> their pages, then the unused tail -> 0 (an in-bounds
    # page id). The pages of one block are a contiguous run in the destination
    # but NUM_KV_HEADS apart in the source, so this scatters a [slot, page]
    # rectangle rather than looping the page axis: one masked store instead of
    # pages_per_block of them, on a path that runs per (query token, kv head).
    pj = tl.arange(0, pages_per_block)
    tl.store(
        sbt_row + bt_dst_base[:, None] + pj[None, :],
        bt_base_phys[:, None] + pj[None, :] * NUM_KV_HEADS,
        mask=bt_valid[:, None],
    )
    off_w = tl.arange(0, BLOCK_SIZE_T * pages_per_block)
    tl.store(
        sbt_row + off_w,
        tl.zeros_like(off_w),
        mask=off_w >= bt_n_valid * pages_per_block,
    )

    bt_tail_tokens = causal_len - self_blk * block_size
    bt_has_tail = tl.sum(bt_is_tail.to(tl.int32), axis=0) > 0
    bt_ctx = bt_n_full * block_size + tl.where(bt_has_tail, bt_tail_tokens, 0)
    bt_ctx = tl.where(
        bt_has_tail, bt_ctx, tl.minimum(bt_n_valid * block_size, causal_len)
    )
    if pages_per_block == 1:
        # ... and attends nothing.
        bt_ctx = tl.maximum(bt_ctx, 0)
    tl.store(sctx_ptr, bt_ctx)


# ---------------------------------------------------------------------------
# Per-row valid column count, and the standalone emission that pairs with it.
# The fused selector keeps a row's causal bound in registers; aiter's takes it
# as a tensor, so serving aiter means writing it down -- once per forward, the
# way `deepseek_v4_attn.csa_n_committed_per_token` does for the sibling indexer.
# ---------------------------------------------------------------------------
# Query rows one bounds program owns. Also the grid's second dimension, so the
# two have to be the same number.
_N_VALID_BLOCK_Q = 128


@triton.jit
def _n_valid_column_per_row_kernel(
    out_ptr,  # [num_idx_heads * total_q] int32
    row_starts,
    row_prefix,
    total_q,
    block_size: tl.constexpr,
    NUM_IDX_HEADS: tl.constexpr,
    DECODE_MAX_Q: tl.constexpr,  # 0 = prefill; else query rows per request
    BLOCK_Q: tl.constexpr,
):
    """Live column count per selector row; preamble mirrors the selector's.

    Stores the head axis itself rather than leaving the caller an
    `expand().contiguous()`, which would move the same numbers through HBM twice.
    """
    pid_b = tl.program_id(0)
    if DECODE_MAX_Q > 0:
        seq_start = pid_b * DECODE_MAX_Q
        block_num = DECODE_MAX_Q
        prefix_len = tl.load(row_prefix + pid_b) - DECODE_MAX_Q
    else:
        seq_start = tl.load(row_starts + pid_b)
        block_num = tl.load(row_starts + pid_b + 1) - seq_start
        prefix_len = tl.load(row_prefix + pid_b)

    # The query axis is the grid's second dimension, not a loop: one request
    # can be the whole batch, and folding its tiles into one program would
    # serve a long prefill from a single compute unit. Ragged requests make
    # the bound per-request, so the short ones exit here.
    off = tl.program_id(1) * BLOCK_Q
    if off >= block_num:
        return
    q = off + tl.arange(0, BLOCK_Q)
    live = q < block_num
    # ceil(causal_len / block_size) for causal_len = prefix_len + q + 1;
    # the selector spells the same thing as its `valid_blocks`.
    n_valid = (prefix_len + q + block_size) // block_size
    for h in tl.static_range(NUM_IDX_HEADS):
        tl.store(out_ptr + h * total_q + seq_start + q, n_valid, mask=live)


def build_n_valid_column_per_row(
    row_starts,
    row_prefix,
    *,
    batch,
    total_q,
    num_idx_heads,
    decode_max_q,
    out=None,
):
    """``[num_idx_heads * total_q]`` int32: live columns of each selector row.

    A row is one (index head, query token) pair, head-major to match
    ``score.view(rows, max_block)``; the count is
    ``ceil(causal_len / SPARSE_BLOCK_SIZE)``, which depends on the token alone,
    so the head axis repeats. None when the batch is empty.

    ``out`` is a persistent buffer to fill, sliced here: a captured decode
    replays against the pointer baked in at capture, so a fresh allocation each
    step would be read at its stale address.
    """
    rows = num_idx_heads * total_q
    if batch <= 0 or rows <= 0:
        return None
    # Slicing a buffer shorter than `rows` yields a shorter tensor without
    # complaining, while the kernel still writes `rows` of them off the raw
    # pointer -- the one failure here that is silent.
    assert (
        out is None or out.numel() >= rows
    ), f"n_valid_column_per_row needs {rows} rows, buffer holds {out.numel()}"
    out = (
        torch.empty(rows, dtype=torch.int32, device=row_starts.device)
        if out is None
        else out[:rows]
    )
    q_tiles = triton.cdiv(decode_max_q or total_q, _N_VALID_BLOCK_Q)
    _n_valid_column_per_row_kernel[(batch, q_tiles)](
        out,
        row_starts,
        row_prefix,
        total_q,
        block_size=SPARSE_BLOCK_SIZE,
        NUM_IDX_HEADS=num_idx_heads,
        DECODE_MAX_Q=decode_max_q,
        BLOCK_Q=_N_VALID_BLOCK_Q,
    )
    return out


def n_valid_column_per_row_for_forward(owner, phase, row_starts, row_prefix, **kw):
    """:func:`build_n_valid_column_per_row`, hoisted to once per forward.

    For the vLLM and SGLang plugins, whose metadata is framework code with no
    field to publish into. Native ATOM reads
    `MiniMaxM3SparseMetadata.n_valid_column_per_row` instead.

    `owner` MUST live exactly one forward -- the framework's per-step metadata
    or batch. That is the whole licence for caching with no content key: both
    frameworks refill persistent length buffers in place, so a cache keyed on
    shapes or pointers would serve the previous step's bounds. `phase` splits
    decode from prefill, which a hybrid batch runs both of over different rows.
    """
    cache = getattr(owner, "_n_valid_column_per_row", None)
    if cache is None:
        cache = {}
        try:
            owner._n_valid_column_per_row = cache
        except AttributeError:
            pass  # slotted metadata: correct, just rebuilt per layer
    if phase not in cache:
        cache[phase] = build_n_valid_column_per_row(row_starts, row_prefix, **kw)
    return cache[phase]


@triton.heuristics({"BLOCK_SIZE_T": lambda args: triton.next_power_of_2(args["topk"])})
@triton.jit
def _emit_sparse_block_table_kernel(
    ti_ptr,  # [num_heads, total_q, topk] the selection to compact
    row_starts,
    row_prefix,
    topk,
    stride_ti_h,
    stride_ti_n,
    stride_ti_t,
    block_table_ptr,
    sparse_bt_ptr,
    sparse_ctx_ptr,
    stride_bt_b,
    stride_sbt_n,
    sample_interval,
    block_size,
    NUM_KV_HEADS: tl.constexpr,
    DECODE_MAX_Q: tl.constexpr,
    pages_per_block: tl.constexpr,
    block_page_stride: tl.constexpr,
    BLOCK_SIZE_T: tl.constexpr,
):
    """The fused selector's emission, reading the selection from HBM instead.

    Same compaction -- it calls the same helper -- so the two paths cannot
    drift. Its cost splits: 2.5-4.7us of device time, and ~14us of python
    launch that a captured replay does not pay at all. In decode only the
    first half is why `_AITER_MIN_WIDTH_WITH_EMIT` asks for a wider row than
    the bare selection does; an eager prefill pays the second half too, which
    is why an emitting gfx950 prefill instead needs rows * width past
    `_AITER_MIN_CELLS_PER_CU` per CU, or a row wider than
    `_AITER_MIN_WIDTH_WITH_EMIT`.
    """
    pid_q = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_h = tl.program_id(2)
    if DECODE_MAX_Q > 0:
        seq_start = pid_b * DECODE_MAX_Q
        block_num = DECODE_MAX_Q
        prefix_len = tl.load(row_prefix + pid_b) - DECODE_MAX_Q
    else:
        seq_start = tl.load(row_starts + pid_b)
        block_num = tl.load(row_starts + pid_b + 1) - seq_start
        prefix_len = tl.load(row_prefix + pid_b)
    if pid_q >= block_num:
        return

    off_t = tl.arange(0, BLOCK_SIZE_T)
    topk_idx = tl.load(
        ti_ptr
        + (seq_start + pid_q) * stride_ti_n
        + pid_h * stride_ti_h
        + off_t * stride_ti_t,
        mask=off_t < topk,
        other=-1,
    ).to(tl.int32)

    emit_row = (seq_start + pid_q) * NUM_KV_HEADS + pid_h
    _emit_sparse_block_table_row(
        topk_idx,
        block_table_ptr + pid_b * stride_bt_b,
        sparse_bt_ptr + emit_row * stride_sbt_n,
        sparse_ctx_ptr + emit_row,
        prefix_len + pid_q * sample_interval + 1,
        topk,
        pid_h,
        block_size,
        pages_per_block,
        # By keyword: these three sit in a row, so dropping one from a
        # positional call shifts the rest up and binds them silently -- which
        # is exactly how two call sites on the indexer-CP path were left
        # mis-bound when this parameter was added.
        block_page_stride=block_page_stride,
        NUM_KV_HEADS=NUM_KV_HEADS,
        BLOCK_SIZE_T=BLOCK_SIZE_T,
    )


# ---------------------------------------------------------------------------
# Index block-score kernel (paged). score[h, token, block] = max over the
# 128-token block of (idx_q . index_k), causal-masked. BLOCK_SIZE_K == 128 so
# each K-tile is exactly one page (BLOCKS_PER_K_BLOCK == 1).
#
# Programs are (query tile, request x head, block chunk). The block chunk is
# what lets the query tile grow: a taller tile amortizes each loaded page over
# more query rows, but on its own it also halves the grid, and past one CTA per
# compute unit the idle half of the machine costs more than the re-read saves.
# Splitting the block axis puts the parallelism back somewhere that does not
# cost traffic, so the two knobs stop fighting. Chunk size is a launch-time
# constant derived from max_seq_len, never from the live lengths, so the grid
# does not move between steps.
# ---------------------------------------------------------------------------
@triton.jit
def _index_block_score_page(
    q,
    q_e,
    q_o,
    ik_cache_ptr,
    iks_ptr,
    page,
    blk,
    off_q,
    off_k,
    off_d,
    q_start,
    sm_scale_log2e,
    stride_ik_blk,
    stride_ik_pos,
    stride_ik_d,
    stride_iks_blk,
    stride_iks_pos,
    head_dim: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    POST_REDUCE_SCALE: tl.constexpr,
    IS_FP4: tl.constexpr,
):
    """One page's dot, causal mask and block max.

    ``IS_FP4``: the page is the FP4 index cache (payload + E4M3 scales), read by
    the scaled WMMA against ``q_e`` (E4M3 query; ``NVFP4_SCALED_DOT``), whole
    against ``q_e`` (fp16 query; ``NVFP4_WHOLE_ROWS``) or as its even / odd head
    dims against ``q_e`` / ``q_o``."""
    i = blk * BLOCK_SIZE_K
    # Every page id names a fully allocated 128-row cache page; the causal mask
    # below removes positions past the live sequence, so this load needs no mask.
    if IS_FP4 and NVFP4_SCALED_DOT:
        # The packed rows to the scaled WMMA against the E4M3 query (``q_e``),
        # as the FP8 cache's prefill rounds its query.
        payload, kscale = nvfp4_load_packed(
            ik_cache_ptr,
            iks_ptr,
            page * stride_ik_blk,
            page * stride_iks_blk,
            off_k,
            head_dim,
        )
        qk = nvfp4_scaled_dot(q_e, None, None, payload, kscale)
    elif IS_FP4 and NVFP4_WHOLE_ROWS:
        k16 = nvfp4_load_rows(
            ik_cache_ptr,
            iks_ptr,
            page * stride_ik_blk,
            page * stride_iks_blk,
            off_k,
            head_dim,
        )
        qk = tl.dot(q_e, tl.trans(k16), out_dtype=tl.float32)
    elif IS_FP4:
        k_e, k_o = nvfp4_load_even_odd(
            ik_cache_ptr,
            iks_ptr,
            page * stride_ik_blk + off_k * stride_ik_pos,
            page * stride_iks_blk + off_k * stride_iks_pos,
            off_k >= 0,
            head_dim,
        )
        qk = tl.dot(q_e, tl.trans(k_e), out_dtype=tl.float32) + tl.dot(
            q_o, tl.trans(k_o), out_dtype=tl.float32
        )
    else:
        k = tl.load(
            ik_cache_ptr
            + page * stride_ik_blk
            + off_k[None, :] * stride_ik_pos
            + off_d[:, None] * stride_ik_d,
        )
        if k.dtype.is_fp8():
            qk = tl.dot(q.to(k.dtype), k, out_dtype=tl.float32)
        else:
            qk = tl.dot(q, k, out_dtype=tl.float32)
    if not POST_REDUCE_SCALE:
        qk *= sm_scale_log2e
    if q_start < i + BLOCK_SIZE_K:
        qk = tl.where(off_q[:, None] >= (i + off_k)[None, :], qk, float("-inf"))
    score = tl.max(qk, axis=1)
    if POST_REDUCE_SCALE:
        score *= sm_scale_log2e
    return score


@triton.jit
def _index_block_score_kernel(
    q_ptr,  # idx_q: [total_q, num_idx_heads, head_dim]
    ik_cache_ptr,  # index-K cache: [num_blocks, 128, head_dim] (FP4: payload [.., D/2])
    iks_ptr,  # FP4 only: index-K scales [num_blocks, 128, D/16] (else unused)
    score_ptr,  # [num_idx_heads, total_q, max_block]
    block_table_ptr,  # [num_reqs, max_blocks]
    cu_seqlens,  # [batch+1] query start offsets
    seq_lens,  # [batch] total K length
    prefix_lens,  # [batch] context length before this chunk's queries
    num_idx_heads,
    head_dim: tl.constexpr,
    sm_scale,
    chunk_blocks,  # 128-blocks one chunk owns
    stride_q_n,
    stride_q_h,
    stride_q_d,
    stride_ik_blk,
    stride_ik_pos,
    stride_ik_d,
    stride_iks_blk,
    stride_iks_pos,
    stride_s_h,
    stride_s_n,
    stride_s_k,
    stride_bt_b,
    BLOCK_SIZE_Q: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,  # == SPARSE_BLOCK_SIZE (128)
    STORE_GROUP: tl.constexpr = 1,
    PREFETCH_PAGES: tl.constexpr = False,
    POST_REDUCE_SCALE: tl.constexpr = False,
    IS_FP4: tl.constexpr = False,
):
    sm_scale_log2e = sm_scale * 1.4426950409
    pid_q = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_chunk = tl.program_id(2)
    pid_b = pid_bh // num_idx_heads
    pid_h = pid_bh % num_idx_heads

    seq_start = tl.load(cu_seqlens + pid_b)
    q_len = tl.load(cu_seqlens + pid_b + 1) - seq_start
    seq_len = tl.load(seq_lens + pid_b)
    prefix_len = tl.load(prefix_lens + pid_b)
    if BLOCK_SIZE_Q * pid_q >= q_len:
        return

    _q_ptrs_0 = (pid_q * BLOCK_SIZE_Q) + tl.arange(0, BLOCK_SIZE_Q)
    _q_ptrs_1 = (0) + tl.arange(0, head_dim)
    q = tl.load(
        q_ptr
        + seq_start * stride_q_n
        + pid_h * stride_q_h
        + _q_ptrs_0[:, None] * (stride_q_n)
        + _q_ptrs_1[None, :] * (stride_q_d),
        mask=(_q_ptrs_0[:, None] < (q_len)),
        other=0.0,
    )
    if IS_FP4 and NVFP4_SCALED_DOT:
        # The scaled-WMMA read: the query in E4M3 (the FP8 cache's prefill
        # rounds it the same way).
        q_e = nvfp4_query_e4m3(q)
        q_o = q_e
    elif IS_FP4 and NVFP4_WHOLE_ROWS:
        # Whole dequantized rows: the query in fp16, its own order.
        q_e = q.to(tl.float16)
        q_o = q_e
    elif IS_FP4:
        # Even / odd head dims as fp16, matching the FP4 cache's de-interleaved
        # load: the score is the even-dim dot plus the odd-dim dot.
        h2 = tl.arange(0, head_dim // 2) * 2
        q_base = (
            q_ptr
            + seq_start * stride_q_n
            + pid_h * stride_q_h
            + _q_ptrs_0[:, None] * stride_q_n
        )
        q_m = _q_ptrs_0[:, None] < q_len
        q_e = tl.load(q_base + h2[None, :] * stride_q_d, mask=q_m, other=0.0).to(
            tl.float16
        )
        q_o = tl.load(q_base + (h2 + 1)[None, :] * stride_q_d, mask=q_m, other=0.0).to(
            tl.float16
        )
    else:
        q_e = q
        q_o = q
    q_start = prefix_len + pid_q * BLOCK_SIZE_Q

    off_q = tl.arange(0, BLOCK_SIZE_Q) + pid_q * BLOCK_SIZE_Q + prefix_len
    off_k = tl.arange(0, BLOCK_SIZE_K)
    off_d = tl.arange(0, head_dim)
    # Block table row for this request.
    bt_row = block_table_ptr + pid_b * stride_bt_b
    # Causal window: only blocks up to the last query token's position, then
    # this chunk's slice of it. Early tiles see fewer blocks than late ones, so
    # their later chunks are empty and exit here.
    hi = min(seq_len, prefix_len + (pid_q + 1) * BLOCK_SIZE_Q)
    blk_end = tl.cdiv(hi, BLOCK_SIZE_K)
    blk_lo = pid_chunk * chunk_blocks
    if blk_lo >= blk_end:
        return
    blk_hi = min(blk_lo + chunk_blocks, blk_end)
    q_row = seq_start + pid_q * BLOCK_SIZE_Q + tl.arange(0, BLOCK_SIZE_Q)
    q_store_mask = (pid_q * BLOCK_SIZE_Q + tl.arange(0, BLOCK_SIZE_Q)) < q_len
    if STORE_GROUP == 1:
        for blk in tl.range(blk_lo, blk_hi):
            page = tl.load(bt_row + blk).to(tl.int64)
            score = _index_block_score_page(
                q,
                q_e,
                q_o,
                ik_cache_ptr,
                iks_ptr,
                page,
                blk,
                off_q,
                off_k,
                off_d,
                q_start,
                sm_scale_log2e,
                stride_ik_blk,
                stride_ik_pos,
                stride_ik_d,
                stride_iks_blk,
                stride_iks_pos,
                head_dim,
                BLOCK_SIZE_K,
                POST_REDUCE_SCALE,
                IS_FP4,
            )
            s_ptrs = (
                score_ptr + pid_h * stride_s_h + q_row * stride_s_n + blk * stride_s_k
            )
            tl.store(s_ptrs, score, mask=q_store_mask)
    else:
        tl.static_assert(STORE_GROUP == 4)
        slots = tl.arange(0, STORE_GROUP)
        num_groups = tl.cdiv(blk_hi - blk_lo, STORE_GROUP)
        for group in tl.range(0, num_groups):
            group_start = blk_lo + group * STORE_GROUP
            if PREFETCH_PAGES:
                pages = (
                    tl.load(bt_row + group_start).to(tl.int64),
                    tl.load(
                        bt_row + group_start + 1,
                        mask=group_start + 1 < blk_hi,
                        other=0,
                    ).to(tl.int64),
                    tl.load(
                        bt_row + group_start + 2,
                        mask=group_start + 2 < blk_hi,
                        other=0,
                    ).to(tl.int64),
                    tl.load(
                        bt_row + group_start + 3,
                        mask=group_start + 3 < blk_hi,
                        other=0,
                    ).to(tl.int64),
                )
            scores = tl.full((BLOCK_SIZE_Q, STORE_GROUP), float("-inf"), tl.float32)
            for slot in tl.static_range(0, STORE_GROUP):
                blk = group_start + slot
                if blk < blk_hi:
                    if PREFETCH_PAGES:
                        page = pages[slot]
                    else:
                        page = tl.load(bt_row + blk).to(tl.int64)
                    score = _index_block_score_page(
                        q,
                        q_e,
                        q_o,
                        ik_cache_ptr,
                        iks_ptr,
                        page,
                        blk,
                        off_q,
                        off_k,
                        off_d,
                        q_start,
                        sm_scale_log2e,
                        stride_ik_blk,
                        stride_ik_pos,
                        stride_ik_d,
                        stride_iks_blk,
                        stride_iks_pos,
                        head_dim,
                        BLOCK_SIZE_K,
                        POST_REDUCE_SCALE,
                        IS_FP4,
                    )
                    scores = tl.where(slots[None, :] == slot, score[:, None], scores)
            blocks = group_start + slots
            s_ptrs = (
                score_ptr
                + pid_h * stride_s_h
                + q_row[:, None] * stride_s_n
                + blocks[None, :] * stride_s_k
            )
            tl.store(
                s_ptrs,
                scores,
                mask=q_store_mask[:, None] & (blocks[None, :] < blk_hi),
            )


# ---------------------------------------------------------------------------
# Top-k selection over per-token block scores (layout-agnostic). block_size_q
# is 1 for M3, so top-k is computed per query token. Both phases select here:
# prefill hands it the score its own kernel materialized, decode the score the
# tiled pass did.
#
# The score and the block id fold into one int64 so that tl.topk does the
# selection. The alternative this replaced carried them as two parallel vectors
# through a bitonic sort, which moves both on every compare-and-swap and fully
# sorts each tile (log2(K)^2/2 stages) to keep only the leading BLOCK_SIZE_T
# lanes; a bitonic top-k instead halves the live data on each stage past
# log2(T), so a 2048-wide tile costs ~38 stages of one vector rather than ~66
# of two. Measured 1.4x on prefill and 1.7x on decode over the deployed shapes.
# ---------------------------------------------------------------------------
@triton.jit
def _pack_score_key(score, index, valid):
    """One int64 that orders exactly like (score descending, block id descending).

    fp32 already compares like a sign-magnitude integer, so flipping the whole
    word for negatives and just the sign bit for positives yields an unsigned
    key with the same order. The 1-based block id rides in the low 16 bits, so
    equal scores resolve to the higher id. Bit 48 keeps every real candidate
    above the zero that masked-off lanes carry, so padding always loses.

    The tie rule is load-bearing, not cosmetic: block scores are a max over 128
    keys from a 3-mantissa-bit fp8 cache, so two blocks land on the same fp32
    score about once per 25k rows. Which one wins does not change the selection
    -- both are in it -- but it changes their order in sparse_bt, which is the
    order the attention accumulates them in. Neither order is more correct, and
    the selector this replaced had no statable rule at all (its order came from
    where an element sat in a sort network, id-monotone in neither direction).
    GSM8K cannot grade the choice: at that prompt length every block is selected
    anyway, and the benchmark moves further between reruns than between rules.

    Caller must keep ``index <= 0xFFFF``; the wrapper bounds max_block for that.
    """
    bits = score.to(tl.uint32, bitcast=True)
    # -0.0 and 0.0 are one score with two bit patterns; give them one key.
    bits = tl.where(bits == 0x80000000, 0, bits)
    ordered = bits ^ tl.where(bits >> 31 != 0, 0xFFFFFFFF, 0x80000000)
    # A NaN bitcasts above +inf and would win every selection it entered. Send
    # it to the bottom -- below -inf, whose image is nonzero. Testing the bits
    # (exponent all ones, mantissa nonzero) rather than `x != x` keeps this in
    # the integer domain and leaves the infinities exactly where they belong.
    ordered = tl.where((bits & 0x7FFFFFFF) > 0x7F800000, 0, ordered)
    key = (1 << _SCORE_KEY_REAL_BIT) | (ordered.to(tl.int64) << 16) | index.to(tl.int64)
    return tl.where(valid, key, 0)


@triton.jit
def _score_tile_keys(
    s_row,
    offset,
    valid_blocks,
    local_start,
    stride_s_k,
    init_blocks: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    """One tile of block scores, forced blocks applied, packed into sort keys.

    Outside the causal window a block is invisible. A forced block is pinned
    above every real score -- init to 1e30, local to 1e29, local applied second
    so a block that is both ends up local. NaN needs no scrub here;
    _pack_score_key ranks it last whichever pin ran first.
    """
    idx = offset + tl.arange(0, BLOCK_SIZE_K)
    valid = idx < valid_blocks
    score = tl.load(s_row + idx * stride_s_k, mask=valid, other=-1e30).to(tl.float32)
    score = tl.where(valid & (idx < init_blocks), 1e30, score)
    score = tl.where(valid & (idx >= local_start), 1e29, score)
    return _pack_score_key(score, idx + 1, valid)


# Selector tile width and warp count. The width that wins tracks a row's
# candidate-block count; the phases get two pairs because only one of them can
# see that number in time.
#
# Prefill derives it, because it is eager: its grids already move with
# max_query_len and max_block, so a shape-dependent constexpr is free and
# bottoms out at four compiled variants. clamp(next_pow2(max_block), 128, 1024)
# is the per-shape best everywhere the selector costs anything -- at 800 and 896
# blocks nothing on a 32..2048 x 1..8 warp sweep beat it. The 128 floor is the
# one place it gives something up: at exactly 128 blocks a 64-wide tile wins
# 12%, because that shape is a first chunk whose rows span 1..128 blocks and the
# narrow tile lets the short majority finish in one pass. The floor stays
# because the next shape down (68 blocks) prefers 128 over 64 by 10%, so
# lowering it is not a one-line change; it is worth ~0.1ms of a prefill step.
#
# Decode can only use the capture-time max-block bound, never the live replay
# length. Its width is selected from that bound and remains fixed for every
# replay of the graph.
#
# Neither phase may autotune, and not for the usual reason: triton's key here
# would be BLOCK_SIZE_T == next_pow2(topk) == 16, a constant, so the first shape
# a process sees would fix the width for every later one. That lottery is not
# academic -- the widths differ by more than 4x across these shapes.
#
# (512, 8) is the chosen pair; the warps are needed because decode's selector
# grid is only 50-200 CTAs.
DECODE_TOPK_BLOCK_SIZE_K = 512
DECODE_TOPK_NUM_WARPS = 8


def _decode_topk_block_size_k(arch: str, max_block: int) -> int:
    if arch != "gfx1250" or max_block <= 512:
        return DECODE_TOPK_BLOCK_SIZE_K
    if max_block >= 2048:
        return 2048
    return 1024


@functools.cache
def _compute_units(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _decode_score_chunks(batch: int, max_block: int) -> int:
    """Chunks one decode score row is split across.

    A count, not a size: the grid is (chunk, request), so this IS the first
    grid dim and it must stay shape-constant for a cuda graph to replay it.
    Enough chunks that a long context is not serialized inside a handful of
    CTAs. This shared legacy policy uses DECODE_SCORE_MIN_BLOCKS to amortize
    query loads, while TARGET_GRID caps large batches. Native gfx1250 decode
    has a separately measured finer-split exception in _native_decode_score_chunks;
    CP continues to use this shared policy.

    The round trip through the size is not redundant. The caller turns this
    count back into a size with the same cdiv, and a count that does not divide
    the blocks overshoots: 800 blocks over 64 chunks is 13 blocks each, and
    13 * 64 covers 832, so the last two chunks start past the end and launch
    only to return. Deriving the count from the size it implies keeps every
    chunk non-empty, and both are still pure functions of launch-time bounds,
    so a cuda graph replays the grid it captured.
    """
    target = max(1, DECODE_SCORE_TARGET_GRID // max(1, batch))
    if max_block <= 0:
        # A grid dim still has to be positive. Capping `chunks` is not enough:
        # the round trip below divides by its own inner `cdiv`, zero here, and
        # the raise lands outside any launch -- one rank down while the others
        # wait in the collective that follows.
        return 1
    chunks = min(1 << (target.bit_length() - 1), max_block)
    # Shared legacy floor: amortize the query-tile load across several blocks.
    # This is not a universal minimum; _native_decode_score_chunks below uses
    # a measured one/two-block exception for small native gfx1250 grids.
    chunks = min(chunks, max(1, triton.cdiv(max_block, DECODE_SCORE_MIN_BLOCKS)))
    return triton.cdiv(max_block, triton.cdiv(max_block, chunks))


def _native_decode_score_chunks(batch: int, max_block: int) -> int:
    """Measured native decode policy; CP keeps the shared legacy policy.

    The native tiled scorer was measured on gfx1250 batch1/2. The CP scorer
    has a different kernel and local-page traversal, so it must not inherit
    this launch tuning without its own validation.
    """
    if (
        0 < batch <= 2
        and 0 < max_block
        and batch * max_block <= 1024
        and get_gfx_runtime() == "gfx1250"
    ):
        return max_block if batch * max_block <= 256 else triton.cdiv(max_block, 2)
    return _decode_score_chunks(batch, max_block)


def _require_packable(max_block: int) -> None:
    """The packed key spends its low 16 bits on the 1-based block id.

    Raised, not asserted: this is input validation (`max_block` follows from
    `--max-model-len` and `--block-size`), and under `python -O` an assertion
    would vanish and let the id wrap into the tie-break field -- a top-k that
    quietly picks the wrong blocks.
    """
    if max_block >= 0xFFFF:
        raise ValueError(
            f"packed top-k addresses at most {0xFFFF - 1} blocks, got "
            f"{max_block}; widening the tie-break field also requires updating "
            "SCORE_KEY_BITS and the indexer-CP mailbox tag layout"
        )


# Per device: the flat FP32 buffer behind the prefill block scores, and the
# stream that last used it.
_PREFILL_SCORE_WORKSPACE: dict[int, tuple[torch.Tensor, object]] = {}


def prefill_score_buffer(
    num_idx_heads: int,
    total_q: int,
    max_block: int,
    device: torch.device,
    reserve: tuple[int, int] | None = None,
) -> torch.Tensor:
    """The ``[num_idx_heads, total_q, max_block]`` FP32 block scores.

    Its width follows the longest context in the batch, so a fresh tensor a
    layer grows with every new longest prompt: 64 MiB at the warmup's 16K
    context, 2.5 GiB at 640K, 4 GiB at 1M (4 heads x 32768 rows). The warmup
    that sizes the KV cache never saw those sizes, and each new maximum leaves
    the caching allocator one more segment it cannot reuse for the next, larger
    one, so its reserve creeps toward the device limit as prompts get longer.

    With ``reserve`` = (rows, blocks), the batch and context bounds, the first
    call allocates the buffer at that bound -- the warmup's forward, so the KV
    budget covers it -- and every later call reuses it. One buffer per device:
    a call on another stream than the last one's (a token graph recording runs
    its eager regions on the capture stream) first waits for that stream, so
    no stream ever needs a second copy. Under graph capture the scores stay a
    tensor of their own, as before.
    """
    shape = (num_idx_heads, total_q, max_block)
    if reserve is None or torch.cuda.is_current_stream_capturing():
        return torch.empty(shape, dtype=torch.float32, device=device)
    need = num_idx_heads * total_q * max_block
    stream = torch.cuda.current_stream(device)
    flat, last = _PREFILL_SCORE_WORKSPACE.get(device.index, (None, None))
    if flat is not None and last != stream:
        stream.wait_stream(last)
        flat.record_stream(stream)
    if flat is None or flat.numel() < need:
        rows, blocks = reserve
        flat = torch.empty(
            max(need, num_idx_heads * rows * blocks),
            dtype=torch.float32,
            device=device,
        )
    _PREFILL_SCORE_WORKSPACE[device.index] = (flat, stream)
    return flat[:need].view(shape)


def _alloc_emit(
    total_q,
    num_idx_heads,
    topk,
    block_table,
    emit,
    device,
    pages_per_block=PAGES_PER_SPARSE_BLOCK,
):
    """Buffers for the fused page-16 emit (``pages_per_block`` pages a block:
    1 for the NVFP4 page-128 table), as (what to return, what to pass).

    One row per (query token, kv-head): the ASM/gluon path collapses kv-head
    into the row dim, so the rows are total_q * num_idx_heads and the page ids
    carry the head. num_idx_heads == 1 reduces to the plain per-token layout.
    Both phases allocate exactly this, which is why it is not inline in either.

    The first half is None when the emit is off, which is also what tells the
    wrapper whether it returns one tensor or three; the second half is always
    four valid kernel arguments, because the kernel dereferences them either
    way.
    """
    if not emit:
        dummy = torch.empty(1, dtype=torch.int32, device=device)
        return None, (dummy, dummy, 0, 0)
    rows = total_q * num_idx_heads
    sparse_bt = torch.empty(
        (rows, topk * pages_per_block), dtype=torch.int32, device=device
    )
    sparse_ctx = torch.empty((rows,), dtype=torch.int32, device=device)
    args = (sparse_bt, sparse_ctx, block_table.stride(0), sparse_bt.stride(0))
    return (sparse_bt, sparse_ctx), args


# Which selector serves a row, by width (in 128-blocks), phase and emission.
# The aiter route is aiter's topk_per_row_small_k, plus
# _emit_sparse_block_table_kernel when the call emits; the Triton route is the
# one fused launch (_topk_index_packed_kernel) that also emits. Measured against
# aiter d22923bbe (it carries ROCm/aiter#8581), whose dispatch picked the build
# per cell: wave_s4 at W128-256, wave_s8 at W320-512, wave_s16 at W640-1024,
# wave_s26 at W1536-2048 for prefill of >= 1024 rows, and the chunked
# k16_n2048_wave64_blk512 build for decode at W1536-2048 and prefill of <= 512
# rows at W2048. Complete-path device us, aiter/Triton, gfx950 (MI355X),
# torch.profiler median of 50 iters after 20 warmup, heads=1 topk=16
# pages_per_block=8, R = selector rows; the two routes' outputs (ids, emitted
# table, sparse ctx) were bit-exact in every cell:
#
#   PREFILL   R     W512       W640       W768       W1024      W1536       W2048
#   emit=ON   4K    9.8/13.5   10.5/22.7  10.4/22.6  10.4/22.7  12.0/43.7   16.3/45.3
#             8K    12.4/21.5  14.1/38.5  14.1/38.8  14.5/40.0  17.9/78.4   25.4/79.2
#             16K   18.2/39.4  21.8/70.9  22.0/71.5  22.5/71.5  27.3/142.4  40.7/145.1
#   emit=OFF  4K    5.5/12.4   6.2/22.2   6.2/21.7   6.2/21.9   7.6/42.7    11.2/43.2
#             8K    7.2/21.2   7.5/37.0   8.0/37.0   8.8/37.5   11.6/76.1   20.4/76.0
#             16K   11.4/35.7  13.4/67.6  13.5/68.3  14.1/70.7  19.4/136.1  34.8/134.2
#   short prefill R=16..2048 (W512/768/1024/2048):
#   emit=ON   128   5.7/6.2               6.2/11.0   6.1/11.1               7.3/20.6
#             2048  7.0/8.4               7.5/14.3   7.6/14.4               11.0/25.9
#   emit=OFF  128   2.9/5.6               3.3/10.6   3.3/10.5               4.4/20.7
#   DECODE    R=32 and R=128 alike:
#   emit=ON         6.6/4.6    ~6.9/6.6 over W640-W1024     8.2/8.8     7.8/10.8
#   emit=OFF        aiter faster everywhere: 1.1x at W<=512, 1.5x at W640-W1024,
#                   2.1x at W2048
#
# Device crossover: prefill with emission at W~192 (8K/16K rows) / ~320 (4K
# rows); prefill without emission and decode without emission, none (aiter is
# faster at every width measured, from W128); decode with emission between W1024
# and W1536. Every gate below sits at or above its device crossover.
#
# Host time decides prefill with emission. aiter + emit is two launches and
# their Python, ~30-44us of back-to-back wall per call at every size measured;
# the one fused Triton launch is ~21-24us until its device time passes that.
# Over the 56 emitting prefill cells measured (R 16..16K, W 128..2048), one rule
# picks the wall winner in every cell: rows * width against
# compute_units * _AITER_MIN_CELLS_PER_CU (256 CUs * 16K = ~4.19M cells here).
# Past W2048 the width term decides instead (strictly wider than
# `_AITER_MIN_WIDTH_WITH_EMIT`), from 24 more emitting cells measured at
# R 16..2048, W 4096/8192/16384 against the same aiter: aiter won all 24 on
# device (aiter 7.2-32.3us, Triton 36.5-194.3us) and on wall (aiter ~29-38us,
# Triton 37.7-199.4us), e.g. R=16: W4096 31.5/38.1, W8192 32.3/72.5,
# W16384 31.2/142.0; R=2048 W4096 30.5/53.3 (aiter/Triton wall us).
#   above it, 16 cells, aiter wins wall and device, e.g. aiter/Triton wall us
#     R=8K W640 30.9/40.2, R=8K W1024 30.4/41.2, R=16K W512 30.5/43.4,
#     R=16K W1024 32.3/74.5, R=16K W2048 44.3/150.8;
#   at or below it, 40 cells, Triton wins wall (aiter still wins device), e.g.
#     R=128 W768 29.7/21.6, R=4K W1024 31.5/24.2 (exactly 4.19M cells),
#     R=8K W512 30.7/22.9 (exactly 4.19M cells).
# So a gfx950 prefill that emits takes aiter above that work or past W2048, and
# Triton otherwise -- including the small-row W2048 cells, where Triton wins
# wall (21-28us against aiter's 30-32us) although aiter is faster on device
# (hence the strict `>` on the width term). Above that work sit the
# 8K-16K-token chunks native prefill emits in once the context passes ~64K
# (8K chunks) / ~32K (16K chunks) tokens. W2049-4095 with few rows is not
# measured; it sits between the W2048 cells (Triton wins wall) and the W4096
# cells (aiter wins wall) and goes to aiter, as on main.
#
# A prefill that does not emit takes aiter from `_AITER_MIN_PREFILL_WIDTH` (512,
# the earlier selector-only crossover): aiter wins there on device and on wall
# (~11us of wall with one launch, against Triton's ~21us) at every row count
# measured. A captured decode replay pays no host time and keeps the width gates.
# Both prefill rules are gfx950 measurements and `_aiter_selector_wins` applies
# them on gfx950 only; any other arch but gfx1250 serves prefill with the decode
# gates until it is benched.
#
# gfx1250's wave32 build has a different crossover: the row count reaches tens
# of thousands in DPEP prefill, and its one-pass narrowing repays the separate
# emit launch once rows * width supplies `_AITER_MIN_CELLS_PER_CU` per CU. The work gate keeps
# short eager calls on the fused Triton selector instead of turning a device win
# into two host submissions. Complete-path A/B at width 1895/3942 was
# 128.2 -> 113.9us and 189.4 -> 167.8us; DPEP q16K was 655.2 -> 579.2us
# (raw logs: https://gist.github.com/XiaobingSuper/8c205499e3dac1349c24d1914fde771d).
_AITER_MIN_WIDTH = 1024
_AITER_MIN_WIDTH_WITH_EMIT = 2048
# Prefill (decode_max_q == 0) without emission, gfx950 only; see the table above.
_AITER_MIN_PREFILL_WIDTH = 512
_GFX1250_AITER_MIN_WIDTH = 512
# Work (selector rows * width) per CU from which aiter repays its extra launch
# in an eager prefill: gfx1250 prefill, and gfx950 prefill with emission.
_AITER_MIN_CELLS_PER_CU = 1 << 14
# gfx950 TP1 prefill (4 index heads, >= 4096 rows): aiter + its emit is 1.07-1.52x the
# fused Triton selector from 160 blocks; Triton wins below ~136. Measured with 4
# index heads per rank (#4100); the gate above was measured with 1 (TP4), so this
# rule takes the 4-head case and the gate the rest.
_GFX950_PREFILL_AITER_MIN_WIDTH = 160
_GFX950_PREFILL_AITER_MIN_ROWS = 4096
_GFX950_PREFILL_AITER_IDX_HEADS = 4


def _aiter_selector_wins(
    width,
    emit,
    *,
    arch,
    selector_rows,
    compute_units,
    num_idx_heads,
    decode_max_q=0,
):
    if arch == "gfx1250":
        # Decode is graph-captured and keeps the width-only crossover
        # (_AITER_MIN_WIDTH / _AITER_MIN_WIDTH_WITH_EMIT).
        if decode_max_q > 0:
            return width >= (_AITER_MIN_WIDTH_WITH_EMIT if emit else _AITER_MIN_WIDTH)
        return (
            width >= _GFX1250_AITER_MIN_WIDTH
            and selector_rows * width >= compute_units * _AITER_MIN_CELLS_PER_CU
        )
    if decode_max_q == 0 and arch == "gfx950":
        if num_idx_heads == _GFX950_PREFILL_AITER_IDX_HEADS:
            # 4 index heads per rank (TP1), measured in #4100: aiter from 160
            # blocks once the call has >= 4096 rows, else the width-only gate.
            if (
                width >= _GFX950_PREFILL_AITER_MIN_WIDTH
                and selector_rows >= _GFX950_PREFILL_AITER_MIN_ROWS
            ):
                return True
            return width >= (_AITER_MIN_WIDTH_WITH_EMIT if emit else _AITER_MIN_WIDTH)
        # Other head counts, from the table above (measured with 1 per rank):
        # without emission a width gate, with it the work gate, or a row wider
        # than any measured Triton wall win.
        if not emit:
            return width >= _AITER_MIN_PREFILL_WIDTH
        return (
            width > _AITER_MIN_WIDTH_WITH_EMIT
            or selector_rows * width > compute_units * _AITER_MIN_CELLS_PER_CU
        )
    return width >= (_AITER_MIN_WIDTH_WITH_EMIT if emit else _AITER_MIN_WIDTH)


@triton.jit
def _prefill_partial_topk_kernel(
    score_ptr,
    partial_key_ptr,
    row_starts,
    row_prefix,
    num_idx_heads,
    init_blocks: tl.constexpr,
    local_blocks: tl.constexpr,
    stride_s_h,
    stride_s_n,
    stride_s_k,
    stride_p_h,
    stride_p_n,
    stride_p_k,
    SPARSE_BLOCK: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_SIZE_T: tl.constexpr,
):
    pid_q = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_group = tl.program_id(2)
    pid_b = pid_bh // num_idx_heads
    pid_h = pid_bh % num_idx_heads

    seq_start = tl.load(row_starts + pid_b)
    block_num = tl.load(row_starts + pid_b + 1) - seq_start
    if pid_q >= block_num:
        return
    prefix_len = tl.load(row_prefix + pid_b)
    valid_blocks = (prefix_len + pid_q + SPARSE_BLOCK) // SPARSE_BLOCK
    local_start = tl.maximum(0, valid_blocks - local_blocks)
    offset = pid_group * BLOCK_SIZE_K
    score_row = score_ptr + pid_h * stride_s_h + (seq_start + pid_q) * stride_s_n
    winners = tl.topk(
        _score_tile_keys(
            score_row,
            offset,
            valid_blocks,
            local_start,
            stride_s_k,
            init_blocks,
            BLOCK_SIZE_K,
        ),
        BLOCK_SIZE_T,
    )
    slots = tl.arange(0, BLOCK_SIZE_T)
    tl.store(
        partial_key_ptr
        + pid_h * stride_p_h
        + (seq_start + pid_q) * stride_p_n
        + (pid_group * BLOCK_SIZE_T + slots) * stride_p_k,
        winners,
    )


# Ints that follow the batch or the context: none keys a compile.
@triton.jit(
    do_not_specialize=[
        "num_partial",
        "chunk_blocks",
        "stride_p_h",
        "stride_p_n",
        "stride_ti_h",
        "stride_bt_b",
    ]
)
def _prefill_merge_topk_kernel(
    partial_key_ptr,
    topk_ptr,
    row_starts,
    row_prefix,
    topk,
    num_partial,
    chunk_blocks,  # blocks a list covers, 0: every list is written
    stride_p_h,
    stride_p_n,
    stride_p_k,
    stride_ti_h,
    stride_ti_n,
    stride_ti_t,
    block_table_ptr,
    sparse_bt_ptr,
    sparse_ctx_ptr,
    stride_bt_b,
    stride_sbt_n,
    NUM_KV_HEADS: tl.constexpr,
    SPARSE_BLOCK: tl.constexpr,
    BLOCK_SIZE_T: tl.constexpr,
    MERGE_TILE: tl.constexpr,
    pages_per_block: tl.constexpr,
    block_page_stride: tl.constexpr,
):
    """A row's top-k of its lists, MERGE_TILE keys at a time: the first
    tile's top-k, then each further tile's top-k joins the running one. The
    keys are unique past the zero padding, so the result is the one top-k of
    the whole row, in the same order."""
    pid_q = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_h = tl.program_id(2)
    seq_start = tl.load(row_starts + pid_b)
    block_num = tl.load(row_starts + pid_b + 1) - seq_start
    if pid_q >= block_num:
        return
    prefix_len = tl.load(row_prefix + pid_b)
    valid_blocks = (prefix_len + pid_q + SPARSE_BLOCK) // SPARSE_BLOCK
    if chunk_blocks > 0:
        # The fused scorer writes the lists of the chunks a row reaches.
        num_partial = (valid_blocks + chunk_blocks - 1) // chunk_blocks * BLOCK_SIZE_T

    row = partial_key_ptr + pid_h * stride_p_h + (seq_start + pid_q) * stride_p_n
    cols = tl.arange(0, MERGE_TILE)
    keys = tl.load(row + cols * stride_p_k, mask=cols < num_partial, other=0)
    winners = tl.topk(keys, BLOCK_SIZE_T)
    for start in range(MERGE_TILE, num_partial, MERGE_TILE):
        cols = start + tl.arange(0, MERGE_TILE)
        keys = tl.load(row + cols * stride_p_k, mask=cols < num_partial, other=0)
        both = tl.join(winners, tl.topk(keys, BLOCK_SIZE_T))
        winners = tl.topk(tl.reshape(both, [2 * BLOCK_SIZE_T]), BLOCK_SIZE_T)
    slots = tl.arange(0, BLOCK_SIZE_T)
    topk_idx = (winners & 0xFFFF).to(tl.int32) - 1
    topk_idx = tl.where(slots < tl.minimum(topk, valid_blocks), topk_idx, -1)
    tl.store(
        topk_ptr
        + pid_h * stride_ti_h
        + (seq_start + pid_q) * stride_ti_n
        + slots * stride_ti_t,
        topk_idx,
        mask=slots < topk,
    )

    emit_row = (seq_start + pid_q) * NUM_KV_HEADS + pid_h
    _emit_sparse_block_table_row(
        topk_idx,
        block_table_ptr + pid_b * stride_bt_b,
        sparse_bt_ptr + emit_row * stride_sbt_n,
        sparse_ctx_ptr + emit_row,
        prefix_len + pid_q + 1,
        topk,
        pid_h,
        SPARSE_BLOCK,
        pages_per_block,
        block_page_stride=block_page_stride,
        NUM_KV_HEADS=NUM_KV_HEADS,
        BLOCK_SIZE_T=BLOCK_SIZE_T,
    )


def _launch_parallel_prefill_selector(
    score,
    topk_idx,
    row_starts,
    row_prefix,
    block_table,
    emit_args,
    rows_per_req,
    topk,
    init_blocks,
    local_blocks,
    block_page_stride,
    pages_per_block,
):
    """Select exact top-k, using sparse_bt as the partial-key workspace (the
    page-128 table is too narrow for it: a workspace of its own then)."""
    num_idx_heads, total_q, max_block = score.shape
    batch = row_starts.shape[0] - 1
    num_groups = triton.cdiv(max_block, PREFILL_TOPK_MAX_BLOCK_SIZE_K)
    block_size_t = triton.next_power_of_2(topk)
    if pages_per_block == PAGES_PER_SPARSE_BLOCK:
        partial_keys = emit_args[0].view(torch.int64).view(num_idx_heads, total_q, -1)
    else:
        partial_keys = torch.empty(
            (num_idx_heads, total_q, num_groups * block_size_t),
            dtype=torch.int64,
            device=score.device,
        )
    assert num_groups * block_size_t <= partial_keys.shape[2]
    _prefill_partial_topk_kernel[(rows_per_req, batch * num_idx_heads, num_groups)](
        score,
        partial_keys,
        row_starts,
        row_prefix,
        num_idx_heads,
        init_blocks,
        local_blocks,
        *score.stride(),
        *partial_keys.stride(),
        SPARSE_BLOCK=SPARSE_BLOCK_SIZE,
        BLOCK_SIZE_K=PREFILL_TOPK_MAX_BLOCK_SIZE_K,
        BLOCK_SIZE_T=block_size_t,
        num_warps=1,
    )

    _launch_prefill_merge(
        partial_keys[:, :, : num_groups * block_size_t],
        topk_idx,
        row_starts,
        row_prefix,
        block_table,
        emit_args,
        rows_per_req,
        topk,
        block_page_stride,
        pages_per_block,
    )


# Keys the merge reads at a time. A loop with runtime bounds, not one tile of
# the whole row: a width that follows the context is a compile-time constant
# and compiled a kernel for each new one while serving (about 104 in one C64
# run).
PREFILL_MERGE_TILE = 256


def _launch_prefill_merge(
    partial_keys,
    topk_idx,
    row_starts,
    row_prefix,
    block_table,
    emit_args,
    rows_per_req,
    topk,
    block_page_stride,
    pages_per_block,
    chunk_blocks=0,
):
    """Each row's top-k of its lists of ``_pack_score_key`` keys
    ``[heads, total_q, lists * 16]``, and the emission. ``chunk_blocks``: a
    list covers that many blocks and only the lists a row reaches are read."""
    num_idx_heads, _, num_partial = partial_keys.shape
    batch = row_starts.shape[0] - 1
    sparse_bt, sparse_ctx, stride_bt_b, stride_sbt_n = emit_args
    _prefill_merge_topk_kernel[(rows_per_req, batch, num_idx_heads)](
        partial_keys,
        topk_idx,
        row_starts,
        row_prefix,
        topk,
        num_partial,
        chunk_blocks,
        *partial_keys.stride(),
        *topk_idx.stride(),
        block_table,
        sparse_bt,
        sparse_ctx,
        stride_bt_b,
        stride_sbt_n,
        NUM_KV_HEADS=num_idx_heads,
        SPARSE_BLOCK=SPARSE_BLOCK_SIZE,
        BLOCK_SIZE_T=triton.next_power_of_2(topk),
        MERGE_TILE=PREFILL_MERGE_TILE,
        pages_per_block=pages_per_block,
        block_page_stride=block_page_stride,
        num_warps=1,
    )


# aiter's support predicate answers from shape, dtype and arch alone, but costs
# 11.4us of Python to ask -- against 7-10us of device time for the selection
# itself, on a path that runs once per sparse layer. Memoized per (width, k, device).
_AITER_SERVES: dict[tuple, bool] = {}


def _aiter_serves(score, topk_idx, n_valid_column_per_row, topk) -> bool:
    """Whether aiter's per-row selector takes this call, by shape, dtype and arch."""
    heads, total_q, max_block = score.shape
    rows = heads * total_q
    # Decode tokens other than `max_query_len` per request give shorter bounds,
    # which aiter declines; checked here, so the row count stays out of the key.
    if n_valid_column_per_row.shape[0] != rows:
        return False
    key = (max_block, topk, score.device)
    served = _AITER_SERVES.get(key)
    if served is None:
        served = _AITER_SERVES[key] = _small_k_selector()[1](
            score.view(rows, max_block),
            n_valid_column_per_row,
            topk_idx.view(rows, topk),
            topk,
        )
    return served


def _select_with_aiter(
    score, topk_idx, n_valid_column_per_row, topk, init_blocks, local_blocks
):
    """Run the selection through aiter, or return False if it cannot serve.

    Declines rather than raises: k past the wave width, or a survivor buffer
    past the LDS budget, are shapes the Triton selector still handles. `topk_idx`
    and `score` are contiguous (every scorer writes one, the FP4 ones into the
    index workspace), so their flattenings are views.
    """
    if not _aiter_serves(score, topk_idx, n_valid_column_per_row, topk):
        return False
    heads, total_q, max_block = score.shape
    rows = heads * total_q
    _small_k_selector()[0](
        score.view(rows, max_block),
        n_valid_column_per_row,
        topk_idx.view(rows, topk),
        topk,
        init_blocks,
        local_blocks,
    )
    return True


@functools.cache
def _fly_block_topk(topk):
    """The one-wave-a-row selector (ATOM_MINIMAX_M3_FLY_BLOCK_TOPK) where it is on and
    serves ``topk``, else None; asked once, and imported when used, as other models run
    this module."""
    if not envs.ATOM_MINIMAX_M3_FLY_BLOCK_TOPK:
        return None
    from atom.models.minimax_m3.mono.gfx1250 import block_topk

    return block_topk if block_topk.enabled(topk) else None


def _one_wave_rows(fly, heads: int) -> int:
    """The fewest rows (queries x index heads) of a prefill the one-wave selector ``fly``
    takes: its own bound, or those of ``ATOM_M3_INDEX_SCORE_FLYDSL_STEP_ROWS`` queries
    where that is set and they are fewer."""
    step_rows = envs.ATOM_M3_INDEX_SCORE_FLYDSL_STEP_ROWS
    return min(fly.MIN_ROWS, step_rows * heads) if step_rows > 0 else fly.MIN_ROWS


def _launch_sparse_block_table_emit(
    topk_idx,
    *,
    row_starts,
    row_prefix,
    batch,
    topk,
    block_table,
    emit_args,
    num_idx_heads,
    rows_per_req,
    decode_max_q,
    block_page_stride,
    pages_per_block,
):
    """Emit the sparse table after a selector that cannot fuse the write."""
    sbt, sctx, bt_stride0, sbt_stride0 = emit_args
    _emit_sparse_block_table_kernel[(rows_per_req, batch, num_idx_heads)](
        topk_idx,
        row_starts,
        row_prefix,
        topk,
        *topk_idx.stride(),
        block_table,
        sbt,
        sctx,
        bt_stride0,
        sbt_stride0,
        1,  # sample_interval (block_size_q)
        SPARSE_BLOCK_SIZE,
        NUM_KV_HEADS=num_idx_heads,
        DECODE_MAX_Q=decode_max_q,
        pages_per_block=pages_per_block,
        # A cache may pack several planes into a physical block, making its
        # stride wider than the number of pages this logical block emits.
        block_page_stride=block_page_stride,
        # The 16x8 compaction has less work than one wave. More warps only add
        # cross-wave work (prefill 8.03us -> 4.66us at one warp).
        num_warps=1,
    )


def _launch_select(
    score,
    topk_idx,
    row_starts,
    row_prefix,
    batch,
    topk,
    init_blocks,
    local_blocks,
    block_table,
    emit_args,
    num_idx_heads,
    rows_per_req,
    decode_max_q,
    block_size_k,
    num_warps,
    emit,
    block_page_stride,
    n_valid_column_per_row=None,
    pages_per_block=PAGES_PER_SPARSE_BLOCK,
    later_ties=False,
    step_rows=None,
):
    """The one selection pass, launched the same way by both phases.

    Five things differ between them, and they are all one decision: prefill's
    rows are ragged so it hands (query starts, keys behind each request) and
    picks its tile from the shape, decode's are dense so both index arrays
    collapse to seq_lens and the tile and warp count have to be constants.

    ``later_ties``: the scorer and the one-wave selector stand in for aiter's fused
    op, which takes the later of two blocks that score the same.
    ``step_rows``: see :func:`minimax_m3_index_topk`.
    """
    device_index = (
        score.device.index
        if score.device.index is not None
        else torch.cuda.current_device()
    )
    arch = get_gfx_runtime()
    compute_units = _compute_units(device_index)
    take_aiter = n_valid_column_per_row is not None and _aiter_selector_wins(
        score.shape[2],
        emit,
        arch=arch,
        selector_rows=score.shape[0] * (step_rows or score.shape[1]),
        compute_units=compute_units,
        num_idx_heads=score.shape[0],
        decode_max_q=decode_max_q,
    )
    fly = _fly_block_topk(topk) if decode_max_q == 0 else None
    rows = score.shape[0] * score.shape[1]
    if (
        fly is not None
        and rows >= _one_wave_rows(fly, score.shape[0])
        and n_valid_column_per_row is not None
        and n_valid_column_per_row.shape[0] == rows
    ):
        table = None
        if emit and pages_per_block == 1:
            table = fly.BlockTable(
                row_starts,
                row_prefix[:batch],
                block_table,
                *emit_args[:2],
                heads=num_idx_heads,
                page_mul=block_page_stride * num_idx_heads,
            )
            if not fly.writes_table(table, rows, score.shape[2]):
                table = None
        if fly.block_topk(
            score.view(rows, score.shape[2]),
            n_valid_column_per_row,
            topk_idx.view(rows, topk),
            init_blocks,
            local_blocks,
            table,
            # equal scores at the 16th place go as the selector below breaks them
            by_chunk=take_aiter
            and not later_ties
            and _aiter_serves(score, topk_idx, n_valid_column_per_row, topk),
        ):
            if emit and table is None:
                _launch_sparse_block_table_emit(
                    topk_idx,
                    row_starts=row_starts,
                    row_prefix=row_prefix,
                    batch=batch,
                    topk=topk,
                    block_table=block_table,
                    emit_args=emit_args,
                    num_idx_heads=num_idx_heads,
                    rows_per_req=rows_per_req,
                    decode_max_q=decode_max_q,
                    block_page_stride=block_page_stride,
                    pages_per_block=pages_per_block,
                )
            return

    # Bounds published and the row wide enough to pay for aiter; the selection
    # runs inside the check, which returns False on a shape aiter declines.
    # Without bounds the Triton kernel serves, holding the bound in registers --
    # deriving a private copy here is the per-layer rebuild that
    # `MiniMaxM3SparseMetadata.n_valid_column_per_row` exists to avoid.
    if take_aiter and _select_with_aiter(
        score, topk_idx, n_valid_column_per_row, topk, init_blocks, local_blocks
    ):
        if emit:
            _launch_sparse_block_table_emit(
                topk_idx,
                row_starts=row_starts,
                row_prefix=row_prefix,
                batch=batch,
                topk=topk,
                block_table=block_table,
                emit_args=emit_args,
                num_idx_heads=num_idx_heads,
                rows_per_req=rows_per_req,
                decode_max_q=decode_max_q,
                block_page_stride=block_page_stride,
                pages_per_block=pages_per_block,
            )
        return

    # The partial keys reuse sparse_bt until the merge overwrites that row.
    if _parallel_prefill_selector_wins(
        arch=arch,
        width=score.shape[2],
        query_rows=score.shape[1],
        compute_units=compute_units,
        emit=emit,
        topk=topk,
        num_idx_heads=num_idx_heads,
        decode_max_q=decode_max_q,
        pages_per_block=pages_per_block,
    ):
        _launch_parallel_prefill_selector(
            score,
            topk_idx,
            row_starts,
            row_prefix,
            block_table,
            emit_args,
            rows_per_req,
            topk,
            init_blocks,
            local_blocks,
            block_page_stride,
            pages_per_block,
        )
        return

    if _split_decode_selector_wins(
        rows=batch * rows_per_req * num_idx_heads,
        width=score.shape[2],
        tile=block_size_k,
        decode_max_q=decode_max_q,
    ):
        _launch_split_decode_selector(
            score,
            topk_idx,
            row_prefix,
            batch,
            topk,
            init_blocks,
            local_blocks,
            block_table,
            emit_args,
            num_idx_heads,
            decode_max_q,
            emit,
            block_page_stride,
            pages_per_block,
        )
        return

    sbt, sctx, bt_stride0, sbt_stride0 = emit_args
    _topk_index_packed_kernel[(rows_per_req, batch, num_idx_heads)](
        score,
        topk_idx,
        1,  # sample_interval (block_size_q)
        SPARSE_BLOCK_SIZE,
        row_starts,
        row_prefix,
        topk,
        init_blocks,
        local_blocks,
        *score.stride(),
        *topk_idx.stride(),
        block_table,
        sbt,
        sctx,
        bt_stride0,
        sbt_stride0,
        NUM_KV_HEADS=num_idx_heads,
        DECODE_MAX_Q=decode_max_q,
        BLOCK_SIZE_K=block_size_k,
        pages_per_block=pages_per_block,
        block_page_stride=block_page_stride,
        EMIT_SPARSE_BT=emit,
        num_warps=num_warps,
    )


# ---------------------------------------------------------------------------
# Split decode selector: the packed selector's row, cut into groups that are
# selected in parallel.
#
# The packed kernel folds tl.topk over a row's tiles one after another, so a
# row past one tile is a serial chain: 8.7us at 510K tokens (two 2048 tiles),
# 15.4us at 1M (four), whatever the batch. Here one program a (group, row)
# keeps its group's top-BLOCK_SIZE_T keys and a second launch merges the groups
# a row reaches and emits, so the chain is one group plus one merge at any
# length. A group past a row's valid blocks returns without writing and the
# merge masks it by the same bound, so the workspace is never cleared. Same
# keys, same tl.topk, same emit: bit-identical to the packed selector.
#
# It is the latency case's selector, not the throughput one's: its two
# launches and (groups x rows) grid cost more than the chain once the machine
# is full. MI455X, 1M launch bound, verify of 8, us (packed -> split):
#
#     tokens a request    batch 1       batch 4       batch 8       batch 16
#     167K (one tile)     5.4 -> 5.4    5.5 -> 5.7    5.6 -> 6.3    5.8 -> 8.2
#     510K (two tiles)    8.8 -> 5.4    8.9 -> 5.7    9.0 -> 6.9    9.5 -> 8.6
#     1M   (four tiles)   15.4 -> 5.4   15.4 -> 5.8
#
# A captured graph cannot see the context, so the gate is the row count alone:
# up to DECODE_SPLIT_TOPK_MAX_ROWS rows it is level at one tile and 1.5-2.8x
# past it. Wider packed tiles are not an alternative: 4096 x 16 warps gains
# 1.1x at 510K and loses 1.45x at 167K.
# ---------------------------------------------------------------------------
DECODE_SPLIT_TOPK_GROUP = 512
DECODE_SPLIT_TOPK_NUM_WARPS = 4
DECODE_SPLIT_TOPK_MAX_ROWS = 32


def _split_decode_selector_wins(*, rows: int, width: int, tile: int, decode_max_q: int):
    """Decode only, few rows, and a launch bound the packed selector would chain
    tiles over. Pure function of launch-time bounds: a cuda graph replays it."""
    return decode_max_q > 0 and 0 < rows <= DECODE_SPLIT_TOPK_MAX_ROWS and width > tile


@triton.jit
def _decode_partial_topk_kernel(
    score_ptr,
    partial_key_ptr,  # [heads, total_q, groups * BLOCK_SIZE_T] int64
    seq_lens,
    stride_s_h,
    stride_s_n,
    stride_s_k,
    stride_p_h,
    stride_p_n,
    init_blocks: tl.constexpr,
    local_blocks: tl.constexpr,
    DECODE_MAX_Q: tl.constexpr,
    SPARSE_BLOCK: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_SIZE_T: tl.constexpr,
):
    pid_g = tl.program_id(0)
    pid_r = tl.program_id(1)  # request-major row, as the packed selector's
    pid_h = tl.program_id(2)
    pid_b = pid_r // DECODE_MAX_Q
    pid_q = pid_r - pid_b * DECODE_MAX_Q
    prefix_len = tl.load(seq_lens + pid_b) - DECODE_MAX_Q
    valid_blocks = (prefix_len + pid_q + SPARSE_BLOCK) // SPARSE_BLOCK
    offset = pid_g * BLOCK_SIZE_K
    if offset >= valid_blocks:
        return
    local_start = tl.maximum(0, valid_blocks - local_blocks)
    s_row = score_ptr + pid_r * stride_s_n + pid_h * stride_s_h
    winners = tl.topk(
        _score_tile_keys(
            s_row,
            offset,
            valid_blocks,
            local_start,
            stride_s_k,
            init_blocks,
            BLOCK_SIZE_K,
        ),
        BLOCK_SIZE_T,
    )
    tl.store(
        partial_key_ptr
        + pid_h * stride_p_h
        + pid_r * stride_p_n
        + pid_g * BLOCK_SIZE_T
        + tl.arange(0, BLOCK_SIZE_T),
        winners,
    )


@triton.jit
def _decode_merge_topk_kernel(
    partial_key_ptr,
    ti_ptr,
    seq_lens,
    topk,
    stride_p_h,
    stride_p_n,
    stride_ti_h,
    stride_ti_n,
    stride_ti_t,
    block_table_ptr,
    sparse_bt_ptr,
    sparse_ctx_ptr,
    stride_bt_b,
    stride_sbt_n,
    DECODE_MAX_Q: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    SPARSE_BLOCK: tl.constexpr,
    GROUP_K: tl.constexpr,
    BLOCK_SIZE_T: tl.constexpr,
    MERGE_SIZE: tl.constexpr,
    pages_per_block: tl.constexpr,
    block_page_stride: tl.constexpr,
    EMIT_SPARSE_BT: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = pid_r // DECODE_MAX_Q
    pid_q = pid_r - pid_b * DECODE_MAX_Q
    prefix_len = tl.load(seq_lens + pid_b) - DECODE_MAX_Q
    valid_blocks = (prefix_len + pid_q + SPARSE_BLOCK) // SPARSE_BLOCK
    # The groups the partial pass wrote for this row; the rest of the
    # workspace is stale.
    written = (valid_blocks + GROUP_K - 1) // GROUP_K * BLOCK_SIZE_T
    cols = tl.arange(0, MERGE_SIZE)
    keys = tl.load(
        partial_key_ptr + pid_h * stride_p_h + pid_r * stride_p_n + cols,
        mask=cols < written,
        other=0,
    )
    winners = tl.topk(keys, BLOCK_SIZE_T)
    off_t = tl.arange(0, BLOCK_SIZE_T)
    topk_idx = (winners & 0xFFFF).to(tl.int32) - 1
    topk_idx = tl.where(off_t < tl.minimum(topk, valid_blocks), topk_idx, -1)
    tl.store(
        ti_ptr + pid_h * stride_ti_h + pid_r * stride_ti_n + off_t * stride_ti_t,
        topk_idx,
        mask=off_t < topk,
    )
    if EMIT_SPARSE_BT:
        emit_row = pid_r * NUM_KV_HEADS + pid_h
        _emit_sparse_block_table_row(
            topk_idx,
            block_table_ptr + pid_b * stride_bt_b,
            sparse_bt_ptr + emit_row * stride_sbt_n,
            sparse_ctx_ptr + emit_row,
            prefix_len + pid_q + 1,
            topk,
            pid_h,
            SPARSE_BLOCK,
            pages_per_block,
            block_page_stride=block_page_stride,
            NUM_KV_HEADS=NUM_KV_HEADS,
            BLOCK_SIZE_T=BLOCK_SIZE_T,
        )


def _launch_split_decode_selector(
    score,
    topk_idx,
    seq_lens,
    batch,
    topk,
    init_blocks,
    local_blocks,
    block_table,
    emit_args,
    num_idx_heads,
    decode_max_q,
    emit,
    block_page_stride,
    pages_per_block,
):
    """The packed selector's result (indices, and the emitted table and
    contexts when ``emit``) through the split passes above."""
    max_block = score.shape[2]
    rows = batch * decode_max_q
    groups = triton.cdiv(max_block, DECODE_SPLIT_TOPK_GROUP)
    block_size_t = triton.next_power_of_2(topk)
    partial_keys = torch.empty(
        (num_idx_heads, rows, groups * block_size_t),
        dtype=torch.int64,
        device=score.device,
    )
    _decode_partial_topk_kernel[(groups, rows, num_idx_heads)](
        score,
        partial_keys,
        seq_lens,
        *score.stride(),
        partial_keys.stride(0),
        partial_keys.stride(1),
        init_blocks=init_blocks,
        local_blocks=local_blocks,
        DECODE_MAX_Q=decode_max_q,
        SPARSE_BLOCK=SPARSE_BLOCK_SIZE,
        BLOCK_SIZE_K=DECODE_SPLIT_TOPK_GROUP,
        BLOCK_SIZE_T=block_size_t,
        num_warps=DECODE_SPLIT_TOPK_NUM_WARPS,
    )
    sbt, sctx, bt_stride0, sbt_stride0 = emit_args
    _decode_merge_topk_kernel[(rows, num_idx_heads)](
        partial_keys,
        topk_idx,
        seq_lens,
        topk,
        partial_keys.stride(0),
        partial_keys.stride(1),
        *topk_idx.stride(),
        block_table,
        sbt,
        sctx,
        bt_stride0,
        sbt_stride0,
        DECODE_MAX_Q=decode_max_q,
        NUM_KV_HEADS=num_idx_heads,
        SPARSE_BLOCK=SPARSE_BLOCK_SIZE,
        GROUP_K=DECODE_SPLIT_TOPK_GROUP,
        BLOCK_SIZE_T=block_size_t,
        MERGE_SIZE=triton.next_power_of_2(groups * block_size_t),
        pages_per_block=pages_per_block,
        block_page_stride=block_page_stride,
        EMIT_SPARSE_BT=emit,
        num_warps=DECODE_SPLIT_TOPK_NUM_WARPS,
    )


# The prefill selector's widest tile on gfx1250. MI455X, M3.1 P (4 index heads
# a rank), 32K-token chunks on 74K-627K contexts: 256 selects in 0.81-0.85x the
# time of 1024 (docs/environment_variables.md).
PREFILL_TOPK_BLOCK_SIZE_K_GFX1250 = 256


def _prefill_topk_block_size_k(arch: str, max_block: int) -> int:
    """Widest tile the row can use, so the merge chain is as short as it gets,
    up to ``ATOM_M3_PREFILL_TOPK_BLOCK_SIZE_K`` (unset: 256 on gfx1250, else
    PREFILL_TOPK_MAX_BLOCK_SIZE_K): a narrower tile folds more of them but each
    sort is cheaper, and which wins is measured per GPU."""
    cap = envs.ATOM_M3_PREFILL_TOPK_BLOCK_SIZE_K
    if cap is None:
        cap = (
            PREFILL_TOPK_BLOCK_SIZE_K_GFX1250
            if arch == "gfx1250"
            else PREFILL_TOPK_MAX_BLOCK_SIZE_K
        )
    if cap < PREFILL_TOPK_MIN_BLOCK_SIZE_K or cap & (cap - 1):
        raise ValueError(
            "ATOM_M3_PREFILL_TOPK_BLOCK_SIZE_K must be a power of two of at least "
            f"{PREFILL_TOPK_MIN_BLOCK_SIZE_K}, got {cap}"
        )
    return min(
        cap,
        max(PREFILL_TOPK_MIN_BLOCK_SIZE_K, triton.next_power_of_2(max(1, max_block))),
    )


@triton.heuristics({"BLOCK_SIZE_T": lambda args: triton.next_power_of_2(args["topk"])})
# Score head/row strides vary with context width and query count. Keep unit-stride
# and algorithm/tile specializations while sharing their alignment variants.
@triton.jit(do_not_specialize_on_alignment=["stride_s_h", "stride_s_n"])
def _topk_index_packed_kernel(
    s_ptr,  # [num_heads, total_q, max_block]
    ti_ptr,  # [num_heads, total_q, topk]
    sample_interval: tl.constexpr,  # block_size_q (1 for M3)
    block_size: tl.constexpr,  # sparse block size (128)
    # How a request's rows are laid out, in the two forms the phases have.
    # Prefill's rows are ragged, so it hands the query starts (cu_seqlens_q,
    # which is also cu_seqblocks_q at block_size_q == 1) and the keys already
    # behind each request. Decode's are a dense DECODE_MAX_Q per request ending
    # at seq_len, so both follow from seq_lens and it passes that twice.
    row_starts,
    row_prefix,
    topk,
    init_blocks: tl.constexpr,
    local_blocks: tl.constexpr,
    stride_s_h,
    stride_s_n,
    stride_s_k,
    stride_ti_h,
    stride_ti_n,
    stride_ti_t,
    # --- fused sparse block-table emission (ASM/gluon prefill path) ---
    block_table_ptr,  # [batch, max_blocks] int32 logical 128-granularity (or dummy)
    sparse_bt_ptr,  # out: [total_q, topk*pages_per_block] int32 (or dummy)
    sparse_ctx_ptr,  # out: [total_q] int32 (or dummy)
    stride_bt_b,
    stride_sbt_n,
    NUM_KV_HEADS: tl.constexpr,  # kv-head count folded into the emitted row + page id
    DECODE_MAX_Q: tl.constexpr,  # 0 = prefill; else query rows per request
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_SIZE_T: tl.constexpr,
    pages_per_block: tl.constexpr,  # pages per sparse block (8 of 16 tokens; 1 for page-128)
    block_page_stride: tl.constexpr,  # pages between logical blocks (>= pages_per_block)
    EMIT_SPARSE_BT: tl.constexpr,  # fuse compaction (per-kv-head row + encoded page)
):
    tl.static_assert(BLOCK_SIZE_K >= BLOCK_SIZE_T)
    pid_q = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_h = tl.program_id(2)
    if DECODE_MAX_Q > 0:
        # Deriving the starts here rather than materializing them cost three
        # elementwise launches per decode step, ~5% of the op.
        seq_start = pid_b * DECODE_MAX_Q
        block_num = DECODE_MAX_Q
        prefix_len = tl.load(row_prefix + pid_b) - DECODE_MAX_Q
    else:
        seq_start = tl.load(row_starts + pid_b)
        block_num = tl.load(row_starts + pid_b + 1) - seq_start
        prefix_len = tl.load(row_prefix + pid_b)
    if pid_q >= block_num:
        return

    s_row = (
        s_ptr + (seq_start + pid_q * sample_interval) * stride_s_n + pid_h * stride_s_h
    )
    valid_blocks = (prefix_len + pid_q * sample_interval + block_size) // block_size
    local_start = tl.maximum(0, valid_blocks - local_blocks)

    # valid_blocks >= 1 for a live row (a pad row's is 0, and selects nothing: its
    # `topk_idx` is all -1 below), so the first tile is unconditional and the loop
    # covers only the rows long enough to need a second one. Folding it into the
    # loop instead would cost the single-tile rows -- the common case -- one
    # extra cat and topk against an all-padding vector. (The two argument lists
    # are spelled out because triton's Python subset has no *args.)
    winners = tl.topk(
        _score_tile_keys(
            s_row, 0, valid_blocks, local_start, stride_s_k, init_blocks, BLOCK_SIZE_K
        ),
        BLOCK_SIZE_T,
    )
    for offset in tl.range(BLOCK_SIZE_K, valid_blocks, BLOCK_SIZE_K):
        tile = tl.topk(
            _score_tile_keys(
                s_row,
                offset,
                valid_blocks,
                local_start,
                stride_s_k,
                init_blocks,
                BLOCK_SIZE_K,
            ),
            BLOCK_SIZE_T,
        )
        winners = tl.topk(tl.cat(winners, tile, can_reorder=True), BLOCK_SIZE_T)

    off_t = tl.arange(0, BLOCK_SIZE_T)
    topk_idx = (winners & 0xFFFF).to(tl.int32) - 1  # back to a 0-based block id
    topk_idx = tl.where(off_t < tl.minimum(topk, valid_blocks), topk_idx, -1)
    ti_ptrs = (
        ti_ptr
        + (seq_start + pid_q) * stride_ti_n
        + pid_h * stride_ti_h
        + off_t * stride_ti_t
    )
    tl.store(ti_ptrs, topk_idx.to(ti_ptrs.dtype.element_ty), mask=off_t < topk)

    if EMIT_SPARSE_BT:
        emit_row = (seq_start + pid_q) * NUM_KV_HEADS + pid_h
        _emit_sparse_block_table_row(
            topk_idx,
            block_table_ptr + pid_b * stride_bt_b,
            sparse_bt_ptr + emit_row * stride_sbt_n,
            sparse_ctx_ptr + emit_row,
            prefix_len + pid_q * sample_interval + 1,
            topk,
            pid_h,
            block_size,
            pages_per_block,
            # By keyword, for the reason given at the other call site.
            block_page_stride=block_page_stride,
            NUM_KV_HEADS=NUM_KV_HEADS,
            BLOCK_SIZE_T=BLOCK_SIZE_T,
        )


# ---------------------------------------------------------------------------
# Decode index-score kernel, tiled over (query row x index head).
#
# One program owns a (request, block chunk) and scores every (row, head) of
# that request against each block it loads: the columns become the N dim of a
# tl.dot, so a 128-token index-K block is read once per request. What this
# replaced scored one (row, head) at a time and re-read each block
# heads * query_rows times -- 8x at tp2 under MTP-4, which is why that
# configuration cost 5x what tp4 plain decode does on identical unique traffic.
#
# The block scores land in HBM instead of being consumed in-register, which
# costs a separate selection pass. That buffer is ~1.3 MB at the 100k/conc-50
# serving point against 1.3 GB of index K, so it is not the trade it looks like.
# ---------------------------------------------------------------------------
@triton.heuristics(
    {
        "BLOCK_SIZE_D": lambda args: triton.next_power_of_2(args["head_dim"]),
        # tl.dot wants a real N; a request with one row and one head would
        # otherwise ask for a 1-wide matmul.
        "BLOCK_SIZE_N": lambda args: max(
            16, triton.next_power_of_2(args["NUM_IDX_HEADS"] * args["MAX_Q"])
        ),
    }
)
@triton.jit
def _decode_index_score_tiled_kernel(
    q_ptr,  # idx_q: [total_q, num_idx_heads, head_dim]
    ik_cache_ptr,  # index-K cache: [num_blocks, 128, head_dim] (FP4: payload [.., D/2])
    iks_ptr,  # FP4 only: index-K scales [num_blocks, 128, D/16] (else unused)
    score_ptr,  # out: [num_idx_heads, total_q, max_block]
    block_table_ptr,  # [num_reqs, max_blocks]
    seq_lens,  # [batch]
    head_dim,
    sm_scale,
    chunk_blocks,  # blocks this program's chunk owns
    stride_q_n,
    stride_q_h,
    stride_q_d,
    stride_ik_blk,
    stride_ik_pos,
    stride_ik_d,
    stride_iks_blk,
    stride_iks_pos,
    stride_s_h,
    stride_s_b,
    stride_s_k,
    stride_bt_b,
    NUM_IDX_HEADS: tl.constexpr,
    MAX_Q: tl.constexpr,  # query tokens per request (num_spec + 1; 1 == plain decode)
    BLOCK_SIZE_K: tl.constexpr,  # == SPARSE_BLOCK_SIZE (128)
    BLOCK_SIZE_D: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    IS_FP4: tl.constexpr = False,
):
    # Chunk on the fastest grid axis: workgroups go to the XCDs round-robin by
    # linear id, so with the request there a batch of 8 put every chunk of a
    # request on one XCD and the longest request set the time (2.3x at bs 8).
    pid_chunk = tl.program_id(0)
    pid_b = tl.program_id(1)

    seq_len = tl.load(seq_lens + pid_b)
    # The request's last query row is the one that sees the most blocks.
    num_blocks = (seq_len + BLOCK_SIZE_K - 1) // BLOCK_SIZE_K
    chunk_start = pid_chunk * chunk_blocks
    chunk_end = tl.minimum(chunk_start + chunk_blocks, num_blocks)
    if chunk_start >= chunk_end:
        return

    off_n = tl.arange(0, BLOCK_SIZE_N)
    tok = off_n // NUM_IDX_HEADS
    head = off_n - tok * NUM_IDX_HEADS
    n_valid = off_n < NUM_IDX_HEADS * MAX_Q
    off_d = tl.arange(0, BLOCK_SIZE_D)
    d_mask = off_d < head_dim
    off_k = tl.arange(0, BLOCK_SIZE_K)
    row = pid_b * MAX_Q + tok

    # [D, N]: one column per (query row, index head) of this request.
    q = tl.load(
        q_ptr
        + row[None, :] * stride_q_n
        + head[None, :] * stride_q_h
        + off_d[:, None] * stride_q_d,
        mask=d_mask[:, None] & n_valid[None, :],
        other=0.0,
    )
    if IS_FP4 and NVFP4_SCALED_DOT:
        # gfx1250: the scaled-WMMA read, as the transposed scorer's (its [N, D]
        # query; the score transposed back).
        q_hi, q_lo, q_lo_scale = nvfp4_split_query(tl.trans(q))
    elif IS_FP4 and NVFP4_WHOLE_ROWS:
        # Whole dequantized rows (`nvfp4_load_rows`): the query in fp16, its
        # own order.
        q_e = q.to(tl.float16)
        q_o = q_e
    elif IS_FP4:
        # [D/2, N] even / odd head dims as fp16 (see the prefill scorer).
        h2 = tl.arange(0, BLOCK_SIZE_D // 2) * 2
        q_base = q_ptr + row[None, :] * stride_q_n + head[None, :] * stride_q_h
        q_e = tl.load(
            q_base + h2[:, None] * stride_q_d, mask=n_valid[None, :], other=0.0
        ).to(tl.float16)
        q_o = tl.load(
            q_base + (h2 + 1)[:, None] * stride_q_d, mask=n_valid[None, :], other=0.0
        ).to(tl.float16)
    else:
        q_e = q
        q_o = q
    # Row `tok` sits at absolute position seq_len - MAX_Q + tok, so its causal
    # cutoff is one past that. Every column has its own.
    causal_len = seq_len - MAX_Q + tok + 1
    bt_row = block_table_ptr + pid_b * stride_bt_b
    sm_scale_log2e = sm_scale * 1.4426950409

    for blk in tl.range(chunk_start, chunk_end):
        page = tl.load(bt_row + blk).to(tl.int64)
        if IS_FP4 and NVFP4_SCALED_DOT:
            payload, kscale = nvfp4_load_packed(
                ik_cache_ptr,
                iks_ptr,
                page * stride_ik_blk,
                page * stride_iks_blk,
                off_k,
                BLOCK_SIZE_D,
            )
            qk = (
                tl.trans(nvfp4_scaled_dot(q_hi, q_lo, q_lo_scale, payload, kscale))
                * sm_scale_log2e
            )
        elif IS_FP4 and NVFP4_WHOLE_ROWS:
            # FP4 is gated on head_dim == BLOCK_SIZE_D == 128 (no d mask needed).
            k16 = nvfp4_load_rows(
                ik_cache_ptr,
                iks_ptr,
                page * stride_ik_blk,
                page * stride_iks_blk,
                off_k,
                BLOCK_SIZE_D,
            )
            qk = tl.dot(k16, q_e, out_dtype=tl.float32) * sm_scale_log2e
        elif IS_FP4:
            # FP4 is gated on head_dim == BLOCK_SIZE_D == 128 (no d mask needed).
            k_e, k_o = nvfp4_load_even_odd(
                ik_cache_ptr,
                iks_ptr,
                page * stride_ik_blk + off_k * stride_ik_pos,
                page * stride_iks_blk + off_k * stride_iks_pos,
                off_k >= 0,
                BLOCK_SIZE_D,
            )
            qk = (
                tl.dot(k_e, q_e, out_dtype=tl.float32)
                + tl.dot(k_o, q_o, out_dtype=tl.float32)
            ) * sm_scale_log2e
        else:
            k = tl.load(
                ik_cache_ptr
                + page * stride_ik_blk
                + off_k[:, None] * stride_ik_pos
                + off_d[None, :] * stride_ik_d,
                mask=d_mask[None, :],
                other=0.0,
            )
            # Keep the query at its own precision and lift the key to meet it,
            # the way the gemv path did -- prefill instead rounds the query down
            # to the cache dtype, and the two phases keep scoring differently.
            qk = tl.dot(k.to(q.dtype), q, out_dtype=tl.float32) * sm_scale_log2e
        pos = blk * BLOCK_SIZE_K + off_k
        qk = tl.where(pos[:, None] < causal_len[None, :], qk, float("-inf"))
        score = tl.max(qk, axis=0)
        tl.store(
            score_ptr + head * stride_s_h + row * stride_s_b + blk * stride_s_k,
            score,
            mask=n_valid,
        )


# Wide-grid gfx1250 variant. It is separate so launch-limited fallback shapes
# retain the exact original compiled kernel.
@triton.heuristics(
    {
        "BLOCK_SIZE_D": lambda args: triton.next_power_of_2(args["head_dim"]),
        "BLOCK_SIZE_N": lambda args: max(
            16, triton.next_power_of_2(args["NUM_IDX_HEADS"] * args["MAX_Q"])
        ),
    }
)
@triton.jit
def _decode_index_score_transposed_kernel(
    q_ptr,
    ik_cache_ptr,
    iks_ptr,  # FP4 only: index-K scales [num_blocks, 128, D/16] (else unused)
    score_ptr,
    block_table_ptr,
    seq_lens,
    head_dim,
    sm_scale,
    chunk_blocks,
    stride_q_n,
    stride_q_h,
    stride_q_d,
    stride_ik_blk,
    stride_ik_pos,
    stride_ik_d,
    stride_iks_blk,
    stride_iks_pos,
    stride_s_h,
    stride_s_b,
    stride_s_k,
    stride_bt_b,
    NUM_IDX_HEADS: tl.constexpr,
    MAX_Q: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_SIZE_D: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    IS_FP4: tl.constexpr = False,
    # FP4 only: the scaled-WMMA read (`nvfp4_scaled_dot`) rather than the fp16
    # dequantized one (`nvfp4_load_rows`).
    FP4_SCALED_DOT: tl.constexpr = False,
):
    # FP4: whole rows, head_dim == BLOCK_SIZE_D.
    tl.static_assert(not IS_FP4 or NVFP4_WHOLE_ROWS)
    pid_b = tl.program_id(0)
    pid_chunk = tl.program_id(1)

    seq_len = tl.load(seq_lens + pid_b)
    num_blocks = (seq_len + BLOCK_SIZE_K - 1) // BLOCK_SIZE_K
    chunk_start = pid_chunk * chunk_blocks
    chunk_end = tl.minimum(chunk_start + chunk_blocks, num_blocks)
    if chunk_start >= chunk_end:
        return

    off_n = tl.arange(0, BLOCK_SIZE_N)
    tok = off_n // NUM_IDX_HEADS
    head = off_n - tok * NUM_IDX_HEADS
    n_valid = off_n < NUM_IDX_HEADS * MAX_Q
    off_d = tl.arange(0, BLOCK_SIZE_D)
    d_mask = off_d < head_dim
    off_k = tl.arange(0, BLOCK_SIZE_K)
    row = pid_b * MAX_Q + tok

    # Exchange the two non-reduction axes so converted BF16 K is WMMA's N
    # operand. The D reduction order and FP32 accumulation stay unchanged.
    q = tl.load(
        q_ptr
        + row[:, None] * stride_q_n
        + head[:, None] * stride_q_h
        + off_d[None, :] * stride_q_d,
        mask=n_valid[:, None] & d_mask[None, :],
        other=0.0,
    )
    if IS_FP4 and FP4_SCALED_DOT:
        # The packed rows straight to the scaled WMMA, the query in two E4M3 terms.
        q_hi, q_lo, q_lo_scale = nvfp4_split_query(q)
    elif IS_FP4:
        # The FP4 rows dequantize to fp16 (exact); the query meets them there.
        q16 = q.to(tl.float16)
    causal_len = seq_len - MAX_Q + tok + 1
    bt_row = block_table_ptr + pid_b * stride_bt_b
    sm_scale_log2e = sm_scale * 1.4426950409

    for blk in tl.range(chunk_start, chunk_end):
        page = tl.load(bt_row + blk).to(tl.int64)
        if IS_FP4 and FP4_SCALED_DOT:
            payload, kscale = nvfp4_load_packed(
                ik_cache_ptr,
                iks_ptr,
                page * stride_ik_blk,
                page * stride_iks_blk,
                off_k,
                BLOCK_SIZE_D,
            )
            score = nvfp4_block_max(
                nvfp4_scaled_dot(q_hi, q_lo, q_lo_scale, payload, kscale),
                blk * BLOCK_SIZE_K,
                off_k,
                causal_len,
                # The first query row's cutoff, the smallest.
                seq_len - MAX_Q + 1,
                sm_scale_log2e,
            )
        else:
            if IS_FP4:
                k16 = nvfp4_load_rows(
                    ik_cache_ptr,
                    iks_ptr,
                    page * stride_ik_blk,
                    page * stride_iks_blk,
                    off_k,
                    BLOCK_SIZE_D,
                )
                qk = tl.dot(q16, tl.trans(k16), out_dtype=tl.float32) * sm_scale_log2e
            else:
                k = tl.load(
                    ik_cache_ptr
                    + page * stride_ik_blk
                    + off_k[None, :] * stride_ik_pos
                    + off_d[:, None] * stride_ik_d,
                    mask=d_mask[:, None],
                    other=0.0,
                    cache_modifier=".cv",
                )
                qk = tl.dot(q, k.to(q.dtype), out_dtype=tl.float32) * sm_scale_log2e
            pos = blk * BLOCK_SIZE_K + off_k
            qk = tl.where(pos[None, :] < causal_len[:, None], qk, float("-inf"))
            score = tl.max(qk, axis=1)
        tl.store(
            score_ptr + head * stride_s_h + row * stride_s_b + blk * stride_s_k,
            score,
            mask=n_valid,
        )


# ---------------------------------------------------------------------------
# Python wrappers
# ---------------------------------------------------------------------------
@functools.cache
def _flydsl_prefill_topk_opts(spec: str) -> tuple[tuple[str, int], ...]:
    """``ATOM_M3_INDEX_TOPK_FLYDSL_PREFILL_OPTS`` ("key=int,...") as the launch
    keywords handed to aiter's fused prefill scorer + top-16 (``chunk_blocks``).
    Empty: from the grid. aiter validates them; none it accepts changes the
    selection."""
    opts = []
    for item in filter(None, (x.strip() for x in spec.split(","))):
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(
                "ATOM_M3_INDEX_TOPK_FLYDSL_PREFILL_OPTS must be "
                f"'key=int,...', got {spec!r}"
            )
        opts.append((key.strip(), int(value)))
    return tuple(opts)


def _flydsl_scorer_takes(longest: int, rows: int) -> bool:
    """Whether aiter's FlyDSL prefill scorer is for a call of ``rows`` rows, ``longest``
    of them its longest request's: that request has
    ``ATOM_M3_INDEX_SCORE_FLYDSL_MIN_ROWS``, or all together
    ``ATOM_M3_INDEX_SCORE_FLYDSL_STEP_ROWS`` (0: off)."""
    step_rows = envs.ATOM_M3_INDEX_SCORE_FLYDSL_STEP_ROWS
    return longest >= envs.ATOM_M3_INDEX_SCORE_FLYDSL_MIN_ROWS or 0 < step_rows <= rows


def _flydsl_prefill_scorer(
    idx_q,
    index_kv_cache,
    index_kv_scale,
    score,
    block_table,
    cu_seqlens_q,
    seq_lens,
    prefix_lens,
    sm_scale,
    max_query_len,
):
    """aiter's FlyDSL prefill scorer unless ``ATOM_M3_INDEX_SCORE_FLYDSL_PREFILL``
    is off, when it serves the call (gfx1250, FP4 index cache, a prefill of
    the rows `_flydsl_scorer_takes` asks for), else None.

    MI455X, one TP4 rank, 14336 new on 99968 cached: 97 us against Triton's 172
    (score + select + emit 141 against 216), bit for bit; short prefills (300
    rows) run 2-4 us slower than Triton, hence the row bound. That is one index
    head a rank: with four it is ahead from 128 rows a step."""
    if (
        index_kv_scale is None
        or not envs.ATOM_M3_INDEX_SCORE_FLYDSL_PREFILL
        or not _flydsl_scorer_takes(max_query_len, idx_q.shape[0])
    ):
        return None
    index_score_prefill_nvfp4 = ext_kernels.aiter(
        "ops.flydsl.index_score_prefill"
    ).index_score_prefill_nvfp4
    index_score_prefill_nvfp4_supported = ext_kernels.aiter(
        "ops.flydsl.index_score_prefill"
    ).index_score_prefill_nvfp4_supported

    if not index_score_prefill_nvfp4_supported(
        idx_q,
        index_kv_cache,
        index_kv_scale,
        score,
        block_table,
        cu_seqlens_q,
        seq_lens,
        prefix_lens,
        sm_scale,
    ):
        return None
    return index_score_prefill_nvfp4


def _flydsl_prefill_topk(
    idx_q,
    index_kv_cache,
    index_kv_scale,
    block_table,
    cu_seqlens_q,
    seq_lens,
    prefix_lens,
    sm_scale,
    max_query_len,
    topk,
    max_block,
    emit,
    step_rows=None,
):
    """(aiter's fused prefill scorer + top-16, its chunk) unless
    ``ATOM_M3_INDEX_TOPK_FLYDSL_PREFILL`` is off, when it serves the call
    (aiter decides: gfx1250, the NVFP4 index cache, top-16) and aiter prefers it to
    the scorer + selector for this shape, else None. The row
    bound is the FlyDSL scorer's -- the same loop -- and the merge that takes
    its keys always emits. Imported directly: an FP4 index cache needs an
    aiter that has the op (or the flag at 0).

    ``(None, 0)``: aiter prefers the op, but the scorer and the one-wave selector
    (ATOM_MINIMAX_M3_FLY_BLOCK_TOPK) run in its place."""
    if (
        index_kv_scale is None
        or not emit
        or not envs.ATOM_M3_INDEX_TOPK_FLYDSL_PREFILL
        or max_query_len < envs.ATOM_M3_INDEX_SCORE_FLYDSL_MIN_ROWS
    ):
        return None
    index_topk_prefill_chunk_blocks = ext_kernels.aiter(
        "ops.flydsl.index_score_prefill"
    ).index_topk_prefill_chunk_blocks
    index_topk_prefill_nvfp4 = ext_kernels.aiter(
        "ops.flydsl.index_score_prefill"
    ).index_topk_prefill_nvfp4
    index_topk_prefill_nvfp4_preferred = ext_kernels.aiter(
        "ops.flydsl.index_score_prefill"
    ).index_topk_prefill_nvfp4_preferred
    index_topk_prefill_nvfp4_supported = ext_kernels.aiter(
        "ops.flydsl.index_score_prefill"
    ).index_topk_prefill_nvfp4_supported

    # aiter decides both: what the op serves, and where it beats the scorer +
    # selector (short contexts and few rows go to those). The second by the shape alone,
    # which is the whole step's where these are some of its rows.
    step_q = idx_q if step_rows is None else idx_q[:1].expand(step_rows, -1, -1)
    if not index_topk_prefill_nvfp4_supported(
        idx_q,
        index_kv_cache,
        index_kv_scale,
        block_table,
        cu_seqlens_q,
        seq_lens,
        prefix_lens,
        sm_scale,
        topk,
        max_block,
    ) or not index_topk_prefill_nvfp4_preferred(step_q, max_block):
        return None
    fly = _fly_block_topk(topk)
    if (
        fly is not None
        and max_block <= fly.MAX_BLOCKS
        and idx_q.shape[0] * idx_q.shape[1] >= fly.MIN_ROWS
    ):
        # The scorer + the one-wave selector: ahead of the fused op up to there, most
        # where a step holds several requests of different lengths. Rows x blocks is no
        # better a bound: it counts every request as long as the longest.
        return None, 0
    opts = dict(_flydsl_prefill_topk_opts(envs.ATOM_M3_INDEX_TOPK_FLYDSL_PREFILL_OPTS))
    if "chunk_blocks" not in opts:
        # aiter's default for this grid, which the merge needs to know.
        batch = cu_seqlens_q.shape[0] - 1
        opts["chunk_blocks"] = index_topk_prefill_chunk_blocks(
            idx_q, max_query_len, batch, max_block
        )
    return functools.partial(index_topk_prefill_nvfp4, **opts), opts["chunk_blocks"]


def _flydsl_decode_index_topk(
    idx_q, index_kv_cache, index_kv_scale, max_block, max_query_len, topk
):
    """(aiter's FlyDSL decode indexer, the score plane it scores into) unless
    ``ATOM_M3_DECODE_INDEX_TOPK_FLYDSL`` is off, when aiter serves the call
    (the plane is aiter's: rows padded as its selector reads them), else None.
    Imported directly: an FP4 index cache needs an aiter that has it (or the
    flag at 0)."""
    if index_kv_scale is None or not envs.ATOM_M3_DECODE_INDEX_TOPK_FLYDSL:
        return None
    index_topk_decode_nvfp4 = ext_kernels.aiter(
        "ops.flydsl.index_score_decode"
    ).index_topk_decode_nvfp4
    index_topk_decode_nvfp4_supported = ext_kernels.aiter(
        "ops.flydsl.index_score_decode"
    ).index_topk_decode_nvfp4_supported
    index_topk_decode_score_plane = ext_kernels.aiter(
        "ops.flydsl.index_score_decode"
    ).index_topk_decode_score_plane

    total_q, heads, _ = idx_q.shape
    score = index_topk_decode_score_plane(heads, total_q, max_block, idx_q.device)
    if not index_topk_decode_nvfp4_supported(
        idx_q, index_kv_cache, index_kv_scale, score, max_query_len, topk
    ):
        return None
    return index_topk_decode_nvfp4, score


class DecodeScorePlan:
    """A forward's shared FlyDSL decode-scorer plan
    (``ATOM_M3_DECODE_INDEX_SHARED_PLAN``): every layer of a decode step scores
    the same lengths and block table, so the first layer that runs aiter's
    scorer records its plan (each scorer workgroup's request, blocks and
    block-table window) and the later layers read it -- one dependent load
    round trip less a layer, the same score bits.

    ``holder`` is the forward's decode metadata; ``layer_num`` the calling
    layer. As with the NVFP4 row map (``_row_map``), a layer number at or
    below the writer's means a new forward (or a graph capture after a warmup
    on the same metadata): that layer writes again, and so does a call on
    other length or block-table tensors. A graph replays the writer before
    its readers, so the records are always the step's own."""

    __slots__ = ("holder", "layer_num")

    def __init__(self, holder, layer_num: int):
        self.holder, self.layer_num = holder, layer_num

    def claim(self, seq_lens: torch.Tensor, block_table: torch.Tensor, blocks: int):
        """``(records, write)`` for this layer's scorer of ``blocks`` blocks
        over these lengths and block table, or ``(None, False)`` with an aiter
        that has no shared plan."""
        try:
            index_topk_decode_score_plan = ext_kernels.aiter(
                "ops.flydsl.index_score_decode"
            ).index_topk_decode_score_plan
        except (ImportError, AttributeError):
            return None, False
        key = (
            seq_lens.data_ptr(),
            seq_lens.shape[0],
            block_table.data_ptr(),
            tuple(block_table.shape),
            block_table.stride(0),
            blocks,
            seq_lens.device,
        )
        entry = getattr(self.holder, "_m3_index_score_plan", None)
        if entry is not None and entry[0] < self.layer_num and entry[1] == key:
            return entry[2], False
        records = index_topk_decode_score_plan(
            seq_lens.shape[0], blocks, seq_lens.device
        )
        self.holder._m3_index_score_plan = (self.layer_num, key, records)
        return records, True


@torch.no_grad()
def minimax_m3_index_topk(
    idx_q: torch.Tensor,  # [total_q, num_idx_heads, head_dim]
    index_kv_cache: torch.Tensor,  # [num_blocks, 128, head_dim]
    block_table: torch.Tensor,  # [batch, max_blocks]
    cu_seqlens_q: torch.Tensor,  # [batch+1] int32
    seq_lens: torch.Tensor,  # [batch] int32
    prefix_lens: torch.Tensor,  # [batch] int32
    max_query_len: int,
    max_seq_len: int,
    topk: int,
    init_blocks: int,
    local_blocks: int,
    num_kv_heads: int,
    sm_scale: float,
    emit_sparse_block_table: bool = False,
    block_page_stride: int = PAGES_PER_SPARSE_BLOCK,
    n_valid_column_per_row: torch.Tensor | None = None,
    pages_per_block: int = PAGES_PER_SPARSE_BLOCK,
    index_scorer=None,
    index_kv_scale: torch.Tensor | None = None,
    score_reserve: tuple[int, int] | None = None,
    score_block_table: torch.Tensor | None = None,
    step_rows: int | None = None,
    score_plan=None,
):
    """Index block-score + top-k selection. block_size_q == 1 (per-token).

    ``score_plan``: this batch's plan (`score_plan.score_planner`), by which aiter's
    FlyDSL scorer is launched where that is the scorer; the scores do not change.

    ``score_block_table``: where the scorer finds each block's index page when
    that is not ``block_table``'s (a sharded index cache's gathered replica,
    `index_shards.IndexGatherPlan.table`); ``block_table`` stays the K/V pages the
    selection emits.

    With an ``index_scorer`` (an `IndexScoreBuffers`, an FP4 index cache only)
    ``index_kv_cache`` is the uint8 page cache (``[num_blocks, 8704]`` MXFP4,
    ``[num_blocks, 9216]`` NVFP4 as ``index_scorer.nvfp4`` says) and aiter's FlyDSL
    prefill scorer writes the scores into ``index_scorer.scores`` (shared by
    every layer, never filled: the selection reads a row only up to its valid
    blocks). Without one the Triton scorer runs. ``pages_per_block`` /
    ``block_page_stride`` describe the emitted block table: 8 / 8 page-16 SHUFFLE,
    1 / 1 MXFP4 KV (the NVFP4 KV takes the logical block ids, no emitted table).

    With ``index_kv_scale`` (the gfx1250 NVFP4 index, ``--index-cache-dtype
    v4g_fp4``) ``index_kv_cache`` is its payload ``[num_blocks, 128, head_dim // 2]``
    uint8 and ``index_kv_scale`` its E4M3 block scales ``[num_blocks, 128,
    head_dim // 16]`` (see index_fp4), scored by the Triton scorer.
    ``pages_per_block`` = ``NVFP4_PAGES_PER_BLOCK`` (with ``block_page_stride``)
    then emits the ATOM_M3_SPARSE_KV_NVFP4 pool's page-128 table ``[total_q *
    num_kv_heads, topk]``, the one ``sparse_attn_nvfp4.nvfp4_page_table`` builds.

    Returns topk_idx [num_kv_heads, total_q, topk] of 0-indexed block ids
    (right-padded with -1). M3 has num_idx_heads == num_kv_heads, so the
    per-index-head top-k maps 1:1 to kv heads (no index-head reduction needed).

    When ``emit_sparse_block_table`` is True the topk kernel ALSO fuses the
    per-query-token block-table compaction and returns ``(topk_idx, sparse_bt
    [total_q, topk * pages_per_block], sparse_ctx [total_q])`` for the prefill
    attention kernel, saving a launch and a topk_idx HBM round-trip.

    ``block_page_stride`` is the distance in physical 16-pages between two
    consecutive logical 128-blocks in the KV cache. It defaults to
    ``PAGES_PER_SPARSE_BLOCK``, which is correct for a cache whose blocks are
    back to back; a caller that packs N planes into one block, so that the
    planes overlap and a block no longer fills its own stride, passes
    ``N * PAGES_PER_SPARSE_BLOCK``.
    ``n_valid_column_per_row`` is the batch's
    ``MiniMaxM3SparseMetadata.n_valid_column_per_row``, built once per forward by
    the attention metadata and handed to every sparse layer. It makes the aiter
    selector eligible -- the row width decides whether it is actually cheaper
    (`_aiter_selector_wins`); omitted, the Triton one runs, which derives the
    same bound in registers.
    ``score_reserve``: (rows, blocks) to size the Triton scorer's buffer at
    once, see :func:`prefill_score_buffer`.
    ``step_rows``: ``idx_q`` holds some rows of a step of this many (`last_rows`). They
    choose the blocks they would among all of them: the launches are picked for the
    whole step, as each settles a tie of two blocks its own way.
    """
    total_q, num_idx_heads, _ = idx_q.shape
    assert (
        num_idx_heads == num_kv_heads
    ), "M3 expects num_idx_heads == num_kv_heads (no topk index reduce)"
    batch = cu_seqlens_q.shape[0] - 1
    max_block = triton.cdiv(max_seq_len, SPARSE_BLOCK_SIZE)
    if score_block_table is None:
        score_block_table = block_table
    _require_packable(max_block)

    topk_idx = torch.empty(
        (num_idx_heads, total_q, topk), dtype=torch.int32, device=idx_q.device
    )
    emit_out, emit_args = _alloc_emit(
        total_q,
        num_idx_heads,
        topk,
        block_table,
        emit_sparse_block_table,
        idx_q.device,
        pages_per_block,
    )
    fused = (
        None
        if index_scorer is not None
        else _flydsl_prefill_topk(
            idx_q,
            index_kv_cache,
            index_kv_scale,
            score_block_table,
            cu_seqlens_q,
            seq_lens,
            prefix_lens,
            sm_scale,
            max_query_len,
            topk,
            max_block,
            emit_sparse_block_table,
            step_rows,
        )
    )
    if fused is not None and fused[0] is not None:
        # aiter's fused scorer + top-16 (ATOM_M3_INDEX_TOPK_FLYDSL_PREFILL): the
        # FlyDSL scorer's scores never reach memory. Each of its workgroups
        # hands on a row's 16 best blocks of its chunk as `_pack_score_key`
        # keys, and the merge below picks the row's 16 and emits: the same
        # keys, top-k and emission as the selectors', so the same outputs.
        _check_fp4_index(index_kv_cache, index_kv_scale, idx_q.shape[2])
        index_topk, chunk_blocks = fused
        keys = index_topk(
            idx_q,
            index_kv_cache,
            index_kv_scale,
            score_block_table,
            cu_seqlens_q,
            seq_lens,
            prefix_lens,
            sm_scale,
            max_query_len,
            max_block,
            init_blocks,
            local_blocks,
        )
        _launch_prefill_merge(
            keys,
            topk_idx,
            cu_seqlens_q,
            prefix_lens,
            block_table,
            emit_args,
            max_query_len,
            topk,
            block_page_stride,
            pages_per_block,
            chunk_blocks,
        )
        return (topk_idx, *emit_out)

    if index_scorer is not None:
        views, score_prefill, _ = _fp4_index_ops(index_scorer)
        k_data, k_scale = views(index_kv_cache)
        score = score_prefill(
            idx_q,
            k_data,
            k_scale,
            score_block_table,
            cu_seqlens_q,
            seq_lens,
            prefix_lens,
            max_query_len,
            max_seq_len,
            sm_scale,
            out=index_scorer.scores.logits(num_idx_heads * total_q, max_block).view(
                num_idx_heads, total_q, max_block
            ),
        )
    else:
        score = _triton_prefill_score(
            idx_q,
            index_kv_cache,
            score_block_table,
            cu_seqlens_q,
            seq_lens,
            prefix_lens,
            max_query_len,
            max_block,
            sm_scale,
            index_kv_scale,
            score_reserve,
            score_plan,
        )

    _launch_select(
        score,
        topk_idx,
        cu_seqlens_q,  # ragged: query starts, one past the end for the count
        prefix_lens,
        batch,
        topk,
        init_blocks,
        local_blocks,
        block_table,
        emit_args,
        num_idx_heads,
        rows_per_req=max_query_len,
        decode_max_q=0,
        block_size_k=_prefill_topk_block_size_k(get_gfx_runtime(), max_block),
        num_warps=PREFILL_TOPK_NUM_WARPS,
        emit=emit_sparse_block_table,
        block_page_stride=block_page_stride,
        n_valid_column_per_row=n_valid_column_per_row,
        pages_per_block=pages_per_block,
        later_ties=fused is not None,
        step_rows=step_rows,
    )
    return (topk_idx, *emit_out) if emit_out else topk_idx


def _triton_prefill_score(
    idx_q,
    index_kv_cache,
    block_table,
    cu_seqlens_q,
    seq_lens,
    prefix_lens,
    max_query_len,
    max_block,
    sm_scale,
    index_kv_scale=None,
    score_reserve=None,
    score_plan=None,
):
    total_q, num_idx_heads, head_dim = idx_q.shape
    batch = cu_seqlens_q.shape[0] - 1
    score = prefill_score_buffer(
        num_idx_heads, total_q, max_block, idx_q.device, score_reserve
    )
    arch = get_gfx_runtime()
    is_fp8 = index_kv_cache.dtype in _FP8_DTYPES
    score_config = _prefill_score_config(
        arch,
        is_fp8,
        max_query_len,
        max_block,
        batch,
        num_idx_heads,
        _compute_units(
            idx_q.device.index
            if idx_q.device.index is not None
            else torch.cuda.current_device()
        ),
        fp4=index_kv_scale is not None,
    )
    is_fp4 = index_kv_scale is not None
    iks = index_kv_scale if is_fp4 else index_kv_cache
    if is_fp4:
        _check_fp4_index(index_kv_cache, index_kv_scale, head_dim)
    q_tiles = triton.cdiv(max_query_len, score_config.block_size_q)
    chunk_blocks = score_config.chunk_blocks
    grid_score = (
        q_tiles,
        batch * num_idx_heads,
        triton.cdiv(max_block, chunk_blocks),
    )
    flydsl_score = _flydsl_prefill_scorer(
        idx_q,
        index_kv_cache,
        index_kv_scale,
        score,
        block_table,
        cu_seqlens_q,
        seq_lens,
        prefix_lens,
        sm_scale,
        max_query_len,
    )
    if flydsl_score is not None:
        # aiter's FlyDSL scorer (ATOM_M3_INDEX_SCORE_FLYDSL_PREFILL): the same
        # scores bit for bit -- the same scaled WMMA for every dot -- with its
        # own data movement (tensor DMA pages, 16 B LDS operand reads).
        if score_plan is not None:
            # Only then: an aiter that makes no plans does not know the argument.
            flydsl_score = functools.partial(flydsl_score, plan=score_plan)
        flydsl_score(
            idx_q,
            index_kv_cache,
            index_kv_scale,
            score,
            block_table,
            cu_seqlens_q,
            seq_lens,
            prefix_lens,
            sm_scale,
            max_query_len,
            score_config.chunk_blocks,
        )
    else:
        _index_block_score_kernel[grid_score](
            idx_q,
            index_kv_cache,
            iks,
            score,
            block_table,
            cu_seqlens_q,
            seq_lens,
            prefix_lens,
            num_idx_heads,
            head_dim,
            sm_scale,
            chunk_blocks,
            idx_q.stride(0),
            idx_q.stride(1),
            idx_q.stride(2),
            index_kv_cache.stride(0),
            index_kv_cache.stride(1),
            index_kv_cache.stride(2),
            iks.stride(0),
            iks.stride(1),
            score.stride(0),
            score.stride(1),
            score.stride(2),
            block_table.stride(0),
            BLOCK_SIZE_Q=score_config.block_size_q,
            BLOCK_SIZE_K=SPARSE_BLOCK_SIZE,
            STORE_GROUP=score_config.store_group,
            PREFETCH_PAGES=score_config.prefetch_pages,
            POST_REDUCE_SCALE=score_config.post_reduce_scale,
            IS_FP4=is_fp4,
            num_warps=score_config.num_warps,
            num_stages=score_config.num_stages,
        )
    return score


def _triton_decode_score(
    idx_q,
    index_kv_cache,
    block_table,
    seq_lens,
    max_block,
    max_query_len,
    sm_scale,
    index_kv_scale=None,
):
    total_q, num_idx_heads, head_dim = idx_q.shape
    batch = seq_lens.shape[0]
    score = torch.empty(
        (num_idx_heads, total_q, max_block),
        dtype=torch.float32,
        device=idx_q.device,
    )
    num_score_chunks = _native_decode_score_chunks(batch, max_block)
    arch = get_gfx_runtime()
    is_fp4 = index_kv_scale is not None
    iks = index_kv_scale if is_fp4 else index_kv_cache
    if is_fp4:
        _check_fp4_index(index_kv_cache, index_kv_scale, head_dim)
    # gfx1250 FP4: the transposed scorer at every shape, its packed rows to the
    # scaled WMMA (`nvfp4_scaled_dot`) -- no decode in registers, so none of the
    # FP8 crossover's reasons apply -- the same read as the indexer-CP scorer.
    fp4_scaled = is_fp4 and arch == "gfx1250"
    if fp4_scaled or use_transposed_decode_score(arch, batch, max_block, max_query_len):
        score_kernel = _decode_index_score_transposed_kernel
        score_grid = (batch, num_score_chunks)
    else:
        # The tiled scorer puts the chunk on the fastest grid axis.
        score_kernel = _decode_index_score_tiled_kernel
        score_grid = (num_score_chunks, batch)
    score_kernel[score_grid](
        idx_q,
        index_kv_cache,
        iks,
        score,
        block_table,
        seq_lens,
        head_dim,
        sm_scale,
        triton.cdiv(max_block, num_score_chunks),
        idx_q.stride(0),
        idx_q.stride(1),
        idx_q.stride(2),
        index_kv_cache.stride(0),
        index_kv_cache.stride(1),
        index_kv_cache.stride(2),
        iks.stride(0),
        iks.stride(1),
        score.stride(0),
        score.stride(1),
        score.stride(2),
        block_table.stride(0),
        NUM_IDX_HEADS=num_idx_heads,
        MAX_Q=max_query_len,
        BLOCK_SIZE_K=SPARSE_BLOCK_SIZE,
        num_warps=(
            DECODE_SCORE_FP4_NUM_WARPS
            if fp4_scaled
            else decode_score_num_warps(arch, batch, max_block, max_query_len)
        ),
        IS_FP4=is_fp4,
        **({"FP4_SCALED_DOT": True} if fp4_scaled else {}),
        # FP4 at one stage: deeper pipelining only holds more tiles in
        # registers (MI455X b64 / 300K q1, one warp: 99.7 us at one stage, slower
        # at two; the even / odd decode built to 667 VGPRs at three).
        num_stages=(
            DECODE_SCORE_FP4_NUM_STAGES
            if is_fp4 and arch == "gfx1250"
            else DECODE_SCORE_NUM_STAGES
        ),
    )
    return score


def _check_uniform_decode(
    idx_q: torch.Tensor, num_kv_heads: int, max_query_len: int
) -> int:
    """The decode index preconditions; returns ``total_q``."""
    total_q, num_idx_heads, _ = idx_q.shape
    assert (
        num_idx_heads == num_kv_heads
    ), "M3 expects num_idx_heads == num_kv_heads (no topk index reduce)"
    assert total_q % max_query_len == 0, (
        f"total_q {total_q} not divisible by max_query_len {max_query_len}: the "
        "decode segment must be uniform, i.e. every request contributes exactly "
        "max_query_len rows, because the kernels recover a request as "
        "row // max_query_len. A ragged segment (spec decode where some request "
        "carries no draft tokens) has to be routed to the prefill path by the "
        "attention metadata builder."
    )
    return total_q


# aiter's four-GPU index scorer (split4) is opt-in: it is a collective and its
# fixed cost only pays on long contexts, which aiter cannot see under a graph.
# On a model of SPLIT4_LONG_TOKENS or more, split4 starts at 16 requests and its
# fused scorer + top-16 at 8 (MI355X TP4, 142K: B=16 -0.97 ms/step, ROCm/ATOM#4189).
SPLIT4_LONG_TOKENS = 128 * 1024
SPLIT4_LONG_MIN_REQS = 16
SPLIT4_TOPK_LONG_MIN_REQS = 8


@functools.cache
def _split4_kwargs(score_decode, long_model: bool = False) -> dict:
    """The split4 keywords ``score_decode`` takes (none in plugin mode or on an
    aiter without them)."""
    import inspect

    from atom.plugin.prepare import is_plugin_mode

    if is_plugin_mode():
        return {}
    try:
        params = inspect.signature(score_decode).parameters
    except (TypeError, ValueError):
        return {}
    if "split4" not in params:
        return {}
    if long_model and "split4_min_reqs" in params:
        return {"split4": True, "split4_min_reqs": SPLIT4_LONG_MIN_REQS}
    return {"split4": True}


@torch.no_grad()
def minimax_m3_index_score_decode(
    idx_q: torch.Tensor,  # [total_q, num_idx_heads, head_dim]
    index_kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    max_seq_len: int,
    num_kv_heads: int,
    sm_scale: float,
    max_query_len: int,
    index_scorer,
) -> torch.Tensor:
    """The FP4 decode scorer alone: the step's fp32 block scores ``[num_kv_heads, total_q,
    max_block]`` (a view of the scorer workspace; only each row's live blocks are written),
    for a consumer that selects the top-k itself (aiter ``sparse_pa_nvfp4_decode(index_score=)``).
    Same scorer call as :func:`minimax_m3_index_topk_decode`."""
    total_q = _check_uniform_decode(idx_q, num_kv_heads, max_query_len)
    views, _, score_decode = _fp4_index_ops(index_scorer)
    if index_scorer.work_map is None:
        raise ValueError(
            "the FP4 index decode needs the step's index_scorer "
            "(a work map and the score workspace)"
        )
    score_max_block = index_scorer.max_block
    if triton.cdiv(max_seq_len, SPARSE_BLOCK_SIZE) > score_max_block:
        raise ValueError(
            f"a context of {max_seq_len} tokens is wider than the {score_max_block} "
            "blocks the index scorer's work map was built at"
        )
    _require_packable(score_max_block)
    # fails if the step outgrows the workspace
    score_out = index_scorer.scores.logits(
        num_kv_heads * total_q, score_max_block
    ).view(num_kv_heads, total_q, score_max_block)
    k_data, k_scale = views(index_kv_cache)
    long_model = score_max_block * SPARSE_BLOCK_SIZE >= SPLIT4_LONG_TOKENS
    opt_in = _split4_kwargs(score_decode, long_model) if index_scorer.nvfp4 else {}
    return score_decode(
        idx_q,
        k_data,
        k_scale,
        block_table,
        seq_lens,
        max_query_len,
        num_kv_heads,
        sm_scale,
        score_max_block,
        work_map=index_scorer.work_map,
        out=score_out,
        **opt_in,
    )


# aiter's minimax_m3_index_split4_topk (ROCm/aiter#9258), called by keyword only
_SPLIT4_TOPK_KWARGS = frozenset(
    [
        "idx_q",
        "k_data",
        "k_scale",
        "block_table",
        "seq_lens",
        "S",
        "H",
        "sm_scale",
        "max_block",
        "topk_idx",
        "init_blocks",
        "local_blocks",
        "min_reqs",
    ]
)


@functools.cache
def _split4_topk_op():
    """aiter's fused four-GPU scorer + top-16, or None (plugin mode, older aiter)."""
    import inspect
    import logging

    from atom.plugin.prepare import is_plugin_mode

    if is_plugin_mode():
        return None
    op = getattr(flydsl_ops(), "minimax_m3_index_split4_topk", None)
    if op is None:
        return None
    try:
        missing = _SPLIT4_TOPK_KWARGS - set(inspect.signature(op).parameters)
    except (TypeError, ValueError):
        missing = _SPLIT4_TOPK_KWARGS
    if missing:
        # aiter has the entry but not the arguments ATOM passes: the B=8/16
        # gain is off, so say so once (the scorer path stays correct)
        logging.getLogger("atom").warning(
            "aiter's minimax_m3_index_split4_topk lacks %s; fused top-16 off",
            sorted(missing),
        )
        return None
    return op


def minimax_m3_index_split4_topk_decode(
    idx_q,
    index_kv_cache,
    block_table,
    seq_lens,
    max_seq_len,
    num_kv_heads,
    sm_scale,
    max_query_len,
    index_scorer,
    topk_idx,  # [1, >= total_q, 16] int32, written when taken
    init_blocks: int,
    local_blocks: int,
) -> bool:
    """Writes the step's top-16 ids (those ``sparse_pa_nvfp4_decode(index_score=)``
    would select) with aiter's fused four-GPU scorer + selector and returns True,
    or returns False and the caller scores as usual. A TP collective when taken."""
    max_block = getattr(index_scorer, "max_block", None)
    op = _split4_topk_op()
    if (
        op is None
        or num_kv_heads != 1
        or not getattr(index_scorer, "nvfp4", False)
        or not isinstance(max_block, int)
    ):
        return False
    _check_uniform_decode(idx_q, num_kv_heads, max_query_len)
    k_data, k_scale = nvfp4_page_views(index_kv_cache)
    long_model = max_block * SPARSE_BLOCK_SIZE >= SPLIT4_LONG_TOKENS
    return bool(
        op(
            idx_q=idx_q,
            k_data=k_data,
            k_scale=k_scale,
            block_table=block_table,
            seq_lens=seq_lens,
            S=max_query_len,
            H=num_kv_heads,
            sm_scale=sm_scale,
            max_block=max_block,
            topk_idx=topk_idx,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
            min_reqs=SPLIT4_TOPK_LONG_MIN_REQS if long_model else None,
        )
    )


def minimax_m3_index_topk_decode(
    idx_q: torch.Tensor,  # [total_q == batch*max_query_len, num_idx_heads, head_dim]
    index_kv_cache: torch.Tensor,  # [num_blocks, 128, head_dim]
    block_table: torch.Tensor,  # [batch, max_blocks]
    seq_lens: torch.Tensor,  # [batch] int32
    max_seq_len: int,
    topk: int,
    init_blocks: int,
    local_blocks: int,
    num_kv_heads: int,
    sm_scale: float,
    emit_sparse_block_table: bool = False,
    max_query_len: int = 1,  # query tokens per request (num_spec+1); 1 == plain decode
    block_page_stride: int = PAGES_PER_SPARSE_BLOCK,
    n_valid_column_per_row: torch.Tensor | None = None,
    pages_per_block: int = PAGES_PER_SPARSE_BLOCK,
    index_scorer=None,
    index_kv_scale: torch.Tensor | None = None,
    score_plan: DecodeScorePlan | None = None,
):
    """Decode index block-score + top-k, both split-K (cudagraph-safe).

    ``index_scorer`` (here with the step's work map), ``index_kv_scale`` and
    ``pages_per_block`` as in :func:`minimax_m3_index_topk`. The FP4 scorers take an e4m3 query (the NVFP4 one
    widens it to bf16); the record's ``max_block`` must not move between graph replays
    (the map's rows are its grid). ``score_plan`` (a :class:`DecodeScorePlan`)
    shares aiter's FlyDSL scorer plan between the forward's layers; the other
    paths ignore it.

    Returns topk_idx [num_kv_heads, total_q, topk] (0-indexed block ids, -1 pad).
    For spec-decode (``max_query_len = num_spec+1``) each of the ``max_query_len``
    query tokens of a request is an independent row with its own causal cutoff
    ``causal_len = seq_len - max_query_len + tok + 1``; ``max_query_len == 1`` is
    plain decode (one token per request).

    When ``emit_sparse_block_table`` is True the selector ALSO fuses the block-table
    compaction and returns ``(topk_idx, sparse_bt [total_q, topk * pages_per_block],
    sparse_ctx [total_q])`` for the decode attention kernel, saving a launch and a
    topk_idx HBM round-trip.

    ``block_page_stride`` is the distance in physical 16-pages between two
    consecutive logical 128-blocks in the KV cache. It defaults to
    ``PAGES_PER_SPARSE_BLOCK``, which is correct for a cache whose blocks are
    back to back; a caller that packs N planes into one block, so that the
    planes overlap and a block no longer fills its own stride, passes
    ``N * PAGES_PER_SPARSE_BLOCK``.
    ``n_valid_column_per_row`` is the batch's
    ``MiniMaxM3SparseMetadata.n_valid_column_per_row``, built once per forward by
    the attention metadata and handed to every sparse layer. It makes the aiter
    selector eligible -- the row width decides whether it is actually cheaper
    (`_aiter_selector_wins`); omitted, the Triton one runs, which derives the
    same bound in registers.
    """
    total_q = _check_uniform_decode(idx_q, num_kv_heads, max_query_len)
    num_idx_heads = num_kv_heads
    batch = seq_lens.shape[0]
    if batch * max_query_len > total_q:
        # Non-unified eager DP decode (a peer rank runs a prefill chunk larger than the
        # biggest token-graph bucket): seq_lens / block_table are padded to the group
        # running_bs while idx_q holds only this rank's rows. Launching on the padded
        # batch writes score / topk_idx rows past total_q.
        batch = total_q // max_query_len
        seq_lens = seq_lens[:batch]
        block_table = block_table[:batch]
        if (
            n_valid_column_per_row is not None
            and n_valid_column_per_row.shape[0] > total_q
        ):
            n_valid_column_per_row = n_valid_column_per_row[:total_q]
    max_block = triton.cdiv(max_seq_len, SPARSE_BLOCK_SIZE)
    _require_packable(max_block)
    topk_idx = torch.empty(
        (num_idx_heads, total_q, topk), dtype=torch.int32, device=idx_q.device
    )
    emit_out, emit_args = _alloc_emit(
        total_q,
        num_idx_heads,
        topk,
        block_table,
        emit_sparse_block_table,
        idx_q.device,
        pages_per_block,
    )

    flydsl_topk = (
        None
        if index_scorer is not None
        else _flydsl_decode_index_topk(
            idx_q, index_kv_cache, index_kv_scale, max_block, max_query_len, topk
        )
    )
    if flydsl_topk is not None:
        # aiter's FlyDSL indexer (ATOM_M3_DECODE_INDEX_TOPK_FLYDSL) on the
        # gfx1250 NVFP4 index: the selection, its order and the emitted table
        # are this file's selector's on the same scores.
        run, score = flydsl_topk
        emit_kw = {}
        if emit_out:
            emit_kw = {
                "sparse_bt": emit_out[0],
                "sparse_ctx": emit_out[1],
                "pages_per_block": pages_per_block,
                "block_page_stride": block_page_stride,
            }
        plan_kw = {}
        if score_plan is not None:
            # aiter's blocks: what the plane and a table row both hold
            records, write = score_plan.claim(
                seq_lens, block_table, min(score.shape[2], block_table.shape[1])
            )
            if records is not None:
                plan_kw = {"score_plan": records, "score_plan_write": write}
        run(
            idx_q,
            index_kv_cache,
            index_kv_scale,
            score,
            block_table,
            seq_lens,
            sm_scale,
            max_query_len,
            topk_idx,
            init_blocks,
            local_blocks,
            **emit_kw,
            **plan_kw,
        )
        return (topk_idx, *emit_out) if emit_out else topk_idx

    if index_scorer is not None:
        score = minimax_m3_index_score_decode(
            idx_q,
            index_kv_cache,
            block_table,
            seq_lens,
            max_seq_len,
            num_idx_heads,
            sm_scale,
            max_query_len,
            index_scorer,
        )
    else:
        score = _triton_decode_score(
            idx_q,
            index_kv_cache,
            block_table,
            seq_lens,
            max_block,
            max_query_len,
            sm_scale,
            index_kv_scale,
        )

    _launch_select(
        score,
        topk_idx,
        seq_lens,  # dense: both the starts and the prefix follow from these
        seq_lens,
        batch,
        topk,
        init_blocks,
        local_blocks,
        block_table,
        emit_args,
        num_idx_heads,
        rows_per_req=max_query_len,
        decode_max_q=max_query_len,
        block_size_k=_decode_topk_block_size_k(get_gfx_runtime(), max_block),
        num_warps=DECODE_TOPK_NUM_WARPS,
        emit=emit_sparse_block_table,
        block_page_stride=block_page_stride,
        n_valid_column_per_row=n_valid_column_per_row,
        pages_per_block=pages_per_block,
    )
    return (topk_idx, *emit_out) if emit_out else topk_idx
