# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton kernels for MiniMax M3 lightning-indexer block scoring + top-k.

Index queries score each 128-token block of index keys (max over the block),
then the top-k blocks (plus forced init/local blocks) are selected per query
token. The KV page size is forced to equal the sparse block size (128), so one
sparse block maps to exactly one page.

The two phases score differently -- prefill over whole query tiles, decode over
one request's rows at a time -- and then share a selector.

Index-K cache layout: ``(num_blocks, 128, idx_head_dim)``. The indexer is MQA:
index_q carries num_idx_heads heads, index_k one, shared by all of them.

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
from aiter.jit.utils.chip_info import get_gfx

from atom.model_ops.minimax_m3.nvfp4_kernels.nvfp4 import (
    NVFP4_SCALED_DOT,
    nvfp4_load_even_odd,
    nvfp4_load_packed,
    nvfp4_query_e4m3,
    nvfp4_scaled_dot,
    nvfp4_split_query,
)
from atom.utils import envs

try:
    # aiter's chunk-narrowing per-row selector: same forced-block pins and tie
    # direction as the Triton one below, same selection on every shape tried.
    # It narrows in one pass where Triton folds tl.topk over
    # ceil(max_block / BLOCK_SIZE_K) tiles, so it pulls ahead as the row widens
    # -- 7us against 36us at a 1M context. `_aiter_selector_wins` says where.
    from aiter.ops.flydsl.topk_per_row_small_k import (
        topk_per_row_small_k,
        topk_per_row_small_k_supported,
    )
except ImportError:  # pragma: no cover - aiter is optional at import time
    topk_per_row_small_k = None
    topk_per_row_small_k_supported = None

try:
    # aiter's FlyDSL prefill block scorer over the FP4 index cache: the same
    # scaled WMMA for every dot, so the same scores bit for bit.
    from aiter.ops.flydsl.index_score_prefill import (
        index_score_prefill_nvfp4,
        index_score_prefill_nvfp4_supported,
    )
except ImportError:  # pragma: no cover - aiter is optional at import time
    index_score_prefill_nvfp4 = None
    index_score_prefill_nvfp4_supported = None

# One sparse block == one KV page.
SPARSE_BLOCK_SIZE = 128
# Query rows one prefill score program owns.
#
# Before the block axis was split, this and the grid were the same knob, so it
# had to be chosen per shape -- narrow wherever a wide one would drop the grid
# below a CTA per compute unit, which on an fp8 cache was everywhere. Chunks
# supply the parallelism now, so a flat tile is free to be the widest one that
# still amortizes: 128 was best or within noise on all 20 measured
# (dtype x heads x shape) points, while the old occupancy rule gives away 12x
# more than it does and no other flat tile comes close (64 gives away 25x, 256
# gives away 9x).
SCORE_BLOCK_SIZE_Q = 128
# Workgroups per compute unit the block-axis split aims for (_score_chunk_blocks).
SCORE_CHUNK_CTAS_PER_CU = 8
# Stages, both score kernels. 2 -- triton's default -- was the worst of 1/2/3
# nearly everywhere. Between 1 and 3, 3 wins on fp8 and ties on bf16; 1 wins the
# short-context rows, which is not where a step spends its time.
SCORE_NUM_STAGES = 3
DECODE_SCORE_NUM_STAGES = 3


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


@functools.cache
def _prefill_score_launch_config(dtype: torch.dtype) -> tuple[int, int]:
    """Return (warps, stages) without changing the tuned gfx950 path."""
    if get_gfx() != "gfx1250":
        return 4, SCORE_NUM_STAGES

    # For FP8 on wave32, a single pipeline stage cuts LDS/register pressure
    # enough that four warps outperform eight on long-context prefill. Keep
    # the BF16 configuration separate: it does not have the same tradeoff.
    fp8_dtypes = (
        getattr(torch, "float8_e4m3fn", None),
        getattr(torch, "float8_e4m3fnuz", None),
        getattr(torch, "float8_e5m2", None),
        getattr(torch, "float8_e5m2fnuz", None),
    )
    if dtype in fp8_dtypes:
        return 4, 1
    if dtype == torch.uint8:
        # The FP4 index payload, read through the scaled WMMA
        # (nvfp4_scaled_dot): one stage, deeper pipelining only holds more
        # tiles in registers.
        return 8, 1
    return 8, SCORE_NUM_STAGES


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
    pages_per_block: tl.constexpr,  # 16-pages per sparse block (8)
    block_page_stride: tl.constexpr,  # 16-pages between logical blocks (>= pages_per_block)
    NUM_KV_HEADS: tl.constexpr,
    BLOCK_SIZE_T: tl.constexpr,
):
    off_t = tl.arange(0, BLOCK_SIZE_T)
    # Tail block: the 128-block holding this token's last causal key. It is the
    # only selected block that can be partial, so it has to land last -- ctx
    # counts the leading full blocks and then however much of it is real.
    self_blk = (causal_len - 1) // block_size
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
    # block_page_stride (16) > pages_per_block (8): consecutive logical blocks sit
    # 16 physical pages apart because the K and V planes overlap half a block.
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
    launch that a captured replay does not pay at all. Only the first half is
    why `_AITER_MIN_WIDTH_WITH_EMIT` asks for a wider row than the bare
    selection does.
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
        # gfx1250: the packed rows go to the scaled WMMA against the query in
        # E4M3 (the FP8 cache's prefill rounds its query the same way).
        q_e = nvfp4_query_e4m3(q)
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
    for blk in tl.range(blk_lo, blk_hi):
        i = blk * BLOCK_SIZE_K
        page = tl.load(bt_row + blk).to(tl.int64)
        pos = i + off_k
        # index-K for this page: [BLOCK_SIZE_D, BLOCK_SIZE_K] (transposed)
        # we don't need masked load for K, because KV cache ensures
        # allocation is multiple of BLOCK_SIZE_K.
        # for tokens beyond seqlen, they will be masked in qk later.
        if IS_FP4 and NVFP4_SCALED_DOT:
            payload, kscale = nvfp4_load_packed(
                ik_cache_ptr,
                iks_ptr,
                page * stride_ik_blk,
                page * stride_iks_blk,
                off_k,
                head_dim,
            )
            qk = nvfp4_scaled_dot(q_e, None, None, payload, kscale) * sm_scale_log2e
        elif IS_FP4:
            k_e, k_o = nvfp4_load_even_odd(
                ik_cache_ptr,
                iks_ptr,
                page * stride_ik_blk + off_k * stride_ik_pos,
                page * stride_iks_blk + off_k * stride_iks_pos,
                off_k >= 0,
                head_dim,
            )
            qk = (
                tl.dot(q_e, tl.trans(k_e), out_dtype=tl.float32)
                + tl.dot(q_o, tl.trans(k_o), out_dtype=tl.float32)
            ) * sm_scale_log2e
        else:
            k = tl.load(
                ik_cache_ptr
                + page * stride_ik_blk
                + off_k[None, :] * stride_ik_pos
                + off_d[:, None] * stride_ik_d,
            )
            if k.dtype.is_fp8():
                qk = tl.dot(q.to(k.dtype), k, out_dtype=tl.float32) * sm_scale_log2e
            else:
                qk = tl.dot(q, k, out_dtype=tl.float32) * sm_scale_log2e
        # apply causal mask as needed
        if q_start < i + BLOCK_SIZE_K:
            qk = tl.where(off_q[:, None] >= pos[None, :], qk, float("-inf"))
        # one sparse block per K-tile -> max over the 128 positions
        score = tl.max(qk, axis=1)  # [BLOCK_SIZE_Q]
        s_ptrs = (
            score_ptr
            + pid_h * stride_s_h
            + (seq_start + pid_q * BLOCK_SIZE_Q + tl.arange(0, BLOCK_SIZE_Q))
            * stride_s_n
            + blk * stride_s_k
        )
        q_store_mask = (pid_q * BLOCK_SIZE_Q + tl.arange(0, BLOCK_SIZE_Q)) < q_len
        tl.store(s_ptrs, score, mask=q_store_mask)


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
    key = (1 << 48) | (ordered.to(tl.int64) << 16) | index.to(tl.int64)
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
# Decode cannot derive it, because it is captured: the wrapper's Python runs
# once, at capture, and capture is handed max_seqlen_k = max_model_len so the
# grid covers every replay. A derived width would therefore be the
# longest-context one on every replay -- (1024, 8) here, which is 1.4-1.7x off
# the per-shape best at 64 blocks. So decode takes a constant, chosen by total
# regret over the deployed shapes. That regret is real and mostly irreducible:
# the per-shape optima span (64, 1) to (1024, 8), and the best single pair,
# (256, 4), is only 0.6% better than this one over 16 shapes.
#
# Neither phase may autotune, and not for the usual reason: triton's key here
# would be BLOCK_SIZE_T == next_pow2(topk) == 16, a constant, so the first shape
# a process sees would fix the width for every later one. That lottery is not
# academic -- the widths differ by more than 4x across these shapes.
#
# Warps go opposite ways for the same reason the widths do. Prefill runs one
# program per query token (16k CTAs), so one warp per row is plenty and more
# only adds cross-lane work: 1 won all 28 cells of the sweep. Decode's selector
# grid is 50-200 CTAs, far too few to fill the machine on their own, so it wants
# the warps instead.
PREFILL_TOPK_MIN_BLOCK_SIZE_K = 128
PREFILL_TOPK_MAX_BLOCK_SIZE_K = 1024
PREFILL_TOPK_NUM_WARPS = 1
DECODE_TOPK_BLOCK_SIZE_K = 512
DECODE_TOPK_NUM_WARPS = 8


@functools.cache
def _compute_units(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _score_chunk_blocks(max_block: int, q_tiles: int, batch: int, heads: int, device):
    """128-blocks one prefill score program owns.

    The query tile decides how many rows share a loaded page; this decides how
    many programs there are. Keeping them separate is the point -- without it
    the only way to raise the grid is to shrink the tile, which is the same
    thing as reading every page more times.

    Derived from max_block, which is a launch-time bound, so a cuda graph
    replays the grid it captured. Chunks are sized rather than counted so that
    chunk z is the same pages for every query tile that reaches it.
    """
    index = device.index if device.index is not None else torch.cuda.current_device()
    want = _compute_units(index) * SCORE_CHUNK_CTAS_PER_CU
    chunks = max(1, want // max(1, q_tiles * batch * heads))
    chunks = min(1 << (chunks.bit_length() - 1), max(1, max_block))
    return triton.cdiv(max_block, chunks)


def _decode_score_chunks(batch: int, max_block: int) -> int:
    """Chunks one decode score row is split across.

    A count, not a size: the grid is (chunk, request), so this IS the first
    grid dim and it must stay shape-constant for a cuda graph to replay it.
    Enough chunks that a long context is not serialized inside a handful of
    CTAs, floored so no chunk shrinks to a single block -- DECODE_SCORE_MIN_BLOCKS
    is what bounds the split, and TARGET_GRID still caps the largest batches.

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
    # Floor the blocks one chunk walks. The query tile is loaded once outside
    # the block loop, so at one block per chunk that fixed cost is the whole
    # cost -- every measured regression was a chunk down to a single block.
    chunks = min(chunks, max(1, triton.cdiv(max_block, DECODE_SCORE_MIN_BLOCKS)))
    return triton.cdiv(max_block, triton.cdiv(max_block, chunks))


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
            f"{max_block}; widen the tie-break field"
        )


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


# Row widths (in 128-blocks) from which aiter's selector is the cheaper way to
# serve the call; under them the fused Triton kernel is, being one launch that
# also emits. Device us, MI355X, topk=16, rows 1..512, rocprofv3-attributed
# (`/app/logs_claude/m3_emit_gate_device*.log`), as triton/aiter:
#
#     width        64     512    1024    2048    8192
#     emit=True   0.6x    0.7x    1.0x    1.4x    3.7x
#     emit=False  0.8x    ~1.0x   1.25x   2.0x    4.8x
#
# Width decides, not rows: at fixed width the ratio moves <0.2x across 1..512
# rows. Emission raises the bar because it costs a second kernel there, 26us
# against the ~4us the fusion charges for the same work.
_AITER_MIN_WIDTH = 1024
_AITER_MIN_WIDTH_WITH_EMIT = 2048


def _aiter_selector_wins(width, emit):
    return width >= (_AITER_MIN_WIDTH_WITH_EMIT if emit else _AITER_MIN_WIDTH)


# aiter's support predicate answers from shape, dtype and arch alone, but costs
# 11.4us of Python to ask -- against 7-10us of device time for the selection
# itself, on a path that runs once per sparse layer. Memoized on what it reads.
_AITER_SERVES: dict[tuple, bool] = {}


def _select_with_aiter(
    score, topk_idx, n_valid_column_per_row, topk, init_blocks, local_blocks
):
    """Run the selection through aiter, or return False if it cannot serve.

    Declines rather than raises: k past the wave width, or a survivor buffer
    past the LDS budget, are shapes the Triton selector still handles. `score`
    and `topk_idx` are contiguous, so the flattening is a view.
    """
    if topk_per_row_small_k is None:
        return False
    heads, total_q, max_block = score.shape
    rows = heads * total_q
    flat_score = score.view(rows, max_block)
    flat_idx = topk_idx.view(rows, topk)
    # The bounds length is in the key, not assumed equal to `rows`: a caller
    # whose decode tokens are not `max_query_len` per request hands a shorter
    # one, and that has to keep declining rather than hit a cached yes.
    key = (rows, max_block, topk, n_valid_column_per_row.shape[0], score.device)
    served = _AITER_SERVES.get(key)
    if served is None:
        served = _AITER_SERVES[key] = topk_per_row_small_k_supported(
            flat_score, n_valid_column_per_row, flat_idx, topk
        )
    if not served:
        return False
    topk_per_row_small_k(
        flat_score, n_valid_column_per_row, flat_idx, topk, init_blocks, local_blocks
    )
    return True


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
):
    """The one selection pass, launched the same way by both phases.

    Five things differ between them, and they are all one decision: prefill's
    rows are ragged so it hands (query starts, keys behind each request) and
    picks its tile from the shape, decode's are dense so both index arrays
    collapse to seq_lens and the tile and warp count have to be constants.
    """
    sbt, sctx, bt_stride0, sbt_stride0 = emit_args
    # Bounds published and the row wide enough to pay for aiter; the selection
    # runs inside the check, which returns False on a shape aiter declines.
    # Without bounds the Triton kernel serves, holding the bound in registers --
    # deriving a private copy here is the per-layer rebuild that
    # `MiniMaxM3SparseMetadata.n_valid_column_per_row` exists to avoid.
    take_aiter = n_valid_column_per_row is not None and _aiter_selector_wins(
        score.shape[2], emit
    )
    if take_aiter and _select_with_aiter(
        score, topk_idx, n_valid_column_per_row, topk, init_blocks, local_blocks
    ):
        if emit:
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
                # Not PAGES_PER_SPARSE_BLOCK: a caller whose cache packs
                # several planes into one block has a stride wider than the
                # pages a block fills. Hard-coding the two to the same constant
                # would emit a block table off by that difference per logical
                # block on this path only -- the fused path below already
                # takes the caller's value.
                block_page_stride=block_page_stride,
                # The compaction alone is a `topk x pages_per_block` tile --
                # 16x8 here -- so a wave is already more lanes than it has
                # work, and the helper's cumsum stops crossing warps. The
                # fused kernel reaches the same number from the other side
                # (`PREFILL_TOPK_NUM_WARPS`); `DECODE_TOPK_NUM_WARPS` is 8 for
                # the scoring this one does not do. Measured prefill device
                # time 8.03us -> 4.66us, decode 2.63 -> 2.50, same bytes out.
                num_warps=1,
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
# long row is a serial chain whatever the batch. Here one program a (group, row)
# keeps its group's top-BLOCK_SIZE_T keys and a second launch merges the groups
# a row reaches and emits, so the chain is one group plus one merge at any
# length. A group past a row's valid blocks returns without writing and the
# merge masks it by the same bound, so the workspace is never cleared. Same
# keys, same tl.topk, same emit: bit-identical to the packed selector.
#
# It is the long-context, low-concurrency selector: its two launches and
# (groups x rows) grid are a ~5us floor and grow with the rows. MI455X, 1M
# launch bound, verify of 8, NVFP4 page table, us (packed -> split):
#
#     tokens a request   batch 1        batch 4        batch 8        batch 24
#     60K  (1 tile)      2.9 -> 5.1     3.0 -> 5.6     3.1 -> 6.0     3.2 -> 9.8
#     167K (3 tiles)     6.0 -> 5.2     6.2 -> 5.6     6.3 -> 6.3     6.4 -> 10.1
#     510K (8 tiles)     13.9 -> 5.3    14.0 -> 5.8    14.3 -> 6.5    14.6 -> 10.6
#     1M   (16 tiles)    26.4 -> 5.4    26.8 -> 5.8    27.1 -> 6.6    27.7 -> 10.9
#
# A captured graph cannot see the context, only its launch bound, so the gate
# is the row count and that bound: up to DECODE_SPLIT_TOPK_MAX_ROWS rows on a
# deployment whose bound is past DECODE_SPLIT_TOPK_MIN_TILES packed tiles
# (max_model_len over 262K at the 512 tile). There a short request pays ~2us a
# layer and a long one saves 8-21us.
# ---------------------------------------------------------------------------
DECODE_SPLIT_TOPK_GROUP = 512
DECODE_SPLIT_TOPK_NUM_WARPS = 4
DECODE_SPLIT_TOPK_MAX_ROWS = 32
DECODE_SPLIT_TOPK_MIN_TILES = 4


def _split_decode_selector_wins(*, rows: int, width: int, tile: int, decode_max_q: int):
    """Decode only, few rows, and a launch bound the packed selector would chain
    many tiles over. Pure function of launch-time bounds: a cuda graph replays it."""
    return (
        decode_max_q > 0
        and 0 < rows <= DECODE_SPLIT_TOPK_MAX_ROWS
        and width > DECODE_SPLIT_TOPK_MIN_TILES * tile
    )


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


def _prefill_topk_block_size_k(max_block: int) -> int:
    """Widest tile the row can use, so the merge chain is as short as it gets."""
    return min(
        PREFILL_TOPK_MAX_BLOCK_SIZE_K,
        max(PREFILL_TOPK_MIN_BLOCK_SIZE_K, triton.next_power_of_2(max(1, max_block))),
    )


# Ints that follow the batch or the context: none keys a compile.
@triton.jit(
    do_not_specialize=[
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
    chunk_blocks,  # blocks a list of BLOCK_SIZE_T keys covers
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
    """A row's top-k of its lists of `_pack_score_key` keys (aiter's fused
    prefill scorer + top-16 writes one list a chunk it reaches), and the emit.
    The lists are read MERGE_TILE keys at a time, each tile's top-k joining the
    running one: the keys are unique past the zero padding, so the result is
    the one top-k of the whole row, in the same order."""
    pid_q = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_h = tl.program_id(2)
    seq_start = tl.load(row_starts + pid_b)
    block_num = tl.load(row_starts + pid_b + 1) - seq_start
    if pid_q >= block_num:
        return
    prefix_len = tl.load(row_prefix + pid_b)
    valid_blocks = (prefix_len + pid_q + SPARSE_BLOCK) // SPARSE_BLOCK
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
    chunk_blocks,
):
    """Each row's top-k of its lists ``[heads, total_q, lists * 16]`` (a list
    covers ``chunk_blocks`` blocks; only those a row reaches are read), and the
    emission."""
    num_idx_heads = partial_keys.shape[0]
    batch = row_starts.shape[0] - 1
    sparse_bt, sparse_ctx, stride_bt_b, stride_sbt_n = emit_args
    _prefill_merge_topk_kernel[(rows_per_req, batch, num_idx_heads)](
        partial_keys,
        topk_idx,
        row_starts,
        row_prefix,
        topk,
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


@triton.heuristics({"BLOCK_SIZE_T": lambda args: triton.next_power_of_2(args["topk"])})
@triton.jit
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
    pages_per_block: tl.constexpr,  # 16-pages per sparse block (8)
    block_page_stride: tl.constexpr,  # 16-pages between logical blocks (>= pages_per_block)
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

    # valid_blocks >= 1 always, so the first tile is unconditional and the loop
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
        # gfx1250: the packed rows to the scaled WMMA, the query ([N, D]) in two
        # E4M3 terms; the score transposed back.
        q_hi, q_lo, q_lo_scale = nvfp4_split_query(tl.trans(q))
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
            # FP4 is gated on head_dim == BLOCK_SIZE_D == 128 (no d mask needed).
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


# ---------------------------------------------------------------------------
# Python wrappers
# ---------------------------------------------------------------------------
# Shortest prefill the FlyDSL scorer takes: below it (e.g. 300 rows) it runs
# 2-4 us slower than the Triton kernel.
FLYDSL_PREFILL_SCORE_MIN_ROWS = 2048


def _flydsl_prefill_scorer(
    idx_q, index_kv_cache, index_kv_scale, score, meta, sm_scale, max_query_len
):
    """aiter's FlyDSL prefill scorer when it serves the call (FP4 index cache, a
    prefill of at least ``FLYDSL_PREFILL_SCORE_MIN_ROWS`` rows, aiter's own
    predicate on the scorer's first nine arguments: gfx1250 and the shapes it
    supports), else None."""
    if (
        index_kv_scale is None
        or index_score_prefill_nvfp4 is None
        or max_query_len < FLYDSL_PREFILL_SCORE_MIN_ROWS
        or not index_score_prefill_nvfp4_supported(
            idx_q, index_kv_cache, index_kv_scale, score, *meta, sm_scale
        )
    ):
        return None
    return index_score_prefill_nvfp4


def _flydsl_prefill_topk(
    idx_q,
    index_kv_cache,
    index_kv_scale,
    meta,
    sm_scale,
    max_query_len,
    topk,
    max_block,
    emit,
):
    """(aiter's fused prefill scorer + top-16, its chunk) when
    ``ATOM_M3_INDEX_TOPK_FLYDSL_PREFILL`` is on, the call emits (the merge
    always does), aiter serves it (gfx1250, the FP4 index cache, top-16) and
    prefers it to the scorer + selector for this shape, else None. Imported
    directly: the flag needs an aiter with the op."""
    if index_kv_scale is None or not emit or not envs.ATOM_M3_INDEX_TOPK_FLYDSL_PREFILL:
        return None
    from aiter.ops.flydsl.index_score_prefill import (
        index_topk_prefill_chunk_blocks,
        index_topk_prefill_nvfp4,
        index_topk_prefill_nvfp4_preferred,
        index_topk_prefill_nvfp4_supported,
    )

    if not index_topk_prefill_nvfp4_supported(
        idx_q, index_kv_cache, index_kv_scale, *meta, sm_scale, topk, max_block
    ) or not index_topk_prefill_nvfp4_preferred(idx_q, max_block):
        return None
    batch = meta[1].shape[0] - 1
    # aiter's default for this grid, which the merge needs to know.
    chunk = index_topk_prefill_chunk_blocks(idx_q, max_query_len, batch, max_block)
    return index_topk_prefill_nvfp4, chunk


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
    index_kv_scale: torch.Tensor | None = None,
    emit_pages_per_block: int = PAGES_PER_SPARSE_BLOCK,
):
    """Index block-score + top-k selection. block_size_q == 1 (per-token).

    With ``index_kv_scale`` (``--index-cache-dtype fp4``) ``index_kv_cache`` is the
    FP4 payload ``[num_blocks, 128, head_dim // 2]`` uint8 and ``index_kv_scale``
    its E4M3 block scales ``[num_blocks, 128, head_dim // 16]`` (see index_fp4).

    Returns topk_idx [num_kv_heads, total_q, topk] of 0-indexed block ids
    (right-padded with -1). M3 has num_idx_heads == num_kv_heads, so the
    per-index-head top-k maps 1:1 to kv heads (no index-head reduction needed).

    When ``emit_sparse_block_table`` is True the topk kernel ALSO fuses the
    per-query-token page-16 SHUFFLE block-table
    compaction and returns ``(topk_idx, sparse_bt [total_q, topk*8], sparse_ctx
    [total_q])`` ready for the ASM prefill kernel -- saving a separate build
    launch + topk_idx HBM round-trip.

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
    ``emit_pages_per_block`` (with ``block_page_stride``) =
    ``NVFP4_PAGES_PER_BLOCK`` emits the NVFP4 pool's page-128 table
    ``[total_q * num_kv_heads, topk]`` instead, the one
    ``sparse_attn_nvfp4.nvfp4_page_table`` builds. Rows past
    ``cu_seqlens_q[-1]`` are not written, as for the page-16 table.
    """
    total_q, num_idx_heads, head_dim = idx_q.shape
    assert (
        num_idx_heads == num_kv_heads
    ), "M3 expects num_idx_heads == num_kv_heads (no topk index reduce)"
    batch = cu_seqlens_q.shape[0] - 1
    max_block = triton.cdiv(max_seq_len, SPARSE_BLOCK_SIZE)
    _require_packable(max_block)

    fused = _flydsl_prefill_topk(
        idx_q,
        index_kv_cache,
        index_kv_scale,
        (block_table, cu_seqlens_q, seq_lens, prefix_lens),
        sm_scale,
        max_query_len,
        topk,
        max_block,
        emit_sparse_block_table,
    )
    if fused is not None:
        # aiter's fused scorer + top-16 (ATOM_M3_INDEX_TOPK_FLYDSL_PREFILL): the
        # scores never reach memory. Each workgroup hands on a row's 16 best
        # blocks of its chunk as `_pack_score_key` keys, and the merge picks the
        # row's 16 and emits: the selector's keys, top-k and emission.
        index_topk, chunk_blocks = fused
        keys = index_topk(
            idx_q,
            index_kv_cache,
            index_kv_scale,
            block_table,
            cu_seqlens_q,
            seq_lens,
            prefix_lens,
            sm_scale,
            max_query_len,
            max_block,
            init_blocks,
            local_blocks,
            chunk_blocks=chunk_blocks,
        )
        topk_idx = torch.empty(
            (num_idx_heads, total_q, topk), dtype=torch.int32, device=idx_q.device
        )
        emit_out, emit_args = _alloc_emit(
            total_q,
            num_idx_heads,
            topk,
            block_table,
            True,
            idx_q.device,
            emit_pages_per_block,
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
            emit_pages_per_block,
            chunk_blocks,
        )
        return (topk_idx, *emit_out)

    score = torch.empty(
        (num_idx_heads, total_q, max_block),
        dtype=torch.float32,
        device=idx_q.device,
    )
    q_tiles = triton.cdiv(max_query_len, SCORE_BLOCK_SIZE_Q)
    chunk_blocks = _score_chunk_blocks(
        max_block, q_tiles, batch, num_idx_heads, idx_q.device
    )
    grid_score = (
        q_tiles,
        batch * num_idx_heads,
        triton.cdiv(max_block, chunk_blocks),
    )
    score_num_warps, score_num_stages = _prefill_score_launch_config(
        index_kv_cache.dtype
    )
    is_fp4 = index_kv_scale is not None
    iks = index_kv_scale if is_fp4 else index_kv_cache
    if is_fp4:
        _check_fp4_index(index_kv_cache, index_kv_scale, head_dim)
    flydsl_score = _flydsl_prefill_scorer(
        idx_q,
        index_kv_cache,
        index_kv_scale,
        score,
        (block_table, cu_seqlens_q, seq_lens, prefix_lens),
        sm_scale,
        max_query_len,
    )
    if flydsl_score is not None:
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
            chunk_blocks,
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
            BLOCK_SIZE_Q=SCORE_BLOCK_SIZE_Q,
            BLOCK_SIZE_K=SPARSE_BLOCK_SIZE,
            IS_FP4=is_fp4,
            num_warps=score_num_warps,
            num_stages=score_num_stages,
        )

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
        emit_pages_per_block,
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
        block_size_k=_prefill_topk_block_size_k(max_block),
        num_warps=PREFILL_TOPK_NUM_WARPS,
        emit=emit_sparse_block_table,
        block_page_stride=block_page_stride,
        n_valid_column_per_row=n_valid_column_per_row,
        pages_per_block=emit_pages_per_block,
    )
    return (topk_idx, *emit_out) if emit_out else topk_idx


@torch.no_grad()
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
    index_kv_scale: torch.Tensor | None = None,
    emit_pages_per_block: int = PAGES_PER_SPARSE_BLOCK,
):
    """Decode index block-score + top-k, both split-K (cudagraph-safe).

    ``index_kv_scale``: FP4 index cache, as in :func:`minimax_m3_index_topk`.

    Returns topk_idx [num_kv_heads, total_q, topk] (0-indexed block ids, -1 pad).
    For spec-decode (``max_query_len = num_spec+1``) each of the ``max_query_len``
    query tokens of a request is an independent row with its own causal cutoff
    ``causal_len = seq_len - max_query_len + tok + 1``; ``max_query_len == 1`` is
    plain decode (one token per request).

    When ``emit_sparse_block_table`` is True the selector ALSO fuses the page-16
    SHUFFLE block-table compaction and returns ``(topk_idx, sparse_bt [total_q,
    topk*8], sparse_ctx [total_q])`` ready for the ASM/gluon decode kernel --
    saving a separate build launch + topk_idx HBM round-trip.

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
    ``emit_pages_per_block``: as in :func:`minimax_m3_index_topk`; rows past
    ``len(seq_lens) * max_query_len`` are not written.
    """
    total_q, num_idx_heads, head_dim = idx_q.shape
    assert (
        num_idx_heads == num_kv_heads
    ), "M3 expects num_idx_heads == num_kv_heads (no topk index reduce)"
    assert total_q % max_query_len == 0, (
        f"total_q {total_q} not divisible by max_query_len {max_query_len}: the "
        "decode segment must be uniform, i.e. every request contributes exactly "
        "max_query_len rows, because the kernels below recover a request as "
        "row // max_query_len. A ragged segment (spec decode where some request "
        "carries no draft tokens) has to be routed to the prefill path by the "
        "attention metadata builder."
    )
    batch = seq_lens.shape[0]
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
        emit_pages_per_block,
    )

    score = torch.empty(
        (num_idx_heads, total_q, max_block),
        dtype=torch.float32,
        device=idx_q.device,
    )
    num_score_chunks = _decode_score_chunks(batch, max_block)
    is_fp4 = index_kv_scale is not None
    iks = index_kv_scale if is_fp4 else index_kv_cache
    if is_fp4:
        _check_fp4_index(index_kv_cache, index_kv_scale, head_dim)
    _decode_index_score_tiled_kernel[(num_score_chunks, batch)](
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
        IS_FP4=is_fp4,
        # FP4 on gfx1250 at one stage: deeper pipelining only holds more tiles
        # in registers.
        num_stages=(
            1 if is_fp4 and get_gfx() == "gfx1250" else DECODE_SCORE_NUM_STAGES
        ),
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
        block_size_k=DECODE_TOPK_BLOCK_SIZE_K,
        num_warps=DECODE_TOPK_NUM_WARPS,
        emit=emit_sparse_block_table,
        block_page_stride=block_page_stride,
        n_valid_column_per_row=n_valid_column_per_row,
        pages_per_block=emit_pages_per_block,
    )
    return (topk_idx, *emit_out) if emit_out else topk_idx
