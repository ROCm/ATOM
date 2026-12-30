# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton kernels for MiniMax M3 block-sparse GQA attention.

Main heads attend only to blocks selected by the lightning indexer. The sparse
block size is 128, matching the KV page length, so each selected block maps to
one page in the ``(num_blocks, 2, 128, num_kv_heads, head_dim)`` cache layout.

Only the MiniMax M3 paths are implemented: base-2 softmax, no attention sink,
and split-K decode with a separate merge step.
"""

import functools
from dataclasses import dataclass, replace
from typing import NamedTuple

import aiter
import torch

# Adapted for ATOM: the vLLM original took these from `vllm.triton_utils`,
# which couples to vLLM internals. ATOM imports triton directly everywhere else.
import triton
import triton.language as tl
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.attention import pa_fwd_asm_supports_arch
from aiter.ops.triton.gluon.pa_decode_gluon import pa_decode_gluon_supports_arch

from atom.model_ops.minimax_m3.geometry import SPARSE_BLOCK_SIZE
from atom.model_ops.minimax_m3.index_buffers import IndexScoreBuffers
from atom.model_ops.minimax_m3.index_shards import IndexGatherPlan
from atom.model_ops.minimax_m3.index_topk import (
    build_n_valid_column_per_row,
    flydsl_ops,
)
from atom.model_ops.minimax_m3.sparse_attn_nvfp4 import prefill_row_positions
from atom.utils import envs
from atom.utils.forward_context import get_forward_context

# Page-16 SHUFFLE layout for the AITER paged-attention path. The KV
# cache is allocated with physical page size 16 (the ASM kernel page), and each
# logical sparse block (128 tokens) spans PAGES_PER_SPARSE_BLOCK contiguous
# physical 16-pages. Used by the fused SHUFFLE KV-insert and the sparse
# block-table builders.
ASM_PAGE_SIZE = 16
PAGES_PER_SPARSE_BLOCK = SPARSE_BLOCK_SIZE // ASM_PAGE_SIZE  # 8


def to_page16_shuffle(k_cache, v_cache, k_scale, v_scale):
    """Reinterpret the standard page-128 SHUFFLE KV/scale views as page-16
    SHUFFLE for the MiniMax-M3 paged kernels. Zero-copy (128 == 8*16):

        K:     [N, nkv, hd//x, 128, x] -> [N*8, nkv, hd//x, 16, x]
        V:     [N, nkv, 128//x, hd, x] -> [N*8, nkv, 16//x, hd, x]
        scale: [N, nkv, 128]           -> [N*8, nkv, 16]   (fp8 only)

    Scales are re-viewed only when present (fp8); bf16 passes them through
    (None).
    """
    n_blocks, nkv = k_cache.shape[0], k_cache.shape[1]
    x = k_cache.shape[-1]
    head_dim = k_cache.shape[2] * x
    num_phys16 = n_blocks * PAGES_PER_SPARSE_BLOCK

    k16 = k_cache.view(num_phys16, nkv, head_dim // x, ASM_PAGE_SIZE, x)
    v16 = v_cache.view(num_phys16, nkv, ASM_PAGE_SIZE // x, head_dim, x)
    if k_scale is not None and v_scale is not None:
        k_scale = k_scale.view(num_phys16, nkv, ASM_PAGE_SIZE)
        v_scale = v_scale.view(num_phys16, nkv, ASM_PAGE_SIZE)
    return k16, v16, k_scale, v_scale


@dataclass
class MiniMaxM3SparsePrefillMetadata:
    qo_indptr: torch.Tensor
    cu_seqlens_q: torch.Tensor
    seq_lens: torch.Tensor
    context_lens: torch.Tensor
    block_table: torch.Tensor
    max_query_len: int
    max_seq_len: int
    nvfp4_row_info: tuple[torch.Tensor, torch.Tensor] | None = None
    """``(row_req_id, row_kv_lens)`` of every prefill row, int32: what the NVFP4 sparse
    PA takes per row. Built once with the step's metadata and read by every sparse layer;
    None unless the KV cache is NVFP4 (``make_sparse_prefill_metadata(nvfp4_kv=True)``)."""
    index_gather: IndexGatherPlan | None = None
    """Under a sharded index cache (``Config.index_cache_shards``): which owned pages
    this rank contributes to the step's gathered replica and where the scorer finds
    each block in it (`index_shards`). None otherwise: the scorer reads
    ``block_table`` over the whole cache."""
    step_rows: int | None = None
    """The rows of the step that these are some of (`last_rows.read_rows`), which picks
    the launches of their selection; None where these are all of them."""
    score_plan: object | None = None
    """aiter's plan of this batch's index scores (`score_plan.score_planner`), by which
    a layer launches the scorer; None: on the scorer's own grid."""


@dataclass
class MiniMaxM3SparseDecodeMetadata:
    seq_lens: torch.Tensor
    block_table: torch.Tensor
    # Query tokens per request: 1 == plain decode, num_spec+1 == eagle3 verify.
    max_query_len: int = 1
    # Under a sharded index cache: each block's index page on its owner rank
    # (`index_shards.index_block_table`), what the CP scorer reads; None reads
    # `block_table`.
    index_block_table: torch.Tensor | None = None


@dataclass
class MiniMaxM3SparseMetadata:
    seq_lens: torch.Tensor
    max_seq_len: int
    slot_mapping: torch.Tensor
    num_prefills: int
    prefill: MiniMaxM3SparsePrefillMetadata | None = None
    decode: MiniMaxM3SparseDecodeMetadata | None = None
    n_valid_column_per_row: torch.Tensor | None = None
    """[num_idx_heads * total_q] int32 GPU -- live columns of each index-selector
    row, head-major to match `score.view(rows, max_block)`. None on an empty batch.

    Built once here and read by every sparse layer: the bound is
    `ceil(causal_len / SPARSE_BLOCK_SIZE)`, a function of the query token alone,
    so a per-layer rebuild would repeat one launch tens of times a step -- what
    `deepseek_v4_attn.csa_n_committed_per_token` hoists out for the sibling
    indexer. `index_topk` consumes it and never derives its own.
    """
    index_scorer: IndexScoreBuffers | None = None
    """The FP4 (MXFP4 or NVFP4) index scorer's record for this step; None for any other
    index cache and on an empty batch (the scorer then refuses)."""
    qkv_chain: bool = False
    """This step's chain-eligible sparse layers may run the QKV front chain
    (`minimax_m3/qkv_chain.py`): decided once per step here, True on a decode step
    that is not a drafter's warmup pass, False on prefill."""
    index_slot_mapping: torch.Tensor | None = None
    """Under a sharded index cache: each token's slot in this rank's index pages, -1
    where another rank owns its block (`index_shards.index_slot_mapping`); the index
    writers take it in place of ``slot_mapping`` (`index_shards.index_write_slots`).
    None: ``slot_mapping``."""
    index_local: bool = False
    """This decode step's sparse layers run the TP-local indexer under indexer CP:
    the rank's own head, every block, no candidate exchange (`index_local_step`,
    `ForwardMode.index_local`); False on prefill and a drafter's mid-step."""


def qkv_chain_step() -> bool:
    """This forward may take the QKV chain: its sparse metadata's per-step flag
    (`MiniMaxM3SparseMetadata.qkv_chain`, decode) and no token graph recording or
    replaying (a replay re-runs the captured quantizer but not the hand-off to the
    attention, an eager region). Set after the metadata is built, so read here."""
    fctx = get_forward_context()
    md = getattr(fctx.attn_metadata, "sparse_attention_metadata", None)
    return md is not None and md.qkv_chain and fctx.tr_graph is None


class QkvChainCodes(NamedTuple):
    """What a sparse layer's qkv front hands its attention impl when it takes the
    QKV chain: the quantized activation and the qkv weight the chain's GEMM reads."""

    codes: torch.Tensor  # [m, K] e4m3, row-major
    scales: torch.Tensor  # [m, K / 32] e8m0
    weight: torch.Tensor  # the (16, 16)-preshuffled qkv weight
    weight_scale: torch.Tensor  # its scale in the chain's layout (`chain_weight_scale`)


def make_sparse_prefill_metadata(
    *,
    cu_seqlens_q: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    slot_mapping: torch.Tensor,
    max_query_len: int,
    max_seq_len: int,
    num_prefills: int,
    num_prefill_tokens: int,
    num_idx_heads: int,
    n_valid_column_per_row_out: torch.Tensor | None = None,
    index_scorer: IndexScoreBuffers | None = None,
    nvfp4_kv: bool = False,
    step_rows: int | None = None,
    score_plan: object | None = None,
) -> MiniMaxM3SparseMetadata:
    """``index_scorer`` is the builder's FP4 (MXFP4 or NVFP4) index scorer record (None
    for any other index cache); a prefill step uses only its score workspace, so the map
    is dropped. ``nvfp4_kv`` (an NVFP4 KV cache) also builds the per-row request id and
    key count the NVFP4 sparse PA reads, once here for every layer of the step.
    ``step_rows``: `MiniMaxM3SparsePrefillMetadata.step_rows`; ``score_plan``: its
    ``score_plan``.
    """
    query_lens = cu_seqlens_q[1 : num_prefills + 1] - cu_seqlens_q[:num_prefills]
    prefix_lens = seq_lens - query_lens
    qo_indptr = torch.arange(num_prefill_tokens, dtype=torch.int32, device="cuda")
    prefill = MiniMaxM3SparsePrefillMetadata(
        qo_indptr=qo_indptr,
        cu_seqlens_q=cu_seqlens_q,
        seq_lens=seq_lens,
        context_lens=prefix_lens,
        block_table=block_table,
        max_query_len=max_query_len,
        max_seq_len=max_seq_len,
        nvfp4_row_info=(
            prefill_row_positions(cu_seqlens_q, prefix_lens, num_prefill_tokens)
            if nvfp4_kv
            else None
        ),
        step_rows=step_rows,
        score_plan=score_plan,
    )
    return MiniMaxM3SparseMetadata(
        seq_lens=seq_lens,
        max_seq_len=max_seq_len,
        slot_mapping=slot_mapping,
        num_prefills=num_prefills,
        prefill=prefill,
        decode=None,
        # Ragged rows: query starts, and the keys already behind each request.
        n_valid_column_per_row=build_n_valid_column_per_row(
            cu_seqlens_q,
            prefix_lens,
            batch=num_prefills,
            total_q=num_prefill_tokens,
            num_idx_heads=num_idx_heads,
            decode_max_q=0,
            out=n_valid_column_per_row_out,
        ),
        index_scorer=(
            None
            if index_scorer is None
            else replace(index_scorer, work_map=None, max_block=0)
        ),
    )


def make_sparse_decode_metadata(
    *,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    slot_mapping: torch.Tensor,
    max_seq_len: int,
    num_idx_heads: int,
    max_query_len: int = 1,
    n_valid_column_per_row_out: torch.Tensor | None = None,
    index_scorer: IndexScoreBuffers | None = None,
    qkv_chain: bool = True,
    index_local: bool = False,
    n_valid_ready: torch.Tensor | None = None,
) -> MiniMaxM3SparseMetadata:
    """``index_scorer`` is the builder's FP4 (MXFP4 or NVFP4) index scorer record (None
    for any other index cache): the step's work map is built into its capacity buffer here, once, at
    its ``max_block``, and the metadata carries the record with that map; an empty batch
    builds none. Under indexer CP the map is the record's shard over every index head
    (``num_idx_heads``, this rank's, times the world). ``seq_lens`` and
    ``block_table`` must be the requests whose rows the scorer, selector and attention
    run (pad requests: length 0): the map and ``n_valid_column_per_row`` both follow
    that batch. ``qkv_chain`` is the step's QKV chain decision
    (`MiniMaxM3SparseMetadata.qkv_chain`); a warmup pass, whose attention is skipped,
    passes False. ``index_local`` is the step's indexer mode
    (`MiniMaxM3SparseMetadata.index_local`).
    """
    decode = MiniMaxM3SparseDecodeMetadata(
        seq_lens=seq_lens, block_table=block_table, max_query_len=max_query_len
    )
    batch = seq_lens.shape[0]
    step_scorer = None
    if index_scorer is not None and batch > 0:
        step_scorer = replace(
            index_scorer,
            work_map=flydsl_ops().minimax_m3_index_score_work_map(
                seq_lens,
                index_scorer.max_block,
                max_query_len,
                num_idx_heads * index_scorer.cp_world,
                out=index_scorer.work_map,
                **index_scorer.shard,
            ),
        )
    return MiniMaxM3SparseMetadata(
        seq_lens=seq_lens,
        max_seq_len=max_seq_len,
        slot_mapping=slot_mapping,
        num_prefills=0,
        prefill=None,
        decode=decode,
        # Dense rows: `max_query_len` per request, so both index arrays collapse
        # to seq_lens and each request's tail token ends at its full length.
        # (``n_valid_ready``: the step's launch before this one already wrote it, `step_prologue`)
        n_valid_column_per_row=(
            n_valid_ready
            if n_valid_ready is not None
            else build_n_valid_column_per_row(
                seq_lens,
                seq_lens,
                batch=batch,
                total_q=batch * max_query_len,
                num_idx_heads=num_idx_heads,
                decode_max_q=max_query_len,
                out=n_valid_column_per_row_out,
            )
        ),
        index_scorer=step_scorer,
        qkv_chain=qkv_chain,
        index_local=index_local,
    )


def _is_fp8_kv_cache_tensor(kv_cache: torch.Tensor) -> bool:
    fp8_dtypes = (
        getattr(torch, "float8_e4m3fn", None),
        getattr(torch, "float8_e4m3fnuz", None),
        getattr(torch, "float8_e5m2", None),
    )
    return kv_cache.dtype in {dtype for dtype in fp8_dtypes if dtype is not None}


@functools.cache
def _gluon_one_pass_max_rows(device_index: int | None) -> int:
    """Rows up to which split-KV still covers the GPU, at aiter's occupancy.

    Under it gluon wins (ASM is launch-bound), over it loses. Both factors are
    aiter's: it sizes its split ladder against `multi_processor_count *
    get_occupancy()`, so the bare CU count would halve this and hand rows
    33..64 to ASM, which loses there. rows=1 asks for its cap, not a copy.

    256 * 2 // 8 = 64 on MI355X, and the measured crossover is 64..80 there
    (gluon 11.2us vs ASM 14.7 at 64 rows; 15.9 vs 15.1 at 80). On triton 3.8 it
    moves to ~36 -- gluon is a Triton JIT and 3.8 compiles it up to 2x slower,
    while ASM is hand-written and does not move. The image pins 3.7 (#2173);
    re-measure on both before touching this.
    """
    from aiter.ops.triton.gluon.pa_decode_gluon import (
        get_occupancy,
        get_recommended_splits,
    )

    cus = torch.cuda.get_device_properties(device_index).multi_processor_count
    return max(1, cus * get_occupancy() // get_recommended_splits(1, 1))


# pa_fwd_asm puts one row on each grid-y slot; one launch of 65536 rows runs on
# gfx950 and 131072 fails to launch, so larger selections go in slices.
_ASM_MAX_ROWS = 1 << 16

# The GQA-16 kernel and that slice cap were measured on gfx950 only. Elsewhere
# (gfx942) a GQA-16 row keeps the earlier route: two 8-head queries of one request,
# the same arithmetic over the same KV, because the maskless fp8 GQA-16 kernel once
# returned NaN for a context of exactly 16 pages with a partial tail (241..255).
_ASM_GQA16_ARCHS = ("gfx950",)
_ASM_NAN_GROUP = 16
_ASM_SPLIT = 2

# A maskless mtp>0 kernel is unreachable through the heuristic (a null qo_indptr
# forces mtp=0, a non-null one forces msk=1), so name the row. An unlisted dtype
# keeps the unsplit path rather than aborting inside aiter.
_ASM_SPLIT_KERNELS = {
    torch.bfloat16: "_ZN5aiter40pa_bf16_pertokenFp8_gqa8_1tg_4w_mtp_msk0E",
    torch.float16: "_ZN5aiter40pa_fp16_pertokenFp8_gqa8_1tg_4w_mtp_msk0E",
}

# Every request contributes two queries, so the indptr is 2 * arange. Allocated
# once past any batch (1 MiB) and narrowed per call: narrow raises where a slice
# would hand the kernel a short tensor, and a pool that grew on demand would
# allocate inside a graph capture.
_SPLIT_INDPTR_ROWS = 1 << 18


@functools.cache
def _split_indptr(device: torch.device) -> torch.Tensor:
    return torch.arange(
        0,
        (_SPLIT_INDPTR_ROWS + 1) * _ASM_SPLIT,
        _ASM_SPLIT,
        dtype=torch.int32,
        device=device,
    )


def _sparse_pa_ran_on_asm(
    q: torch.Tensor,  # [rows, query_group_size, head_dim]
    k_cache: torch.Tensor,  # page-16 SHUFFLE, kv-head already collapsed
    v_cache: torch.Tensor,
    sparse_bt: torch.Tensor,
    sparse_ctx: torch.Tensor,
    k_scale: torch.Tensor | None,
    v_scale: torch.Tensor | None,
    out: torch.Tensor,
) -> bool:
    """Run the selection on ASM; False if ASM is unfit or unprofitable here.

    The test sits with the call because past ``PA_ASM_MAX_QUERY_GROUP_SIZE``
    the heuristic substitutes an mtp=1 kernel and answers wrongly rather than
    refusing -- a test that can be skipped is one that will be. bf16 KV is in
    the table but unmeasured, so it is not claimed; too few rows and ASM fits
    but loses, see ``_gluon_one_pass_max_rows``.
    """
    from atom.model_ops.base_attention import (
        PA_ASM_MAX_QUERY_GROUP_SIZE,
        run_pa_fwd_asm,
    )

    rows, group, head_dim = q.shape
    if (
        not pa_fwd_asm_supports_arch()
        or k_scale is None
        or not _is_fp8_kv_cache_tensor(k_cache)
        or group > PA_ASM_MAX_QUERY_GROUP_SIZE
        or rows <= _gluon_one_pass_max_rows(q.device.index)
    ):
        return False

    pages, pbs = k_cache.shape[0], k_scale.shape[-1]
    k_scale = k_scale.view(pages, 1, pbs)
    v_scale = v_scale.view(pages, 1, pbs)
    split_kernel = (
        _ASM_SPLIT_KERNELS.get(q.dtype)
        if group == _ASM_NAN_GROUP and get_gfx_runtime() not in _ASM_GQA16_ARCHS
        else None
    )
    if split_kernel:
        # Rows 2b/2b+1 are request b's head halves -- the kernel's own
        # q[b*qlen + i] layout, so one block-table row still serves both.
        run_pa_fwd_asm(
            q=q.view(rows * _ASM_SPLIT, group // _ASM_SPLIT, head_dim),
            k_cache=k_cache,
            v_cache=v_cache,
            block_tables=sparse_bt,
            context_lens=sparse_ctx,
            k_scale=k_scale,
            v_scale=v_scale,
            out=out.view(rows * _ASM_SPLIT, group // _ASM_SPLIT, head_dim),
            qo_indptr=_split_indptr(q.device).narrow(0, 0, rows + 1),
            max_qlen=_ASM_SPLIT,
            kernel_name=split_kernel,
        )
        return True
    for start in range(0, rows, _ASM_MAX_ROWS):
        end = min(start + _ASM_MAX_ROWS, rows)
        run_pa_fwd_asm(
            q=q[start:end],
            k_cache=k_cache,
            v_cache=v_cache,
            block_tables=sparse_bt[start:end],
            context_lens=sparse_ctx[start:end],
            k_scale=k_scale,
            v_scale=v_scale,
            out=out[start:end],
        )
    return True


# ---------------------------------------------------------------------------
# GQA block-sparse attention. BLOCK_SIZE_K == 128, matching one selected block.
# ---------------------------------------------------------------------------
@triton.heuristics(
    {
        "BLOCK_SIZE_D": lambda args: triton.next_power_of_2(args["head_dim"]),
        "BLOCK_SIZE_H": lambda args: triton.next_power_of_2(args["gqa_group_size"]),
        "BLOCK_SIZE_T": lambda args: triton.next_power_of_2(args["max_topk"]),
        "BLOCK_SIZE_QH": lambda args: (
            args["BLOCK_SIZE_Q"] * triton.next_power_of_2(args["gqa_group_size"])
        ),
    }
)
@triton.jit
def _gqa_sparse_fwd_kernel(
    q_ptr,  # [total_q, num_heads, head_dim]
    kv_cache_ptr,  # main cache: [num_blocks, 2, 128, num_kv_heads, head_dim]
    t_ptr,  # topk_idx: [num_kv_heads, total_q, topk]
    o_ptr,  # [total_q, num_heads, head_dim]
    block_table_ptr,  # [num_reqs, max_blocks]
    cu_seqlens_q,
    cu_seqblocks_q,
    seq_lens,
    prefix_lens,
    num_kv_heads,
    gqa_group_size,
    head_dim,
    max_topk,
    num_q_loop,
    sm_scale,
    stride_qn,
    stride_qh,
    stride_qd,
    stride_kv_blk,
    stride_kv_kv,
    stride_kv_pos,
    stride_kv_h,
    stride_kv_d,
    stride_th,
    stride_tn,
    stride_tk,
    stride_on,
    stride_oh,
    stride_od,
    stride_bt_b,
    BLOCK_SIZE_Q: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,  # == SPARSE_BLOCK_SIZE (128)
    BLOCK_SIZE_D: tl.constexpr,
    BLOCK_SIZE_H: tl.constexpr,
    BLOCK_SIZE_T: tl.constexpr,
    BLOCK_SIZE_QH: tl.constexpr,
    FP8_KV_CACHE: tl.constexpr,
):
    sm_scale_log2e = sm_scale * 1.4426950409
    pid_q = tl.program_id(0)
    pid_kh = tl.program_id(1)
    pid_b = tl.program_id(2)
    pid_h = pid_kh * gqa_group_size
    q_start = tl.load(cu_seqlens_q + pid_b)
    q_len = tl.load(cu_seqlens_q + pid_b + 1) - q_start
    q_block_start = tl.load(cu_seqblocks_q + pid_b)
    q_block_len = tl.load(cu_seqblocks_q + pid_b + 1) - q_block_start
    seq_len = tl.load(seq_lens + pid_b)
    prefix_len = tl.load(prefix_lens + pid_b)
    if pid_q * num_q_loop >= q_block_len:
        return
    real_q_loop = min(num_q_loop, q_block_len - pid_q * num_q_loop)
    bt_row = block_table_ptr + pid_b * stride_bt_b
    off_n = tl.arange(0, BLOCK_SIZE_K)
    off_d = tl.arange(0, BLOCK_SIZE_D)
    d_mask = off_d < head_dim
    for j in range(real_q_loop):
        pid_q_j = pid_q * num_q_loop + j
        t_ptr_j = t_ptr + (q_block_start + pid_q_j) * stride_tn + pid_kh * stride_th
        off_t = tl.arange(0, BLOCK_SIZE_T)
        topk_idx = tl.load(t_ptr_j + off_t * stride_tk, mask=off_t < max_topk, other=-1)
        real_topk = tl.sum((topk_idx >= 0).to(tl.int32), axis=0)
        _q_ptrs_0 = (pid_q_j * BLOCK_SIZE_Q) + tl.arange(0, BLOCK_SIZE_Q)
        _q_ptrs_1 = (0) + tl.arange(0, BLOCK_SIZE_H)
        _q_ptrs_2 = (0) + tl.arange(0, BLOCK_SIZE_D)
        q = tl.load(
            q_ptr
            + q_start * stride_qn
            + pid_h * stride_qh
            + _q_ptrs_0[:, None, None] * (stride_qn)
            + _q_ptrs_1[None, :, None] * (stride_qh)
            + _q_ptrs_2[None, None, :] * (stride_qd),
            mask=(_q_ptrs_0[:, None, None] < (q_len))
            & (_q_ptrs_1[None, :, None] < (gqa_group_size))
            & (_q_ptrs_2[None, None, :] < (head_dim)),
            other=0.0,
        )
        off_q = (
            tl.arange(0, BLOCK_SIZE_Q)[:, None]
            + pid_q_j * BLOCK_SIZE_Q
            + prefix_len
            - tl.arange(0, BLOCK_SIZE_K)[None, :]
        )
        m_i = tl.full((BLOCK_SIZE_QH,), float("-inf"), dtype=tl.float32)
        lse_i = tl.full((BLOCK_SIZE_QH,), float("-inf"), dtype=tl.float32)
        acc_o = tl.zeros((BLOCK_SIZE_QH, BLOCK_SIZE_D), dtype=tl.float32)
        q = tl.reshape(q, BLOCK_SIZE_QH, BLOCK_SIZE_D)
        for _ in range(real_topk):
            blk = tl.load(t_ptr_j).to(tl.int32)
            t_ptr_j = t_ptr_j + stride_tk
            c = blk * BLOCK_SIZE_K
            page = tl.load(bt_row + blk).to(tl.int64)
            pos = c + off_n
            pos_mask = pos < seq_len
            k = tl.load(
                kv_cache_ptr
                + page * stride_kv_blk
                + 0 * stride_kv_kv
                + off_n[None, :] * stride_kv_pos
                + pid_kh * stride_kv_h
                + off_d[:, None] * stride_kv_d,
                mask=d_mask[:, None] & pos_mask[None, :],
                other=0.0,
            )
            if FP8_KV_CACHE:
                # Triton/ROCm does not support fp8 as RHS for tl.dot here.
                k = k.to(q.dtype)
            qk = tl.zeros((BLOCK_SIZE_Q, BLOCK_SIZE_H, BLOCK_SIZE_K), dtype=tl.float32)
            # causal: q_abs_pos - k_off >= block_start (c)
            qk += tl.where(off_q[:, None, :] >= c, 0, float("-inf"))
            qk = tl.reshape(qk, BLOCK_SIZE_QH, BLOCK_SIZE_K)
            qk += tl.dot(q, k) * sm_scale_log2e
            qk += tl.where(pos_mask[None, :], 0, float("-inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.exp2(qk - m_ij[:, None])
            l_ij = tl.sum(p, axis=1)
            acc_o = acc_o * tl.exp2(m_i - m_ij)[:, None]
            v = tl.load(
                kv_cache_ptr
                + page * stride_kv_blk
                + 1 * stride_kv_kv
                + off_n[:, None] * stride_kv_pos
                + pid_kh * stride_kv_h
                + off_d[None, :] * stride_kv_d,
                mask=pos_mask[:, None] & d_mask[None, :],
                other=0.0,
            )
            if FP8_KV_CACHE:
                v = v.to(q.dtype)
            acc_o += tl.dot(p.to(v.dtype), v)
            m_i = m_ij
            lse_i = m_ij + tl.log2(tl.exp2(lse_i - m_ij) + l_ij)
        acc_o = acc_o * tl.exp2(m_i - lse_i)[:, None]
        acc_o = tl.reshape(acc_o, BLOCK_SIZE_Q, BLOCK_SIZE_H, BLOCK_SIZE_D)
        _o_ptrs_0 = (pid_q_j * BLOCK_SIZE_Q) + tl.arange(0, BLOCK_SIZE_Q)
        _o_ptrs_1 = (0) + tl.arange(0, BLOCK_SIZE_H)
        _o_ptrs_2 = (0) + tl.arange(0, BLOCK_SIZE_D)
        tl.store(
            o_ptr
            + q_start * stride_on
            + pid_h * stride_oh
            + _o_ptrs_0[:, None, None] * (stride_on)
            + _o_ptrs_1[None, :, None] * (stride_oh)
            + _o_ptrs_2[None, None, :] * (stride_od),
            acc_o.to(o_ptr.dtype.element_ty),
            mask=(_o_ptrs_0[:, None, None] < (q_len))
            & (_o_ptrs_1[None, :, None] < (gqa_group_size))
            & (_o_ptrs_2[None, None, :] < (head_dim)),
        )


# ---------------------------------------------------------------------------
# Decode kernels (split-K). Decode == one query token per request, so the
# prefill kernel (which parallelizes over the query dim) leaves the GPU idle.
# This instead parallelizes over the selected top-k blocks, producing partials
# that the merge kernel combines (flash-decoding). All chunk counts depend only
# on shape constants so the grid is fixed within a cuda graph. Base-2
# (exp2/log2) softmax matches the prefill kernel.
# ---------------------------------------------------------------------------
@triton.heuristics(
    {
        "BLOCK_SIZE_H": lambda args: max(
            16, triton.next_power_of_2(args["gqa_group_size"])
        ),
        "BLOCK_SIZE_D": lambda args: triton.next_power_of_2(args["head_dim"]),
        "BLOCK_SIZE_T": lambda args: triton.next_power_of_2(args["max_topk"]),
    }
)
@triton.jit
def _gqa_sparse_decode_kernel(
    q_ptr,  # [total_q (== batch), num_heads, head_dim]
    kv_cache_ptr,  # main cache: [num_blocks, 2, 128, num_kv_heads, head_dim]
    t_ptr,  # topk_idx: [num_kv_heads, batch, topk]
    o_ptr,  # partial out: [NUM_TOPK_CHUNKS, batch, num_heads, head_dim]
    lse_ptr,  # partial lse (log2): [NUM_TOPK_CHUNKS, batch, num_heads]
    block_table_ptr,  # [num_reqs, max_blocks]
    seq_lens,  # [batch]
    batch_size,
    gqa_group_size,
    head_dim,
    max_topk,
    sm_scale,
    stride_qn,
    stride_qh,
    stride_qd,
    stride_kv_blk,
    stride_kv_kv,
    stride_kv_pos,
    stride_kv_h,
    stride_kv_d,
    stride_th,
    stride_tn,
    stride_tk,
    stride_o_c,
    stride_o_b,
    stride_o_h,
    stride_o_d,
    stride_l_c,
    stride_l_b,
    stride_l_h,
    stride_bt_b,
    BLOCK_SIZE_K: tl.constexpr,  # == SPARSE_BLOCK_SIZE (128)
    NUM_TOPK_CHUNKS: tl.constexpr,
    BLOCK_SIZE_H: tl.constexpr,
    BLOCK_SIZE_D: tl.constexpr,
    BLOCK_SIZE_T: tl.constexpr,
    FP8_KV_CACHE: tl.constexpr,
):
    sm_scale_log2e = sm_scale * 1.4426950409
    # split-K over the topk dimension: pid(0) folds (batch, chunk) together.
    pid_bc, pid_kh = tl.program_id(0), tl.program_id(1)
    pid_b = pid_bc % batch_size
    pid_c = pid_bc // batch_size
    pid_h = pid_kh * gqa_group_size
    chunk_size_topk = (max_topk + NUM_TOPK_CHUNKS - 1) // NUM_TOPK_CHUNKS
    chunk_start_topk = pid_c * chunk_size_topk
    chunk_end_compiletime = chunk_start_topk + chunk_size_topk
    seq_len = tl.load(seq_lens + pid_b)
    # number of valid (non-padded) selected blocks for this request
    off_t = tl.arange(0, BLOCK_SIZE_T)
    idx_base = t_ptr + pid_kh * stride_th + pid_b * stride_tn
    topk_idx = tl.load(idx_base + off_t * stride_tk, mask=off_t < max_topk, other=-1)
    real_topk = tl.sum((topk_idx >= 0).to(tl.int32), axis=0)
    chunk_end_topk = tl.minimum(chunk_end_compiletime, real_topk)

    off_n = tl.arange(0, BLOCK_SIZE_K)
    off_d = tl.arange(0, BLOCK_SIZE_D)
    d_mask = off_d < head_dim
    bt_row = block_table_ptr + pid_b * stride_bt_b

    m_i = tl.full((BLOCK_SIZE_H,), float("-inf"), dtype=tl.float32)
    lse_i = tl.full((BLOCK_SIZE_H,), float("-inf"), dtype=tl.float32)
    acc_o = tl.zeros((BLOCK_SIZE_H, BLOCK_SIZE_D), dtype=tl.float32)
    _q_ptrs_0 = (0) + tl.arange(0, BLOCK_SIZE_H)
    _q_ptrs_1 = (0) + tl.arange(0, BLOCK_SIZE_D)
    q = tl.load(
        q_ptr
        + pid_b * stride_qn
        + pid_h * stride_qh
        + _q_ptrs_0[:, None] * (stride_qh)
        + _q_ptrs_1[None, :] * (stride_qd),
        mask=(_q_ptrs_0[:, None] < (gqa_group_size))
        & (_q_ptrs_1[None, :] < (head_dim)),
        other=0.0,
    )

    cur_idx_ptr = idx_base + chunk_start_topk * stride_tk
    for _ in tl.range(chunk_start_topk, chunk_end_topk):
        blk = tl.load(cur_idx_ptr).to(tl.int32)
        cur_idx_ptr = cur_idx_ptr + stride_tk
        c = blk * BLOCK_SIZE_K
        page = tl.load(bt_row + blk).to(tl.int64)
        pos = c + off_n
        pos_mask = pos < seq_len  # decode query is the last token: attend all valid
        k = tl.load(
            kv_cache_ptr
            + page * stride_kv_blk
            + 0 * stride_kv_kv
            + off_n[None, :] * stride_kv_pos
            + pid_kh * stride_kv_h
            + off_d[:, None] * stride_kv_d,
            mask=d_mask[:, None] & pos_mask[None, :],
            other=0.0,
        )
        if FP8_KV_CACHE:
            # Triton/ROCm does not support fp8 as RHS for tl.dot here.
            k = k.to(q.dtype)
        qk = tl.zeros((BLOCK_SIZE_H, BLOCK_SIZE_K), dtype=tl.float32)
        qk += tl.where(pos_mask[None, :], 0, float("-inf"))
        qk += tl.dot(q, k) * sm_scale_log2e
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp2(qk - m_ij[:, None])
        l_ij = tl.sum(p, axis=1)
        acc_o = acc_o * tl.exp2(m_i - m_ij)[:, None]
        v = tl.load(
            kv_cache_ptr
            + page * stride_kv_blk
            + 1 * stride_kv_kv
            + off_n[:, None] * stride_kv_pos
            + pid_kh * stride_kv_h
            + off_d[None, :] * stride_kv_d,
            mask=pos_mask[:, None] & d_mask[None, :],
            other=0.0,
        )
        if FP8_KV_CACHE:
            v = v.to(q.dtype)
        acc_o += tl.dot(p.to(v.dtype), v)
        m_i = m_ij
        lse_i = m_ij + tl.log2(tl.exp2(lse_i - m_ij) + l_ij)
    # empty chunks (chunk_start >= real_topk) keep lse_i = -inf -> weight 0 in merge
    scale = tl.where(lse_i > float("-inf"), tl.exp2(m_i - lse_i), tl.zeros_like(lse_i))
    acc_o = acc_o * scale[:, None]
    _o_ptrs_0 = (0) + tl.arange(0, BLOCK_SIZE_H)
    _o_ptrs_1 = (0) + tl.arange(0, BLOCK_SIZE_D)
    tl.store(
        o_ptr
        + pid_c * stride_o_c
        + pid_b * stride_o_b
        + pid_h * stride_o_h
        + _o_ptrs_0[:, None] * (stride_o_h)
        + _o_ptrs_1[None, :] * (stride_o_d),
        acc_o.to(o_ptr.dtype.element_ty),
        mask=(_o_ptrs_0[:, None] < (gqa_group_size))
        & (_o_ptrs_1[None, :] < (head_dim)),
    )
    _lse_ptrs_0 = (0) + tl.arange(0, BLOCK_SIZE_H)
    tl.store(
        lse_ptr
        + pid_c * stride_l_c
        + pid_b * stride_l_b
        + pid_h * stride_l_h
        + _lse_ptrs_0 * (stride_l_h),
        lse_i.to(lse_ptr.dtype.element_ty),
        mask=(_lse_ptrs_0 < (gqa_group_size)),
    )


@triton.heuristics(
    {"BLOCK_SIZE_D": lambda args: triton.next_power_of_2(args["head_dim"])}
)
@triton.jit
def _merge_topk_attn_out_kernel(
    o_ptr,  # partials: [NUM_TOPK_CHUNKS, batch, num_heads, head_dim]
    lse_ptr,  # partials (log2): [NUM_TOPK_CHUNKS, batch, num_heads]
    out_ptr,  # merged out: [total_q (== batch), num_heads, head_dim]
    head_dim,
    stride_o_c,
    stride_o_b,
    stride_o_h,
    stride_o_d,
    stride_l_c,
    stride_l_b,
    stride_l_h,
    stride_out_n,
    stride_out_h,
    stride_out_d,
    NUM_TOPK_CHUNKS: tl.constexpr,
    BLOCK_SIZE_D: tl.constexpr,
):
    pid_b, pid_h = tl.program_id(0), tl.program_id(1)
    off_c = tl.arange(0, NUM_TOPK_CHUNKS)
    off_d = tl.arange(0, BLOCK_SIZE_D)
    lse_ptrs = lse_ptr + pid_b * stride_l_b + pid_h * stride_l_h + off_c * stride_l_c
    _o_ptrs_0 = (0) + tl.arange(0, NUM_TOPK_CHUNKS)
    _o_ptrs_1 = (0) + tl.arange(0, BLOCK_SIZE_D)
    o = tl.load(
        o_ptr
        + pid_b * stride_o_b
        + pid_h * stride_o_h
        + _o_ptrs_0[:, None] * (stride_o_c)
        + _o_ptrs_1[None, :] * (stride_o_d),
        mask=(_o_ptrs_0[:, None] < (NUM_TOPK_CHUNKS))
        & (_o_ptrs_1[None, :] < (head_dim)),
        other=0.0,
    )
    lse = tl.load(lse_ptrs)  # empty chunks contribute -inf -> weight 0
    lse_max = tl.max(lse, axis=0)
    weights = tl.exp2(lse - lse_max)
    weights = weights / tl.sum(weights, axis=0)
    o_merged = tl.sum(o * weights[:, None], axis=0)
    out_ptrs = (
        out_ptr + pid_b * stride_out_n + pid_h * stride_out_h + off_d * stride_out_d
    )
    tl.store(out_ptrs, o_merged.to(out_ptr.dtype.element_ty), mask=off_d < head_dim)


# ---------------------------------------------------------------------------
# Python wrappers
# ---------------------------------------------------------------------------
@torch.no_grad()
def minimax_m3_sparse_attn(
    q: torch.Tensor,  # [total_q, num_heads, head_dim]
    kv_cache: torch.Tensor,  # [num_blocks, 2, 128, num_kv_heads, head_dim]
    topk_idx: torch.Tensor,  # [num_kv_heads, total_q, topk]
    block_table: torch.Tensor,  # [batch, max_blocks]
    cu_seqlens_q: torch.Tensor,  # [batch+1] int32
    seq_lens: torch.Tensor,  # [batch] int32
    prefix_lens: torch.Tensor,  # [batch] int32
    max_query_len: int,
    num_kv_heads: int,
    sm_scale: float,
    output: torch.Tensor,  # [total_q, num_heads, head_dim]
) -> None:
    """GQA block-sparse attention over the selected blocks. block_size_q == 1."""
    _total_q, num_heads, head_dim = q.shape
    batch = cu_seqlens_q.shape[0] - 1
    topk = topk_idx.shape[-1]
    gqa_group_size = num_heads // num_kv_heads
    grid = (max_query_len, num_kv_heads, batch)
    _gqa_sparse_fwd_kernel[grid](
        q,
        kv_cache,
        topk_idx,
        output,
        block_table,
        cu_seqlens_q,
        cu_seqlens_q,  # cu_seqblocks_q == cu_seqlens_q when block_size_q == 1
        seq_lens,
        prefix_lens,
        num_kv_heads,
        gqa_group_size,
        head_dim,
        topk,
        1,  # num_q_loop
        sm_scale,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        kv_cache.stride(0),
        kv_cache.stride(1),
        kv_cache.stride(2),
        kv_cache.stride(3),
        kv_cache.stride(4),
        topk_idx.stride(0),
        topk_idx.stride(1),
        topk_idx.stride(2),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        block_table.stride(0),
        BLOCK_SIZE_Q=1,
        BLOCK_SIZE_K=SPARSE_BLOCK_SIZE,
        FP8_KV_CACHE=_is_fp8_kv_cache_tensor(kv_cache),
        num_stages=1,
    )


@torch.no_grad()
def minimax_m3_sparse_attn_decode(
    q: torch.Tensor,  # [batch, num_heads, head_dim]
    kv_cache: torch.Tensor,  # [num_blocks, 2, 128, num_kv_heads, head_dim]
    topk_idx: torch.Tensor,  # [num_kv_heads, batch, topk]
    block_table: torch.Tensor,  # [batch, max_blocks]
    seq_lens: torch.Tensor,  # [batch] int32
    num_kv_heads: int,
    sm_scale: float,
    output: torch.Tensor,  # [batch, num_heads, head_dim]
) -> None:
    """GQA block-sparse attention for decode (split-K over the top-k blocks)."""
    batch, num_heads, head_dim = q.shape
    max_topk = topk_idx.shape[-1]
    gqa_group_size = num_heads // num_kv_heads
    # split-K over the selected blocks; chunk count is shape-constant (cuda graph).
    TARGET_GRID = 256
    target = max(1, min(max_topk, TARGET_GRID // max(1, batch * num_kv_heads)))
    num_topk_chunks = 1 << (target.bit_length() - 1)
    o_partial = torch.empty(
        num_topk_chunks, batch, num_heads, head_dim, dtype=q.dtype, device=q.device
    )
    lse_partial = torch.empty(
        num_topk_chunks, batch, num_heads, dtype=torch.float32, device=q.device
    )
    grid = (batch * num_topk_chunks, num_kv_heads)
    _gqa_sparse_decode_kernel[grid](
        q,
        kv_cache,
        topk_idx,
        o_partial,
        lse_partial,
        block_table,
        seq_lens,
        batch,
        gqa_group_size,
        head_dim,
        max_topk,
        sm_scale,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        kv_cache.stride(0),
        kv_cache.stride(1),
        kv_cache.stride(2),
        kv_cache.stride(3),
        kv_cache.stride(4),
        topk_idx.stride(0),
        topk_idx.stride(1),
        topk_idx.stride(2),
        o_partial.stride(0),
        o_partial.stride(1),
        o_partial.stride(2),
        o_partial.stride(3),
        lse_partial.stride(0),
        lse_partial.stride(1),
        lse_partial.stride(2),
        block_table.stride(0),
        BLOCK_SIZE_K=SPARSE_BLOCK_SIZE,
        NUM_TOPK_CHUNKS=num_topk_chunks,
        FP8_KV_CACHE=_is_fp8_kv_cache_tensor(kv_cache),
        num_stages=1,
    )
    merge_grid = (batch, num_heads)
    _merge_topk_attn_out_kernel[merge_grid](
        o_partial,
        lse_partial,
        output,
        head_dim,
        o_partial.stride(0),
        o_partial.stride(1),
        o_partial.stride(2),
        o_partial.stride(3),
        lse_partial.stride(0),
        lse_partial.stride(1),
        lse_partial.stride(2),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        NUM_TOPK_CHUNKS=num_topk_chunks,
    )


# ---------------------------------------------------------------------------
# Fused qknorm + RoPE + KV insert (SHUFFLE main cache writer).
#
# Fused Gemma-RMSNorm + partial-NeoX-RoPE + page-16 SHUFFLE KV insert.
# This lets AITER ASM paged-attention (``pa_fwd_asm``) read the M3 main KV
# cache during decode.
# ---------------------------------------------------------------------------
@triton.jit
def _gemma_norm_rope_head(
    row_ptr,  # pointer to this head's input row (head_dim contiguous)
    w_ptr,  # norm weight [head_dim]
    cos_ptr,  # [half] cos for this token
    sin_ptr,  # [half] sin for this token
    HEAD_DIM: tl.constexpr,
    ROT_HALF: tl.constexpr,  # rotary_dim // 2
    eps,
):
    """Gemma (1+w) RMSNorm in fp32 + partial NeoX RoPE; returns fp32 [HEAD_DIM].

    Processes the head as low/high halves so the rope pairing (d, d+half) is a
    plain elementwise op between the two half-vectors (no register permutation).
    """
    d = tl.arange(0, HEAD_DIM)
    vals = tl.load(row_ptr + d).to(tl.float32)
    w = tl.load(w_ptr + d).to(tl.float32)
    var = tl.sum(vals * vals, axis=0) / HEAD_DIM
    normed = vals * tl.rsqrt(var + eps) * (1.0 + w)  # [HEAD_DIM] fp32

    # rotate-half partner: for d in [0,half) partner = normed[d+half];
    #                      for d in [half,rot) partner = normed[d-half].
    dh = tl.arange(0, HEAD_DIM)
    is_low = dh < ROT_HALF
    in_rot = dh < (2 * ROT_HALF)
    partner_idx = tl.where(is_low, dh + ROT_HALF, dh - ROT_HALF)
    # gather partner from `normed` via masked load of the head again (same source,
    # post-norm): recompute is cheap and avoids register permute. Load partner raw
    # then norm it with its own weight.
    pvals = tl.load(row_ptr + partner_idx, mask=in_rot, other=0.0).to(tl.float32)
    pw = tl.load(w_ptr + partner_idx, mask=in_rot, other=0.0).to(tl.float32)
    # partner shares the SAME rms variance (same head), so normed partner:
    p_normed = pvals * tl.rsqrt(var + eps) * (1.0 + pw)

    # cos/sin per d: index j = d for low, d-half for high (both in [0,half)).
    j = tl.where(is_low, dh, dh - ROT_HALF)
    cos = tl.load(cos_ptr + j, mask=in_rot, other=0.0)
    sin = tl.load(sin_ptr + j, mask=in_rot, other=0.0)
    # low:  normed*cos - partner*sin ; high: normed*cos + partner*sin
    sign = tl.where(is_low, -1.0, 1.0)
    roped = normed * cos + sign * p_normed * sin
    return tl.where(in_rot, roped, normed)


@triton.jit
def _fused_qknorm_rope_kv_insert_shuffle_kernel(
    qkv_ptr,  # [num_tokens, row_elems]
    q_norm_w_ptr,  # [head_dim]
    k_norm_w_ptr,  # [head_dim]
    iq_norm_w_ptr,  # [idx_head_dim]
    ik_norm_w_ptr,  # [idx_head_dim]
    cos_sin_ptr,  # [max_pos, rotary_dim]  (first half cos, second half sin)
    positions_ptr,  # [num_tokens] int64
    slot_mapping_ptr,  # [num_tokens] int64 (logical slot = block*128 + offset)
    q_out_ptr,  # [num_tokens, num_heads*head_dim]
    iq_out_ptr,  # [num_tokens, num_index_heads*idx_head_dim]
    kc_ptr,  # SHUFFLE K [nb, nkv, head_dim//x, 16, x]  (contiguous)
    vc_ptr,  # SHUFFLE V [nb, nkv, 16//x, head_dim, x]  (contiguous)
    index_cache_ptr,  # [*, idx_head_dim]  flat page-128 (contiguous)
    num_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    num_index_heads: tl.constexpr,
    head_dim: tl.constexpr,
    idx_head_dim: tl.constexpr,
    rotary_dim: tl.constexpr,
    eps,
    row_elems: tl.constexpr,
    x: tl.constexpr,  # 16 // itemsize
    ASM_PAGE: tl.constexpr,  # 16
):
    """Fused Gemma-RMSNorm + partial-NeoX-RoPE + SHUFFLE KV insert, one token/program.

    Sub-ops (match the PyTorch reference exactly):
      (1) q[num_heads]        : norm(q_norm) + rope            -> q_out
      (2) index_q[niq]        : norm(iq_norm) + rope           -> iq_out
      (3) k[num_kv_heads]     : norm(k_norm) + rope            -> SHUFFLE K cache
      (4) v[num_kv_heads]     : raw                            -> SHUFFLE V cache
      (5) index_k[1]          : norm(ik_norm) + rope           -> index_cache (page-128 flat)
    """
    tok = tl.program_id(0)
    half = rotary_dim // 2
    pos = tl.load(positions_ptr + tok)
    cos_row = cos_sin_ptr + pos * rotary_dim  # [:half] cos
    sin_row = cos_sin_ptr + pos * rotary_dim + half  # [half:] sin

    # qkv row layout: [q (nq*hd) | k (nkv*hd) | v (nkv*hd) | iq (niq*idx) | ik (idx)]
    q_base = 0
    k_base = num_heads * head_dim
    v_base = k_base + num_kv_heads * head_dim
    iq_base = v_base + num_kv_heads * head_dim
    ik_base = iq_base + num_index_heads * idx_head_dim
    row = qkv_ptr + tok * row_elems
    d = tl.arange(0, head_dim)

    # ----- (1) q heads -----
    for h in tl.static_range(num_heads):
        out = _gemma_norm_rope_head(
            row + q_base + h * head_dim,
            q_norm_w_ptr,
            cos_row,
            sin_row,
            head_dim,
            half,
            eps,
        )
        tl.store(
            q_out_ptr + tok * (num_heads * head_dim) + h * head_dim + d,
            out.to(q_out_ptr.dtype.element_ty),
        )

    # ----- (2) index_q heads -----
    for h in tl.static_range(num_index_heads):
        out = _gemma_norm_rope_head(
            row + iq_base + h * idx_head_dim,
            iq_norm_w_ptr,
            cos_row,
            sin_row,
            idx_head_dim,
            half,
            eps,
        )
        di = tl.arange(0, idx_head_dim)
        tl.store(
            iq_out_ptr + tok * (num_index_heads * idx_head_dim) + h * idx_head_dim + di,
            out.to(iq_out_ptr.dtype.element_ty),
        )

    slot = tl.load(slot_mapping_ptr + tok)
    page = slot // ASM_PAGE
    s = slot % ASM_PAGE
    valid_slot = slot >= 0

    # ----- (3) k heads -> SHUFFLE K, (4) v heads -> SHUFFLE V -----
    # K [nb, nkv, hd//x, 16, x]: off(d) = ((page*nkv+h)*(hd//x)+d//x)*16*x + s*x + d%x
    # V [nb, nkv, 16//x, hd, x]: off(d) = ((page*nkv+h)*(16//x)+s//x)*hd*x + d*x + s%x
    for h in tl.static_range(num_kv_heads):
        kout = _gemma_norm_rope_head(
            row + k_base + h * head_dim,
            k_norm_w_ptr,
            cos_row,
            sin_row,
            head_dim,
            half,
            eps,
        )
        k_off = (
            ((page * num_kv_heads + h) * (head_dim // x) + d // x) * (ASM_PAGE * x)
            + s * x
            + (d % x)
        )
        tl.store(kc_ptr + k_off, kout.to(kc_ptr.dtype.element_ty), mask=valid_slot)

        vvals = tl.load(row + v_base + h * head_dim + d)  # raw, no norm/rope
        v_off = (
            ((page * num_kv_heads + h) * (ASM_PAGE // x) + s // x) * (head_dim * x)
            + d * x
            + (s % x)
        )
        tl.store(vc_ptr + v_off, vvals.to(vc_ptr.dtype.element_ty), mask=valid_slot)

    # ----- (5) index_k -> index_cache page-128 flat scatter -----
    ikout = _gemma_norm_rope_head(
        row + ik_base, ik_norm_w_ptr, cos_row, sin_row, idx_head_dim, half, eps
    )
    di = tl.arange(0, idx_head_dim)
    tl.store(
        index_cache_ptr + slot * idx_head_dim + di,
        ikout.to(index_cache_ptr.dtype.element_ty),
        mask=valid_slot,
    )


@torch.no_grad()
def minimax_m3_fused_qknorm_rope_kv_insert_shuffle(
    qkv: torch.Tensor,  # [num_tokens, q_size + 2*kv_size + iq_size + ik_size]
    q_norm_weight: torch.Tensor,  # [head_dim]
    k_norm_weight: torch.Tensor,  # [head_dim]
    cos_sin_cache: torch.Tensor,  # [max_pos, rotary_dim]
    positions: torch.Tensor,  # [num_tokens] int
    num_heads: int,
    num_kv_heads: int,
    rotary_dim: int,
    eps: float,
    index_q_norm_weight: torch.Tensor,  # [idx_head_dim]
    index_k_norm_weight: torch.Tensor,  # [idx_head_dim]
    num_index_heads: int,
    slot_mapping: torch.Tensor,  # [num_tokens] int64 logical slots
    kv_cache_k: torch.Tensor,  # SHUFFLE K cache [phys, num_kv_heads, head_dim//x, 16, x]
    kv_cache_v: torch.Tensor,  # SHUFFLE V cache [phys, num_kv_heads, 16//x, head_dim, x]
    index_cache: torch.Tensor,  # index K cache, viewable as [-1, idx_head_dim]
    q_out: torch.Tensor,  # [num_tokens, q_size] normed+roped q
    index_q_out: torch.Tensor,  # [num_tokens, iq_size] normed+roped index_q
    idx_head_dim: int,
) -> None:
    """Fused Gemma-RMSNorm + partial-NeoX-RoPE + page-16 SHUFFLE KV insert (Triton).

    One fused kernel doing q/index_q norm+rope (-> q_out/index_q_out), k norm+rope
    + raw v -> SHUFFLE K/V cache, and index_k norm+rope -> page-128 index cache.
    Math matches the AITER fused op oracle; K/V writes match
    ``reshape_and_cache(asm_layout=True)``.
    """
    num_tokens = qkv.shape[0]
    head_dim = q_norm_weight.shape[-1]
    x = 16 // kv_cache_k.element_size()
    assert head_dim == 128, "M3 fused shuffle insert requires head_dim == 128"
    assert kv_cache_k.is_contiguous() and kv_cache_v.is_contiguous()
    assert index_cache.is_contiguous()

    _fused_qknorm_rope_kv_insert_shuffle_kernel[(num_tokens,)](
        qkv,
        q_norm_weight,
        k_norm_weight,
        index_q_norm_weight,
        index_k_norm_weight,
        cos_sin_cache,
        positions,
        slot_mapping,
        q_out,
        index_q_out,
        kv_cache_k,
        kv_cache_v,
        index_cache,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        num_index_heads=num_index_heads,
        head_dim=head_dim,
        idx_head_dim=idx_head_dim,
        rotary_dim=rotary_dim,
        eps=eps,
        row_elems=qkv.shape[1],
        x=x,
        ASM_PAGE=16,
    )


# ---------------------------------------------------------------------------
# Sparse block-table builders: compact selected logical 128-blocks into a
# dense page-16 block_table + context_lens for the paged-attention
# decode/prefill path. Each selected 128-block expands into
# PAGES_PER_SPARSE_BLOCK == 8 contiguous physical 16-pages.
# ---------------------------------------------------------------------------
@triton.jit
def _build_sparse_block_table_kernel(
    t_ptr,  # topk_idx: [1, batch, topk] int32, 0-indexed 128-blocks, -1 pad
    block_table_ptr,  # logical block_table [batch, max_blocks] int32 (128-granularity)
    seq_lens_ptr,  # [batch] int32
    sparse_bt_ptr,  # out: compacted 16-page block_table [batch, topk*8] int32
    sparse_ctx_ptr,  # out: compacted context_lens [batch] int32
    max_topk,
    sm_block_size: tl.constexpr,  # logical sparse block size (128)
    pages_per_block: tl.constexpr,  # 16-pages per sparse block (8)
    block_page_stride: tl.constexpr,  # 16-pages between logical blocks (8 or 16)
    asm_page_size: tl.constexpr,  # physical page size (16)
    stride_tn,
    stride_tk,
    stride_bt_b,
    stride_sbt_b,
    BLOCK_SIZE_T: tl.constexpr,
):
    pid_b = tl.program_id(0)
    seq_len = tl.load(seq_lens_ptr + pid_b)
    # logical 128-block containing the last valid token (the partial tail block).
    last_blk = (seq_len - 1) // sm_block_size
    bt_row = block_table_ptr + pid_b * stride_bt_b
    t_row = t_ptr + pid_b * stride_tn
    sbt_row = sparse_bt_ptr + pid_b * stride_sbt_b

    off_t = tl.arange(0, BLOCK_SIZE_T)
    blk = tl.load(t_row + off_t * stride_tk, mask=off_t < max_topk, other=-1)
    valid = blk >= 0
    is_tail = valid & (blk == last_blk)
    is_full = valid & (blk != last_blk)

    # Stable compaction in units of SPARSE BLOCKS: full blocks first (in
    # selection order), tail block last. Each sparse block then expands to
    # `pages_per_block` physical 16-pages.
    n_full = tl.sum(is_full.to(tl.int32), axis=0)
    n_valid = tl.sum(valid.to(tl.int32), axis=0)
    earlier_full = tl.cumsum(is_full.to(tl.int32), axis=0) - is_full.to(tl.int32)
    slot = tl.where(is_full, earlier_full, n_full)  # tail -> slot n_full

    # logical 128-page id of each selected block -> 8 physical 16-pages:
    #   physical = logical_id * block_page_stride + j
    # block_page_stride == pages_per_block for back-to-back blocks; it is twice
    # that when K and V share a block (the planes are the same buffer half a
    # block apart), so consecutive blocks sit 16 pages apart, each filling 8.
    logical_page = tl.load(bt_row + blk, mask=valid, other=0).to(tl.int32)
    base_phys = logical_page * block_page_stride  # [BLOCK_SIZE_T]
    dst_base = slot * pages_per_block  # [BLOCK_SIZE_T]

    # Write EVERY destination slot so the output buffer can be torch.empty (no
    # memset): valid selected blocks -> their physical pages; all remaining slots
    # (padding beyond n_valid, or BLOCK_SIZE_T > max_topk) -> 0 (an in-bounds page
    # id; masked out by context_lens at attention time). Avoids the per-call
    # torch.zeros memset that dominates at low concurrency.
    for j in range(pages_per_block):
        tl.store(sbt_row + dst_base + j, base_phys + j, mask=valid)
    # zero the unused tail [n_valid*pages_per_block : width).
    n_used = n_valid * pages_per_block
    off_w = tl.arange(0, BLOCK_SIZE_T * pages_per_block)
    tl.store(sbt_row + off_w, tl.zeros_like(off_w), mask=off_w >= n_used)

    # true valid token count: full blocks contribute 128 each, tail the remainder.
    tail_tokens = seq_len - last_blk * sm_block_size
    has_tail = tl.sum(is_tail.to(tl.int32), axis=0) > 0
    ctx = n_full * sm_block_size + tl.where(has_tail, tail_tokens, 0)
    ctx = tl.where(has_tail, ctx, tl.minimum(n_valid * sm_block_size, seq_len))
    tl.store(sparse_ctx_ptr + pid_b, ctx)


@torch.no_grad()
def minimax_m3_build_sparse_block_table(
    topk_idx: torch.Tensor,  # [1, batch, topk] int32 (num_kv_heads == 1)
    block_table: torch.Tensor,  # [batch, max_blocks] int32, logical 128-granularity
    seq_lens: torch.Tensor,  # [batch] int32
    block_page_stride: int = PAGES_PER_SPARSE_BLOCK,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compact per-request selected 128-blocks into a dense 16-page block_table +
    context_lens for `pa_fwd_asm`.

    Each selected logical 128-block expands to its 8 physical 16-pages
    (``logical_id * block_page_stride + j``). ``block_page_stride`` is the
    distance between consecutive logical blocks and defaults to
    ``PAGES_PER_SPARSE_BLOCK``, which is correct for a cache whose blocks are
    back to back; a caller that packs N planes into one block passes
    ``N * PAGES_PER_SPARSE_BLOCK``. The partial tail block is packed last so
    pa_fwd_asm's tail mask (context_lens % 16) lands on it.

    Returns (sparse_bt [batch, topk*8] int32, sparse_ctx_lens [batch] int32).
    The compacted width is fixed (topk*8), so the grid is shape-constant
    (cudagraph-safe).
    """
    assert topk_idx.shape[0] == 1, "ASM PA decode requires num_kv_heads == 1"
    batch = topk_idx.shape[1]
    topk = topk_idx.shape[-1]
    width = topk * PAGES_PER_SPARSE_BLOCK
    # Both buffers are FULLY written by the kernel (sparse_bt: every slot incl.
    # padding -> 0; sparse_ctx: one entry per program), so torch.empty is safe and
    # skips the per-call memset that hurts low-concurrency decode.
    sparse_bt = torch.empty((batch, width), dtype=torch.int32, device=topk_idx.device)
    sparse_ctx = torch.empty((batch,), dtype=torch.int32, device=topk_idx.device)
    _build_sparse_block_table_kernel[(batch,)](
        topk_idx,
        block_table,
        seq_lens,
        sparse_bt,
        sparse_ctx,
        topk,
        SPARSE_BLOCK_SIZE,
        PAGES_PER_SPARSE_BLOCK,
        block_page_stride,
        ASM_PAGE_SIZE,
        topk_idx.stride(1),
        topk_idx.stride(2),
        block_table.stride(0),
        sparse_bt.stride(0),
        BLOCK_SIZE_T=triton.next_power_of_2(topk),
    )
    return sparse_bt, sparse_ctx


# qo_indptr=[0,1,...,total_q] (each token a length-1 segment). Verified: pa_fwd_asm
# honors per-token block_table/context_len indexing under qo_indptr.
#
# Causal: query token at absolute pos p sees keys k_abs <= p. So its effective
# length is p+1: full selected blocks below the self-block (p//128) contribute 128
# each; the self-block (packed LAST so pa_fwd_asm's tail mask lands on it)
# contributes p%128 + 1. Selected blocks above the self-block are causally invalid
# (the causal indexer should not pick them, but we mask defensively by excluding
# any block with blk > p//128).
# ---------------------------------------------------------------------------
@triton.jit
def _build_sparse_block_table_prefill_kernel(
    t_ptr,  # topk_idx: [1, total_q, topk] int32, 0-indexed 128-blocks, -1 pad
    block_table_ptr,  # logical block_table [batch, max_blocks] int32 (128-granularity)
    req_id_ptr,  # [total_q] int32: request index b of each query token (precomputed)
    abs_pos_ptr,  # [total_q] int32: absolute position p of each query token (precomputed)
    sparse_bt_ptr,  # out: compacted 16-page block_table [total_q, topk*8] int32
    sparse_ctx_ptr,  # out: compacted context_lens [total_q] int32
    max_topk,
    sm_block_size: tl.constexpr,  # logical sparse block size (128)
    pages_per_block: tl.constexpr,  # 16-pages per sparse block (8)
    block_page_stride: tl.constexpr,  # 16-pages between logical blocks (8 or 16)
    stride_tn,
    stride_tk,
    stride_bt_b,
    stride_sbt_n,
    BLOCK_SIZE_T: tl.constexpr,
):
    pid_n = tl.program_id(0)  # query token index (global)
    # req_id / abs_pos are layer-invariant and precomputed once in prepare_prefill
    # (numpy, no device sync), reused across all sparse layers -> no per-layer D2H.
    b = tl.load(req_id_ptr + pid_n)
    p = tl.load(abs_pos_ptr + pid_n)
    causal_len = p + 1
    self_blk = p // sm_block_size  # logical block containing this query token

    bt_row = block_table_ptr + b * stride_bt_b
    t_row = t_ptr + pid_n * stride_tn
    sbt_row = sparse_bt_ptr + pid_n * stride_sbt_n

    off_t = tl.arange(0, BLOCK_SIZE_T)
    blk = tl.load(t_row + off_t * stride_tk, mask=off_t < max_topk, other=-1)
    # causal: drop any selected block strictly above the self-block.
    valid = (blk >= 0) & (blk <= self_blk)
    is_tail = valid & (blk == self_blk)
    is_full = valid & (blk < self_blk)

    n_full = tl.sum(is_full.to(tl.int32), axis=0)
    n_valid = tl.sum(valid.to(tl.int32), axis=0)
    earlier_full = tl.cumsum(is_full.to(tl.int32), axis=0) - is_full.to(tl.int32)
    slot = tl.where(is_full, earlier_full, n_full)  # tail -> slot n_full

    logical_page = tl.load(bt_row + blk, mask=valid, other=0).to(tl.int32)
    base_phys = logical_page * block_page_stride
    dst_base = slot * pages_per_block

    # Write EVERY destination slot so the output buffer can be torch.empty (no
    # memset): valid selected blocks -> their physical pages; the unused tail ->
    # 0 (in-bounds page id, masked out by context_lens at attention time).
    for j in range(pages_per_block):
        tl.store(sbt_row + dst_base + j, base_phys + j, mask=valid)
    n_used = n_valid * pages_per_block
    off_w = tl.arange(0, BLOCK_SIZE_T * pages_per_block)
    tl.store(sbt_row + off_w, tl.zeros_like(off_w), mask=off_w >= n_used)

    # full blocks contribute 128 each; tail (self-block) contributes p%128 + 1.
    tail_tokens = causal_len - self_blk * sm_block_size
    has_tail = tl.sum(is_tail.to(tl.int32), axis=0) > 0
    ctx = n_full * sm_block_size + tl.where(has_tail, tail_tokens, 0)
    ctx = tl.where(has_tail, ctx, tl.minimum(n_valid * sm_block_size, causal_len))
    tl.store(sparse_ctx_ptr + pid_n, ctx)


@torch.no_grad()
def minimax_m3_build_sparse_block_table_prefill(
    topk_idx: torch.Tensor,  # [1, total_q, topk] int32 (num_kv_heads == 1)
    block_table: torch.Tensor,  # [batch, max_blocks] int32, logical 128-granularity
    query_req_id: torch.Tensor,  # [total_q] int32, precomputed in prepare_prefill
    query_abs_pos: torch.Tensor,  # [total_q] int32, precomputed in prepare_prefill
    block_page_stride: int = PAGES_PER_SPARSE_BLOCK,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-query-token compacted 16-page block_table + causal context_lens.

    Returns (sparse_bt [total_q, topk*8], sparse_ctx [total_q]). Each query token
    becomes a length-1 "request" for pa_fwd_asm; its causal cutoff (absolute pos
    p, so length p+1) is folded into context_len with the self-block packed last.

    ``query_req_id`` / ``query_abs_pos`` are layer-invariant and built ONCE in
    prepare_prefill (host numpy, no device sync) -> this per-layer build is fully
    on-device with zero D2H.
    """
    assert topk_idx.shape[0] == 1, "ASM PA prefill requires num_kv_heads == 1"
    total_q = topk_idx.shape[1]
    topk = topk_idx.shape[-1]
    device = topk_idx.device

    width = topk * PAGES_PER_SPARSE_BLOCK
    # Fully written by the kernel (every slot incl. padding -> 0; one ctx per
    # program), so torch.empty is safe and skips the per-call memset.
    sparse_bt = torch.empty((total_q, width), dtype=torch.int32, device=device)
    sparse_ctx = torch.empty((total_q,), dtype=torch.int32, device=device)
    _build_sparse_block_table_prefill_kernel[(total_q,)](
        topk_idx,
        block_table,
        query_req_id,
        query_abs_pos,
        sparse_bt,
        sparse_ctx,
        topk,
        SPARSE_BLOCK_SIZE,
        PAGES_PER_SPARSE_BLOCK,
        block_page_stride,
        topk_idx.stride(1),
        topk_idx.stride(2),
        block_table.stride(0),
        sparse_bt.stride(0),
        BLOCK_SIZE_T=triton.next_power_of_2(topk),
    )
    return sparse_bt, sparse_ctx


# ---------------------------------------------------------------------------
# Paged-attention runners over the page-16 SHUFFLE KV cache (fp8|bf16).
# decode + prefill (per-token-as-decode); fp8 selected by the cache dtype.
# ---------------------------------------------------------------------------
@torch.no_grad()
def minimax_m3_sparse_attn_decode_asm(
    q: torch.Tensor,  # [batch, num_heads, head_dim==128]
    k_cache: torch.Tensor,  # SHUFFLE K [num_blocks, num_kv_heads, head_dim//x, 16, x]
    v_cache: torch.Tensor,  # SHUFFLE V [num_blocks, num_kv_heads, 16//x, head_dim, x]
    topk_idx: torch.Tensor,  # [num_kv_heads, batch, topk] int32
    block_table: torch.Tensor,  # [batch, max_blocks] int32, logical 128-granularity
    seq_lens: torch.Tensor,  # [batch] int32
    num_kv_heads: int,
    sm_scale: float,
    output: torch.Tensor,  # [batch, num_heads, head_dim]
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    sparse_bt: torch.Tensor | None = None,  # prebuilt (fused topk) -> skip build
    sparse_ctx: torch.Tensor | None = None,
    block_page_stride: int = PAGES_PER_SPARSE_BLOCK,
    plan_step_owner=None,
) -> None:
    """Block-sparse decode attention over the page-16 SHUFFLE KV cache.

    The lightning-indexer's selected logical 128-blocks are compacted into a
    dense PHYSICAL 16-page block_table (each 128-block -> 8 pages, tail packed
    last) + exact context_lens, then run one row per sequence. A ``sparse_bt`` /
    ``sparse_ctx`` built fused inside the topk merge kernel skips the standalone
    compaction launch.

    Requires per-rank num_kv_heads == 1 (the indexer top-k is per-kv-head; one
    shared block_table cannot express per-kv-head selection) and head_dim == 128.
    """
    if sparse_bt is None or sparse_ctx is None:
        # Standalone (non-fused) build is num_kv_heads==1 only; the fused topk emit
        # is what produces the kv-head-collapsed sparse_bt/ctx for num_kv_heads>1.
        assert num_kv_heads == 1, (
            "minimax_m3_sparse_attn_decode_asm with num_kv_heads>1 requires the "
            "kv-head-encoded sparse_bt/sparse_ctx from the fused topk emit."
        )
        sparse_bt, sparse_ctx = minimax_m3_build_sparse_block_table(
            topk_idx, block_table, seq_lens, block_page_stride=block_page_stride
        )

    # With sparse_local_block >= 1 the tail block is always selected, so every
    # sparse layer of a step (sharing one topk/init/local config) has the same
    # per-row lengths and the FlyDSL plan is refreshed once per step. Callers
    # pass no plan_step_owner otherwise.
    sparse_pa_per_row(
        q,
        k_cache,
        v_cache,
        sparse_bt,
        sparse_ctx,
        num_kv_heads,
        sm_scale,
        output,
        k_scale,
        v_scale,
        plan_step_owner=plan_step_owner,
    )


@torch.no_grad()
def sparse_pa_per_row(
    q: torch.Tensor,  # [total_q, num_heads, head_dim==128]
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    sparse_bt: torch.Tensor,  # [total_q, topk*8] int32 (per-token 16-page table)
    sparse_ctx: torch.Tensor,  # [total_q] int32 (per-token causal ctx)
    num_kv_heads: int,
    sm_scale: float,
    output: torch.Tensor,  # [total_q, num_heads, head_dim]
    k_scale: torch.Tensor | None,
    v_scale: torch.Tensor | None,
    plan_step_owner=None,
    plan_cache_owner=None,
    max_context_length: int | None = None,
) -> None:
    """Run one sparse selection per row, on ASM where it pays and PA decode else.

    ``max_context_length``: an upper bound on every row's length when the caller
    has one (a sliding window). It lets the split heuristic size the partitions
    to the rows instead of the legacy cap of 8, which at a few rows of a few
    thousand keys leaves each CTA 512 keys and most CUs idle.

    A row is a decode sequence or a prefill query token -- both are a length-1
    "sequence" with its own 16-page block_table + context_len, so both halves
    are this one function and the shape alone picks the kernel.

    Prefill was Gluon-only until the pa_fwd_asm "maskless-fp8 NaN at the
    256-token boundary" it was avoiding turned out not to reproduce: 32768 rows
    over every causal length 1..2048 give zero NaN and cos 0.9993 vs gluon.
    """
    from aiter.ops.triton.gluon.pa_decode_gluon import get_recommended_splits

    from atom.model_ops.base_attention import flydsl_row_chunks, run_pa_decode

    assert q.shape[-1] == 128, "Paged attention here requires head_dim == 128."
    # Collapse (token, kv_head) -> row so PA decode sees num_kv_heads_view == 1.
    # sparse_bt/ctx already carry kv-head-encoded page ids (page = phys16*Hkv +
    # kvh), matching the collapsed cache view. Zero-copy; Hkv == 1 is identity.
    assert q.is_contiguous(), "contiguous q required for the kv-head view"
    T, num_q_heads_total, head_size = q.shape
    chunks = (
        flydsl_row_chunks(T, num_kv_heads)
        if envs.ATOM_PA_FLYDSL and not pa_decode_gluon_supports_arch()
        else [(0, T)]
    )
    if len(chunks) > 1:
        # Past one FlyDSL plan's sequences, whole-token chunks, each one plan.
        # Equal chunks share a plan key, so none keeps a step-scoped plan.
        for start, end in chunks:
            seq_slice = slice(start * num_kv_heads, end * num_kv_heads)
            sparse_pa_per_row(
                q[start:end],
                k_cache,
                v_cache,
                sparse_bt[seq_slice],
                sparse_ctx[seq_slice],
                num_kv_heads,
                sm_scale,
                output[start:end],
                k_scale,
                v_scale,
                plan_cache_owner=plan_cache_owner,
                max_context_length=max_context_length,
            )
        return
    g = num_q_heads_total // num_kv_heads
    q_view = q.view(T * num_kv_heads, g, head_size)
    out_view = output.view(T * num_kv_heads, g, head_size)
    # .view, not .reshape: the SHUFFLE slices are contiguous so this is always
    # zero-copy, and a copy would silently break the page-id encoding alignment.
    nph16, _hkv = k_cache.shape[0], k_cache.shape[1]
    k_cache_view = k_cache.view(nph16 * _hkv, 1, *k_cache.shape[2:])
    v_cache_view = v_cache.view(nph16 * _hkv, 1, *v_cache.shape[2:])

    if _sparse_pa_ran_on_asm(
        q_view,
        k_cache_view,
        v_cache_view,
        sparse_bt,
        sparse_ctx,
        k_scale,
        v_scale,
        out_view,
    ):
        return

    num_seqs = T * num_kv_heads
    num_kv_heads_view = 1
    max_context_partition_num = get_recommended_splits(
        num_seqs, num_kv_heads_view, max_context_length=max_context_length
    )
    context_partition_size = 256
    # compute_type / scales follow the actual KV-cache dtype (this helper serves
    # both bf16 and fp8); the scale tensor collapses like the cache.
    is_fp8 = _is_fp8_kv_cache_tensor(k_cache)
    compute_type = aiter.dtypes.fp8 if is_fp8 else torch.bfloat16
    if is_fp8 and k_scale is not None:
        pbs = k_scale.shape[-1]
        pa_k_scale = k_scale.view(nph16 * _hkv, 1, pbs).unsqueeze(-1)
        pa_v_scale = v_scale.view(nph16 * _hkv, 1, pbs).unsqueeze(-1)
    else:
        pa_k_scale = pa_v_scale = None
    run_pa_decode(
        output=out_view,
        q=q_view,
        k_cache=k_cache_view,
        v_cache=v_cache_view,
        context_lens=sparse_ctx,
        block_tables=sparse_bt,
        softmax_scale=sm_scale,
        max_seqlen_q=1,
        max_context_partition_num=max_context_partition_num,
        context_partition_size=context_partition_size,
        compute_type=compute_type,
        q_scale=None,
        k_scale=pa_k_scale,
        v_scale=pa_v_scale,
        alibi_slopes=None,
        sinks=None,
        sliding_window=-1,
        ps=True,
        plan_step_owner=plan_step_owner,
        plan_cache_owner=plan_cache_owner,
        # Bounded topk window per row: keep the static split cap.
        plan_partition_cap=max_context_partition_num,
    )


@functools.cache
def _fp8_output_plan_budget(device) -> int:
    """The FlyDSL plan's workgroup budget for a sparse PA writing FP8: six per CU.

    With aiter's default, two per CU, a call whose rows x split pass it gets
    fewer partitions than the split asks for and a slower merge, which for an
    FP8 output also quantizes in a launch of its own. One MI455X (256 CUs),
    FP8 KV, 2048-token windows, us per call, default -> six per CU (median of
    7, interleaved, CUDA graphs): decode rows 72 9.12 -> 6.08, 96 9.85 -> 8.12,
    160 11.43 -> 8.35, 192 13.53 -> 10.52, 240 14.45 -> 11.11, 256 13.39 ->
    12.73, 320 21.28 -> 14.23, 384 22.16 -> 14.84; prefill 300 rows 16.31 ->
    15.61; within 1% at 1-64, 128 and 512 decode rows and 600 prefill rows.
    """
    return 6 * torch.cuda.get_device_properties(device).multi_processor_count


@torch.no_grad()
def sparse_pa_fp8_per_row(
    q: torch.Tensor,  # [rows, num_heads, head_dim==128], one KV head
    k_cache: torch.Tensor,  # FP8 page-16 SHUFFLE [pages, 1, ...], as above
    v_cache: torch.Tensor,
    sparse_bt: torch.Tensor,  # [>= rows, topk*8] int32
    sparse_ctx: torch.Tensor,  # [>= rows] int32
    sm_scale: float,
    output: torch.Tensor,  # [rows, num_heads, head_dim]: the layout, not written
    k_scale: torch.Tensor | None,
    v_scale: torch.Tensor | None,
    quantized_output: torch.Tensor,  # OCP FP8, q's rows then any pad rows
    output_scale: torch.Tensor,  # FP32 [quantized_output rows, 1]
    plan_step_owner=None,
    plan_cache_owner=None,
) -> None:
    """``sparse_pa_per_row`` writing o_proj's per-token FP8 input instead, in
    FlyDSL's paged decode (aiter #7401), with the pad rows past q's written as
    FP8 zeros with a unit descale. On a plan whose epilogue aiter quantizes
    (one partition, or a cluster merge with one sequence per cluster) the PA
    launch does both and stores no BF16. On any other plan, e.g. clusters
    shared by several sequences (more than 15 rows per 16 CUs: past 240 decode
    rows on 256 CUs, as at 320), aiter stores BF16 to a buffer of its own, then
    quantizes it and fills the pad rows in separate launches.

    Only for ``SparseMHAPagedAttentionImpl.supports_output_quant``: an FP8 KV,
    one KV head (a token's row is then one PA sequence, which its one descale
    covers) and a GPU without gluon, whose sparse PA is FlyDSL's on every call.
    A separate entry so that every call without an FP8 output runs
    ``sparse_pa_per_row`` -> ``run_pa_decode`` unchanged.
    """
    from aiter.ops.flydsl.pa_decode import pa_decode
    from aiter.ops.triton.gluon.pa_decode_gluon import get_recommended_splits

    from atom.model_ops.base_attention import (
        _flydsl_context_bound,
        _flydsl_plan_scratch,
        _flydsl_prepare_explicit_plan,
    )

    rows, group, head_dim = q.shape
    bound = _flydsl_context_bound(None, sparse_bt, k_cache)
    plan = _flydsl_prepare_explicit_plan(
        q=q,
        k_cache=k_cache,
        context_lens=sparse_ctx,
        num_seqs=rows,
        query_length=1,
        # the static split cap of `sparse_pa_per_row`, with the budget above
        plan_partition_cap=get_recommended_splits(rows, 1),
        plan_workgroup_budget=_fp8_output_plan_budget(q.device),
        context_bound=bound,
        existing_plan=None,
        plan_step_owner=plan_step_owner,
        plan_cache_owner=plan_cache_owner,
    )
    exp_sums, max_logits, tmp = _flydsl_plan_scratch(
        plan, 1, group, head_dim, output.dtype, q.device, plan_cache_owner
    )
    if k_scale is not None:  # per-page scales, collapsed as the cache
        k_scale = k_scale.view(-1, 1, k_scale.shape[-1], 1)
        v_scale = v_scale.view(-1, 1, v_scale.shape[-1], 1)
    pa_decode(
        output,
        q,
        k_cache,
        v_cache,
        sparse_ctx[:rows],
        sparse_bt[:rows],
        sm_scale,
        1,
        context_partition_size=256,
        compute_type=aiter.dtypes.fp8,
        key_scale=k_scale,
        value_scale=v_scale,
        exp_sums=exp_sums,
        max_logits=max_logits,
        temporary_output=tmp,
        sliding_window=0,
        work_plan=plan,
        max_context_length=bound,
        quantized_output=quantized_output.view(-1, group, head_dim),
        output_scale=output_scale,
        store_output=False,
        quantized_pad_rows=quantized_output.shape[0] - rows,
    )


@torch.no_grad()
def minimax_m3_sparse_attn_prefill_asm(
    q: torch.Tensor,  # [total_q, num_heads, head_dim==128]
    k_cache: torch.Tensor,  # SHUFFLE K [num_blocks, num_kv_heads, head_dim//x, 16, x]
    v_cache: torch.Tensor,  # SHUFFLE V [num_blocks, num_kv_heads, 16//x, head_dim, x]
    topk_idx: torch.Tensor,  # [num_kv_heads, total_q, topk] int32
    block_table: torch.Tensor,  # [batch, max_blocks] int32, logical 128-granularity
    query_req_id: (
        torch.Tensor | None
    ),  # [total_q] int32, precomputed in prepare_prefill
    query_abs_pos: (
        torch.Tensor | None
    ),  # [total_q] int32, precomputed in prepare_prefill
    qo_indptr: torch.Tensor | None,  # [total_q+1] int32, per-token CSR (precomputed)
    num_kv_heads: int,
    sm_scale: float,
    output: torch.Tensor,  # [total_q, num_heads, head_dim]
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    cu_seqlens_q: torch.Tensor | None = None,  # [batch+1] int32, for the fallback
    prefix_lens: torch.Tensor | None = None,  # [batch] int32, for the fallback
    sparse_bt: torch.Tensor | None = None,  # prebuilt (fused topk) -> skip build
    sparse_ctx: torch.Tensor | None = None,
    block_page_stride: int = PAGES_PER_SPARSE_BLOCK,
    plan_step_owner=None,
    plan_cache_owner=None,
) -> None:
    """Block-sparse PREFILL via AITER ASM pa_fwd_asm, per-token-as-decode.

    Each query token is a length-1 segment (qo_indptr=[0..total_q], max_qlen=1)
    with its own causal-capped block_table/context_len. The per-token metadata
    (query_req_id, query_abs_pos, qo_indptr) is layer-invariant and built once in
    prepare_prefill, so the hot path has zero host sync. Requires per-rank
    num_kv_heads == 1 and head_dim == 128.

    Fallback: if the precomputed metadata is None (e.g. spec-decode prefill paths
    that don't populate it), derive it on-device, SYNC-FREE, via searchsorted /
    arange (no .item(), no GPU repeat_interleave).

    ``plan_step_owner``: the step's prefill metadata, passed only while every
    sparse layer of the step has the same per-row lengths, i.e. while
    ``local_blocks >= 1`` keeps the tail block selected (one model-wide
    topk/init/local config). The FlyDSL plan is then refreshed once per step;
    otherwise pass None, or later layers run on the first layer's lengths.
    """
    total_q = q.shape[0]
    device = q.device
    if qo_indptr is None:
        qo_indptr = torch.arange(total_q + 1, dtype=torch.int32, device=device)

    if sparse_bt is None or sparse_ctx is None:
        # Non-fused fallback build is per-token (num_kv_heads==1) only; num_kv_heads>1
        # requires the kv-head-encoded sparse_bt/ctx from the fused topk emit.
        assert num_kv_heads == 1, (
            "minimax_m3_sparse_attn_prefill_asm with num_kv_heads>1 requires the "
            "kv-head-encoded sparse_bt/sparse_ctx from the fused topk emit."
        )
        if query_req_id is None or query_abs_pos is None:
            # Sync-free on-device derivation: req_id[n] = #(cu_seqlens_q[1:] <= n),
            # abs_pos[n] = prefix_lens[req] + (n - cu_seqlens_q[req]).
            assert cu_seqlens_q is not None and prefix_lens is not None
            pos = torch.arange(total_q, dtype=torch.int32, device=device)
            query_req_id = torch.searchsorted(
                cu_seqlens_q[1:].contiguous(), pos, right=True
            ).to(torch.int32)
            query_abs_pos = (
                prefix_lens[query_req_id] + (pos - cu_seqlens_q[query_req_id])
            ).to(torch.int32)
        sparse_bt, sparse_ctx = minimax_m3_build_sparse_block_table_prefill(
            topk_idx,
            block_table,
            query_req_id,
            query_abs_pos,
            block_page_stride=block_page_stride,
        )

    sparse_pa_per_row(
        q,
        k_cache,
        v_cache,
        sparse_bt,
        sparse_ctx,
        num_kv_heads,
        sm_scale,
        output,
        k_scale,
        v_scale,
        plan_step_owner=plan_step_owner,
        plan_cache_owner=plan_cache_owner,
    )
