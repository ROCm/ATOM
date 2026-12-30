# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Block-sparse attention over MiniMax-M3's NVFP4 sparse K/V, two layouts.

* ``--kv-cache-dtype nvfp4`` (gfx950): aiter's ``sparse_pa_nvfp4_{decode,prefill}``
  (``aiter.ops.flydsl``), called straight from the attention impl, over one page
  buffer per layer. Only :func:`prefill_row_positions` lives here: the (request,
  causal key count) of each prefill row, built once per step.
* ``ATOM_M3_SPARSE_KV_NVFP4=1`` under ``--kv-cache-dtype fp8`` (gfx1250 first): the
  rest of this module, described below.

The cache is the NVFP4 layout of ``index_fp4`` per kv head:

- ``k_payload`` / ``v_payload`` ``[blocks, Hkv, 128, D // 2]`` uint8,
- ``k_scale`` / ``v_scale`` ``[blocks, Hkv, 128, D // 16]`` uint8 (E4M3).

A row is a decode query row or a prefill query token. It attends the top-k
128-blocks the indexer picked for it, addressed through its request's block
table, up to its own causal length. This module maps ATOM's batch onto its
per-row (request, causal length) arguments.

gfx950 runs the Gluon kernel of ``nvfp4_kernels.decode`` over the top-k ids.
gfx1250 runs aiter's FlyDSL paged decode, the operator the FP8 sparse path
runs there, with its NVFP4 K/V: like the FP8 path, every row (and kv head) is
a length-1 sequence with its own compacted table of selected pages, and the
plan's partitions merge in the kernel or the reducer. The top-k selectors emit
that table in the launch that selects (``emit_pages_per_block`` =
``NVFP4_PAGES_PER_BLOCK``); ``nvfp4_page_table`` builds it for the selectors
that do not. Like the FP8 path it can also write o_proj's per-token FP8 input
(``quantized_output``), split the same way. aiter decides which shapes it serves.
"""

import functools
import logging
import math

import torch
import triton
import triton.language as tl
from aiter.jit.utils.chip_info import get_gfx

from atom.model_ops import ext_kernels
from atom.model_ops.minimax_m3.nvfp4_kernels.nvfp4 import Nvfp4Cache
from atom.utils import envs

logger = logging.getLogger("atom")

BLOCK = 128  # sparse block == cache page


@functools.cache
def _gluon_kernel() -> bool:
    """gfx950 runs the Gluon kernel over top-k ids (``nvfp4_kernels.decode``,
    CDNA4 MFMA and buffer loads); gfx1250 aiter's FlyDSL paged decode over
    ``nvfp4_page_table``."""
    return get_gfx() == "gfx950"


def reads_page_table() -> bool:
    """Whether the attention reads a page-128 table (gfx1250's paged decode),
    which the selectors then emit, or only the top-k ids (gfx950's Gluon kernel)."""
    return not _gluon_kernel()


def check_nvfp4_sparse_attention(q, k_payload, k_scale, v_payload, v_scale, topk_idx):
    """gfx950: raise unless the Gluon kernel serves these shapes (16 q heads per
    kv head, head dim 128, 128-token pages). The shapes are fixed per deployment,
    so one call per layer at its first forward is enough. gfx1250: nothing to
    check here; aiter's paged decode refuses what it does not serve."""
    if not _gluon_kernel():
        return
    from atom.model_ops.minimax_m3.nvfp4_kernels.decode import can_use_nvfp4_decode

    k = Nvfp4Cache(payload=k_payload, scales=k_scale)
    v = Nvfp4Cache(payload=v_payload, scales=v_scale)
    if not can_use_nvfp4_decode(q, k, v, topk_idx, BLOCK):
        raise ValueError(
            "ATOM_M3_SPARSE_KV_NVFP4: the NVFP4 attention kernel needs "
            f"16 q heads per kv head and head dim 128; got q {tuple(q.shape)}, "
            f"k payload {tuple(k_payload.shape)} (e.g. MiniMax-M3.1 at TP4)."
        )


@triton.jit
def _page_table_kernel(
    topk_ptr,  # [Hkv, rows, topk] logical block ids, -1 padded
    block_table_ptr,  # [reqs, max_blocks] physical page of each logical block
    row_req_ptr,  # [rows]
    row_seq_ptr,  # [rows] causal length
    table_ptr,  # out [rows * Hkv, topk] page ids of the (page, kv head) view
    ctx_ptr,  # out [rows * Hkv] tokens to attend
    topk,
    stride_t_h,
    stride_t_n,
    stride_bt,
    NUM_KV_HEADS: tl.constexpr,
    TOPK_P: tl.constexpr,
):
    row = tl.program_id(0)
    kvh = tl.program_id(1)
    seq = tl.load(row_seq_ptr + row)
    req = tl.load(row_req_ptr + row).to(tl.int64)
    off = tl.arange(0, TOPK_P)
    blk = tl.load(
        topk_ptr + kvh * stride_t_h + row * stride_t_n + off,
        mask=off < topk,
        other=-1,
    )
    # The block holding the row's last token; blocks past it hold no visible
    # token. A zero-length (padding) row selects nothing, whatever its list.
    self_blk = (tl.maximum(seq, 1) - 1) // 128
    valid = (blk >= 0) & (blk <= self_blk) & (seq > 0)
    is_tail = valid & (blk == self_blk)
    is_full = valid & (blk < self_blk)
    n_full = tl.sum(is_full.to(tl.int32), axis=0)
    has_tail = tl.sum(is_tail.to(tl.int32), axis=0) > 0
    # Full blocks first in selection order, the partial tail block last: the
    # paged decode masks a sequence's tokens past its length, which then fall
    # in the tail block only.
    slot = tl.where(is_full, tl.cumsum(is_full.to(tl.int32), axis=0) - 1, n_full)
    slot = tl.where(valid, slot, -1)
    page = tl.load(block_table_ptr + req * stride_bt + blk, mask=valid, other=0)
    page = page * NUM_KV_HEADS + kvh
    # Gather, not scatter: entry j is the page whose slot is j. Unused slots
    # hold page 0 (never read), so every slot is written and the table needs no
    # memset.
    hit = slot[None, :] == off[:, None]
    compact = tl.sum(tl.where(hit, page[None, :], 0), axis=1)
    out_row = row * NUM_KV_HEADS + kvh
    tl.store(table_ptr + out_row.to(tl.int64) * topk + off, compact, mask=off < topk)
    ctx = n_full * 128 + tl.where(has_tail, seq - self_blk * 128, 0)
    tl.store(ctx_ptr + out_row, ctx)


def nvfp4_page_table(
    topk_idx: torch.Tensor,  # [Hkv, rows, topk] int32 block ids, -1 right-padded
    block_table: torch.Tensor,  # [reqs, max_blocks] int32
    row_req: torch.Tensor,  # [rows]
    row_seq_len: torch.Tensor,  # [rows]
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """gfx1250: the paged decode's per-(row, kv head) compacted page table
    ``[rows * Hkv, topk]`` and lengths ``[rows * Hkv]``, page ``p * Hkv + h`` of
    the ``[pages * Hkv, 1, ...]`` cache view; the attention of every sparse layer
    sharing the top-k reads it. gfx950 reads the top-k ids: (None, None)."""
    if _gluon_kernel():
        return None, None
    num_kv_heads, rows, topk = topk_idx.shape
    table = torch.empty(
        rows * num_kv_heads, topk, dtype=torch.int32, device=topk_idx.device
    )
    ctx = torch.empty(rows * num_kv_heads, dtype=torch.int32, device=topk_idx.device)
    if rows:
        assert topk_idx.stride(-1) == 1 and block_table.stride(-1) == 1
        _page_table_kernel[(rows, num_kv_heads)](
            topk_idx,
            block_table,
            row_req,
            row_seq_len,
            table,
            ctx,
            topk,
            topk_idx.stride(0),
            topk_idx.stride(1),
            block_table.stride(0),
            NUM_KV_HEADS=num_kv_heads,
            TOPK_P=triton.next_power_of_2(topk),
        )
    return table, ctx


@functools.cache
def _cluster_resident_rows(device) -> int:
    """Sequences (one KV head each) whose workgroup clusters all stay resident:
    gfx1250 keeps 15 clusters per 16 CUs, whatever their size."""
    return torch.cuda.get_device_properties(device).multi_processor_count * 15 // 16


def fused_reduce_split(seqs: int, device) -> tuple[int, int | None, int, int]:
    """(partitions, workgroup budget, page groups, rows a cluster) of the
    decode rows when ``ATOM_M3_PA_FUSED_REDUCE`` merges the top-k window inside
    the paged attention instead of the PS reduce kernel.

    While every row's cluster stays resident (gfx1250: 15 clusters a 16 CUs) a
    row's pages split over a cluster of P CTAs that merge on chip; past that
    one CTA a row, whose four wave groups split its pages and merge in LDS.
    MI455X, C64 decode, CUDA graph, us/layer (fused vs the split path today):
    rows 32: 4.6 vs 5.1 (cluster8), 64: 5.1 vs 6.5 (cluster4, two wave groups),
    80: 6.3 vs 8.5, 128: 6.9 vs 8.6, 192: 8.5 vs 13.0 (cluster4).

    Past the resident bound, clusters of four rows (``cluster_rows``) while
    those stay resident, then one CTA a row (a planned direct output: aiter's
    plan-free one is wrong, see ``_flydsl_attention``). MI455X, DEP4 rank
    decode (N requests x 8 rows x 4 KV heads, top-16), hipgraph of 16 layers,
    us a launch, all against an FP32 reference at the MXFP8 output's floor:
    256 sequences 9.2 (P 4 x 4 rows; one CTA a row, 4 wave groups: 11.8), 384:
    14.2 (P 2 x 4 rows; 15.6), 1024: 28.0 (one CTA a row, one wave group; 4
    groups: 46.5)."""
    cus = torch.cuda.get_device_properties(device).multi_processor_count
    resident = cus * 15 // 16
    if seqs * 8 <= cus:
        return 8, 8 * seqs, 1, 1
    if seqs * 4 <= cus:
        return 4, 4 * seqs, 2, 1
    if seqs <= resident:
        return 4, 4 * seqs, 1, 1
    if seqs <= 4 * resident:
        partitions = 4 if seqs <= cus else 2
        return partitions, partitions * seqs, 1, 4
    return 1, None, 1, 1


# Tokens a reuse CTA takes when ATOM_M3_SPARSE_PREFILL_REUSE_TQ is 0: each
# implementation's measured choice (v2 the M3.1 D recipe's, v3 aiter's
# `M31_PREFILL_CALL`).
PREFILL_REUSE_TILE_ROWS = {"v1": 4, "v2": 2, "v3": 8}


def prefill_tile_rows() -> int:
    """The consecutive rows a CTA of the reuse kernel takes."""
    return envs.ATOM_M3_SPARSE_PREFILL_REUSE_TQ or PREFILL_REUSE_TILE_ROWS.get(
        envs.ATOM_M3_SPARSE_PREFILL_REUSE_IMPL, 4
    )


@functools.cache
def _prefill_reuse_impl(bounded: bool = False):
    """The reuse kernel's implementation keywords (``ATOM_M3_SPARSE_PREFILL_REUSE_IMPL``
    and ``_OPTS``, the compile options of that implementation: aiter's ``v2=`` or
    ``v3=`` dict); empty for the default v1. ``p_bf16`` only for a layer whose scores
    are ``bounded`` (`score_bound`)."""
    impl = envs.ATOM_M3_SPARSE_PREFILL_REUSE_IMPL
    if impl == "v1":
        return {}
    opts = {}
    for item in filter(None, envs.ATOM_M3_SPARSE_PREFILL_REUSE_OPTS.split(",")):
        k, v = item.split("=")
        opts[k.strip()] = int(v)
    if not bounded:
        opts.pop("p_bf16", None)
    return {"impl": impl, impl: opts}


# How much longer than the normalised one the K a score is taken from can be: NVFP4
# (the scale of a group of 16 is E4M3 of a sixth of its largest value, the codes the
# nearest of 0 .. 6) lengthens a group by up to 1.19, the BF16 roundings of q, k, cos
# and sin both vectors by 1.012 together.
_ROUNDING_GROWTH = 1.21


def score_bound(q_gain: torch.Tensor, k_gain: torch.Tensor, sm_scale: float) -> float:
    """How far from 0 a score of a layer can lie, in log2 units, whatever its input: q
    and k leave their RMS norms no longer than sqrt(D) times the largest gain ``1 + w``
    (``[D]`` each), and RoPE only turns them. Reads the weights: one sync."""
    longest = q_gain.float().abs().max() * k_gain.float().abs().max()
    bits = sm_scale * math.log2(math.e) * q_gain.numel()
    return float(longest) * bits * _ROUNDING_GROWTH


def wants_free_p() -> bool:
    """Whether the options ask for P = 2**score (v3's ``p_bf16``)."""
    v3 = _prefill_reuse_impl(True).get("v3")
    return bool(v3 and v3.get("p_bf16"))


@functools.cache
def _free_p_limit() -> float | None:
    """How far from 0 aiter's kernel lets a score lie with ``p_bf16``; None where it has
    no such option. Asked once."""
    try:
        kernel = ext_kernels.aiter("ops.flydsl.kernels.pa_sparse_prefill_nvfp4_v3")
        return kernel.SCORE_BOUND
    except (ImportError, AttributeError):
        logger.info("p_bf16 declined: this aiter's sparse prefill has no such option")
        return None


def free_p_bounded(bound: float) -> bool:
    """Whether a layer whose scores lie within ``bound`` of 0 takes ``p_bf16``."""
    if not wants_free_p():
        return False
    limit = _free_p_limit()
    return limit is not None and bound <= limit  # False for a NaN


def prefill_free_p(rows: int, num_kv_heads: int) -> bool:
    """Whether a prefill of ``rows`` tokens is one that v3 itself runs (aiter gives the
    smaller grids to v2)."""
    default = ext_kernels.aiter("ops.flydsl.pa_sparse_prefill").V3_MIN_CTAS
    v3 = _prefill_reuse_impl(True).get("v3") or {}
    ctas = -(-rows // prefill_tile_rows()) * num_kv_heads
    return wants_free_p() and ctas >= v3.get("min_ctas", default)


# The most rows of an XCD that ATOM_M3_PA_EVEN_XCDS was measured with
EVEN_ROWS_MOST = 12

_even_logged: set[bool] = set()


def _even_rows(rows: int, rows_per_request: int, xcds: int) -> int:
    """ATOM_M3_PA_EVEN_XCDS: the consecutive decode rows an XCD takes when all of them
    take as many, or 0 where a request's rows stay on one XCD.

    The launch pads its grid to whole rounds of the XCDs and ends with the fullest one:
    whole requests of 8 rows leave 8 rows on it at 1-8 requests and 16 at 9-16, an equal
    share one row a request. Taken where that is at least two rows less (at 7 and 15
    requests it is one) and at most ``EVEN_ROWS_MOST``. MI455X TP4, M3.1's decode graphs
    of 8 rows a request behind the candidate exchange: a layer was faster than with whole
    requests at every row count measured (8 to 48, 72, 80 and 96), and at 56 rows, which
    are not taken, only slightly."""
    even = -(-rows // xcds)
    whole = -(-rows // (rows_per_request * xcds)) * rows_per_request
    taken = whole - even > 1 and even <= EVEN_ROWS_MOST
    if taken not in _even_logged:
        _even_logged.add(taken)
        if taken:
            logger.info(
                "ATOM_M3_PA_EVEN_XCDS armed: the decode rows are dealt evenly to the "
                "XCDs (first: %d rows, %d an XCD)",
                rows,
                even,
            )
        else:
            logger.info(
                "ATOM_M3_PA_EVEN_XCDS declined, a request's rows stay on one XCD: %d "
                "rows, %d on the fullest XCD, %d if dealt evenly",
                rows,
                whole,
                even,
            )
    return even if taken else 0


def _pa_placement(rows, num_kv_heads, rows_per_request, cluster_rows):
    """The plan-free launch's XCD placement: a request's rows (all its KV
    heads) on one XCD; with several KV heads a row, head-major and an equal
    contiguous share an XCD instead, so a (request, KV head)'s rows share an
    XCD without padding the grid -- one request's 4 KV heads x 8 rows would
    otherwise put 32 sequences (256 cluster CTAs) on one XCD and pad the grid
    to all eight. Placement only: the same bytes."""
    from aiter.jit.utils.chip_info import get_num_xcds

    seqs = rows * num_kv_heads
    xcds = get_num_xcds()
    if (
        num_kv_heads > 1
        and rows_per_request > 1
        and rows % rows_per_request == 0
        and cluster_rows == 1
        and xcds > 1
        and seqs % xcds == 0
    ):
        return {
            "xcd_rows": seqs // xcds,
            "head_rows": rows_per_request,
            "head_kv": num_kv_heads,
        }
    if cluster_rows == 1 and envs.ATOM_M3_PA_XCD_ROWS > 0:
        # A fixed share a XCD instead of a request's rows: 1-4 requests' rows
        # then fill 2-8 XCDs instead of the first 1-4 (ATOM_M3_PA_XCD_ROWS).
        return {"xcd_rows": envs.ATOM_M3_PA_XCD_ROWS}
    if (
        envs.ATOM_M3_PA_EVEN_XCDS
        and num_kv_heads == cluster_rows == 1
        and rows_per_request > 1
    ):
        even = _even_rows(rows, rows_per_request, xcds)
        if even:
            return {"xcd_rows": even}
    return {"xcd_rows": rows_per_request * num_kv_heads}


def _flydsl_attention(
    q, k_payload, k_scale, v_payload, v_scale, table, ctx, sm_scale,
    plan_step_owner, plan_cache_owner,
    quantized_output=None, output_scale=None, quantized_direct=True,
    rows_per_request=0, output=None, bounded=False,
):  # fmt: skip
    """aiter's FlyDSL paged decode over the NVFP4 cache, one length-1 sequence a
    (row, kv head), planned and scratch-cached like the FP8 sparse path's.

    ``quantized_output`` / ``output_scale``: o_proj's FP8 input, written by the
    attention's epilogue instead of the BF16 output (rows past q's are a padded
    token bucket's, written inert). FP32 ``[rows, 1]`` per-token descales (one
    kv head a rank: a token's scale spans every head) are split as
    ``sparse_attn.sparse_pa_per_row`` splits the FP8 path's: prefill rows
    (``quantized_direct``) one task a row, decode rows a cluster of eight. E8M0
    ``[rows, heads * D // 32]`` MXFP8 scales keep the BF16 output's split: aiter
    writes them in every output mode, bit for bit the BF16 output quantized as
    o_proj's ``quantize_fp8`` would. A group of 32 never spans two heads, so
    with several kv heads the (row, kv head) sequences write the row-major
    values and scales through ``[rows * Hkv, group * D // 32]`` views."""
    from aiter.ops.flydsl.pa_decode import pa_decode

    pa_decode_m31 = ext_kernels.aiter("ops.flydsl.pa_decode_m31").pa_decode_m31
    from aiter.ops.triton.gluon.pa_decode_gluon import get_recommended_splits

    from atom.model_ops.base_attention import (
        _flydsl_plan_scratch,
        _flydsl_prepare_explicit_plan,
        flydsl_row_chunks,
    )

    rows, num_q_heads, head_dim = q.shape
    pages, num_kv_heads = k_payload.shape[:2]
    group = num_q_heads // num_kv_heads
    seqs = rows * num_kv_heads
    if output is None:  # else a chunk's rows of the caller's output
        output = torch.empty_like(q)
    quant_args = {}
    mxfp8 = quantized_output is not None and output_scale.dtype != torch.float32
    if quantized_output is not None:
        assert (
            mxfp8 or num_kv_heads == 1
        ), "per-token o_proj quantization needs one kv head"
        quantized_view = quantized_output.view(-1, group, head_dim)
        quant_seqs = quantized_view.shape[0]
        pad_rows = quant_seqs - seqs
        assert pad_rows >= 0 and output_scale.shape[0] * num_kv_heads == quant_seqs
        quant_args = {
            "quantized_output": quantized_view,
            # A sequence's slice of its row's scales (MXFP8).
            "output_scale": (
                output_scale.view(quant_seqs, -1) if mxfp8 else output_scale
            ),
            # Nothing reads the BF16 output.
            "store_output": False,
            "quantized_pad_rows": pad_rows,
        }
    if seqs == 0:
        if quantized_output is not None:
            from atom.model_ops.base_attention import fill_unit_scale

            quantized_output.zero_()
            fill_unit_scale(output_scale)
        return output
    # (row, kv head) -> sequence, as the FP8 path collapses them; zero-copy
    # (.view raises rather than copy, which would break the page encoding).
    q_view = q.view(seqs, group, head_dim)
    out_view = output.view(seqs, group, head_dim)
    caches = [
        t.view(pages * num_kv_heads, 1, *t.shape[2:])
        for t in (k_payload, v_payload, k_scale, v_scale)
    ]
    k_view, v_view = caches[0], caches[1]
    ks_view, vs_view = (t.view(torch.float8_e4m3fn) for t in caches[2:])
    if (
        quantized_direct
        # The BF16 output, or o_proj's MXFP8 input (E8M0 scales, any number of
        # kv heads); the per-token FP32 FP8 output keeps the paged decode.
        and (quantized_output is None or mxfp8)
        and envs.ATOM_M3_SPARSE_PREFILL_REUSE
        and rows >= envs.ATOM_M3_SPARSE_PREFILL_REUSE_MIN_ROWS
    ):
        pa_sparse_prefill_nvfp4 = ext_kernels.aiter(
            "ops.flydsl.pa_sparse_prefill"
        ).pa_sparse_prefill_nvfp4
        pa_sparse_prefill_nvfp4_supported = ext_kernels.aiter(
            "ops.flydsl.pa_sparse_prefill"
        ).pa_sparse_prefill_nvfp4_supported

        if pa_sparse_prefill_nvfp4_supported(q_view, k_view, table):
            # Prefill rows: a CTA walks the union of a tile of consecutive
            # tokens' pages once (aiter `pa_sparse_prefill_nvfp4`), instead of a
            # CTA a token gathering its own 16 pages.
            mx_args = {}
            if quantized_output is not None:
                mx_args = {
                    "quantized_output": quant_args["quantized_output"],
                    "output_scale": quant_args["output_scale"],
                    "quantized_pad_rows": quant_args["quantized_pad_rows"],
                }
            pa_sparse_prefill_nvfp4(
                out_view,
                q_view,
                k_view,
                v_view,
                ks_view,
                vs_view,
                table,
                ctx,
                sm_scale,
                kv_heads=num_kv_heads,
                tile_rows=prefill_tile_rows(),
                **mx_args,
                **_prefill_reuse_impl(bounded),
            )
            return output
    chunks = flydsl_row_chunks(rows, num_kv_heads)
    if len(chunks) > 1:
        # Past one plan's sequences (PP x TP1 prefill keeps every KV head),
        # whole-token chunks, one plan each. Equal chunks share a plan key, so
        # none keeps the step's plan: it would hold another chunk's lengths.
        for start, end in chunks:
            tail = None if end == rows else end  # a padded bucket's rows
            seq_slice = slice(start * num_kv_heads, end * num_kv_heads)
            _flydsl_attention(
                q[start:end], k_payload, k_scale, v_payload, v_scale,
                table[seq_slice], ctx[seq_slice], sm_scale, None, plan_cache_owner,
                None if quantized_output is None else quantized_output[start:tail],
                None if output_scale is None else output_scale[start:tail],
                quantized_direct, rows_per_request, output[start:end],
            )  # fmt: skip
        return output
    # The FP8 sparse path's split: a bounded top-k window per row.
    partitions = get_recommended_splits(seqs, 1)
    workgroup_budget = None
    page_groups = None
    cluster_rows = 1
    # ATOM_M3_PA_FUSED_REDUCE: aiter's MiniMax-M3.1 paged decode module
    # (page groups, plan-free cluster merges, head-major dispatch)
    fused = False
    if (
        envs.ATOM_M3_PA_FUSED_REDUCE
        and not quantized_direct
        and (quantized_output is None or output_scale.dtype != torch.float32)
    ):
        # Decode rows (a full top-k window each) merge their partitions in the
        # paged attention: clusters while every row's cluster is resident, else
        # one CTA a row whose wave groups split its pages.
        partitions, workgroup_budget, page_groups, cluster_rows = fused_reduce_split(
            seqs, q.device
        )
        fused = bool(page_groups)
    elif quantized_output is not None and output_scale.dtype == torch.float32:
        # The FP8 epilogue is in the one-task (direct) and cluster-of-8 output
        # modes; any other mode the plan picks quantizes after the BF16 output
        # inside aiter (`sparse_pa_per_row` explains the choice).
        if quantized_direct:
            partitions = 1
        elif seqs <= _cluster_resident_rows(q.device):
            partitions, workgroup_budget = 8, 8 * seqs
    context_bound = table.shape[1] * BLOCK
    plan = _flydsl_prepare_explicit_plan(
        q=q_view,
        k_cache=k_view,
        context_lens=ctx,
        num_seqs=seqs,
        query_length=1,
        plan_partition_cap=partitions,
        context_bound=context_bound,
        existing_plan=None,
        plan_step_owner=plan_step_owner,
        plan_cache_owner=plan_cache_owner,
        plan_workgroup_budget=workgroup_budget,
        m31=fused,
    )
    exp_sums, max_logits, partials = _flydsl_plan_scratch(
        plan, 1, group, head_dim, q.dtype, q.device, plan_cache_owner=plan_cache_owner
    )
    if fused and partitions > 1:
        # The extension owns shape selection, not the plan or the scratch.
        # A planned direct call must keep aiter's original launch.
        pa_decode_m31 = ext_kernels.resolve(
            "minimax_m3.gfx1250.sparse_pa", "pa_decode_m31", pa_decode_m31
        )
    (pa_decode_m31 if fused else pa_decode)(
        out_view,
        q_view,
        k_view,
        v_view,
        ctx,
        table,
        sm_scale,
        1,
        key_scale=ks_view,
        value_scale=vs_view,
        exp_sums=exp_sums,
        max_logits=max_logits,
        temporary_output=partials,
        work_plan=plan,
        max_context_length=context_bound,
        **quant_args,
        **(
            {
                "page_groups": page_groups,
                # No plan lookups; rows that share most selected pages
                # dispatch on one XCD (_pa_placement). Cluster merges only:
                # aiter's plan-free one-partition (direct) NVFP4 output is
                # wrong at the image's aiter (cb4a64f / 26bc427; every
                # nonempty row, rel. L2 error ~0.94 against an FP32
                # reference, BF16 and MXFP8 outputs alike), while the planned
                # direct output is right -- one CTA a row takes the plan.
                "plan_free": partitions > 1,
                **_pa_placement(rows, num_kv_heads, rows_per_request, cluster_rows),
                "cluster_rows": cluster_rows,
            }
            if fused
            else {}
        ),
    )
    return output


@torch.no_grad()
def nvfp4_sparse_attention(
    q: torch.Tensor,  # [rows, num_heads, D]
    k_payload: torch.Tensor,
    k_scale: torch.Tensor,
    v_payload: torch.Tensor,
    v_scale: torch.Tensor,
    topk_idx: torch.Tensor,  # [Hkv, rows, topk] int32 block ids, -1 right-padded
    block_table: torch.Tensor,  # [reqs, max_blocks] int32
    row_req: torch.Tensor,  # [rows] request index of each row
    row_seq_len: torch.Tensor,  # [rows] causal length each row attends to
    sm_scale: float,
    page_table: tuple[torch.Tensor, torch.Tensor] | None = None,
    plan_step_owner=None,
    plan_cache_owner=None,
    quantized_output: torch.Tensor | None = None,
    output_scale: torch.Tensor | None = None,
    quantized_direct: bool = True,
    rows_per_request: int = 0,
    bounded: bool = False,
) -> torch.Tensor:
    """O ``[rows, num_heads, D]`` of every row over its top-k blocks.

    ``page_table``: gfx1250, ``nvfp4_page_table`` of these arguments (or the
    selector's NVFP4 emission) when the caller already built it (it is shared
    by the sparse layers of a step); built here otherwise.
    ``plan_step_owner`` / ``plan_cache_owner``: as for the FP8 sparse path's
    ``sparse_pa_per_row``. ``quantized_output`` / ``output_scale`` /
    ``quantized_direct`` (gfx1250): see ``_flydsl_attention``; the returned BF16
    output is then unspecified. ``bounded``: the layer's scores are
    (`free_p_bounded`), so the reuse kernel may take its ``p_bf16`` option.
    """
    if _gluon_kernel():
        if quantized_output is not None:
            raise NotImplementedError(
                "the gfx950 NVFP4 attention writes its BF16 output only"
            )
        from atom.model_ops.minimax_m3.nvfp4_kernels.decode import flash_decode_nvfp4

        return flash_decode_nvfp4(
            q.contiguous(),
            Nvfp4Cache(payload=k_payload, scales=k_scale),
            Nvfp4Cache(payload=v_payload, scales=v_scale),
            block_table,
            row_seq_len,
            row_req,
            BLOCK,
            topk_idx.contiguous(),
            sm_scale,
        )
    if page_table is None or page_table[0] is None:
        page_table = nvfp4_page_table(
            topk_idx.contiguous(), block_table, row_req, row_seq_len
        )
    return _flydsl_attention(
        q.contiguous(),
        k_payload,
        k_scale,
        v_payload,
        v_scale,
        *page_table,
        sm_scale,
        plan_step_owner,
        plan_cache_owner,
        quantized_output,
        output_scale,
        quantized_direct,
        rows_per_request,
        bounded=bounded,
    )


@triton.jit
def _decode_rows_kernel(
    seq_ptr, req_ptr, len_ptr, rows, num_reqs, Q: tl.constexpr, BLOCK: tl.constexpr
):
    r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = r < rows
    req = r // Q
    live = m & (req < num_reqs)
    seq = tl.load(seq_ptr + req, mask=live, other=0).to(tl.int32)
    length = tl.where(live, tl.maximum(seq - Q + (r - req * Q) + 1, 0), 0)
    tl.store(req_ptr + r, tl.where(live, req, 0).to(tl.int32), mask=m)
    tl.store(len_ptr + r, length, mask=m)


def decode_rows(seq_lens: torch.Tensor, rows: int, max_query_len: int):
    """(row_req, row_seq_len) of a uniform spec-verify decode: rows are
    request-major, ``max_query_len`` query tokens per request, the last at the
    request's full length. Rows past ``len(seq_lens) * max_query_len`` are
    padding: request 0, length 0, so no kernel reads a block for them. One
    launch, once per forward (``SparseMHAPagedAttentionImpl._row_map``), shared
    by the index top-k and the attention of every sparse layer."""
    req = torch.empty(rows, dtype=torch.int32, device=seq_lens.device)
    seq = torch.empty(rows, dtype=torch.int32, device=seq_lens.device)
    block = 256
    _decode_rows_kernel[(triton.cdiv(rows, block),)](
        seq_lens, req, seq, rows, seq_lens.shape[0], Q=max_query_len, BLOCK=block
    )
    return req, seq


def prefill_rows(cu_seqlens_q: torch.Tensor, prefix_lens: torch.Tensor, rows: int):
    """(row_req, row_seq_len) of prefill query tokens: token i of request b sits
    at absolute position prefix_lens[b] + i. Rows past ``cu_seqlens_q[-1]`` pad a
    token-graph bucket: request 0, length 0."""
    cu = cu_seqlens_q.to(torch.int32)
    tok = torch.arange(rows, device=cu.device, dtype=torch.int32)
    live = tok < cu[-1]
    req = torch.where(
        live, torch.searchsorted(cu[1:], tok, right=True, out_int32=True), 0
    )
    seq = prefix_lens.to(torch.int32)[req] + (tok - cu[req]) + 1
    return req, torch.where(live, seq, 0)


def prefill_row_positions(
    cu_seqlens_q: torch.Tensor, prefix_lens: torch.Tensor, total_q: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """(request id, causal key count) of each of ``total_q`` prefill rows, int32.

    Row ``r`` of request ``b`` (``cu[b] <= r < cu[b+1]``) sits at position
    ``prefix_lens[b] + r - cu[b]`` and so attends ``position + 1`` keys. No host
    sync: a searchsorted over the chunk's cumulative lengths.
    """
    rows = torch.arange(total_q, dtype=cu_seqlens_q.dtype, device=cu_seqlens_q.device)
    last = prefix_lens.shape[0] - 1
    req = torch.searchsorted(cu_seqlens_q[1:], rows, right=True).clamp_(max=last)
    kv_lens = prefix_lens[req] + (rows - cu_seqlens_q[req]) + 1
    return req.to(torch.int32), kv_lens.to(torch.int32)
