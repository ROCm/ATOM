# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Row mapping for block-sparse attention over the NVFP4 KV cache
(``--kv-cache-dtype nvfp4``).

The attention itself is aiter's ``sparse_pa_nvfp4_{decode,prefill}``
(``aiter.ops.flydsl``), called straight from the attention impl. They take what the
selector emits as it is: ``topk_idx [Hkv, rows, 16]`` of logical block ids (-1 padded,
any order, the tail block always among them) and the request-level block table of
128-token pages. There is no page-16 table to build (``emit_sparse_block_table=False``)
and no length array per row; q is bf16 ``[rows, Hq, 128]`` and the output bf16 as well.
The layer's fp32 global K / V scale tensors ride along (K folds into the softmax scale,
V into the output, inside the kernel).

Decode rows are dense: ``query_len`` rows per request, row ``i`` the query token
``i % query_len`` of request ``i // query_len``, causal against ``seq_lens``. Prefill
rows are ragged: the kernel takes each row's request and key count (position + 1), which
:func:`prefill_row_positions` builds once per step from the chunk's ``cu_seqlens_q`` and
``prefix_lens``.

The NVFP4 sparse K/V pool (``ATOM_M3_SPARSE_KV_NVFP4=1`` under ``--kv-cache-dtype fp8``,
gfx1250) is another layout, per kv head:

- ``k_payload`` / ``v_payload`` ``[blocks, Hkv, 128, D // 2]`` uint8 (e2m1),
- ``k_scale`` / ``v_scale`` ``[blocks, Hkv, 128, D // 16]`` uint8 (E4M3).

:func:`nvfp4_sparse_attention` runs aiter's FlyDSL paged decode over it, the operator
the FP8 sparse path runs on gfx1250: every (row, kv head) is a length-1 sequence with
its own compacted table of selected pages, and the plan's partitions merge in the
kernel or the reducer. The top-k selectors emit that table in the launch that selects
(``pages_per_block`` = ``block_page_stride`` = 1). Beside the BF16 output it can write
o_proj's per-token FP8 input, as the FP8 path does, or its MXFP8 input. aiter decides
which shapes it serves.

Prefills of ``REUSE_PREFILL_MIN_ROWS`` tokens or more take aiter's reuse kernel
instead where aiter has it (``pa_sparse_prefill_nvfp4``): a CTA walks the union of
the pages a tile of consecutive tokens selected once, over the same page table, with
no work plan.
"""

import functools
import importlib
import logging

import torch

logger = logging.getLogger("atom")

BLOCK = 128  # sparse block == cache page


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


# aiter's reuse prefill kernel (ROCm/aiter#8459), and the fewest prefill tokens it takes.
REUSE_PREFILL_MODULE = "aiter.ops.flydsl.pa_sparse_prefill"
REUSE_PREFILL_MIN_ROWS = 256


@functools.cache
def _reuse_prefill_module():
    """The module of aiter's reuse prefill kernel, or None with an aiter that does not
    have it: every prefill then runs the paged decode, and one INFO line says so. A
    module that is there and does not import raises."""
    try:
        return importlib.import_module(REUSE_PREFILL_MODULE)
    except ModuleNotFoundError as e:
        if e.name != REUSE_PREFILL_MODULE:
            raise
        logger.info(
            "MiniMax-M3 NVFP4 sparse prefill: aiter has no reuse kernel (%s); "
            "prefills run the paged decode",
            REUSE_PREFILL_MODULE,
        )
        return None


@functools.cache
def _cluster_resident_rows(device) -> int:
    """Sequences (one KV head each) whose workgroup clusters all stay resident:
    gfx1250 keeps 15 clusters per 16 CUs, whatever their size."""
    return torch.cuda.get_device_properties(device).multi_processor_count * 15 // 16


def _flydsl_attention(
    q,
    k_payload,
    k_scale,
    v_payload,
    v_scale,
    table,
    ctx,
    sm_scale,
    plan_step_owner,
    plan_cache_owner,
    quantized_output=None,
    output_scale=None,
    quantized_direct=True,
    output=None,
):
    """aiter's FlyDSL paged decode over the NVFP4 cache, one length-1 sequence a
    (row, kv head), planned and scratch-cached like the FP8 sparse path's.

    ``quantized_output`` / ``output_scale``: o_proj's FP8 input, written by the
    attention's epilogue instead of the BF16 output (rows past q's are a padded
    token bucket's, written inert). ``output``: a chunk's rows of the caller's BF16
    output.

    FP32 ``[rows, 1]`` per-token descales (one kv head a rank: a token's scale spans
    every head) have a split of the pool's own: prefill rows (``quantized_direct``)
    one task a row, decode rows a cluster of eight, the two modes whose epilogue
    quantizes in the attention's launch. The FP8 path
    (``sparse_attn.sparse_pa_fp8_per_row``) takes the static split for both and a
    larger workgroup budget instead.

    E8M0 ``[rows, heads * D // 32]`` MXFP8 scales keep the BF16 output's split: aiter
    writes them in every output mode, bit for bit the BF16 output quantized as
    o_proj's ``quantize_fp8`` would. A group of 32 never spans two heads, so with
    several kv heads the (row, kv head) sequences write the row-major values and
    scales through ``[rows * Hkv, group * D // 32]`` views."""
    from aiter.ops.flydsl.pa_decode import pa_decode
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
    reuse_eligible = (
        quantized_direct
        # The BF16 output or o_proj's MXFP8 input; the kernel has no per-token
        # FP8 output.
        and (quantized_output is None or mxfp8)
        and rows >= REUSE_PREFILL_MIN_ROWS
    )
    if reuse_eligible and _prefill_reuse(
        q,
        k_payload,
        k_scale,
        v_payload,
        v_scale,
        table,
        ctx,
        sm_scale,
        output,
        quant_args,
        mxfp8,
    ):
        return output
    chunks = flydsl_row_chunks(rows, num_kv_heads)
    if len(chunks) > 1:
        # Past one plan's sequences (a TP1 prefill keeps every KV head),
        # whole-token chunks, one plan each. Equal chunks share a plan key, so
        # none keeps the step's plan: it would hold another chunk's lengths.
        for start, end in chunks:
            tail = None if end == rows else end  # a padded bucket's rows
            seq_slice = slice(start * num_kv_heads, end * num_kv_heads)
            _flydsl_attention(
                q[start:end],
                k_payload,
                k_scale,
                v_payload,
                v_scale,
                table[seq_slice],
                ctx[seq_slice],
                sm_scale,
                None,
                plan_cache_owner,
                None if quantized_output is None else quantized_output[start:tail],
                None if output_scale is None else output_scale[start:tail],
                quantized_direct,
                output[start:end],
            )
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
    # The FP8 sparse path's split: a bounded top-k window per row.
    partitions = get_recommended_splits(seqs, 1)
    workgroup_budget = None
    if quantized_output is not None and not mxfp8:
        # The FP8 epilogue is in the one-task (direct) and cluster-of-8 output
        # modes; in any other mode aiter quantizes the BF16 output in another
        # launch.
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
    )
    exp_sums, max_logits, partials = _flydsl_plan_scratch(
        plan, 1, group, head_dim, q.dtype, q.device, plan_cache_owner=plan_cache_owner
    )
    pa_decode(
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
    )
    return output


def _prefill_reuse(
    q,
    k_payload,
    k_scale,
    v_payload,
    v_scale,
    table,
    ctx,
    sm_scale,
    output,
    quant_args,
    mxfp8,
):
    """Prefill rows on aiter's reuse kernel (``pa_sparse_prefill_nvfp4``), in the
    implementation and tile aiter names for MiniMax-M3.1 (``M31_PREFILL_CALL``; aiter
    itself takes another one on small grids). False where aiter lacks the kernel or
    does not serve these shapes."""
    aiter_prefill = _reuse_prefill_module()
    if aiter_prefill is None:
        return False
    rows, num_q_heads, head_dim = q.shape
    pages, num_kv_heads = k_payload.shape[:2]
    group = num_q_heads // num_kv_heads
    seqs = rows * num_kv_heads
    # (row, kv head) -> sequence, the paged decode's views (zero-copy).
    q_view = q.view(seqs, group, head_dim)
    caches = [
        t.view(pages * num_kv_heads, 1, *t.shape[2:])
        for t in (k_payload, v_payload, k_scale, v_scale)
    ]
    k_view, v_view = caches[0], caches[1]
    if not aiter_prefill.pa_sparse_prefill_nvfp4_supported(q_view, k_view, table):
        return False
    ks_view, vs_view = (t.view(torch.float8_e4m3fn) for t in caches[2:])
    call = dict(aiter_prefill.M31_PREFILL_CALL)
    if mxfp8:
        for name in ("quantized_output", "output_scale", "quantized_pad_rows"):
            call[name] = quant_args[name]
        if call["impl"] == "v3":  # its own MXFP8 store; else aiter runs v2 for it
            call["v3"] = {**call.get("v3", {}), "mxfp8": True}
    aiter_prefill.pa_sparse_prefill_nvfp4(
        output.view(seqs, group, head_dim),
        q_view,
        k_view,
        v_view,
        ks_view,
        vs_view,
        table,
        ctx,
        sm_scale,
        kv_heads=num_kv_heads,
        **call,
    )
    return True


@torch.no_grad()
def nvfp4_sparse_attention(
    q: torch.Tensor,  # [rows, num_heads, D]
    k_payload: torch.Tensor,
    k_scale: torch.Tensor,
    v_payload: torch.Tensor,
    v_scale: torch.Tensor,
    page_table: torch.Tensor,  # [rows * Hkv, topk] int32 page of the (page, kv head) view
    lengths: torch.Tensor,  # [rows * Hkv] int32 tokens to attend
    sm_scale: float,
    plan_step_owner=None,
    plan_cache_owner=None,
    quantized_output: torch.Tensor | None = None,
    output_scale: torch.Tensor | None = None,
    quantized_direct: bool = True,
) -> torch.Tensor:
    """O ``[rows, num_heads, D]`` of every row over its top-k blocks.

    ``page_table`` / ``lengths``: the selector's emission, shared by the sparse
    layers that share its top-k.
    ``plan_step_owner`` / ``plan_cache_owner``: as for the FP8 sparse path's
    ``sparse_pa_per_row``. ``quantized_output`` / ``output_scale`` /
    ``quantized_direct``: see ``_flydsl_attention``; the returned BF16 output is
    then unspecified.
    """
    return _flydsl_attention(
        q.contiguous(),
        k_payload,
        k_scale,
        v_payload,
        v_scale,
        page_table,
        lengths,
        sm_scale,
        plan_step_owner,
        plan_cache_owner,
        quantized_output,
        output_scale,
        quantized_direct,
    )
