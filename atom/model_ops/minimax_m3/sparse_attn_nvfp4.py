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
kernel or the reducer. The top-k selection emits that table (``pages_per_block`` =
``block_page_stride`` = 1), in the same launch except where aiter's selector serves the
step. Beside the BF16 output the attention can write o_proj's per-token FP8 input, as the
FP8 path does, or its MXFP8 input. aiter decides which shapes it serves.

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
def reuse_prefill_module():
    """The module of aiter's reuse prefill kernel, or None with an aiter that does not
    have it: every prefill then runs the paged decode, and one INFO line says so.

    Resolved when a layer of the pool is built. A module that is there and does not
    import, or lacks a name ATOM uses, raises then, not in the first long prefill."""
    try:
        module = importlib.import_module(REUSE_PREFILL_MODULE)
    except ModuleNotFoundError as e:
        if e.name != REUSE_PREFILL_MODULE:
            raise
        logger.info(
            "MiniMax-M3 NVFP4 sparse prefill: aiter has no reuse kernel (%s); "
            "prefills run the paged decode",
            REUSE_PREFILL_MODULE,
        )
        return None
    for name in (
        "M31_PREFILL_CALL",
        "pa_sparse_prefill_nvfp4",
        "pa_sparse_prefill_nvfp4_supported",
    ):
        getattr(module, name)
    return module


def row_chunks(rows: int, num_kv_heads: int) -> list[tuple[int, int]]:
    """Balanced query-row ranges ``[start, end)`` whose (row, kv head) sequences each fit
    one FlyDSL plan (``_flydsl_plan_max_batch``: 81792 on gfx1250). One range, the whole
    call, whenever it fits: a TP1 prefill keeps four KV heads, so its limit is 20448 rows.
    """
    from atom.model_ops.base_attention import (
        _FLYDSL_PLAN_MAX_BATCH,
        _flydsl_plan_max_batch,
    )

    if rows * num_kv_heads <= _FLYDSL_PLAN_MAX_BATCH:  # every plan's floor
        return [(0, rows)]
    per_chunk = _flydsl_plan_max_batch() // num_kv_heads
    step = -(-rows // -(-rows // per_chunk))
    return [(start, min(start + step, rows)) for start in range(0, rows, step)]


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
    prefill=False,
):
    """aiter's FlyDSL paged decode over the NVFP4 cache, one length-1 sequence a
    (row, kv head), planned and scratch-cached like the FP8 sparse path's. Rows past one
    plan's run in chunks of whole tokens, a plan segment each.

    ``quantized_output`` / ``output_scale``: o_proj's FP8 input, written by the
    attention's epilogue instead of the BF16 output (rows past q's are a padded
    token bucket's, written inert).

    FP32 ``[rows, 1]`` per-token descales need one kv head a rank: a token's scale
    spans every head.

    E8M0 ``[rows, heads * D // 32]`` MXFP8 scales keep the BF16 output's plan: aiter
    writes them in every output mode, bit for bit the BF16 output quantized as
    o_proj's ``quantize_fp8`` would. A group of 32 never spans two heads, so with
    several kv heads the (row, kv head) sequences write the row-major values and
    scales through ``[rows * Hkv, group * D // 32]`` views.

    ``prefill``: the rows are a prefill's, which aiter's reuse kernel serves where it
    can (`_prefill_reuse`)."""
    from aiter.ops.flydsl.pa_decode import pa_decode
    from aiter.ops.triton.gluon.pa_decode_gluon import get_recommended_splits

    from atom.model_ops.base_attention import (
        _flydsl_plan_scratch,
        _flydsl_prepare_explicit_plan,
    )
    from atom.model_ops.minimax_m3.sparse_attn import _fp8_output_plan_budget

    rows, num_q_heads, head_dim = q.shape
    pages, num_kv_heads = k_payload.shape[:2]
    group = num_q_heads // num_kv_heads
    output = torch.empty_like(q)
    # (row, kv head) -> sequence, as the FP8 path collapses them; zero-copy
    # (.view raises rather than copy, which would break the page encoding).
    q_view, out_view = (t.view(-1, group, head_dim) for t in (q, output))
    caches = [
        t.view(pages * num_kv_heads, 1, *t.shape[2:])
        for t in (k_payload, v_payload, k_scale, v_scale)
    ]
    k_view, v_view = caches[0], caches[1]
    ks_view, vs_view = (t.view(torch.float8_e4m3fn) for t in caches[2:])
    # The FP8 sparse path's plan: a bounded top-k window per row, and for a per-token
    # FP8 output the budget that path was measured with.
    workgroup_budget = None
    if quantized_output is not None:
        mxfp8 = output_scale.dtype != torch.float32
        assert (
            mxfp8 or num_kv_heads == 1
        ), "per-token o_proj quantization needs one kv head"
        quantized_view = quantized_output.view(-1, group, head_dim)
        quant_seqs = quantized_view.shape[0]
        assert output_scale.shape[0] * num_kv_heads == quant_seqs >= rows * num_kv_heads
        # A sequence's slice of its row's scales (MXFP8).
        scale_view = output_scale.view(quant_seqs, -1)
        if not mxfp8:
            workgroup_budget = _fp8_output_plan_budget(q.device)
    # The reuse kernel writes the BF16 output or o_proj's MXFP8 input, no per-token FP8.
    if (
        prefill
        and rows >= REUSE_PREFILL_MIN_ROWS
        and (quantized_output is None or mxfp8)
        and _prefill_reuse(
            out_view,
            q_view,
            k_view,
            v_view,
            ks_view,
            vs_view,
            table,
            ctx,
            sm_scale,
            num_kv_heads,
            None if quantized_output is None else (quantized_view, scale_view),
        )
    ):
        return output
    context_bound = table.shape[1] * BLOCK
    scratch_plans = {}
    for segment, (start, end) in enumerate(row_chunks(rows, num_kv_heads)):
        seqs = slice(start * num_kv_heads, end * num_kv_heads)
        num_seqs = seqs.stop - seqs.start
        plan = _flydsl_prepare_explicit_plan(
            q=q_view[seqs],
            k_cache=k_view,
            context_lens=ctx[seqs],
            num_seqs=num_seqs,
            query_length=1,
            plan_partition_cap=get_recommended_splits(num_seqs, 1),
            context_bound=context_bound,
            existing_plan=None,
            plan_step_owner=plan_step_owner,
            plan_cache_owner=plan_cache_owner,
            plan_segment=segment,
            plan_workgroup_budget=workgroup_budget,
        )
        # The chunks run one after another, so those whose plans have the same capacity
        # share one set: at 65536 sequences it is over 250 MB.
        exp_sums, max_logits, partials = _flydsl_plan_scratch(
            scratch_plans.setdefault(plan.capacity, plan),
            1,
            group,
            head_dim,
            q.dtype,
            q.device,
            plan_cache_owner=plan_cache_owner,
        )
        quant_args = {}
        if quantized_output is not None:
            # The last chunk also writes the padded bucket's rows.
            tail = slice(seqs.start, None if end == rows else seqs.stop)
            quant_args = {
                "quantized_output": quantized_view[tail],
                "output_scale": scale_view[tail],
                # Nothing reads the BF16 output.
                "store_output": False,
                "quantized_pad_rows": quantized_view[tail].shape[0] - num_seqs,
            }
        pa_decode(
            out_view[seqs],
            q_view[seqs],
            k_view,
            v_view,
            ctx[seqs],
            table[seqs],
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
    out_view,
    q_view,
    k_view,
    v_view,
    ks_view,
    vs_view,
    table,
    ctx,
    sm_scale,
    num_kv_heads,
    quantized,
):
    """Prefill rows on aiter's reuse kernel (``pa_sparse_prefill_nvfp4``), in the
    implementation and tile aiter names for MiniMax-M3.1 (``M31_PREFILL_CALL``; aiter
    itself takes another one on small grids), on the paged decode's views. ``quantized``:
    the views of o_proj's MXFP8 input and its scales, padded rows included, or None.
    False where aiter lacks the kernel or does not serve these shapes."""
    aiter_prefill = reuse_prefill_module()
    if aiter_prefill is None or not aiter_prefill.pa_sparse_prefill_nvfp4_supported(
        q_view, k_view, table
    ):
        return False
    call = dict(aiter_prefill.M31_PREFILL_CALL)
    if quantized is not None:
        call["quantized_output"], call["output_scale"] = quantized
        call["quantized_pad_rows"] = quantized[0].shape[0] - q_view.shape[0]
        if call["impl"] == "v3":  # its own MXFP8 store; else aiter runs v2 for it
            call["v3"] = {**call.get("v3", {}), "mxfp8": True}
    aiter_prefill.pa_sparse_prefill_nvfp4(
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
    prefill: bool = False,
) -> torch.Tensor:
    """O ``[rows, num_heads, D]`` of every row over its top-k blocks.

    ``page_table`` / ``lengths``: the selector's emission, shared by the sparse
    layers that share its top-k.
    ``plan_step_owner`` / ``plan_cache_owner``: as for the FP8 sparse path's
    ``sparse_pa_per_row``. ``quantized_output`` / ``output_scale`` / ``prefill``:
    see ``_flydsl_attention``; with the first two the returned BF16 output is
    unspecified.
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
        prefill,
    )
