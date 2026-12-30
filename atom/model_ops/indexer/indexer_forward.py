# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""One DSA indexer layer's forward, as the `sparse_attn_indexer` custom op.

It writes the step's index keys, scores its rows (`score_topk`) and hands the
selection to sparse MLA as KV slots: through the DCP candidate exchange on a
DCP decode, the owned-slot filter on a "q" DCP prefill, rows of the gathered
KV at the global indptr on a "kv" DCP prefill, a request-to-global conversion
otherwise. The `Indexer` module (models/deepseek_v2.py) owns the
projections and calls this op.
"""

import torch
from aiter import dtypes, indexer_k_quant_and_cache

from atom.config import get_current_atom_config
from atom.distributed.dcp_utils import get_dcp_group, get_dcp_rank, get_dcp_world_size
from atom.distributed.pcp_utils import pcp_is_enabled
from atom.model_ops.attention_mla import (
    indexer_qk_rope_quant_and_cache,
    triton_convert_req_index_to_global_index,
    triton_convert_req_index_to_global_index_dsa_prefill,
    triton_gather_kv_indices_sparse,
)
from atom.model_ops.dcp_ops import (
    dcp_decode_candidate_exchange_fused,
    triton_dcp_sparse_prefill_kv_index,
    triton_filter_and_convert_dcp_index_prefill,
)
from atom.model_ops.dsa_row_parallel import DsaRowParallel
from atom.model_ops.sparse_indexer_fp4 import FP4_QUANT_BLOCK_SIZE, fp4_q_scale_shape
from atom.utils import envs
from atom.utils.custom_register import direct_register_custom_op
from atom.utils.forward_context import get_forward_context
from atom.utils.region_graph import eager_region, live_prefill_rows
from atom.utils.tbo.ubatching import tbo_active

from . import fp4_stage
from .layout import MFMA, PRESHUFFLE
from .nope import indexer_nope_quant_and_cache
from .rows import IndexCache
from .score import _gather_split, score_topk
from .topk_bylen import DecodeSlots


def _dcp_stage_indexer_fp4_prefill(
    kv_cache: torch.Tensor,
    kv_cache_scale: torch.Tensor,
    prefill_metadata,
    layout=PRESHUFFLE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stage the whole key set's FP4 index planes into pages of this rank's own.

    Same three steps as `score._gather_pass_keys` -- read the local shard,
    all-gather it, de-interleave back to global order -- on the two E2M1/e8m0
    planes instead of the one FP8 one. It ends in pages rather than a flat
    buffer because every FP4 mqa-logits kernel is paged: each request's keys
    from a page of their own, which `dcp_indexer_fp4_block_tables` lists as
    the request's own block table does its cache pages.

    In PRESHUFFLE the two planes disagree on their row axis, so the scale
    read and write use `fp4_index_scale_rows`. MFMA instead gathers each
    logical row's four scale bytes through the metadata's offsets and scatters
    that OPUS permutation into the staged scale plane after the all-gather.
    `layout` selects the matching data and scale addressing for both.
    """
    # Built once per forward by the metadata builder.
    page = prefill_metadata.dcp_indexer_fp4_read_page
    row = prefill_metadata.dcp_indexer_fp4_read_row
    if layout == MFMA:
        # Move each row's 64 packed data bytes and four scale bytes together.
        rows = torch.cat(
            (
                kv_cache[page, :, row, :].flatten(1),
                kv_cache_scale.view(-1)[prefill_metadata.dcp_indexer_fp4_read_scale_at],
            ),
            dim=1,
        )
        rows = get_dcp_group().all_gather(rows, dim=0)
        rows = rows.index_select(0, prefill_metadata.dcp_indexer_gather_index)
        page = prefill_metadata.dcp_indexer_fp4_stage_page
        row = prefill_metadata.dcp_indexer_fp4_stage_row
        pages = prefill_metadata.dcp_indexer_fp4_stage_pages
        staged = kv_cache.new_zeros(pages, *kv_cache.shape[1:])
        staged_scale = kv_cache_scale.new_zeros(pages, *kv_cache_scale.shape[1:])
        staged[page, :, row, :] = rows[:, :64].unflatten(1, (4, 16))
        scale_at = prefill_metadata.dcp_indexer_fp4_stage_scale_at
        staged_scale.view(-1)[scale_at] = rows[:, 64:]
        return staged, staged_scale
    data = kv_cache[page, :, :, row, :]
    scale = kv_cache_scale[page, :, :, prefill_metadata.dcp_indexer_fp4_read_scale_row]

    dcp_group = get_dcp_group()
    gather_index = prefill_metadata.dcp_indexer_gather_index
    data = dcp_group.all_gather(data, dim=0).index_select(0, gather_index)
    scale = dcp_group.all_gather(scale, dim=0).index_select(0, gather_index)

    page = prefill_metadata.dcp_indexer_fp4_stage_page
    row = prefill_metadata.dcp_indexer_fp4_stage_row
    scale_row = prefill_metadata.dcp_indexer_fp4_stage_scale_row
    pages = prefill_metadata.dcp_indexer_fp4_stage_pages
    staged = kv_cache.new_zeros(pages, *kv_cache.shape[1:])
    staged[page, :, :, row, :] = data
    staged_scale = kv_cache_scale.new_zeros(pages, *kv_cache_scale.shape[1:])
    staged_scale[page, :, :, scale_row] = scale
    return staged, staged_scale


def _dcp_stage_indexer_fp4_mfma_fused(
    kv_cache: torch.Tensor,
    kv_cache_scale: torch.Tensor,
    prefill_metadata,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`_dcp_stage_indexer_fp4_prefill`'s MFMA branch in two launches around
    the all-gather, byte for byte (`fp4_stage`)."""
    rows = fp4_stage.pack_rows(
        kv_cache,
        kv_cache_scale,
        prefill_metadata.dcp_indexer_fp4_read_page,
        prefill_metadata.dcp_indexer_fp4_read_row,
        prefill_metadata.dcp_indexer_fp4_read_scale_at,
    )
    rows = get_dcp_group().all_gather(rows, dim=0)
    return fp4_stage.stage_rows(
        rows,
        prefill_metadata.dcp_indexer_gather_index,
        prefill_metadata.dcp_indexer_fp4_stage_row_of,
        kv_cache,
        kv_cache_scale,
    )


def sparse_attn_indexer(
    hidden_states: torch.Tensor,
    k_cache_prefix: str,
    kv_cache: torch.Tensor,
    q_input: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    quant_block_size: int,
    scale_fmt: str | None,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    total_seq_lens: int,
    sparse_kv_indices_buffer: torch.Tensor,
    dcp_sparse_kv_indptr_buffer: torch.Tensor,
    dcp_owned_counts_buffer: torch.Tensor,
    k_norm_weight: torch.Tensor,
    k_norm_bias: torch.Tensor,
    k_norm_eps: float,
    positions: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    weights_scale: float,
    is_neox_style: bool,
    use_qk_rope_cache_fusion: bool,
    stable_topk: bool,
    kv_cache_scale: torch.Tensor | None = None,
) -> None:
    """The DSA indexer op: a prefill recording breaks at `_indexer_region`
    (a decode one keeps the work inline); every other call runs
    `_sparse_attn_indexer_body` directly."""
    forward_context = get_forward_context()
    run = (
        _indexer_region
        if forward_context.tr_graph == "record" and forward_context.context.is_prefill
        else _sparse_attn_indexer_body
    )
    run(
        hidden_states,
        k_cache_prefix,
        kv_cache,
        q_input,
        k,
        weights,
        quant_block_size,
        scale_fmt,
        topk_tokens,
        head_dim,
        max_model_len,
        total_seq_lens,
        sparse_kv_indices_buffer,
        dcp_sparse_kv_indptr_buffer,
        dcp_owned_counts_buffer,
        k_norm_weight,
        k_norm_bias,
        k_norm_eps,
        positions,
        cos_cache,
        sin_cache,
        weights_scale,
        is_neox_style,
        use_qk_rope_cache_fusion,
        stable_topk,
        kv_cache_scale,
    )


def _sparse_attn_indexer_body(
    hidden_states: torch.Tensor,
    k_cache_prefix: str,
    kv_cache: torch.Tensor,
    q_input: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    quant_block_size: int,
    scale_fmt: str | None,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    total_seq_lens: int,
    sparse_kv_indices_buffer: torch.Tensor,
    dcp_sparse_kv_indptr_buffer: torch.Tensor,
    dcp_owned_counts_buffer: torch.Tensor,
    k_norm_weight: torch.Tensor,
    k_norm_bias: torch.Tensor,
    k_norm_eps: float,
    positions: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    weights_scale: float,
    is_neox_style: bool,
    use_qk_rope_cache_fusion: bool,
    stable_topk: bool,
    kv_cache_scale: torch.Tensor | None,
) -> None:
    """One indexer layer's work, which the op and its region both call."""
    forward_context = get_forward_context()
    context = forward_context.context
    attn_metadata = forward_context.attn_metadata
    slot_mapping = attn_metadata.slot_mapping
    if (
        forward_context.tr_graph is not None
        and context.is_prefill
        and (live := live_prefill_rows(hidden_states.shape[0])) is not None
    ):
        # Later readers keep the bucket's slots.
        hidden_states, q_input, k, weights = (
            t[:live] for t in (hidden_states, q_input, k, weights)
        )
        positions = None if positions is None else positions[:live]
        slot_mapping = slot_mapping[:live]
    # Room for the DCP prefill all-gather to land in place. It produces
    # `world_size * ceil(N_q / world_size)` rows, up to `world_size - 1` more
    # than there are prefill rows; giving the allocation that slack is what
    # lets the gather write straight into this tensor instead of through a
    # staging buffer. Those trailing rows are never read: the owned-slot filter
    # (`triton_filter_and_convert_dcp_index_prefill`) sizes its grid from
    # `num_tokens`, `sparse_kv_indptr`'s rows, not from this tensor.
    _dcp_gather_slack = max(get_dcp_world_size() - 1, 0)
    topk_indices = torch.empty(
        hidden_states.shape[0] + _dcp_gather_slack,
        topk_tokens,
        dtype=torch.int32,
        device=hidden_states.device,
    )
    # Skip for dummy runs to avoid corrupting KV cache
    if forward_context.context.is_dummy_run:
        # dummy runner
        return
    runner_block_size = get_current_atom_config().kv_cache_block_size
    cp_kv_cache_interleave_size = get_current_atom_config().dcp_config.interleave_size
    # Which width this indexer's cache is in -- the one thing the arguments
    # cannot say, and a thing the traced graph piece already committed to.
    fwd_ctx = get_current_atom_config().compilation_config.static_forward_context
    # A custom op cannot take a module, so the Indexer is reached by undoing the
    # one name `Indexer.__init__` builds: `prefix` + ".k_cache". Both spellings
    # have to move together; a miss is a KeyError here, at the first forward.
    indexer_module = fwd_ctx[k_cache_prefix.rsplit(".k_cache", 1)[0]]
    indexer_fp4 = indexer_module._indexer_fp4
    q_fp4_scale = None
    if not indexer_fp4:
        kv_cache = kv_cache.view(-1, runner_block_size, kv_cache.shape[-1])
    # PCP prefill: `k` (and `positions`) arrive as the full PADDED key set
    # [S_pad] produced by an all-gather of the round-robin shards. The KV-cache
    # write (driven by slot_mapping) uses the real token count S_real ==
    # slot_mapping length, so trim the round-robin padding here. Gated on the
    # same condition as the caller's PCP path (a sparse prefill); no-op
    # otherwise.
    if pcp_is_enabled() and context.is_prefill and attn_metadata.run_sparse:
        n_real = slot_mapping.shape[0]
        k = k[:n_real]
        if positions is not None:
            positions = positions[:n_real]
    if indexer_fp4 and indexer_module._index_cache_layout == MFMA:
        if kv_cache_scale is None:
            raise ValueError(
                "OPUS DSA FP4 requires its mutated scale plane as an op argument"
            )
        q_quant = torch.empty(
            (*q_input.shape[:-1], head_dim // 2),
            device=q_input.device,
            dtype=torch.uint8,
        )
        q_fp4_scale = torch.empty(
            fp4_q_scale_shape(
                q_input.shape[0], q_input.shape[1], head_dim, layout=MFMA
            ),
            device=q_input.device,
            dtype=torch.uint8,
        )
        weights_mqa = torch.empty(
            weights.shape, device=weights.device, dtype=weights.dtype
        )
        indexer_qk_rope_quant_and_cache(
            q_input,
            q_quant,
            weights,
            weights_mqa,
            k,
            kv_cache,
            slot_mapping,
            k_norm_weight,
            k_norm_bias,
            positions,
            cos_cache,
            sin_cache,
            k_norm_eps,
            FP4_QUANT_BLOCK_SIZE,
            scale_fmt,
            weights_scale,
            is_neox=is_neox_style,
            q_scale_out=q_fp4_scale,
            kv_cache_scale=kv_cache_scale,
            scale_layout="opus",
            rope_dim=indexer_module.rope_dim,
        )
    elif indexer_fp4:
        # `weights_out` comes back unscaled in q's dtype: the FP4 mqa-logits
        # kernels apply the per-group q scale inside the MFMA and take
        # `weights_scale` as their own fp32 scalar, so either folded in here
        # would be applied twice. `preshuffle` has no FP4 spelling.
        q_bf16 = q_input
        q_quant = torch.empty(
            (*q_bf16.shape[:-1], head_dim // 2), device=q_bf16.device, dtype=torch.uint8
        )
        q_fp4_scale = torch.empty(
            fp4_q_scale_shape(q_bf16.shape[0], q_bf16.shape[1], head_dim),
            device=q_bf16.device,
            dtype=torch.uint8,
        )
        # AITER requires contiguous [rows, heads] output. Non-DCP skips
        # slot<0 rows, whose scorer bounds are empty; DCP computes every row.
        weights_mqa = torch.empty(
            weights.shape,
            dtype=weights.dtype,
            device=weights.device,
        )
        indexer_qk_rope_quant_and_cache(
            q_bf16,
            q_quant,
            weights,
            weights_mqa,
            k,
            kv_cache,
            slot_mapping,
            k_norm_weight,
            k_norm_bias,
            positions,
            cos_cache,
            sin_cache,
            k_norm_eps,
            FP4_QUANT_BLOCK_SIZE,
            scale_fmt,
            weights_scale,
            is_neox=is_neox_style,
            q_scale_out=q_fp4_scale,
            kv_cache_scale=indexer_module.k_cache.kv_cache_scale,
        )
    elif indexer_module.use_nope_cache_fusion and q_input.dtype == dtypes.fp8:
        q_quant = q_input  # `dsa_fold.front` made it, the weights and the keys
    elif indexer_module.use_nope_cache_fusion:
        q_quant, weights = indexer_nope_quant_and_cache(
            q_input,
            k,
            weights,
            kv_cache.view(torch.uint8),
            slot_mapping,
            k_norm_weight,
            k_norm_bias,
            k_norm_eps,
            weights_scale,
        )
    elif use_qk_rope_cache_fusion:
        q_bf16 = q_input
        q_quant = torch.empty_like(q_bf16, dtype=dtypes.fp8)
        weights_out = torch.empty(
            weights.shape, device=weights.device, dtype=torch.float32
        )
        indexer_qk_rope_quant_and_cache(
            q_bf16,
            q_quant,
            weights,
            weights_out,
            k,
            kv_cache,
            slot_mapping,
            k_norm_weight,
            k_norm_bias,
            positions,
            cos_cache,
            sin_cache,
            k_norm_eps,
            quant_block_size,
            scale_fmt,
            weights_scale,
            preshuffle=True,
            is_neox=is_neox_style,
        )
        weights = weights_out
    else:
        q_quant = q_input
        indexer_k_quant_and_cache(
            k,
            kv_cache,
            slot_mapping,
            quant_block_size,
            scale_fmt,
            preshuffle=True,
        )
    if not indexer_fp4:
        weights_mqa = weights
    if context.is_prefill and not attn_metadata.run_sparse:
        # A dense prefill reads every key: there is nothing to select.
        return
    if not context.is_prefill and get_dcp_world_size() > 1:
        # The fused exchange scores this rank's own shard and writes the KV
        # slots it owns -- ownership filter, slot localize and compaction all
        # inside the op -- straight into the forward's selection and its DCP
        # compact offsets, so nothing below is left to do.
        dcp_decode_candidate_exchange_fused(
            attn_metadata,
            # The running rows, padding included: every DCP rank exchanges the
            # same shape, an idle one too.
            q_quant[: context.running_tokens].reshape(
                context.running_bs, -1, *q_quant.shape[1:]
            ),
            kv_cache if indexer_fp4 else kv_cache.unsqueeze(-2),
            weights_mqa,
            get_dcp_rank(),
            context.running_tokens,
            topk_tokens,
            max_model_len,
            runner_block_size,
            stable_topk,
            cp_kv_cache_interleave_size,
            out_kv_indices=attn_metadata.sparse_kv_indices,
            out_kv_indptr=attn_metadata.dcp_sparse_kv_indptr,
            owned_counts=attn_metadata.dcp_owned_counts,
            q_scale=q_fp4_scale,
            kv_scale=indexer_module.k_cache.kv_cache_scale if indexer_fp4 else None,
            weights_scale=weights_scale,
            cache_layout=indexer_module._index_cache_layout,
        )
        return
    if context.is_prefill and isinstance(
        attn_metadata.dcp_sparse_prefill_kv, DsaRowParallel
    ):
        return _row_parallel_select(
            indexer_module,
            q_quant,
            q_fp4_scale,
            weights_mqa,
            kv_cache,
            attn_metadata,
            attn_metadata.dcp_sparse_prefill_kv,
            topk_indices,
            topk_tokens,
            weights_scale,
            stable_topk,
            cp_kv_cache_interleave_size,
        )
    rows = attn_metadata.index_rows
    if (
        indexer_module.exchange_stream is not None
        and context.is_prefill
        and get_dcp_world_size() > 1
        and attn_metadata.dcp_sparse_prefill_kv is None
        and rows.passes is None
        and (exchange := _exchange_stream(indexer_module.exchange_stream)) is not None
    ):
        return _dcp_prefill_exchange(
            exchange,
            indexer_module,
            q_quant,
            q_fp4_scale,
            weights_mqa,
            kv_cache,
            attn_metadata,
            topk_indices,
            topk_tokens,
            weights_scale,
            stable_topk,
            runner_block_size,
            cp_kv_cache_interleave_size,
        )
    # A single-rank prefill's slot conversion subtracts concat rows' request
    # base itself; decode, the DCP filter and the "kv" index read request-local
    # ids.
    single_rank_prefill = context.is_prefill and get_dcp_world_size() == 1
    slots = None
    if (
        not context.is_prefill
        and attn_metadata.max_seqlen_q > 1
        and attn_metadata.sparse_kv_indices is not None
        and (envs.ATOM_INDEX_TOPK_BYLEN or rows.launches)
    ):
        slots = DecodeSlots(
            attn_metadata.kv_indices,
            attn_metadata.kv_indptr,
            attn_metadata.batch_id_per_q_token,
            attn_metadata.sparse_kv_indptr,
            attn_metadata.sparse_kv_indices,
        )
    topk_indices = score_topk(
        ((q_quant.unsqueeze(1), q_fp4_scale.unsqueeze(1)) if indexer_fp4 else q_quant),
        weights_mqa,
        _index_cache(indexer_module, kv_cache, attn_metadata, context.is_prefill),
        rows,
        topk=topk_tokens,
        weight_scale=weights_scale,
        stable=stable_topk,
        out=topk_indices[: rows.out_rows],
        request_local=not single_rank_prefill,
        slots=slots,
    )
    if not context.is_prefill:
        if slots is not None and slots.written == topk_indices.shape[0]:
            pass  # the top-k has looked them up
        elif attn_metadata.max_seqlen_q > 1:
            triton_gather_kv_indices_sparse(
                attn_metadata.sparse_kv_indptr,
                attn_metadata.batch_id_per_q_token,
                topk_indices,
                attn_metadata.kv_indices,
                attn_metadata.kv_indptr,
                NUM_TOPK_TOKENS=topk_tokens,
                out=attn_metadata.sparse_kv_indices,
            )
        else:
            triton_convert_req_index_to_global_index(
                attn_metadata.cu_seqlens_q,
                attn_metadata.kv_indptr,
                attn_metadata.sparse_kv_indptr,
                attn_metadata.kv_indices,
                topk_indices,
                NUM_TOPK_TOKENS=topk_tokens,
                out=attn_metadata.sparse_kv_indices,
            )
    elif not single_rank_prefill:
        dcp_kv_plan = attn_metadata.dcp_sparse_prefill_kv
        if dcp_kv_plan is not None:
            # "kv" transport: every candidate, as a row of the gathered KV, at the
            # global offsets; the attention reads it as the dcp=1 prefill does.
            triton_dcp_sparse_prefill_kv_index(
                attn_metadata.sparse_kv_indptr,
                attn_metadata.batch_id_per_q_token,
                topk_indices,
                dcp_kv_plan,
                get_dcp_world_size(),
                out=attn_metadata.sparse_kv_indices,
                NUM_TOPK_TOKENS=topk_tokens,
                cp_kv_cache_interleave_size=cp_kv_cache_interleave_size,
            )
        else:
            # Keep only the positions this rank owns, mapped through the
            # round-robin virtual-block layout and compacted to the front -- the
            # decode exchange's treatment, a query token for a request. Handed the
            # WHOLE selection: the filter `.contiguous()`s what it gets, so a row
            # slice would copy what the in-place gather avoided moving, and its
            # grid follows `sparse_kv_indptr`, so the gather's tail is never read.
            triton_filter_and_convert_dcp_index_prefill(
                attn_metadata.sparse_kv_indptr.shape[0] - 1,
                attn_metadata.batch_id_per_q_token,
                topk_indices,
                attn_metadata.block_tables,
                get_dcp_rank(),
                get_dcp_world_size(),
                runner_block_size,
                out_kv_indptr=attn_metadata.dcp_sparse_kv_indptr,
                owned_counts=attn_metadata.dcp_owned_counts,
                NUM_TOPK_TOKENS=topk_tokens,
                out=attn_metadata.sparse_kv_indices,
                cp_kv_cache_interleave_size=cp_kv_cache_interleave_size,
            )
    else:
        triton_convert_req_index_to_global_index_dsa_prefill(
            attn_metadata.sparse_cu_seqlens_q,
            attn_metadata.sparse_kv_indptr,
            attn_metadata.batch_id_per_q_token,
            topk_indices,
            attn_metadata.block_tables,
            attn_metadata.cu_seqlens_k,
            NUM_TOPK_TOKENS=topk_tokens,
            PAGE_SIZE=runner_block_size,
            out=attn_metadata.sparse_kv_indices,
            row_starts=None if rows.concat is None else rows.concat.row_starts,
        )


def _dcp_prefill_exchange(
    exchange,
    indexer,
    query,
    query_scale,
    weights,
    kv_cache,
    metadata,
    topk_indices,
    topk,
    weight_scale,
    stable,
    block_size,
    interleave_size,
):
    """Score the local rows, then gather and filter on the assigned side stream."""
    rows = metadata.index_rows
    # Native DCP prefill uses contiguous row shares, not rank-major stripes.
    assert not rows.split.stripe
    local_rows = rows._replace(split=rows.split._replace(world=1))
    topk_indices = score_topk(
        (
            (query.unsqueeze(1), query_scale.unsqueeze(1))
            if indexer._indexer_fp4
            else query
        ),
        weights,
        _index_cache(indexer, kv_cache, metadata, True),
        local_rows,
        topk=topk,
        weight_scale=weight_scale,
        stable=stable,
        out=topk_indices[: rows.out_rows],
    )
    exchange.wait_stream(torch.cuda.current_stream())
    topk_indices.record_stream(exchange)
    with torch.cuda.stream(exchange):
        _gather_split(topk_indices, rows.split)
        triton_filter_and_convert_dcp_index_prefill(
            metadata.sparse_kv_indptr.shape[0] - 1,
            metadata.batch_id_per_q_token,
            topk_indices,
            metadata.block_tables,
            get_dcp_rank(),
            get_dcp_world_size(),
            block_size,
            out_kv_indptr=metadata.dcp_sparse_kv_indptr,
            owned_counts=metadata.dcp_owned_counts,
            NUM_TOPK_TOKENS=topk,
            out=metadata.sparse_kv_indices,
            cp_kv_cache_interleave_size=interleave_size,
        )
    metadata.index_exchange_done = exchange.record_event()


def _row_parallel_select(
    indexer,
    query,
    query_scale,
    weights,
    kv_cache,
    metadata,
    plan,
    topk_indices,
    topk,
    weight_scale,
    stable,
    interleave_size,
):
    """A row-parallel prefill step (`dsa_row_parallel`): score this rank's
    rows -- the rows its attention runs, `plan.split`, which the builder also
    built the index rows on -- and map their whole top-k to rows of the
    step's gathered KV. Nothing is exchanged or filtered."""
    rows = metadata.index_rows
    topk_indices = score_topk(
        (
            (query.unsqueeze(1), query_scale.unsqueeze(1))
            if indexer._indexer_fp4
            else query
        ),
        weights,
        _index_cache(indexer, kv_cache, metadata, True),
        rows._replace(split=plan.split._replace(world=1)),
        topk=topk,
        weight_scale=weight_scale,
        stable=stable,
        out=topk_indices[: rows.out_rows],
    )
    own = slice(plan.split.first, plan.split.end)
    triton_dcp_sparse_prefill_kv_index(
        metadata.sparse_kv_indptr[own.start : own.stop + 1],
        metadata.batch_id_per_q_token[own],
        topk_indices[own],
        plan.kv,
        get_dcp_world_size(),
        out=metadata.sparse_kv_indices,
        NUM_TOPK_TOKENS=topk,
        cp_kv_cache_interleave_size=interleave_size,
    )


def _exchange_stream(stream):
    """Use an eligible DCP prefill's side stream outside graph capture and TBO.
    The caller excludes decode, DCP=1, packed passes and absent streams."""
    if torch.cuda.is_current_stream_capturing() or tbo_active():
        return None
    return stream


def _index_cache(indexer, kv_cache, attn_metadata, is_prefill) -> IndexCache:
    """The keys an indexer layer scores against: its own index cache -- but
    under DCP a prefill's FP4 keys from every rank's shard, staged."""
    block = get_current_atom_config().kv_cache_block_size
    if not indexer._indexer_fp4:
        return IndexCache(kv_cache, None, block)
    scales = indexer.k_cache.kv_cache_scale
    layout = indexer._index_cache_layout
    if is_prefill and get_dcp_world_size() > 1:
        build = getattr(attn_metadata, "dcp_indexer_gather_unbuilt", None)
        if build is not None:  # `ATOM_DCP_LAZY_INDEX_GATHER`: the step's first gather
            attn_metadata.dcp_indexer_gather_unbuilt = None
            build(attn_metadata)
        if (
            layout == MFMA
            and getattr(attn_metadata, "dcp_indexer_fp4_stage_row_of", None) is not None
            and fp4_stage.supports(kv_cache, scales)
        ):
            kv_cache, scales = _dcp_stage_indexer_fp4_mfma_fused(
                kv_cache, scales, attn_metadata
            )
        else:
            kv_cache, scales = _dcp_stage_indexer_fp4_prefill(
                kv_cache, scales, attn_metadata, layout
            )
    return IndexCache(kv_cache, scales, block, layout)


# The indexer as a prefill recording's break.
_indexer_region = eager_region()(_sparse_attn_indexer_body)

# The selection buffers are declared mutated so a compiled graph orders the
# write before every sparse MLA layer's read; the op writes the forward's own
# share of them (`AttentionMetaData.sparse_kv_indices`).
direct_register_custom_op(
    op_name="sparse_attn_indexer",
    op_func=sparse_attn_indexer,
    mutates_args=[
        "kv_cache",
        "kv_cache_scale",
        "sparse_kv_indices_buffer",
        "dcp_sparse_kv_indptr_buffer",
        "dcp_owned_counts_buffer",
    ],
    fake_impl=lambda *_args, **_kwargs: None,
)
