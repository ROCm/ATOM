# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2024, Tri Dao.
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# The conv body is adapted from atom/model_ops/mamba_ops/causal_conv1d.py
# (Apache-2.0, itself adapted from https://github.com/Dao-AILab/causal-conv1d) and
# the gating from atom/model_ops/attention_gdn.py, which carries vLLM's
# fused_gdn_gating_kernel (Apache-2.0; see qwen3_next.py in vLLM v0.12.0).
"""Fused front of the SGLang GDN verify step: conv, SiLU, q/k/v split and gating.

Reached only through SGLangGatedDeltaNet's opt-in path
(ATOM_SGLANG_REPLAYSSM_FUSED_FRONT). The convolution body is ATOM's causal-conv
update restricted to width 4, varlen speculative windows, no bias and SiLU, and
keeps that update's multiply/add order and scratch indexing. The q/k L2 norm,
recurrence, ring, commit, flush and tracking state stay in ReplaySSM.

The kernel copies the bodies of ``_causal_conv1d_update_kernel``
(atom/model_ops/mamba_ops/causal_conv1d.py) and ``fused_gdn_gating_kernel``
(atom/model_ops/attention_gdn.py). A fix to either must be repeated here.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit()
def _fused_replayssm_verify_front_kernel(
    x_ptr,
    w_ptr,
    conv_state_ptr,
    conv_state_in_ptr,
    conv_state_indices_ptr,
    conv_state_indices_in_ptr,
    num_accepted_tokens_ptr,
    query_start_loc_ptr,
    query_ptr,
    key_ptr,
    value_ptr,
    batch: int,
    dim: tl.constexpr,
    seqlen: tl.constexpr,
    k_dim_size: tl.constexpr,
    state_len: tl.constexpr,
    num_cache_lines: tl.constexpr,
    stride_x_dim: tl.constexpr,
    stride_x_token: tl.constexpr,
    stride_w_dim: tl.constexpr,
    stride_w_width: tl.constexpr,
    stride_conv_state_seq: tl.constexpr,
    stride_conv_state_dim: tl.constexpr,
    stride_conv_state_tok: tl.constexpr,
    stride_conv_state_in_seq: tl.constexpr,
    stride_conv_state_in_dim: tl.constexpr,
    stride_conv_state_in_tok: tl.constexpr,
    stride_state_indices: tl.constexpr,
    stride_q_seq: tl.constexpr,
    stride_q_dim: tl.constexpr,
    stride_k_seq: tl.constexpr,
    stride_k_dim: tl.constexpr,
    stride_v_seq: tl.constexpr,
    stride_v_dim: tl.constexpr,
    pad_slot_id: tl.constexpr,
    NP2_STATELEN: tl.constexpr,
    BLOCK_N: tl.constexpr,
    a_ptr,
    b_ptr,
    A_log_ptr,
    dt_bias_ptr,
    g_ptr,
    beta_ptr,
    stride_a_batch: tl.constexpr,
    stride_a_token: tl.constexpr,
    stride_b_batch: tl.constexpr,
    stride_b_token: tl.constexpr,
):
    idx_seq = tl.program_id(0)
    if idx_seq >= batch:
        return
    if tl.program_id(1) == 0:
        heads = tl.arange(0, 32)
        head_mask = heads < 24
        gate_A_log = tl.load(A_log_ptr + heads, mask=head_mask)
        gate_dt_bias = tl.load(dt_bias_ptr + heads, mask=head_mask)
        for gate_token in tl.static_range(4):
            gate_a = tl.load(
                a_ptr + idx_seq * stride_a_batch + gate_token * stride_a_token + heads,
                mask=head_mask,
            )
            gate_b = tl.load(
                b_ptr + idx_seq * stride_b_batch + gate_token * stride_b_token + heads,
                mask=head_mask,
            )
            gate_x = gate_a.to(tl.float32) + gate_dt_bias.to(tl.float32)
            gate_softplus = tl.where(
                1.0 * gate_x <= 20.0, 1 / 1.0 * tl.log(1 + tl.exp(1.0 * gate_x)), gate_x
            )
            gate_g = -tl.exp(gate_A_log.to(tl.float32)) * gate_softplus
            gate_offset = (idx_seq * 4 + gate_token) * 24 + heads
            tl.store(
                g_ptr + gate_offset, gate_g.to(g_ptr.dtype.element_ty), mask=head_mask
            )
            gate_beta = tl.sigmoid(gate_b.to(tl.float32))
            tl.store(
                beta_ptr + gate_offset,
                gate_beta.to(beta_ptr.dtype.element_ty),
                mask=head_mask,
            )
    idx_feats = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    k_start_point: tl.constexpr = k_dim_size
    v_start_point: tl.constexpr = k_dim_size * 2
    q_feat_idx = idx_feats
    k_feat_idx = idx_feats - k_start_point
    v_feat_idx = idx_feats - v_start_point
    is_q_block = idx_feats < k_start_point
    is_k_block = (idx_feats >= k_start_point) & (idx_feats < v_start_point)
    is_v_block = (idx_feats >= v_start_point) & (idx_feats < dim)
    conv_state_init = 0
    current_last_index = 0
    conv_states_input_coord = tl.load(
        conv_state_indices_in_ptr + idx_seq * stride_state_indices + conv_state_init
    ).to(tl.int64)
    if conv_states_input_coord == pad_slot_id:
        return
    query_start_index = tl.load(query_start_loc_ptr + idx_seq).to(tl.int64)
    query_end_index = tl.load(query_start_loc_ptr + (idx_seq + 1)).to(tl.int64)
    state_len = state_len - (seqlen - (query_end_index - query_start_index))
    seqlen = query_end_index - query_start_index
    x_offset = query_start_index * stride_x_token
    q_base = query_start_index * stride_q_seq
    k_base = query_start_index * stride_k_seq
    v_base = query_start_index * stride_v_seq
    q_tok_stride = stride_q_seq
    k_tok_stride = stride_k_seq
    v_tok_stride = stride_v_seq
    if query_start_index == query_end_index:
        return
    conv_state_token_offset = (
        tl.load(num_accepted_tokens_ptr + idx_seq).to(tl.int64) - 1
    )
    conv_states_base = (
        conv_state_in_ptr
        + conv_states_input_coord * stride_conv_state_in_seq
        + idx_feats * stride_conv_state_in_dim
    )
    mask_w = idx_feats < dim
    prior_tokens = conv_states_base + conv_state_token_offset * stride_conv_state_in_tok
    conv_states_ptrs = prior_tokens
    col0 = tl.load(conv_states_ptrs, mask_w, 0.0)
    conv_states_ptrs = prior_tokens + 1 * stride_conv_state_in_tok
    col1 = tl.load(conv_states_ptrs, mask_w, 0.0)
    conv_states_ptrs = prior_tokens + 2 * stride_conv_state_in_tok
    col2 = tl.load(conv_states_ptrs, mask_w, 0.0)
    idx_tokens = tl.arange(0, NP2_STATELEN)
    conv_state_ptrs_source = (
        conv_state_in_ptr
        + conv_states_input_coord * stride_conv_state_in_seq
        + conv_state_token_offset * stride_conv_state_in_tok
        + (idx_feats * stride_conv_state_in_dim)[None, :]
        # A speculative step advances the window by one token.
        + ((idx_tokens + 1) * stride_conv_state_in_tok)[:, None]
    )
    mask = (
        (conv_states_input_coord < num_cache_lines)
        & (idx_tokens + seqlen < state_len)[:, None]
        & (idx_feats < dim)[None, :]
    )
    conv_state = tl.load(conv_state_ptrs_source, mask, other=0.0)
    VAL = state_len - seqlen
    x_base = x_ptr + x_offset + idx_feats * stride_x_dim
    x_ptrs = x_base[None, :] + ((idx_tokens - VAL) * stride_x_token)[:, None]
    mask_x = (
        (idx_tokens - VAL >= 0)[:, None]
        & (idx_tokens - VAL < seqlen)[:, None]
        & (idx_feats < dim)[None, :]
    )
    loaded_x = tl.load(x_ptrs, mask_x, 0.0)
    tl.debug_barrier()
    new_conv_state = tl.where(mask, conv_state, loaded_x)
    conv_states_offset = tl.load(
        conv_state_indices_ptr + idx_seq * stride_state_indices + current_last_index
    ).to(tl.int64)
    conv_state_ptrs_target = (
        conv_state_ptr
        + conv_states_offset * stride_conv_state_seq
        + idx_feats * stride_conv_state_dim
    )[None, :] + (idx_tokens * stride_conv_state_tok)[:, None]
    mask = (idx_tokens < state_len)[:, None] & (idx_feats < dim)[None, :]
    tl.store(conv_state_ptrs_target, new_conv_state, mask)
    acc_preload = tl.zeros((BLOCK_N,), dtype=tl.float32)
    w_base = w_ptr + idx_feats * stride_w_dim
    mask_w = idx_feats < dim
    w_ptrs = w_base + 0 * stride_w_width
    w_col0 = tl.load(w_ptrs, mask_w, other=0.0)
    w_ptrs = w_base + 1 * stride_w_width
    w_col1 = tl.load(w_ptrs, mask_w, other=0.0)
    w_ptrs = w_base + 2 * stride_w_width
    w_col2 = tl.load(w_ptrs, mask_w, other=0.0)
    w_ptrs = w_base + 3 * stride_w_width
    w_col3 = tl.load(w_ptrs, mask_w, other=0.0)
    x_base_1d = x_base
    mask_x_1d = idx_feats < dim
    for idx_token in tl.range(seqlen):
        acc = acc_preload
        matrix_w = w_col0
        matrix_x = col0
        for j in tl.static_range(4):
            if j == 1:
                matrix_w = w_col1
                matrix_x = col1
            elif j == 2:
                matrix_w = w_col2
                matrix_x = col2
            elif j == 3:
                matrix_w = w_col3
                x_ptrs_1d = x_base_1d + idx_token * stride_x_token
                matrix_x = tl.load(x_ptrs_1d, mask=mask_x_1d)
            acc += matrix_x * matrix_w
        col0 = col1
        col1 = col2
        col2 = matrix_x
        acc = acc / (1 + tl.exp(-acc))
        mask_token = idx_token < seqlen
        q_ptrs = (
            query_ptr + q_base + idx_token * q_tok_stride + q_feat_idx * stride_q_dim
        )
        tl.store(q_ptrs, acc, mask=mask_token & is_q_block)
        k_ptrs = key_ptr + k_base + idx_token * k_tok_stride + k_feat_idx * stride_k_dim
        tl.store(k_ptrs, acc, mask=mask_token & is_k_block)
        v_ptrs = (
            value_ptr + v_base + idx_token * v_tok_stride + v_feat_idx * stride_v_dim
        )
        tl.store(v_ptrs, acc, mask=mask_token & is_v_block)


def _positive_nonoverlapping(tensor: torch.Tensor) -> bool:
    # Conservative metadata-only check: no device read or synchronization.
    covered = 1
    for stride, size in sorted(zip(tensor.stride(), tensor.shape)):
        if size > 1:
            if stride < covered:
                return False
            covered += (size - 1) * stride
    return True


def _separate_storage(left: torch.Tensor, right: torch.Tensor) -> bool:
    # Reject a shared allocation conservatively, even if its views are disjoint.
    # Storage metadata is host-side; do not inspect device tensor values.
    return left.untyped_storage().data_ptr() != right.untyped_storage().data_ptr()


def _front_supported(
    *,
    mixed_blocks,
    a_blocks,
    b_blocks,
    conv_weights,
    conv_states,
    cache_indices,
    conv_window_phys,
    slot_table,
    accepted_tokens,
    cu_seqlens,
    A_log,
    dt_bias,
    batch_size,
    draft_token_num,
) -> bool:
    if type(batch_size) is not int or batch_size <= 0 or draft_token_num != 4:
        return False
    tensors = (
        mixed_blocks,
        a_blocks,
        b_blocks,
        conv_weights,
        conv_states,
        cache_indices,
        conv_window_phys,
        slot_table,
        accepted_tokens,
        cu_seqlens,
        A_log,
        dt_bias,
    )
    if any(not isinstance(t, torch.Tensor) for t in tensors):
        return False
    device = mixed_blocks.device
    if device.type != "cuda" or any(t.device != device for t in tensors):
        return False
    if mixed_blocks.shape != (batch_size, 4, 5120):
        return False
    if mixed_blocks.dtype != torch.bfloat16:
        return False
    # The qkv columns are usually a slice of a wider projection row (8192 for
    # qkvz, 8240 for qkvzba); the kernel takes the token stride as an argument.
    if (
        mixed_blocks.stride(2) != 1
        or mixed_blocks.stride(1) < 5120
        or mixed_blocks.stride(0) != 4 * mixed_blocks.stride(1)
    ):
        return False
    floating = (torch.bfloat16, torch.float16, torch.float32)
    for tensor in (a_blocks, b_blocks):
        if (
            tensor.shape != (batch_size, 4, 24)
            or tensor.dtype not in floating
            or tensor.stride(2) != 1
            or tensor.stride(1) < 24
            or tensor.stride(0) != 4 * tensor.stride(1)
        ):
            return False
    if (
        conv_weights.shape != (5120, 4)
        or conv_weights.dtype != torch.bfloat16
        or conv_weights.stride(1) != 1
        or conv_weights.stride(0) < 4
    ):
        return False
    if (
        conv_states.ndim != 3
        or conv_states.shape[0] <= 0
        or conv_states.shape[1] != 5120
        or conv_states.shape[2] < 3
        or conv_states.dtype not in (torch.bfloat16, torch.float32)
        or not _positive_nonoverlapping(conv_states)
    ):
        return False
    if (
        conv_window_phys.ndim != 3
        or conv_window_phys.shape[0] < batch_size
        or conv_window_phys.shape[1:] != (5120, 6)
        or conv_window_phys.stride() != (5120 * 6, 6, 1)
        or conv_window_phys.dtype != conv_states.dtype
        or not _separate_storage(conv_states, conv_window_phys)
    ):
        return False
    integer = (torch.int32, torch.int64)
    for tensor in (cache_indices, slot_table):
        if tensor.shape != (batch_size, 1) or tensor.dtype not in integer:
            return False
        if tensor.stride(0) != 1 or tensor.stride(1) != 1:
            return False
    if (
        accepted_tokens.shape != (batch_size,)
        or accepted_tokens.dtype not in integer
        or accepted_tokens.stride(0) != 1
        or cu_seqlens.shape != (batch_size + 1,)
        or cu_seqlens.dtype not in integer
        or cu_seqlens.stride(0) != 1
    ):
        return False
    for tensor in (A_log, dt_bias):
        if (
            tensor.shape != (24,)
            or tensor.dtype not in floating
            or tensor.stride(0) != 1
        ):
            return False
    return True


def fused_replayssm_verify_front(
    *,
    mixed_blocks,
    a_blocks,
    b_blocks,
    conv_weights,
    conv_states,
    cache_indices,
    conv_window_phys,
    slot_table,
    accepted_tokens,
    cu_seqlens,
    A_log,
    dt_bias,
    batch_size,
    draft_token_num,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Return five front outputs, or None before any launch for unsupported metadata.

    The caller owns cached slot_table (batch row), accepted_tokens (ones),
    cu_seqlens (draft boundaries) and valid live slots (-1 for padding). Their
    device values are read by the kernel; no host sync or hidden replacement
    tensors are introduced. Runtime compile/launch errors deliberately surface.
    """
    if not _front_supported(
        mixed_blocks=mixed_blocks,
        a_blocks=a_blocks,
        b_blocks=b_blocks,
        conv_weights=conv_weights,
        conv_states=conv_states,
        cache_indices=cache_indices,
        conv_window_phys=conv_window_phys,
        slot_table=slot_table,
        accepted_tokens=accepted_tokens,
        cu_seqlens=cu_seqlens,
        A_log=A_log,
        dt_bias=dt_bias,
        batch_size=batch_size,
        draft_token_num=draft_token_num,
    ):
        return None
    num_tokens = batch_size * draft_token_num
    # Match the original wrapper's cast target and order, then use the real
    # post-cast stride. A dtype conversion compacts the token stride to 5120.
    x = mixed_blocks.reshape(num_tokens, 5120).to(conv_window_phys.dtype)
    query = torch.empty((1, num_tokens, 8, 128), dtype=x.dtype, device=x.device)
    key = torch.empty_like(query)
    value = torch.empty((1, num_tokens, 24, 128), dtype=x.dtype, device=x.device)
    g = torch.empty((1, num_tokens, 24), dtype=torch.float32, device=x.device)
    beta = torch.empty((1, num_tokens, 24), dtype=b_blocks.dtype, device=x.device)
    _fused_replayssm_verify_front_kernel[(batch_size, 20)](
        x_ptr=x,
        w_ptr=conv_weights,
        conv_state_ptr=conv_window_phys,
        conv_state_in_ptr=conv_states,
        conv_state_indices_ptr=slot_table,
        conv_state_indices_in_ptr=cache_indices,
        num_accepted_tokens_ptr=accepted_tokens,
        query_start_loc_ptr=cu_seqlens,
        query_ptr=query,
        key_ptr=key,
        value_ptr=value,
        batch=batch_size,
        dim=5120,
        seqlen=draft_token_num,
        k_dim_size=1024,
        state_len=6,
        num_cache_lines=conv_states.shape[0],
        stride_x_dim=x.stride(1),
        stride_x_token=x.stride(0),
        stride_w_dim=conv_weights.stride(0),
        stride_w_width=conv_weights.stride(1),
        stride_conv_state_seq=conv_window_phys.stride(0),
        stride_conv_state_dim=conv_window_phys.stride(1),
        stride_conv_state_tok=conv_window_phys.stride(2),
        stride_conv_state_in_seq=conv_states.stride(0),
        stride_conv_state_in_dim=conv_states.stride(1),
        stride_conv_state_in_tok=conv_states.stride(2),
        stride_state_indices=slot_table.stride(0),
        stride_q_seq=query.stride(1),
        stride_q_dim=query.stride(3),
        stride_k_seq=key.stride(1),
        stride_k_dim=key.stride(3),
        stride_v_seq=value.stride(1),
        stride_v_dim=value.stride(3),
        pad_slot_id=-1,
        NP2_STATELEN=8,
        BLOCK_N=256,
        a_ptr=a_blocks,
        b_ptr=b_blocks,
        A_log_ptr=A_log,
        dt_bias_ptr=dt_bias,
        g_ptr=g,
        beta_ptr=beta,
        stride_a_batch=a_blocks.stride(0),
        stride_a_token=a_blocks.stride(1),
        stride_b_batch=b_blocks.stride(0),
        stride_b_token=b_blocks.stride(1),
    )
    return query, key, value, g, beta
