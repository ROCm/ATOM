# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""aiter's fused GDN decode and MTP verify: conv, gating, q/k L2 norm and
recurrence in one FlyDSL launch per layer.

The kernels read the in_proj rows themselves, so the caller must own rows laid out
as [q | k | v | z] and [b | a] (`in_proj_rows`). The SSM state is aiter's physical
VK pool, not ATOM's logical KV view. A rejected layer leaves every buffer untouched;
an admitted launch error propagates, because the kernel may already have written
state and running the unfused path would apply the step twice.
"""

import functools
import logging

import torch
from aiter.ops.flydsl.gdn_decode import (
    fused_qkvzba_conv1d_gated_delta_rule_decode_flydsl,
    fused_qkvzba_conv1d_gated_delta_rule_verify_flydsl,
    gdn_fused_decode_supported,
)

from .gdn_flydsl import _log_dispatch

logger = logging.getLogger(__name__)


@functools.cache
def _warn_once(message):
    logger.warning(message)


def warn_unused(*, replayssm):
    """Say once why a layer that asked for the fused kernels keeps another path."""
    _warn_once(
        "ATOM_ENABLE_GDN_FUSED_DECODE=1 has no effect: FlyDSL GDN decode is off for "
        "this arch, state or configuration"
        + (
            ", or aiter's fused verify cannot replay this server's ReplaySSM records "
            "(an explicit ATOM_REPLAYSSM_ROUTE, a long ATOM_REPLAYSSM_CACHE_LEN, more "
            "than 8 draft tokens, or heads or dtypes it does not serve)"
            if replayssm
            else ""
        )
    )


def in_proj_rows(mixed_qkv, b, value_dim):
    """The [q|k|v|z] and [b|a] rows that `mixed_qkv` and `b` are the heads of.

    A copy instead of a view does not span such rows, and as_strided raises on it.
    """
    tokens, conv_dim = mixed_qkv.shape
    qkvz = mixed_qkv.as_strided((tokens, conv_dim + value_dim), mixed_qkv.stride())
    ba = b.as_strided((tokens, 2 * b.shape[1]), b.stride())
    return qkvz, ba


def _supported(inputs, num_k_heads):
    if gdn_fused_decode_supported(*inputs, num_k_heads, qkvz_layout="flat"):
        return True
    _warn_once(
        "aiter's fused GDN decode/verify does not support this layer (arch, heads or "
        "tensors); ATOM_ENABLE_GDN_FUSED_DECODE keeps the unfused path"
    )
    return False


def can_replay(inputs, num_k_heads, capacity, num_draft_tokens):
    """Whether aiter's verify serves ReplaySSM records of this shape.

    `inputs` is as in `try_fused_decode`, with state pools of one slot. Asked before
    the pool's layout is chosen: a VK checkpoint has no unfused ReplaySSM verify.
    """
    ssm_state = inputs[-1]
    records = (*ssm_state.shape[:2], capacity)
    return gdn_fused_decode_supported(
        *inputs,
        num_k_heads,
        qkvz_layout="flat",
        replay_records=(
            ssm_state.new_empty((*records, ssm_state.shape[-1]), dtype=torch.bfloat16),
            ssm_state.new_empty((*records, ssm_state.shape[-2]), dtype=torch.bfloat16),
            ssm_state.new_empty(records, dtype=torch.float32),
            ssm_state.new_empty(1, dtype=torch.int32),
        ),
        num_draft_tokens=num_draft_tokens,
    )


def try_fused_decode(inputs, out, slots, num_k_heads):
    """One token per request into `out`; False when aiter rejects the layer.

    `inputs` is (qkvz, ba, conv_state, conv_weight, A_log, dt_bias, ssm_state).
    `slots` indexes both state pools, which are updated in place (-1 = pad).
    """
    if not _supported(inputs, num_k_heads):
        return False
    fused_qkvzba_conv1d_gated_delta_rule_decode_flydsl(
        *inputs, out, slots, num_k_heads, qkvz_layout="flat"
    )
    _log_dispatch("decode (fused conv + recurrence)")
    return True


def try_fused_verify(
    inputs,
    out,
    slots,
    step_states,
    step_rows,
    step_conv_windows,
    num_k_heads,
    num_draft_tokens,
    replay_records=None,
):
    """A chain of draft tokens per request into `out`; False when unsupported.

    `inputs` and `slots` are as in `try_fused_decode`. Step t of request i writes its
    state and conv window to row `step_rows[i]`, step t, and the SSM pool is only read.
    The live conv state is shifted past every draft token: the caller must rewrite it
    from the window of the last accepted step.

    With ReplaySSM's `replay_records` (k, u, g, write_pos) `step_states` is None: the
    pool holds the checkpoint, which a flush rewrites, and each step appends a record.
    `can_replay` admitted them, so aiter raises rather than this returning False.
    """
    if replay_records is None and not _supported(inputs, num_k_heads):
        return False
    fused_qkvzba_conv1d_gated_delta_rule_verify_flydsl(
        *inputs,
        out,
        slots,
        step_states,
        step_rows,
        step_conv_windows,
        num_k_heads,
        num_draft_tokens,
        # The kernel always writes a contiguous z; ATOM's gated norm reads its own.
        torch.empty_like(out),
        qkvz_layout="flat",
        # Left out for full states, which ROCm/aiter#8792 alone can serve.
        **({} if replay_records is None else {"replay_records": replay_records}),
    )
    _log_dispatch(
        "MTP verify (fused conv + recurrence"
        + (")" if replay_records is None else " on ReplaySSM)")
    )
    return True
