# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Opt-in GDN prefill front: aiter's FlyDSL conv, split and q/k L2 norm in one launch.

A caller that has the batch's sequence lengths on the host passes them once per
eager batch (front_schedule). The first layer the front runs builds the 128-token
conv schedule from them and the batch's other layers reuse it, so a batch whose
layers aiter rejects builds none. Without the lengths, and under graph capture,
the existing convolution runs.
Slot values remain the allocator's contract: unique live destinations, no
destination aliasing another sequence's source, shared read-only sources
permitted. No per-layer host synchronization.
"""

import functools
import inspect
import logging

import torch

from atom.utils import envs

logger = logging.getLogger(__name__)

_ENABLED = envs.ATOM_ENABLE_GDN_PREFILL_FRONT


@functools.cache
def _log_once(level, message):
    logger.log(level, message)


@functools.cache
def _ops():
    """aiter's FlyDSL prefill front, or None when this aiter cannot serve it.

    The caller reads and writes conv state through separate slot tables, so the
    kernel must accept `cache_indices_in`.
    """
    try:
        from aiter.ops.flydsl.gdn_prefill import (
            flydsl_gdn_prefill_front,
            gdn_prefill_front_supported,
        )
        from aiter.ops.prefill_batch_metadata import (
            build_causal_conv_prefill_metadata,
        )
    except ImportError:
        logger.warning(
            "aiter has no FlyDSL GDN prefill front; ATOM_ENABLE_GDN_PREFILL_FRONT "
            "keeps the Triton conv"
        )
        return None
    if "cache_indices_in" not in inspect.signature(flydsl_gdn_prefill_front).parameters:
        logger.warning(
            "aiter's flydsl_gdn_prefill_front takes no cache_indices_in; "
            "ATOM_ENABLE_GDN_PREFILL_FRONT keeps the Triton conv"
        )
        return None
    return (
        flydsl_gdn_prefill_front,
        gdn_prefill_front_supported,
        build_causal_conv_prefill_metadata,
    )


class FrontSchedule:
    """One eager batch's host lengths, and the conv schedule built from them."""

    def __init__(self, query_start_loc, lengths):
        self.query_start_loc = query_start_loc
        self.lengths = lengths

    @functools.cached_property
    def metadata(self):
        return _ops()[2](
            self.lengths, query_start_loc=self.query_start_loc, block_sizes=(128,)
        )


def front_schedule(query_start_loc, lengths):
    if (
        not _ENABLED
        or _ops() is None
        or lengths is None
        or not query_start_loc.is_cuda
        or torch.cuda.is_current_stream_capturing()
        or query_start_loc.ndim != 1
        or query_start_loc.dtype not in (torch.int32, torch.int64)
        or query_start_loc.numel() <= 1
        or len(lengths) != query_start_loc.numel() - 1
    ):
        return None
    return FrontSchedule(query_start_loc, lengths)


def try_prefill_front(
    qkv,
    weight,
    conv_state,
    write_slots,
    read_slots,
    has_initial_state,
    query_start_loc,
    num_k_heads,
    num_v_heads,
    *,
    head_k_dim,
    head_v_dim,
    bias,
    activation,
    schedule,
    block_state_updates,
):
    """Return 2-D q/k/v with normalized q/k, or None for the original path.

    An admitted launch failure propagates: the kernel may already have updated the
    state, so retrying the original convolution would apply the step twice.
    """
    if (
        not _ENABLED
        or schedule is None
        or block_state_updates
        or bias is not None
        or not (activation is True or activation in ("silu", "swish"))
        or head_k_dim != 128
        or head_v_dim != 128
        or not qkv.is_cuda
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    ops = _ops()
    if ops is None:
        return None
    run, supported, _ = ops
    if not supported(
        qkv, weight, conv_state, num_k_heads, num_v_heads, qkvz_layout="flat"
    ):
        _log_once(
            logging.WARNING,
            "aiter's FlyDSL GDN prefill front does not support this layer (arch, "
            "heads or tensors); ATOM_ENABLE_GDN_PREFILL_FRONT keeps the Triton conv",
        )
        return None
    if query_start_loc is None or query_start_loc.ndim != 1:
        return None
    n = query_start_loc.numel() - 1
    # Only flat int32/int64 slot tables on the qkv device are accepted; block
    # tables and other layouts keep the Triton conv.
    for index in (query_start_loc, write_slots, read_slots):
        if (
            index is None
            or index.ndim != 1
            or index.dtype not in (torch.int32, torch.int64)
            or index.device != qkv.device
        ):
            return None
    if write_slots.numel() != n or read_slots.numel() != n:
        return None
    if has_initial_state is not None and (
        has_initial_state.ndim != 1
        or has_initial_state.numel() != n
        or has_initial_state.device != qkv.device
        or has_initial_state.dtype
        not in (torch.bool, torch.uint8, torch.int32, torch.int64)
    ):
        return None
    q, k, v = run(
        qkv,
        weight,
        conv_state,
        write_slots,
        has_initial_state,
        query_start_loc,
        num_k_heads,
        num_v_heads,
        metadata=schedule.metadata,
        qkvz_layout="flat",
        cache_indices_in=read_slots,
    )
    _log_once(logging.INFO, "GDN prefill: using aiter's FlyDSL prefill front")
    tokens = qkv.shape[0]
    return (
        q.view(tokens, num_k_heads * head_k_dim),
        k.view(tokens, num_k_heads * head_k_dim),
        v.view(tokens, num_v_heads * head_v_dim),
    )
