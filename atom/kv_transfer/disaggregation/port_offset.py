# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

"""Deterministic side-channel port layout for KV disaggregation."""

from __future__ import annotations


def side_channel_port_offset(
    dp_rank: int,
    tp_rank: int,
    tp_size: int = 1,
    pp_rank: int = 0,
    pp_size: int = 1,
    dp_size: int = 1,
) -> int:
    """Return the unique port offset for a worker's (pp, dp, tp) position."""
    return pp_rank * (dp_size * tp_size) + dp_rank * tp_size + tp_rank


def paired_prefill_ranks(
    decode_rank: int, prefill_tp: int, decode_tp: int
) -> tuple[int, range]:
    """The prefill TP rank that serves decode TP rank ``decode_rank``, and those
    that a decode narrower than the prefill leaves with no decode rank: this one
    releases them too, or nobody would."""
    unserved = range(decode_rank + decode_tp, prefill_tp, decode_tp)
    return decode_rank % prefill_tp, unserved


def decode_ranks_served(prefill_rank: int, prefill_tp: int, decode_tp: int) -> int:
    """How many decode TP ranks prefill TP rank ``prefill_rank`` serves, the inverse
    of `paired_prefill_ranks`; 1, the rank that releases it, for an unserved one."""
    return max(1, len(range(prefill_rank, decode_tp, prefill_tp)))


def consumer_region_indices(
    num_local_regions: int,
    num_local_layers: int,
    start_layer: int,
    num_consumer_regions: int,
    pp_size: int,
) -> list[int] | None:
    """Map a PP stage's local RDMA regions to consumer indices (group-major).

    Stride is derived from ``num_consumer_regions``, not ``num_hidden_layers``,
    so spec-decode's extra draft layer is handled automatically.

    Returns None when the layout is not uniform group-major.
    """
    if pp_size == 1 or num_local_layers == 0 or num_local_regions == 0:
        return list(range(num_local_regions))
    groups, remainder = divmod(num_local_regions, num_local_layers)
    if remainder != 0:
        return None
    stride, extra = divmod(num_consumer_regions, groups)
    if extra != 0:
        return None
    indices = [
        g * stride + start_layer + layer
        for g in range(groups)
        for layer in range(num_local_layers)
    ]
    if indices[-1] >= num_consumer_regions:
        return None
    return indices
