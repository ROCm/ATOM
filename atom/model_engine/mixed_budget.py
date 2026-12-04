# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Token bounds shared by mixed admission, configuration and startup profiling."""


def prefill_floor(token_budget: int) -> int:
    return max(1, token_budget // 8)


def decode_seats(token_budget: int, max_seqs: int, width: int, prefill=1) -> int:
    """Decode rows that fit beside at least one prefill row."""
    return max(0, min(max_seqs - 1, (token_budget - prefill) // width))


def max_schedulable_decode_bs(
    max_num_seqs: int, max_num_batched_tokens: int, full_q_len: int
) -> int:
    """Largest decode batch admitted by the scheduler's per-engine bounds.

    Admission charges the full speculative width before any query shrinking.
    The token bound is not divided by DP or PCP size.
    """
    return min(max_num_seqs, max_num_batched_tokens // full_q_len)
