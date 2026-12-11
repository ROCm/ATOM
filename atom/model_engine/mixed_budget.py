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


def max_schedulable_decode(runner) -> tuple[int, int]:
    """The largest decode one rank can schedule -> ``(requests, width)``.

    ``width`` is the scheduler's tokens per request: ``1 + mtp_k`` (the
    drafter's, or the speculative config's on a PP stage without the
    drafter), but 1 on a P/D producer, whose scheduler never verifies drafts.
    The one source for the startup DP decode warmup, the mixed memory profile
    and the DP lm_head calibration ladder."""
    config = runner.config
    if getattr(getattr(runner, "tokenID_processor", None), "is_pd_producer", False):
        spec_tokens = 0
    elif getattr(runner, "drafter", None) is not None:
        spec_tokens = runner.drafter.mtp_k
    else:
        spec = getattr(config, "speculative_config", None)
        spec_tokens = getattr(spec, "num_speculative_tokens", 0) or 0
    width = 1 + spec_tokens
    decode_bs = max_schedulable_decode_bs(
        config.max_num_seqs, config.max_num_batched_tokens, width
    )
    return decode_bs, width
