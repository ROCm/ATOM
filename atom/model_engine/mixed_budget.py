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


def num_tokens_per_req(config, has_drafter: bool = True) -> int:
    """A decode graph's tokens a request: the draft tokens and one where the
    rank runs the drafter (a speculative config on the last PP stage; its
    ``mtp_k`` is ``num_speculative_tokens``), else one.

    ``ModelRunner.capture_cudagraph``'s ``full_q_len`` and the mono runners'
    AOT preloads' (``aot_keys.graph_rows``)."""
    spec = config.speculative_config if has_drafter else None
    return 1 if spec is None else 1 + spec.num_speculative_tokens


def captured_decode_sizes(config, full_q_len: int, ladder=None) -> list[int]:
    """The decode batch sizes this deployment captures a CUDA graph at,
    widest first: the capture ladder (``Config.capture_sizes``, or
    ``ladder``, a runner's rounding of it) up to the widest decode batch the
    scheduler admits at ``full_q_len`` tokens a request
    (``max_schedulable_decode_bs``, ``num_tokens_per_req``); none under
    ``--enforce-eager``, which captures no graph.

    ``ModelRunner.capture_cudagraph`` captures these, and the mono runners'
    AOT preloads build the kernels of these (``aot_keys.graph_rows``)."""
    if config.enforce_eager:
        return []
    max_bs = max_schedulable_decode_bs(
        config.max_num_seqs, config.max_num_batched_tokens, full_q_len
    )
    sizes = config.capture_sizes if ladder is None else ladder
    return sorted((s for s in sizes if s <= max_bs), reverse=True)


def max_schedulable_decode(runner) -> tuple[int, int]:
    """The largest decode one rank can schedule -> ``(requests, width)``.

    ``width`` is the scheduler's tokens per request: ``1 + mtp_k`` (the
    drafter's, or the speculative config's on a PP stage without the
    drafter), but 1 on a P/D producer, whose scheduler never verifies drafts.
    The one source for the startup DP decode warmup, the mixed memory profile
    and the DP lm_head calibration ladder."""
    config = runner.config
    if runner.tokenID_processor.is_pd_producer:
        spec_tokens = 0
    elif getattr(runner, "drafter", None) is not None:
        spec_tokens = runner.drafter.mtp_k
    elif config.speculative_config is None:
        spec_tokens = 0
    else:
        spec_tokens = config.speculative_config.num_speculative_tokens
    width = 1 + spec_tokens
    decode_bs = max_schedulable_decode_bs(
        config.max_num_seqs, config.max_num_batched_tokens, width
    )
    return decode_bs, width
