# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The sampled DSpark Markov op's build keys and their kernel symbols, apart
from the kernels so a host without the GPU compiler reaches them: every
parameter a build compiles in is in its symbol (`build_key.kernel_symbol`),
a value a step passes at run time is not. Every key is the name of what it
carries, ``tp`` as `build_key.parallel_tag` spells it."""

from atom.mono.plan.build_key import kernel_symbol

#: `q_select_and_sample`'s launch forms on one GPU: a token split over units
#: whose units it holds at once (``split``), else a CTA a token
#: (``fused``); over TP ranks, `markov_sample_across_ranks`
#: (`unit_plan.shard_bits`).
STAGES = ("fused", "split")


#: How a planes build addresses the Markov tables' rows
#: (`markov_logits_and_tile_stats.row_layout`): ``c`` contiguous, each row
#: ``markov_rank`` elements past the last (a build constant); ``e`` / ``o`` each
#: table's row stride a kernel argument, every stride even / some stride
#: odd.
ROW_LAYOUTS = ("c", "e", "o")


def planes_symbol(
    markov_rank: int,
    int64_prev_ids: bool,
    logits: str,
    tables: str,
    tables_int64_base: bool,
    timeline: bool,
    row_layout: str,
    cta_waves: int,
    has_run_maxima: bool,
) -> str:
    """`markov_logits_and_tile_stats`' build: ``markov_rank`` the Markov rank
    (any; W2's K), ``int64_prev_ids`` int64 previous ids, ``logits`` /
    ``tables`` the base logits' and the tables' dtypes, ``tables_int64_base``
    the tables read from each row's 64-bit base, ``timeline`` the timeline
    stamps, ``row_layout`` the tables' row layout (`ROW_LAYOUTS`),
    ``cta_waves`` a CTA's waves, ``has_run_maxima`` the run maxima stored."""
    return kernel_symbol(
        "markov_logits_and_tile_stats",
        markov_rank=markov_rank,
        int64_prev_ids=int64_prev_ids,
        logits=logits,
        tables=tables,
        tables_int64_base=tables_int64_base,
        timeline=timeline,
        row_layout=row_layout,
        cta_waves=cta_waves,
        has_run_maxima=has_run_maxima,
    )


def q_sample_symbol(
    stage: str, int64_out: bool, keys_per_thread: int, limits: tuple, timeline: bool
) -> str:
    """`q_select_and_sample`'s build: ``stage`` its launch form (`STAGES`),
    ``int64_out`` int64 output ids, ``keys_per_thread`` the keys a thread,
    ``max_tp_size`` / ``max_units`` / ``max_head_blocks`` the most ranks,
    units and head blocks a token has (`q_select_and_sample.TokenLimits`),
    ``timeline`` the timeline stamps."""
    max_tp_size, max_units, max_head_blocks = limits
    return kernel_symbol(
        "markov_top_q_store_and_sample",
        stage=stage,
        int64_out=int64_out,
        keys_per_thread=keys_per_thread,
        max_tp_size=max_tp_size,
        max_units=max_units,
        max_head_blocks=max_head_blocks,
        timeline=timeline,
    )


def across_ranks_symbol(int64_out: bool, keys_per_thread: int, tp_size: int) -> str:
    """`markov_sample_across_ranks`' build: ``int64_out`` int64 output ids,
    ``keys_per_thread`` the keys a thread of a rank's plane row, ``tp_size``
    the TP ranks it hands off over (the key ``tp``,
    `build_key.parallel_tag`'s)."""
    return kernel_symbol(
        "markov_sample_across_ranks",
        int64_out=int64_out,
        keys_per_thread=keys_per_thread,
        tp=tp_size,
    )
