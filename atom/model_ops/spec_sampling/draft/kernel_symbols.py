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
#: (`unit_plan.shard_bits`) whose units it holds at once (``split``), else a
#: CTA a token (``fused``); over TP ranks, `markov_sample_across_ranks`.
STAGES = ("fused", "split")


#: How a `markov_logits_and_tile_stats` build addresses the Markov tables'
#: rows (`markov_tile_gemv.row_layout`): ``c`` contiguous, each row
#: ``markov_rank`` elements past the last (a build constant); ``e`` / ``o`` each
#: table's row stride a kernel argument, every stride even / some stride
#: odd.
ROW_LAYOUTS = ("c", "e", "o")


def logits_and_tile_stats_symbol(
    markov_rank: int,
    int64_prev_ids: bool,
    logit_dtype: str,
    table_dtype: str,
    tables_int64_base: bool,
    row_layout: str,
    num_waves: int,
    has_run_maxima: bool,
    has_planes: bool,
) -> str:
    """`markov_logits_and_tile_stats`' build: ``markov_rank`` the Markov rank
    (any; W2's K), ``int64_prev_ids`` int64 previous ids, ``logit_dtype`` /
    ``table_dtype`` the base logits' and the tables' dtypes,
    ``tables_int64_base`` the tables read from each row's 64-bit base,
    ``row_layout`` the tables' row layout (`ROW_LAYOUTS`), ``num_waves`` a
    CTA's waves, ``has_run_maxima`` the run maxima stored, ``has_planes`` the
    key and low planes stored."""
    return kernel_symbol(
        "markov_logits_and_tile_stats",
        markov_rank=markov_rank,
        int64_prev_ids=int64_prev_ids,
        logit_dtype=logit_dtype,
        table_dtype=table_dtype,
        tables_int64_base=tables_int64_base,
        row_layout=row_layout,
        num_waves=num_waves,
        has_run_maxima=has_run_maxima,
        has_planes=has_planes,
    )


def candidate_tiles_symbol(keys_per_thread: int, max_head_blocks: int) -> str:
    """`markov_candidate_tiles`' build: ``keys_per_thread`` the tile maxima'
    keys a thread holds, ``max_head_blocks`` the most head blocks a token has
    (`q_sample_device.head_block_limit`)."""
    return kernel_symbol(
        "markov_candidate_tiles",
        keys_per_thread=keys_per_thread,
        max_head_blocks=max_head_blocks,
    )


def survivors_symbol(
    markov_rank: int,
    int64_prev_ids: bool,
    logit_dtype: str,
    table_dtype: str,
    num_waves: int,
) -> str:
    """`markov_survivors`' build: its GEMV's parameters as
    `markov_logits_and_tile_stats`' (`logits_and_tile_stats_symbol`) but the
    row layout and the 64-bit bases (contiguous rows, at 32-bit offsets),
    ``markov_rank`` a resident one."""
    return kernel_symbol(
        "markov_survivors",
        markov_rank=markov_rank,
        int64_prev_ids=int64_prev_ids,
        logit_dtype=logit_dtype,
        table_dtype=table_dtype,
        num_waves=num_waves,
    )


def survivor_sample_symbol(int64_out: bool, tiles_per_thread: int) -> str:
    """`survivor_select_and_sample`'s build: ``int64_out`` int64 output ids,
    ``tiles_per_thread`` the tiles a thread gathers the survivors of."""
    return kernel_symbol(
        "survivor_select_and_sample",
        int64_out=int64_out,
        tiles_per_thread=tiles_per_thread,
    )


def q_sample_symbol(
    stage: str,
    int64_out: bool,
    keys_per_thread: int,
    max_head_blocks: int,
    is_unit_0_unclaimed: bool = False,
) -> str:
    """`q_select_and_sample`'s build: ``stage`` its launch form (`STAGES`),
    ``int64_out`` int64 output ids, ``keys_per_thread`` the keys a thread,
    ``max_head_blocks`` the most head blocks a token has
    (`q_sample_device.head_block_limit`); ``is_unit_0_unclaimed`` a test's
    build alone, the rescue path forced (`q_select_and_sample.build_stage`),
    a stem of its own so no deployment's symbol changes; False is the
    deployment's build (`markov_sample_plan.stage_args` never passes it)."""
    stem = "q_select_and_sample"
    if is_unit_0_unclaimed:
        stem = "q_select_and_sample_unit_0_unclaimed"
    return kernel_symbol(
        stem,
        stage=stage,
        int64_out=int64_out,
        keys_per_thread=keys_per_thread,
        max_head_blocks=max_head_blocks,
    )


def across_ranks_symbol(
    int64_out: bool, keys_per_thread: int, tp_size: int, replicated: int = 0
) -> str:
    """`markov_sample_across_ranks`' build: ``int64_out`` int64 output ids,
    ``keys_per_thread`` the keys a thread of a rank's plane row, ``tp_size``
    the TP ranks it hands off over (the key ``tp``,
    `build_key.parallel_tag`'s). ``replicated``: a replicated build's most
    tokens a launch, always `REPLICATED_MAX_TOKENS` (every rank samples
    every token of a batch of at most that many; the key names the build
    replicated); 0: the owner build, whose symbol has no such key."""
    keys = {"int64_out": int64_out, "keys_per_thread": keys_per_thread}
    if replicated:
        keys["replicated"] = replicated
    return kernel_symbol("markov_sample_across_ranks", **keys, tp=tp_size)
