# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Every build of the sampled DSpark Markov op's kernels gets its own symbol,
on the CPU: the symbols come from `kernel_symbols` alone."""

import itertools

from atom.model_ops.spec_sampling.draft.kernel_symbols import (
    ROW_LAYOUTS,
    STAGES,
    across_ranks_symbol,
    candidate_tiles_symbol,
    logits_and_tile_stats_symbol,
    q_sample_symbol,
    survivor_sample_symbol,
    survivors_symbol,
)

#: A sampling's keys a thread: whole 16-byte loads up to
#: `top_k_radix_select.MAX_KEYS`.
PLANE_KEYS = range(8, 129, 8)
FLAGS = (False, True)
#: Markov ranks: `markov_logits_and_tile_stats` builds any, resident to
#: `markov_tile_gemv.RESIDENT_MARKOV_RANK` and streamed past it.
MARKOV_RANKS = range(1, 2049)
#: `markov_tile_gemv.LOGIT_DTYPES`' format names and
#: `TABLE_DTYPES`' names.
LOGITS = ("bf16", "f16", "f32")
TABLES = ("bf16", "f16")
#: A token's most head blocks (`q_sample_device.head_block_limit`): one
#: launch's, and past it a wave's blocks a trip.
HEAD_BLOCK_LIMITS = (64, 128, 320)
#: TP degrees `markov_sample_across_ranks` hands off over.
TP_SIZES = (1, 2, 4, 8, 16)
#: A Markov GEMV CTA's waves (`markov_logits_and_tile_stats._cta_wave_counts`).
NUM_WAVES = (1, 2, 4, 8)
#: Resident Markov ranks, the ones `markov_survivors` builds.
RESIDENT_MARKOV_RANKS = range(1, 513)
#: `markov_candidate_tiles`' tile keys a thread
#: (`markov_candidate_tiles.tile_keys_per_thread`): powers of two up to a
#: candidate word's tiles, every drafter's vocabulary's on every target among
#: them (`test_markov_unit_plan.test_the_drafters_tile_keys_a_thread`); a
#: wave's three blocks, past twice the waves' blocks, no drafter's reaches.
TILE_KEYS_PER_THREAD = (2, 4, 8, 16, 32)
#: `survivor_select_and_sample`'s tiles a thread
#: (`survivor_tiles_per_thread`).
TILES_PER_THREAD = range(1, 33)


def test_every_q_sample_build_has_its_own_symbol():
    builds = list(
        itertools.product(STAGES, FLAGS, PLANE_KEYS, HEAD_BLOCK_LIMITS, FLAGS)
    )
    symbols = {q_sample_symbol(*build) for build in builds}
    assert len(symbols) == len(builds)


def test_every_across_ranks_build_has_its_own_symbol():
    builds = list(itertools.product(FLAGS, PLANE_KEYS, TP_SIZES, (0, 8)))
    symbols = {across_ranks_symbol(*build) for build in builds}
    assert len(symbols) == len(builds)


def test_every_logits_and_tile_stats_build_has_its_own_symbol():
    builds = list(
        itertools.product(
            MARKOV_RANKS,
            FLAGS,
            LOGITS,
            TABLES,
            FLAGS,
            ROW_LAYOUTS,
            NUM_WAVES,
            FLAGS,
            FLAGS,
        )
    )
    symbols = {logits_and_tile_stats_symbol(*build) for build in builds}
    assert len(symbols) == len(builds)


def test_every_survivors_form_build_has_its_own_symbol():
    builds = [
        (candidate_tiles_symbol, build)
        for build in itertools.product(TILE_KEYS_PER_THREAD, HEAD_BLOCK_LIMITS)
    ]
    builds += [
        (survivors_symbol, build)
        for build in itertools.product(
            RESIDENT_MARKOV_RANKS, FLAGS, LOGITS, TABLES, NUM_WAVES
        )
    ]
    builds += [
        (survivor_sample_symbol, build)
        for build in itertools.product(FLAGS, TILES_PER_THREAD)
    ]
    symbols = {symbol_of(*build) for symbol_of, build in builds}
    assert len(symbols) == len(builds)


def test_symbols_spell_every_build_parameter():
    stem = (
        "q_select_and_sample"
        "_stagesplit_int64_out1_keys_per_thread16"
        "_max_head_blocks64"
    )
    symbol = q_sample_symbol("split", True, 16, 64)
    assert symbol == f"_ZN4atom{len(stem)}{stem}E"
    stem = "markov_sample_across_ranks_int64_out0_keys_per_thread24_tp8"
    symbol = across_ranks_symbol(False, 24, 8)
    assert symbol == f"_ZN4atom{len(stem)}{stem}E"
    stem = (
        "markov_logits_and_tile_stats_markov_rank256_int64_prev_ids0"
        "_logit_dtypef16_table_dtypebf16_tables_int64_base1_row_layouto"
        "_num_waves4_has_run_maxima1_has_planes1"
    )
    symbol = logits_and_tile_stats_symbol(
        256, False, "f16", "bf16", True, "o", 4, True, True
    )
    assert symbol == f"_ZN4atom{len(stem)}{stem}E"
    stem = "markov_candidate_tiles_keys_per_thread4_max_head_blocks64"
    symbol = candidate_tiles_symbol(4, 64)
    assert symbol == f"_ZN4atom{len(stem)}{stem}E"
    stem = (
        "markov_survivors_markov_rank256_int64_prev_ids1"
        "_logit_dtypef32_table_dtypebf16_num_waves8"
    )
    symbol = survivors_symbol(256, True, "f32", "bf16", 8)
    assert symbol == f"_ZN4atom{len(stem)}{stem}E"
    stem = "survivor_select_and_sample_int64_out0_tiles_per_thread2"
    symbol = survivor_sample_symbol(False, 2)
    assert symbol == f"_ZN4atom{len(stem)}{stem}E"
