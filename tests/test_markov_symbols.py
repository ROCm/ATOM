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
    planes_symbol,
    q_sample_symbol,
)

#: A sampling's keys a thread: whole 16-byte loads up to
#: `top_k_radix_select.MAX_KEYS`.
PLANE_KEYS = range(8, 129, 8)
FLAGS = (False, True)
#: Markov ranks: the planes kernel builds any, resident to
#: `markov_logits_and_tile_stats.RESIDENT_MARKOV_RANK` and streamed past it.
MARKOV_RANKS = range(1, 2049)
#: `markov_logits_and_tile_stats.LOGIT_DTYPES`' format names and
#: `TABLE_DTYPES`' names.
LOGITS = ("bf16", "f16", "f32")
TABLES = ("bf16", "f16")
#: Token limits (`q_select_and_sample.TokenLimits`): one launch's,
#: TP16's, and a 2M-id token's on one GPU and at TP16.
LIMITS = ((8, 16, 64), (16, 16, 64), (8, 32, 320), (16, 16, 256))
#: TP degrees `markov_sample_across_ranks` hands off over.
TP_SIZES = (1, 2, 4, 8, 16)
#: A planes CTA's waves (`markov_logits_and_tile_stats.cta_grid`):
#: `max_cta_waves` and its halvings.
CTA_WAVES = (1, 2, 4, 8)


def test_every_q_sample_build_has_its_own_symbol():
    builds = list(itertools.product(STAGES, FLAGS, PLANE_KEYS, LIMITS, FLAGS))
    symbols = {q_sample_symbol(*build) for build in builds}
    assert len(symbols) == len(builds)


def test_every_across_ranks_build_has_its_own_symbol():
    builds = list(itertools.product(FLAGS, PLANE_KEYS, TP_SIZES))
    symbols = {across_ranks_symbol(*build) for build in builds}
    assert len(symbols) == len(builds)


def test_every_planes_build_has_its_own_symbol():
    builds = list(
        itertools.product(
            MARKOV_RANKS,
            FLAGS,
            LOGITS,
            TABLES,
            FLAGS,
            FLAGS,
            ROW_LAYOUTS,
            CTA_WAVES,
            FLAGS,
        )
    )
    symbols = {planes_symbol(*build) for build in builds}
    assert len(symbols) == len(builds)


def test_symbols_spell_every_build_parameter():
    stem = (
        "markov_top_q_store_and_sample"
        "_stagesplit_int64_out1_keys_per_thread16"
        "_max_tp_size8_max_units16_max_head_blocks64_timeline0"
    )
    symbol = q_sample_symbol("split", True, 16, (8, 16, 64), False)
    assert symbol == f"_ZN4atom{len(stem)}{stem}E"
    stem = "markov_sample_across_ranks_int64_out0_keys_per_thread24_tp8"
    symbol = across_ranks_symbol(False, 24, 8)
    assert symbol == f"_ZN4atom{len(stem)}{stem}E"
    stem = (
        "markov_logits_and_tile_stats_markov_rank256_int64_prev_ids0_logitsf16"
        "_tablesbf16_tables_int64_base1_timeline1_row_layouto_cta_waves4"
        "_has_run_maxima1"
    )
    symbol = planes_symbol(256, False, "f16", "bf16", True, True, "o", 4, True)
    assert symbol == f"_ZN4atom{len(stem)}{stem}E"
