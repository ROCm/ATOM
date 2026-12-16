# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The sampled DSpark Markov op's host plans on the CPU: a token's shards
(`unit_plan.least_shard_bits`, `unit_plan.shard_bits`) and the planes
launch's grid (`markov_logits_and_tile_stats.cta_grid`), over the drafters'
vocabularies, TP sizes and token counts on MI355X's CUs and MI300X's."""

import pytest
import torch
from conftest import gpu_stack_import

from atom.model_ops.spec_sampling.draft.unit_plan import (
    BLOCK_IDS,
    MAX_KEYS,
    MAX_UNITS,
    THREADS,
    least_shard_bits,
    shard_bits,
)
from atom.model_ops.spec_sampling.verify.layout import logit_format

planes = gpu_stack_import(
    "atom.model_ops.spec_sampling.draft.markov_logits_and_tile_stats"
)

#: (vocab_size, markov_rank): DeepSeek-V4.1's, Kimi-K3's, Kimi-K3.1's drafters.
CONFIGS = ((129280, 256), (163840, 256), (163840, 512))
TP_SIZES = (1, 2, 4, 8)
NUM_TOKENS = (1, 2, 16, 31, 32, 33, 64, 128, 255, 256, 512, 1000, 2000, 4096, 16384)
#: MI355X's CUs and MI300X's.
COMPUTE_UNITS = (256, 304)
#: Plane widths past one CTA's keys (`MAX_KEYS` x `THREADS`).
WIDE_PLANE_IDS = (MAX_KEYS * THREADS, MAX_KEYS * THREADS + 1, 4 * MAX_KEYS * THREADS)


def cdiv(a, b):
    return -(-a // b)


def _shard_holds(plane_ids, plane_shard_bits):
    return cdiv(plane_ids, 1 << plane_shard_bits) <= MAX_KEYS * THREADS


def _plane_ids_of(vocab_size, tp_size):
    return planes.plane_ids(cdiv(vocab_size, tp_size))


@pytest.mark.parametrize("plane_ids", (1, BLOCK_IDS, *WIDE_PLANE_IDS))
def test_least_shard_bits_is_the_fewest_shards_a_cta_holds(plane_ids):
    plane_shard_bits = least_shard_bits(plane_ids)
    assert _shard_holds(plane_ids, plane_shard_bits)
    assert plane_shard_bits == 0 or not _shard_holds(plane_ids, plane_shard_bits - 1)


@pytest.mark.parametrize("vocab_size,markov_rank", CONFIGS)
@pytest.mark.parametrize("num_compute_units", COMPUTE_UNITS)
def test_shard_bits_is_the_most_shards_within_every_bound(
    vocab_size, markov_rank, num_compute_units
):
    plane_ids = _plane_ids_of(vocab_size, 1)
    least = least_shard_bits(plane_ids)
    num_blocks = cdiv(plane_ids, BLOCK_IDS)
    for num_tokens in NUM_TOKENS:
        plane_shard_bits = shard_bits(num_tokens, plane_ids, num_compute_units)
        assert plane_shard_bits >= least
        if plane_shard_bits > least:
            # every step past the least kept within each bound
            assert 1 << plane_shard_bits <= num_blocks
            assert 1 << plane_shard_bits <= MAX_UNITS
            assert num_tokens << plane_shard_bits <= num_compute_units
        # one more shard breaks a bound
        more = plane_shard_bits + 1
        assert (
            1 << more > num_blocks
            or 1 << more > MAX_UNITS
            or num_tokens << more > num_compute_units
        )


@pytest.mark.parametrize("vocab_size,markov_rank", CONFIGS)
@pytest.mark.parametrize("tp_size", TP_SIZES)
@pytest.mark.parametrize("num_compute_units", COMPUTE_UNITS)
@pytest.mark.parametrize("logit_dtype", (torch.bfloat16, torch.float32))
def test_cta_grid_gives_every_token_cta_a_group(
    vocab_size, markov_rank, tp_size, num_compute_units, logit_dtype
):
    num_tiles = planes.tile_count(cdiv(vocab_size, tp_size))
    logits = logit_format(logit_dtype)
    wave_counts = planes._fitting_wave_counts(markov_rank, "c", logits)
    widest = wave_counts[0]
    for num_tokens in NUM_TOKENS:
        groups_per_cta, num_waves, token_ctas = planes.cta_grid(
            num_tokens, num_tiles, markov_rank, num_compute_units, logits, "c"
        )
        num_groups = cdiv(num_tokens, planes.GROUP_TOKENS)
        assert num_waves in wave_counts
        # every group covered, and the last token CTA has one
        assert groups_per_cta * token_ctas >= num_groups
        assert groups_per_cta * (token_ctas - 1) < num_groups
        # a narrower CTA only where its tiles leave no CU idle
        if num_waves < widest:
            assert cdiv(num_tiles, num_waves) <= num_compute_units
