# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The sampled DSpark Markov op's host plans without a GPU: a token's shards
(`unit_plan.least_shard_bits`, `unit_plan.shard_bits`) and the first
launch's grid (`markov_logits_and_tile_stats.cta_grid`), over the drafters'
vocabularies, TP sizes and token counts on MI355X's CUs and MI300X's, and
the launch's narrower widths on MI355X (`balanced_cta_grid`, by the CTAs a
CU holds as HIP answered them there); the candidate tiles' share of a
token's head blocks a wave (`markov_candidate_tiles.tile_keys_per_thread`)
at every head block count on each wave width; the batches the ``survivors``
form takes (`markov_sample_plan._batch_takes_survivors`) on every target,
on one GPU alone (`markov_sample_plan.survivors_max_num_tokens`)."""

import pytest
import torch

from atom.model_ops.spec_sampling.draft import markov_logits_and_tile_stats as planes
from atom.model_ops.spec_sampling.draft import markov_sample_plan as sample_plan
from atom.model_ops.spec_sampling.draft.markov_candidate_tiles import (
    KEYS_PER_WORD,
    MAX_NUM_TILES,
    tile_keys_per_thread,
    waves_per_head_block,
)
from atom.model_ops.spec_sampling.draft.q_sample_device import (
    head_block_limit,
    head_block_tiles,
)
from atom.model_ops.spec_sampling.draft.top_k_radix_select import cta_waves
from atom.model_ops.spec_sampling.draft.unit_plan import (
    BLOCK_IDS,
    MAX_KEYS,
    THREADS,
    least_shard_bits,
    shard_bits,
)
from atom.model_ops.spec_sampling.targets import IMPLEMENTED_ARCHS
from atom.model_ops.spec_sampling.verify.layout import logit_format
from atom.mono.device.ops import wave_of

#: (vocab_size, markov_rank): DeepSeek-V4.1's, Kimi-K3's, Kimi-K3.1's drafters.
CONFIGS = ((129280, 256), (163840, 256), (163840, 512))
#: The drafters' vocabularies: a token's shards are its plane's alone.
VOCAB_SIZES = tuple(sorted({vocab_size for vocab_size, _ in CONFIGS}))
TP_SIZES = (1, 2, 4, 8)
NUM_TOKENS = (1, 2, 16, 31, 32, 33, 64, 128, 255, 256, 512, 1000, 2000, 4096, 16384)
#: MI355X's CUs and MI300X's.
COMPUTE_UNITS = (256, 304)
#: {num_compute_units: {num_tokens: shard_bits}} of a one-GPU plane of either
#: vocabulary (16 and 20 head blocks), worked out by hand: 16 units (the most
#: a token has, no more than its blocks) while every unit takes a CU of its
#: own, halved as the tokens double; fewer than 4 units leave a unit more
#: than `MAX_SPLIT_KEYS` keys a thread, so those tokens run fused (0).
SHARD_BITS = {
    256: {1: 4, 2: 4, 16: 4, 31: 3, 32: 3, 33: 2, 64: 2},
    304: {1: 4, 2: 4, 16: 4, 31: 3, 32: 3, 33: 3, 64: 2},
}
#: The max batch a work's ``survivors`` hand-offs are sized for: past the
#: fewest tokens the form takes at any rank.
WORK_MAX_NUM_TOKENS = 4096
#: Plane widths past one CTA's keys (`MAX_KEYS` x `THREADS`).
WIDE_PLANE_IDS = (MAX_KEYS * THREADS, MAX_KEYS * THREADS + 1, 4 * MAX_KEYS * THREADS)
#: MI355X's CUs, and the CTAs one holds of each bf16-logit planes build by
#: (markov_rank, num_waves): HIP's answer there
#: (`code_objects.compiled_ctas_per_cu`).
NUM_COMPUTE_UNITS = 256
MI355X_CTAS_PER_CU = {
    (256, 8): 1,
    (256, 4): 3,
    (256, 2): 5,
    (256, 1): 6,
    (512, 4): 1,
    (512, 2): 2,
    (512, 1): 3,
}
#: The token counts `balanced_cta_grid` is checked at.
BALANCED_NUM_TOKENS = tuple(2**i for i in range(15))
#: (vocab_size, markov_rank, tp_size): {num_tokens: num_waves}, the batches
#: whose launch `balanced_cta_grid` narrows past `cta_grid` on MI355X.
NARROWED = {
    (163840, 256, 1): {num_tokens: 2 for num_tokens in (1, 2, 4, 8, 16)},
    (163840, 256, 2): {num_tokens: 2 for num_tokens in (1, 2, 4, 8, 16)},
    (163840, 256, 4): {32: 2},
    (163840, 256, 8): {64: 2},
    (163840, 512, 1): {num_tokens: 2 for num_tokens in (1, 2, 4, 8, 16)},
    (163840, 512, 2): {num_tokens: 2 for num_tokens in (1, 2, 4, 8, 16)},
}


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


@pytest.mark.parametrize("vocab_size", VOCAB_SIZES)
@pytest.mark.parametrize("num_compute_units", COMPUTE_UNITS)
def test_shard_bits_is_the_most_shards_within_every_bound(
    vocab_size, num_compute_units
):
    """The most shards within every bound, or 0 (``fused``) where they leave
    a unit past `MAX_SPLIT_KEYS` keys a thread: the shards worked out by
    hand (`SHARD_BITS`)."""
    plane_ids = _plane_ids_of(vocab_size, 1)
    expected = SHARD_BITS[num_compute_units]
    for num_tokens in NUM_TOKENS:
        assert shard_bits(num_tokens, plane_ids, num_compute_units) == expected.get(
            num_tokens, 0
        ), num_tokens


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


def _mi355x_balanced_grid(vocab_size, markov_rank, tp_size, num_tokens):
    """`balanced_cta_grid` of a bf16-logit batch on MI355X, and the widths
    whose CTAs a CU holds it asked, in order."""
    asked = []

    def ctas_per_cu(num_waves):
        asked.append(num_waves)
        return MI355X_CTAS_PER_CU[markov_rank, num_waves]

    grid = planes.balanced_cta_grid(
        num_tokens,
        planes.tile_count(cdiv(vocab_size, tp_size)),
        markov_rank,
        NUM_COMPUTE_UNITS,
        logit_format(torch.bfloat16),
        "c",
        ctas_per_cu,
    )
    return grid, asked


@pytest.mark.parametrize("vocab_size,markov_rank", CONFIGS)
@pytest.mark.parametrize("tp_size", TP_SIZES)
def test_balanced_cta_grid_narrows_only_the_batches_mi355x_holds(
    vocab_size, markov_rank, tp_size
):
    narrowed = NARROWED.get((vocab_size, markov_rank, tp_size), {})
    num_tiles = planes.tile_count(cdiv(vocab_size, tp_size))
    logits = logit_format(torch.bfloat16)
    for num_tokens in BALANCED_NUM_TOKENS:
        grid, asked = _mi355x_balanced_grid(
            vocab_size, markov_rank, tp_size, num_tokens
        )
        old = planes.cta_grid(
            num_tokens, num_tiles, markov_rank, NUM_COMPUTE_UNITS, logits, "c"
        )
        if num_tokens in narrowed:
            num_groups = cdiv(num_tokens, planes.GROUP_TOKENS)
            assert grid == (1, narrowed[num_tokens], num_groups)
            assert grid[1] < old[1]
        else:
            # the same waves and token CTAs, so the same build and grid
            assert grid == old
        # a narrower width asked is the one taken: no build compiled in vain
        narrower_asked = [num_waves for num_waves in asked if num_waves != old[1]]
        assert narrower_asked == ([grid[1]] if grid != old else [])


@pytest.mark.parametrize("arch", IMPLEMENTED_ARCHS)
def test_every_head_block_is_held_in_shares_of_whole_key_words(arch, monkeypatch):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
    waves, tiles_per_block = cta_waves(), head_block_tiles()
    whole_block_keys = tiles_per_block // wave_of(None)
    for num_blocks in range(1, MAX_NUM_TILES // tiles_per_block + 1):
        for num_tiles in (
            (num_blocks - 1) * tiles_per_block + 1,
            num_blocks * tiles_per_block,
        ):
            keys_per_thread = tile_keys_per_thread(num_tiles)
            waves_per_block = waves_per_head_block(keys_per_thread)
            keys_per_block = whole_block_keys // waves_per_block
            blocks_per_wave = keys_per_thread // keys_per_block
            held_blocks = blocks_per_wave * (waves // waves_per_block)
            # every block held by its waves, a share of whole key words each,
            # within the build's head blocks
            assert waves_per_block & (waves_per_block - 1) == 0
            assert waves % waves_per_block == 0
            assert keys_per_block % KEYS_PER_WORD == 0
            assert blocks_per_wave * keys_per_block == keys_per_thread
            assert num_blocks <= held_blocks <= head_block_limit(num_tiles)
            # the fewest blocks a wave
            assert held_blocks - waves // waves_per_block < num_blocks


@pytest.mark.parametrize(
    "arch, vocab_size, keys_per_thread",
    [
        ("gfx950", 129280, 2),
        ("gfx950", 163840, 4),
        ("gfx1250", 129280, 4),
        ("gfx1250", 163840, 8),
    ],
)
def test_the_drafters_tile_keys_a_thread(
    arch, vocab_size, keys_per_thread, monkeypatch
):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
    assert tile_keys_per_thread(planes.tile_count(vocab_size)) == keys_per_thread


@pytest.mark.parametrize("arch", IMPLEMENTED_ARCHS)
def test_blocks_past_twice_the_waves_take_three_a_wave_whole(arch, monkeypatch):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
    num_tiles = (2 * cta_waves() + 1) * head_block_tiles()
    whole_block_keys = head_block_tiles() // wave_of(None)
    assert tile_keys_per_thread(num_tiles) == 3 * whole_block_keys


@pytest.fixture
def cta_grids_uncached():
    """`cta_grid`'s cache, keyed without the target, emptied around a test
    that switches the target: no target's grids reach another's."""
    planes.cta_grid.cache_clear()
    yield
    planes.cta_grid.cache_clear()


@pytest.mark.parametrize("arch", IMPLEMENTED_ARCHS)
@pytest.mark.parametrize("vocab_size,markov_rank", CONFIGS)
@pytest.mark.parametrize("num_compute_units", COMPUTE_UNITS)
def test_the_survivors_form_starts_at_its_fewest_tokens_on_one_gpu_alone(
    arch, vocab_size, markov_rank, num_compute_units, monkeypatch, cta_grids_uncached
):
    """Where the dispatch's rule (`markov_sample_plan._batch_takes_survivors`)
    takes the ``survivors`` form, asked at every token count up to
    `WORK_MAX_NUM_TOKENS`, over the drafters' tables and bf16 base logits on
    every target: on MI355X from its fewest tokens on (`SURVIVORS_MIN_TOKENS`);
    never on a target without the 16-byte global LDS DMA (gfx942) or at a
    rank it does not list. Over TP ranks the hand-offs hold no rows
    (`survivors_max_num_tokens`)."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
    monkeypatch.setattr(
        sample_plan, "compute_units", lambda device_index: num_compute_units
    )
    markov_w1, markov_w2 = (
        torch.empty(vocab_size, markov_rank, dtype=torch.bfloat16, device="meta")
        for _ in range(2)
    )
    table_args = (vocab_size, markov_w1, markov_w2, torch.bfloat16)
    taken = [
        num_tokens
        for num_tokens in range(1, WORK_MAX_NUM_TOKENS + 1)
        if sample_plan._batch_takes_survivors(num_tokens, *table_args, None)
    ]
    for tp_size in TP_SIZES[1:]:
        num_rows = sample_plan.survivors_max_num_tokens(
            WORK_MAX_NUM_TOKENS, *table_args, tp_size, None
        )
        assert num_rows == 0, tp_size
    if arch == "gfx942" or markov_rank not in sample_plan.SURVIVORS_MIN_TOKENS:
        assert not taken
    elif arch == "gfx950" and num_compute_units == NUM_COMPUTE_UNITS:
        assert taken[0] == sample_plan.SURVIVORS_MIN_TOKENS[markov_rank]
