# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Each ratio verify FlyDSL kernel's symbol names its whole build
(`launch_keys`): every builder has a symbol function of its very
parameters, the build keys a deployment launches give distinct symbols, and
so does every key over each parameter's whole range (shard splits, q
candidate counts), no two kernels sharing a stem. No GPU."""

import inspect
import itertools

import pytest
import torch

from atom.model_ops.spec_sampling.sampling_filter import request_filters
from atom.model_ops.spec_sampling.sparse_q_store import num_q_candidates_for
from atom.model_ops.spec_sampling.verify import softmax_tile_stats_from_logits as stats
from atom.model_ops.spec_sampling.verify.floor_bin_counts import COUNTED_KEY_BITS
from atom.model_ops.spec_sampling.verify.launch_keys import (
    renorm_symbol,
    stats_symbol,
)
from atom.model_ops.spec_sampling.verify.layout import (
    BF16,
    F16,
    F32,
    MASS_FRAC_BITS,
    ROW_MASS_BITS,
    THREADS,
    TILE,
    cta_waves,
    group_span,
    group_tile,
    group_tiles,
    mass_frac_bits,
    tile_groups,
    tile_reduce_lanes,
    wave_tile_words,
)
from atom.model_ops.spec_sampling.verify.logits import LogitShards
from atom.model_ops.spec_sampling.verify.pending_floor_queue import queue_parts
from atom.model_ops.spec_sampling.verify.ratio_verify import (
    _verify_work,
    filter_variant,
    warmup_forms,
)
from atom.model_ops.spec_sampling.verify.renorm import (
    top_k_top_p_renorm_from_tile_stats as renorm,
)
from atom.mono.device.ops import SUPPORTED_WAVE_SIZES, WAVE32, WAVE64

#: The vocabularies the verify serves (DeepSeek-V3 / V4.1, Kimi-K3,
#: MiniMax-M3.1).
VOCAB_SIZES = (129280, 163840, 200064)
#: Drafts a step verifies, up to the sequential drafters' default bound.
SPEC_STEPS = range(1, 9)
#: int32 or int64 input ids.
WORDS = (1, 2)
#: The logits' formats an LM head emits.
FORMATS = (BF16, F16, F32)

#: Each kernel's build parameters (the stats builder's own; the renorm
#: builder's key, `RenormBuildParams`) and its symbol function.
BUILDS = (
    (stats._build_stats.__wrapped__, stats_symbol),
    (renorm.RenormBuildParams, renorm_symbol),
)


def whole_vocab_shards(vocab_size: int) -> LogitShards:
    """A token's whole-vocab geometry, as the verify serves it: one shard."""
    return LogitShards(1, vocab_size, TILE)


def _filter_variants():
    return {filter_variant(request_filters(k, p, 1)) for k, p in warmup_forms(1, "cpu")}


def _deployed_keys():
    """(symbol function, build key) of every build a deployment launches:
    a filtered one only over keys the floor counts resolve (no build yet
    for the others)."""
    keys = set()
    for vocab_size, steps, f, fmt in itertools.product(
        VOCAB_SIZES, SPEC_STEPS, _filter_variants(), FORMATS
    ):
        if f.filtered and fmt.key_bits != COUNTED_KEY_BITS:
            continue
        slots_per_req = steps + 1
        geometry = whole_vocab_shards(vocab_size)
        for share in stats.SLICES_PER_TILE_CHOICES:
            key = (
                slots_per_req,
                f.filtered,
                f.has_per_req_top_k,
                f.has_per_req_top_p,
                geometry,
                share,
                fmt,
            )
            keys.add((stats_symbol, key))
        for ids in WORDS:
            key = (
                slots_per_req,
                geometry,
                num_q_candidates_for(vocab_size),
                f.filtered,
                f.has_per_req_top_k,
            )
            key += (f.has_per_req_top_p, ids, fmt)
            keys.add((renorm_symbol, key))
    return keys


@pytest.mark.parametrize("build, symbol", BUILDS)
def test_a_kernel_symbol_takes_every_parameter_of_its_build(build, symbol):
    assert inspect.signature(symbol).parameters == inspect.signature(build).parameters


def test_every_deployed_build_has_its_own_symbol():
    keys = _deployed_keys()
    symbols = {symbol(*key) for symbol, key in keys}
    assert len(symbols) == len(keys)
    assert {symbol for symbol, _ in keys} == {symbol for _, symbol in BUILDS}


FLAGS = (False, True)
SLOTS_PER_REQ = range(2, 9)
#: Beyond what a deployment launches: every shard split and q candidate
#: count a build takes.
SHARDED = tuple(
    LogitShards(num_vocab_shards, -(-VOCAB_SIZES[0] // num_vocab_shards), TILE)
    for num_vocab_shards in (1, 2, 4, 8)
)
Q_CANDIDATE_COUNTS = (16, 256, 512, 1024)
#: A renorm key's ranges, in `RenormBuildParams`' field order.
RENORM_RANGES = (
    SLOTS_PER_REQ,
    SHARDED,
    Q_CANDIDATE_COUNTS,
    FLAGS,
    FLAGS,
    FLAGS,
    WORDS,
    FORMATS,
)


def _all_keys():
    """(symbol function, build key) over every parameter's whole range."""
    for key in itertools.product(
        SLOTS_PER_REQ,
        FLAGS,
        FLAGS,
        FLAGS,
        SHARDED,
        stats.SLICES_PER_TILE_CHOICES,
        FORMATS,
    ):
        yield stats_symbol, key
    for key in itertools.product(*RENORM_RANGES):
        yield renorm_symbol, key


def test_every_build_key_has_its_own_symbol():
    by_kernel = {}
    for symbol, key in _all_keys():
        by_kernel.setdefault(symbol, []).append(symbol(*key))
    for names in by_kernel.values():
        assert len(set(names)) == len(names)


def test_no_two_kernels_share_a_symbol_stem():
    firsts = {}
    for symbol, key in _all_keys():
        firsts.setdefault(symbol, symbol(*key))
    stems = [name.split("_slots_per_req2_")[0] for name in firsts.values()]
    assert len(firsts) == len(BUILDS) and len(set(stems)) == len(stems)


@pytest.mark.parametrize("vocab_size", VOCAB_SIZES)
def test_the_renorm_holds_a_served_vocab_in_one_group_a_tile_a_lane(vocab_size):
    tiles = -(-vocab_size // TILE)
    lanes = tile_reduce_lanes(tiles, WAVE64)
    assert tile_groups(tiles, WAVE64) == 1 and group_span(tiles, WAVE64) == lanes
    assert tiles <= lanes <= WAVE64 and lanes & (lanes - 1) == 0
    assert mass_frac_bits(vocab_size) == MASS_FRAC_BITS


@pytest.mark.parametrize("wave_size", SUPPORTED_WAVE_SIZES)
@pytest.mark.parametrize(
    "vocab_size",
    [*VOCAB_SIZES, WAVE32 * TILE + 1, WAVE64 * TILE + 1, 300000, 2**20 + 1, 2**24],
)
def test_a_vocab_holds_its_tiles_in_groups_of_a_wave(vocab_size, wave_size):
    tiles = -(-vocab_size // TILE)
    groups = tile_groups(tiles, wave_size)
    assert sum(group_tiles(tiles, g, wave_size) for g in range(groups)) == tiles
    assert all(group_tiles(tiles, g, wave_size) == wave_size for g in range(groups - 1))
    lanes = tile_reduce_lanes(tiles, wave_size)
    if groups > 1:
        # Every group, the last one too, a wave's lanes: one store address.
        assert lanes == wave_size
    else:
        assert tiles <= lanes <= wave_size and lanes & (lanes - 1) == 0
    assert group_span(tiles, wave_size) == groups * lanes
    num_waves = cta_waves(wave_size)
    assert num_waves * wave_size == THREADS
    assert wave_tile_words(tiles, wave_size) == num_waves * group_span(tiles, wave_size)
    # The token's whole fixed-point mass stays in an int64 with a bit to spare.
    assert vocab_size << mass_frac_bits(vocab_size) <= 1 << ROW_MASS_BITS


def test_a_wave64_target_holds_its_tiles_in_groups_of_64_four_waves_a_cta():
    # gfx942 / gfx950
    assert cta_waves(WAVE64) == 4
    assert tile_groups(WAVE64 * 3 + 1, WAVE64) == 4
    assert [group_tile(5, g, WAVE64) for g in range(3)] == [5, 69, 133]
    assert wave_tile_words(40, WAVE64) == 4 * 64


@pytest.mark.parametrize("wave_size", SUPPORTED_WAVE_SIZES)
@pytest.mark.parametrize("num_slots", [1, 31, 64, 65, 72])
def test_the_scratch_holds_a_floor_queue_part_a_lane_of_the_targets_wave(
    num_slots, wave_size
):
    tiles = -(-VOCAB_SIZES[0] // TILE)
    work = _verify_work(num_slots, VOCAB_SIZES[0], tiles, wave_size)
    parts = queue_parts(wave_size)
    assert parts == wave_size
    assert work.floor.queue.shape == (parts * -(-num_slots // parts),)
    # A part's count a 128-byte line, two sync sets.
    assert work.sync.words.shape == (2, parts * 32)
    assert work.sync.words.dtype == torch.int32
    # A request's unfinished slots a word: room for a verify of one slot a
    # request.
    assert work.sync.num_unfinished_slots.shape == (num_slots,)
    assert work.sync.num_unfinished_slots.dtype == torch.int32
    # A coarse unit's claim a 64-bit tag: room for a unit a tile.
    assert work.sync.coarse_claims.shape == (num_slots * tiles,)
    assert work.sync.coarse_claims.dtype == torch.int64


def test_a_wave32_target_holds_its_tiles_in_groups_of_32_eight_waves_a_cta():
    # gfx1250
    assert cta_waves(WAVE32) == 8
    assert tile_groups(WAVE32 * 3 + 1, WAVE32) == 4
    assert [group_tile(5, g, WAVE32) for g in range(3)] == [5, 37, 69]
    assert [group_tiles(40, g, WAVE32) for g in range(2)] == [32, 8]
    assert tile_reduce_lanes(20, WAVE32) == 32 and tile_reduce_lanes(40, WAVE32) == 32
    assert group_span(40, WAVE32) == 2 * 32
    assert wave_tile_words(40, WAVE32) == 8 * 2 * 32
