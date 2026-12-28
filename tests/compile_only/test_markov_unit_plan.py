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
form takes (`markov_sample_plan.batch_takes_survivors`) on every target,
on one GPU alone (`markov_sample_plan.survivors_max_num_tokens`)."""

from types import SimpleNamespace

import pytest
import torch

from atom.model_ops.spec_sampling.draft import markov_logits_and_tile_stats as planes
from atom.model_ops.spec_sampling.draft import markov_sample_launch as sample_launch
from atom.model_ops.spec_sampling.draft import markov_sample_plan as sample_plan
from atom.model_ops.spec_sampling.draft import markov_survivors as survivors
from atom.model_ops.spec_sampling.draft import top_k_radix_select as radix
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
    keys_per_thread,
    least_shard_bits,
    shard_bits,
)
from atom.model_ops.spec_sampling.targets import IMPLEMENTED_ARCHS
from atom.model_ops.spec_sampling.verify.layout import logit_format
from atom.mono.device.ops import wave_of

#: (vocab_size, markov_rank): DeepSeek-V4.1's, Kimi-K3's, Kimi-K3.1's,
#: MiniMax-M3.1's drafters.
CONFIGS = ((129280, 256), (163840, 256), (163840, 512), (200064, 256))
#: The drafters' vocabularies: a token's shards are its plane's alone.
VOCAB_SIZES = tuple(sorted({vocab_size for vocab_size, _ in CONFIGS}))
TP_SIZES = (1, 2, 4, 8)
NUM_TOKENS = (1, 2, 16, 31, 32, 33, 64, 128, 255, 256, 512, 1000, 2000, 4096, 16384)
#: MI355X's CUs and MI300X's.
COMPUTE_UNITS = (256, 304)
#: {num_compute_units: {num_tokens: shard_bits}} of a one-GPU plane
#: of any vocabulary (16, 20 and 25 head blocks), worked out by hand: 16 units (the most
#: a token has, no more than its blocks) while every unit takes a CU of its
#: own, halved as the tokens double; fewer than 4 units leave a unit more
#: than `MAX_SPLIT_KEYS` keys a thread, so those tokens run fused (0).
SHARD_BITS = {
    256: {1: 4, 2: 4, 16: 4, 31: 3, 32: 3, 33: 2, 64: 2},
    304: {1: 4, 2: 4, 16: 4, 31: 3, 32: 3, 33: 3, 64: 2},
}
#: The vocabularies whose plane needs more than 4 units: 4 of MiniMax-M3.1's
#: 200064 ids hold 56 keys a thread, so its tokens of 4 units run fused too.
LEAST_SPLIT_SHARD_BITS = {200064: 3}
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
    (200064, 256, 1): {num_tokens: 2 for num_tokens in (1, 2, 4, 8, 16)},
}


@pytest.mark.parametrize("next_row", [0, 0xFFFFFFFF])
def test_kimi_tp8_tail_quads_cannot_read_the_next_token(monkeypatch, next_row):
    """gfx950 bounds-checks the vector offset before adding the scalar offset."""
    ids = 163840 // 8
    width = keys_per_thread(ids)
    tid = ids // width
    assert width == 24 and ids - tid * width == 8
    size = ids // 2
    memory = [1] * size + [next_row] * 8

    def load(row, offset, vec_width, dtype, soffset_bytes=0):
        if offset >= size:
            return [0] * vec_width
        start = offset + soffset_bytes // 4
        return memory[start : start + vec_width]

    class Predicate:
        def __ne__(self, other):
            return self

        def select(self, yes, no):
            return yes

    monkeypatch.setattr(radix, "plane_row", lambda *args: memory)
    monkeypatch.setattr(radix, "range_constexpr", range)
    monkeypatch.setattr(radix.bo, "buffer_load", load)
    monkeypatch.setattr(radix, "T", SimpleNamespace(i32=int))
    monkeypatch.setattr(radix.fx, "Vector", list)
    monkeypatch.setattr(radix, "umax2", max)
    monkeypatch.setattr(radix, "sub_sat_u2", lambda a, b: Predicate())
    words = radix.plane_words(memory, 0, ids, 0, width, tid)
    assert words == [1] * 4 + [0] * 8
    low = radix._LowQuads(memory, tid * width // 2, size, 0, ())
    assert radix._low_quad(words, 0, low) == [1] * 4
    assert radix._low_quad(words, 1, low) == [0] * 4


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
    for num_tokens in NUM_TOKENS:
        expected = SHARD_BITS[num_compute_units].get(num_tokens, 0)
        if expected < LEAST_SPLIT_SHARD_BITS.get(vocab_size, 0):
            expected = 0
        got = shard_bits(num_tokens, plane_ids, num_compute_units)
        assert got == expected, num_tokens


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
    keys_per_block = tiles_per_block // wave_of(None)
    for num_blocks in range(1, MAX_NUM_TILES // tiles_per_block + 1):
        for num_tiles in (
            (num_blocks - 1) * tiles_per_block + 1,
            num_blocks * tiles_per_block,
        ):
            keys_per_thread = tile_keys_per_thread(num_tiles)
            waves_per_block = waves_per_head_block(keys_per_thread)
            keys_per_share = keys_per_block // waves_per_block
            blocks_per_wave = keys_per_thread // keys_per_share
            held_blocks = blocks_per_wave * (waves // waves_per_block)
            # every block held by its waves, a share of whole key words each,
            # within the build's head blocks
            assert waves_per_block & (waves_per_block - 1) == 0
            assert waves % waves_per_block == 0
            assert keys_per_share % KEYS_PER_WORD == 0
            assert blocks_per_wave * keys_per_share == keys_per_thread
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
    keys_per_block = head_block_tiles() // wave_of(None)
    assert tile_keys_per_thread(num_tiles) == 3 * keys_per_block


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
    """Where the common batch rule (`markov_sample_plan.batch_takes_survivors`)
    takes the ``survivors`` form, asked at every token count up to
    `WORK_MAX_NUM_TOKENS`, over the drafters' tables and bf16 base logits on
    every target: on MI355X from its fewest tokens on (`SURVIVORS_MIN_TOKENS`);
    never on a target without the 16-byte global LDS DMA (gfx942) or at a
    rank it does not list. Over TP ranks the hand-offs hold no rows
    (`survivors_max_num_tokens`)."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
    monkeypatch.setattr(
        sample_launch, "compute_units", lambda device_index: num_compute_units
    )
    markov_w1, markov_w2 = (
        torch.empty(vocab_size, markov_rank, dtype=torch.bfloat16, device="meta")
        for _ in range(2)
    )
    table_args = (vocab_size, markov_w1, markov_w2, torch.bfloat16)
    taken = [
        num_tokens
        for num_tokens in range(1, WORK_MAX_NUM_TOKENS + 1)
        if sample_plan.batch_takes_survivors(num_tokens, *table_args, num_compute_units)
    ]
    assert sample_launch.device_survivors_max_num_tokens(
        WORK_MAX_NUM_TOKENS, *table_args, 1, None
    ) == (WORK_MAX_NUM_TOKENS if taken else 0)
    for tp_size in TP_SIZES[1:]:
        num_rows = sample_launch.device_survivors_max_num_tokens(
            WORK_MAX_NUM_TOKENS, *table_args, tp_size, None
        )
        assert num_rows == 0, tp_size
    if arch == "gfx942" or markov_rank not in sample_plan.SURVIVORS_MIN_TOKENS:
        assert not taken
    elif arch == "gfx950" and num_compute_units == NUM_COMPUTE_UNITS:
        assert taken[0] == sample_plan.SURVIVORS_MIN_TOKENS[markov_rank]


@pytest.mark.parametrize(
    "k, allocated, stride, counts, fits",
    [
        (1, 1024, 1024, 2, True),
        (7, 1024, 1024, 2, True),
        (16, 16, 16, 2, True),
        (16, 16, 32, 2, False),
        (16, 8, 8, 2, False),
        (16, 32, 32, 1, False),
    ],
)
def test_split_staging_keeps_the_allocated_row_stride(
    monkeypatch, k, allocated, stride, counts, fits
):
    words = 2 * sample_launch.PAIRS_PER_STAGED_ENTRY
    staging = torch.empty((2, stride, words), dtype=torch.int32)[:, :allocated]
    work = SimpleNamespace(
        staging=staging,
        counts=torch.zeros(
            counts, sample_launch.ARRIVAL_TOKEN_WORDS, dtype=torch.int32
        ),
    )
    inputs = SimpleNamespace(
        out=torch.zeros(2),
        keys=torch.zeros(1),
        store=(torch.empty(2, k, dtype=torch.int32),),
    )
    monkeypatch.setattr(
        sample_launch, "stage_args", lambda *args: ("split", args[-1][1])
    )
    monkeypatch.setattr(sample_launch, "resident_ctas", lambda *args: 4)
    if fits:
        # A later store can be narrower while the token counters persist.
        for width in (k, allocated, 1, k):
            inputs.store = (torch.empty(2, width, dtype=torch.int32),)
            assert sample_launch._split_args(inputs, work, 1) == ("split", allocated)
    else:
        with pytest.raises(AssertionError):
            sample_launch._split_args(inputs, work, 1)


@pytest.fixture
def survivor_tables(monkeypatch):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
    monkeypatch.setattr(survivors, "compute_units", lambda _: NUM_COMPUTE_UNITS)
    monkeypatch.setattr(sample_launch, "compute_units", lambda _: NUM_COMPUTE_UNITS)
    vocab, rank = CONFIGS[0]
    rows = sample_plan.SURVIVORS_MIN_TOKENS[rank]
    tables = [
        torch.empty((vocab, rank), dtype=torch.bfloat16, device="meta")
        for _ in range(2)
    ]
    base = torch.empty((rows, vocab), dtype=torch.bfloat16, device="meta")
    tiles = survivors.tile_count(vocab)
    buffers = [
        torch.empty(
            (rows, survivors.HEAD_AND_FLOOR_WORDS), device="meta", dtype=torch.int32
        ),
        torch.empty(
            (survivors.num_tile_words(tiles), rows), device="meta", dtype=torch.int32
        ),
        torch.empty(
            (rows, tiles, survivors.SURVIVOR_RECORD_WORDS),
            device="meta",
            dtype=torch.int32,
        ),
    ]
    assert survivors.survivor_buffers_unsupported(base, buffers) is None
    assert _dispatches_survivors(base, tables, buffers)
    return base, tables, buffers


@pytest.mark.parametrize(
    "case,reason",
    [
        ("rank", "not resident"),
        ("tiles", "tiles are more"),
        ("table", "tables span"),
        ("dma", "does not share rows"),
        ("alignment", "not 16-byte aligned"),
        ("ids", "contiguous ids"),
        ("stride", "2^32 bytes"),
        ("heads", "fewer than"),
        ("candidates", "fewer than"),
        ("records", "fewer than"),
        ("offset", "too large"),
    ],
)
def test_survivors_refusal_precedes_launch(survivor_tables, monkeypatch, case, reason):
    base, tables, buffers = survivor_tables
    rows, vocab = base.shape
    if case == "rank":
        tables[1] = tables[1].new_empty((vocab, 255))
    elif case == "tiles":
        base = base.new_empty((rows, MAX_NUM_TILES * survivors.tile_ids() + 8))
    elif case == "table":
        tables[0] = tables[0].new_empty((survivors.TABLE_OFFSET_BYTES // 512, 256))
    elif case == "dma":
        monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    elif case == "ids":
        base = torch.empty_strided(
            base.shape, (2 * vocab, 2), dtype=base.dtype, device="meta"
        )
    elif case == "alignment":
        base = torch.empty_strided(
            base.shape, (vocab + 1, 1), dtype=base.dtype, device="meta"
        )
    elif case == "stride":
        base = torch.empty_strided(
            base.shape, (2**31, 1), dtype=base.dtype, device="meta"
        )
    elif case == "heads":
        buffers[0] = buffers[0][:-1]
    elif case == "candidates":
        buffers[1] = buffers[1][:, :-1]
    elif case == "records":
        buffers[2] = buffers[2][:-1]
    else:
        buffers[2] = buffers[2].new_empty((rows, 2**29 // rows))
    refusal = survivors.survivors_batch_unsupported(
        *base.shape, *tables, base.dtype, NUM_COMPUTE_UNITS
    )
    assert reason in (refusal or survivors.survivor_buffers_unsupported(base, buffers))
    assert not _dispatches_survivors(base, tables, buffers)
    if case in ("stride", "tiles"):
        message = "row stride" if case == "stride" else "tile count"
        with pytest.raises(AssertionError, match=message):
            survivors.launch_args(
                base, None, *tables, *buffers[:2], None, None, buffers[2]
            )


def test_survivors_accept_last_aligned_stride(survivor_tables):
    base, _, buffers = survivor_tables
    base = torch.empty_strided(
        base.shape, (2**31 - 8, 1), dtype=base.dtype, device="meta"
    )
    assert survivors.survivor_buffers_unsupported(base, buffers) is None


def test_survivors_warmup_covers_the_actual_launch_keys(monkeypatch, survivor_tables):
    base, tables, _ = survivor_tables
    vocab_size = base.shape[1]
    max_num_tokens = base.shape[0] + 1
    num_tiles = planes.tile_count(vocab_size)

    def buf(*shape, dtype=torch.int32):
        return torch.empty(*shape, device="meta", dtype=dtype)

    heads = buf(max_num_tokens, survivors.HEAD_AND_FLOOR_WORDS)
    candidates = buf(survivors.num_tile_words(num_tiles), max_num_tokens)
    records = buf(max_num_tokens, num_tiles, survivors.SURVIVOR_RECORD_WORDS)
    plane = buf(max_num_tokens, planes.plane_ids(vocab_size), dtype=torch.int16)
    stats = buf(max_num_tokens, num_tiles, planes.STAT_WORDS, dtype=torch.float32)
    held = []
    monkeypatch.setattr(
        sample_launch, "compile_gated", lambda kernel, abi: held.append(kernel)
    )
    monkeypatch.setattr(sample_launch, "compiled_ctas_per_cu", lambda kernel: 1)
    args = (vocab_size, *tables, base.dtype, NUM_COMPUTE_UNITS)
    sample_launch.warmup_survivors(base.shape[0] - 1, *args)
    assert not held
    sample_launch.warmup_survivors(max_num_tokens, *args)
    launched = set()

    def occupancy(kernel, args):
        launched.add(kernel)
        return 1

    monkeypatch.setattr(planes, "compute_units", lambda _: NUM_COMPUTE_UNITS)
    monkeypatch.setattr(planes, "launcher_ctas_per_cu", occupancy)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    for num_tokens in sample_plan.survivors_widths(max_num_tokens, *args):
        ids = buf(num_tokens)
        logits = buf(num_tokens, 5, vocab_size, dtype=base.dtype)[:, 2]
        launched.add(
            planes.launch_args(
                logits,
                ids,
                *tables,
                buf(num_tokens, dtype=torch.float32),
                None,
                None,
                None,
                stats,
            )[0]
        )
        launched.add(
            sample_launch.candidate_tiles_launch_args(
                stats,
                buf(num_tokens, dtype=torch.float32),
                ids,
                ids,
                1024,
                heads,
                candidates,
            )[0]
        )
        launched.add(
            survivors.launch_args(
                logits, ids, *tables, heads, candidates, plane, plane, records
            )[0]
        )
        launched.add(
            sample_launch.survivor_sample_launch_args(
                (plane, plane), heads, candidates, records, ids.dtype, (), num_tokens
            )[0]
        )
    assert len(set(held)) == len(held)
    assert launched == set(held)


def test_warmup_obeys_the_same_admission_as_allocation(monkeypatch):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
    weights = torch.empty(129280, 128, dtype=torch.bfloat16, device="meta")
    args = (300, 129280, weights, weights, weights.dtype, 256)
    held = []
    monkeypatch.setattr(
        sample_launch, "compile_gated", lambda kernel, abi: held.append(kernel)
    )
    monkeypatch.setattr(sample_launch, "compiled_ctas_per_cu", lambda kernel: 1)
    assert sample_plan.survivors_max_num_tokens(*args) == 0
    sample_launch.warmup_survivors(*args)
    assert not held
    monkeypatch.setattr(
        sample_plan, "is_survivors_batch", lambda n, rank: n == 300 and rank == 128
    )
    assert sample_plan.survivors_max_num_tokens(*args) == 300
    sample_launch.warmup_survivors(*args)
    assert len(set(held)) >= 4


def _dispatches_survivors(base, tables, buffers):
    heads, tiles, records = buffers
    inputs = SimpleNamespace(
        heads_and_floors=heads, candidate_tiles=tiles, survivor_records=records
    )
    return sample_launch._takes_survivors((base, None, *tables), inputs)
