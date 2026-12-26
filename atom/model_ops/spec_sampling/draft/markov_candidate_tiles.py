# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The sampled DSpark draft's candidate tiles: the second of the
``survivors`` form's four launches (`dspark_markov_sample`), a FlyDSL kernel
of 1024-thread CTAs, a CTA a token, over the tile statistics
`markov_logits_and_tile_stats` stores (a build without planes). A head
block's keys are shared by `waves_per_head_block` waves, more than one only
where the token's blocks leave waves idle: wave w holds share w %
waves_per_block of head blocks w // waves_per_block, + waves //
waves_per_block, .. of the token's statistics
(`q_sample_device.block_stats`), one load a tile for the block's head and
its max's key alike, a block's first wave loading the rest of the block for
its head.

1. The token's head -- M, its lowest id, Z -- as a ``fused`` token's
   (`q_sample_device.stats_head`, `merge_heads`): the same bits, merged by
   the wave taking the cuts (`top_k_radix_select.CUT_WAVE`) while the CTA
   counts.
2. A sampled token's floor (sampled as ``fused`` decides): the cut of the
   n = min(cap, tiles in reach) largest of its tiles' maxima' keys within
   its reach (`top_k_radix_select.high_byte_cut` / `low_byte_cut`, cap the
   token's `token_cap`), its first pass counting every live tile's key
   before the reach is known (at or above ``MASKED_KEY`` + 1:
   `high_byte_cut` takes counts under a reach at most the token's), each
   cut taken by `CUT_WAVE` and handed to the CTA through LDS
   (`high_byte_cut_shared` / `low_byte_cut_shared`). The n largest
   keys of the token lie at or above it: where the cut splits, at least cap
   tiles' maxima at or above the floor hold a key each, so the token's
   cap-th largest key is at or above it; else the floor is the reach. A key
   at or above the floor lies in a tile whose max is at or above it: a
   candidate tile.
3. The candidate tiles, a bit each of the token's words of
   ``candidate_tiles`` (`TILES_PER_WORD` tiles a word), ballots of a
   wave's keys; none for a token not sampled, so `markov_survivors` passes
   it by.
4. Its head and floor into ``heads_and_floors`` (`HEAD_AND_FLOOR_WORDS`;
   floor 0 for a token not sampled), for `markov_survivors` and
   `survivor_select_and_sample`.

A sampled token's floor is at or above its reach, at least ``MASKED_KEY`` +
1: the 0 keys a thread holds past the token's tiles lie below it, as every
key past a row does in the selections after it. A token's tiles are at most
`MAX_NUM_TILES`, `TILES_PER_WORD` maxima' keys a thread
(`tile_keys_per_thread`).
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import gpu, range_constexpr
from flydsl.expr.typing import Float32, Int32, Int64

from atom.model_ops.spec_sampling.draft.kernel_symbols import candidate_tiles_symbol
from atom.model_ops.spec_sampling.draft.markov_logits_and_tile_stats import (
    MASKED_KEY,
    STAT_WORDS,
)
from atom.model_ops.spec_sampling.draft.q_sample_device import (
    BlockStats,
    block_stats,
    block_tiles,
    clear_words,
    head_block_limit,
    head_block_tiles,
    is_finite,
    key16,
    lds_head_out,
    lds_heads,
    lowest_storable_key,
    merge_heads,
    samples_token,
    stats_head,
    token_cap,
    token_stats,
)
from atom.model_ops.spec_sampling.draft.top_k_radix_select import (
    CUT_WAVE,
    MIN_COPIES,
    NUM_CUT_SLOTS,
    PART_STRIDE,
    at_or_above,
    count_parts,
    cta_waves,
    high_byte_cut_shared,
    low_byte_cut_shared,
    low_span,
    pass_part_words,
    within,
)
from atom.model_ops.spec_sampling.draft.unit_plan import THREADS
from atom.mono.device.ops import (
    ballot,
    launcher,
    rsrc,
    store_kept,
    traced,
    uniform,
    uniform_below,
    wave_of,
)
from atom.mono.device.pointers import ld_inv_i32

#: A token's candidate tiles a ``candidate_tiles`` word, a bit each (tile
#: ``TILES_PER_WORD w + b`` bit b of word w).
TILES_PER_WORD = 32
#: The most tiles of a token: `TILES_PER_WORD` maxima' keys a thread
#: (`tile_keys_per_thread`).
MAX_NUM_TILES = TILES_PER_WORD * THREADS
#: A thread's tile maxima' keys a word (`_tile_key_words`): the fewest keys
#: a wave's share of a head block holds a thread (`tile_keys_per_thread`).
KEYS_PER_WORD = 2
#: A token's words of ``heads_and_floors``: its head's (M's bits, its lowest
#: id, Z's bits), then its floor, the last (`FLOOR_WORD`).
HEAD_AND_FLOOR_WORDS = 4
# Zero is below every sampled floor. The final draw reads this sentinel.
NO_SAMPLE_FLOOR = 0
FLOOR_WORD = HEAD_AND_FLOOR_WORDS - 1

_CURRENT_STREAM = fx.Stream(None)


def head_and_floor(heads_and_floors, token_idx):
    """Token ``token_idx``'s words of ``heads_and_floors`` as this launch
    stores them, uniform loads: (M, its lowest id, Z, its floor)."""
    address = heads_and_floors + Int64(token_idx) * (HEAD_AND_FLOOR_WORDS * 4)
    max_logit, argmax, z, floor = (
        ld_inv_i32(address + 4 * word) for word in range(HEAD_AND_FLOOR_WORDS)
    )
    return max_logit.bitcast(Float32), argmax, z.bitcast(Float32), floor


def tile_keys_per_thread(num_tiles: int) -> int:
    """The tile maxima' keys a thread holds of a token's ``num_tiles`` (at
    most `MAX_NUM_TILES`), every wave as many: its wave's share of each head
    block the wave holds (`waves_per_head_block` waves a block; waves the
    `cta_waves`). A block's waves are the most, a power of two, at which the
    token's blocks take the CTA's waves at most once and a share holds
    `KEYS_PER_WORD` keys a thread at least: more than one only where the
    blocks are fewer than the waves, each wave then a share of one block."""
    assert num_tiles <= MAX_NUM_TILES, num_tiles
    waves = cta_waves()
    keys_per_block = head_block_tiles() // wave_of(None)
    num_blocks = -(-num_tiles // head_block_tiles())
    waves_per_block = 1
    while (
        2 * waves_per_block * num_blocks <= waves
        and keys_per_block // (2 * waves_per_block) >= KEYS_PER_WORD
    ):
        waves_per_block *= 2
    blocks_per_wave = -(-num_blocks * waves_per_block // waves)
    return blocks_per_wave * keys_per_block // waves_per_block


def waves_per_head_block(keys_per_thread: int) -> int:
    """The waves sharing a head block's keys at ``keys_per_thread``
    (`tile_keys_per_thread`): one where a thread holds a whole block's keys
    (`head_block_tiles` / wave_size), else as many as share them out
    ``keys_per_thread`` a thread."""
    return max(1, head_block_tiles() // wave_of(None) // keys_per_thread)


def num_tile_words(num_tiles):
    """A token's ``candidate_tiles`` words of ``num_tiles`` tiles (an int or
    a traced count)."""
    return (num_tiles + (TILES_PER_WORD - 1)) // TILES_PER_WORD


def _tile_key_words(loaded):
    """(the keys of the maxima of the wave's tiles (`block_stats`' loads
    ``loaded`` of its share of each block it holds, lane l tiles l, l +
    wave_size, .. of a share), two a word, the lower tile the low half;
    their keys, one a tile): 0 past the token's tiles."""
    keys = []
    for block in loaded:
        for tile_stat, has_tile in zip(block.tile_stats, block.has_tiles):
            keys.append(has_tile.select(key16(tile_stat[0]), 0))
    words = [keys[2 * i] | (keys[2 * i + 1] << 16) for i in range(len(keys) // 2)]
    return words, keys


def _candidate_words(keys, floor, keys_per_share: int, lane):
    """The candidate bits (a key at or above ``floor``) of the wave's tiles
    (`_tile_key_words`' ``keys``, ``keys_per_share`` of each of its blocks),
    a ballot a key: of the wave's share of each block, lane j its
    `TILES_PER_WORD`-tile word j. -> a word a block."""
    words_per_ballot = wave_of(None) // TILES_PER_WORD
    words = []
    for first_key in range(0, len(keys), keys_per_share):
        word = Int32(0)
        for k in range_constexpr(keys_per_share):
            tiles = ballot(keys[first_key + k] >= floor)
            for half in range_constexpr(words_per_ballot):
                word = (lane == k * words_per_ballot + half).select(
                    Int32(tiles >> (TILES_PER_WORD * half)), word
                )
        words.append(word)
    return words


@traced
def _block_heads_out(
    held, rest_stats, blocks, num_blocks, share, temperature, heads, lane
):
    """The heads of the token's head blocks ``blocks`` the wave holds, a
    block's taken by its first wave (``share`` 0) from its loads
    (`block_stats`: ``held`` its share's, ``rest_stats`` the rest of the
    block's), into LDS ``heads`` (`lds_heads`) as `heads_out` stores them,
    for the caller's barrier."""
    for i in range_constexpr(len(blocks)):
        if (blocks[i] < num_blocks) & (share == 0):
            block = BlockStats(*(a + b for a, b in zip(held[i], rest_stats[i])))
            head = stats_head(block, temperature)
            if lane == 0:
                lds_head_out(head, heads, blocks[i])


@traced
def _floor(words, max_logit, temperature, cap, parts, cut_slots, wave, lane):
    """A sampled token's floor: the cut of the n = min(cap, tiles in reach)
    largest of its tiles' maxima' keys ``words`` within its reach, every
    live key counted already into the first pass's partial histograms at
    LDS ``parts`` (`count_parts`, `MIN_COPIES` copies, the second pass's
    past them), its cuts read from the LDS words ``cut_slots``
    (`high_byte_cut_shared`, `low_byte_cut_shared`)."""
    copies = MIN_COPIES
    high_parts, low_parts = parts, parts + pass_part_words(copies)
    reach = lowest_storable_key(max_logit, temperature)
    high_cut = high_byte_cut_shared(
        high_parts, copies, reach, cap, cut_slots, wave, lane, PART_STRIDE
    )
    low_bound, span = low_span(high_cut[0], reach)
    count_parts(words, within(low_bound, span), 0, low_parts, copies, lane)
    cut, _ = low_byte_cut_shared(
        low_parts, copies, high_cut, reach, cap, cut_slots, wave, lane, PART_STRIDE
    )
    return cut


@functools.cache
def build_candidate_tiles(keys_per_thread: int, max_head_blocks: int):
    """The launcher of a token's ``keys_per_thread`` tile maxima' keys a
    thread (`tile_keys_per_thread`) and at most ``max_head_blocks`` head
    blocks (`q_sample_device.head_block_limit`)."""
    lanes, waves = wave_of(None), cta_waves()
    tiles_per_block = head_block_tiles()
    waves_per_block = waves_per_head_block(keys_per_thread)
    assert waves % waves_per_block == 0, keys_per_thread
    # a thread's keys of each block its wave holds: of the wave's share
    keys_per_share = tiles_per_block // (lanes * waves_per_block)
    assert keys_per_share % KEYS_PER_WORD == 0, keys_per_thread
    assert keys_per_thread % keys_per_share == 0, keys_per_thread
    blocks_per_wave = keys_per_thread // keys_per_share
    assert (
        blocks_per_wave * (waves // waves_per_block) <= max_head_blocks
    ), keys_per_thread
    tiles_per_share = keys_per_share * lanes
    words_per_block = tiles_per_block // TILES_PER_WORD
    words_per_share = tiles_per_share // TILES_PER_WORD
    part_words = pass_part_words(MIN_COPIES)

    @fx.struct
    class LdsLayout:
        # the two passes' partial histograms (`count_parts`), the first's
        # first
        parts: fx.Array[Int32, 2 * part_words, 16]
        heads: fx.Array[Int32, 4 * max_head_blocks, 16]
        # `CUT_WAVE`'s hand-offs: the token's head (`lds_head_out`), its
        # cuts
        token_head: fx.Array[Int32, 4, 16]
        cuts: fx.Array[Int32, NUM_CUT_SLOTS, 16]

    name = candidate_tiles_symbol(keys_per_thread, max_head_blocks)

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        stats: Int64,
        num_local_tiles: Int32,
        temperatures: Int64,
        top_k: Int64,
        q_row_base: Int64,
        num_q_candidates: Int32,
        heads_and_floors: Int64,
        candidate_tiles: Int64,
        max_num_tokens: Int32,
    ):
        token_idx = fx.block_idx.x
        tid = fx.thread_idx.x
        lane = tid % lanes
        wave = uniform_below(tid // lanes, waves)
        # the wave's share of each block it holds; the first share's wave
        # takes the block's head
        share = wave % waves_per_block
        share_first_tile = share * tiles_per_share
        lds = fx.SharedAllocator().allocate(LdsLayout).peek()
        stats_rsrc = token_stats(stats, token_idx, num_local_tiles)
        # the wave's blocks' statistics first, nothing they wait on: a load
        # a tile for the block's head and its max's key alike; the rest of a
        # block on its first wave, on the others loads past the token's
        # tiles, out of the resource's range (read as 0, never used)
        blocks, held, rest_stats = [], [], []
        for i in range_constexpr(blocks_per_wave):
            block = wave // waves_per_block + waves // waves_per_block * i
            first_tile, num_tiles = block_tiles(num_local_tiles, block)
            held.append(
                block_stats(
                    stats_rsrc,
                    (first_tile + share_first_tile) * STAT_WORDS,
                    num_tiles - share_first_tile,
                    lane,
                    keys_per_share,
                )
            )
            rest_tile = (share == 0).select(
                first_tile + tiles_per_share, num_local_tiles
            )
            rest_stats.append(
                block_stats(
                    stats_rsrc,
                    rest_tile * STAT_WORDS,
                    num_tiles - tiles_per_share,
                    lane,
                    keys_per_share * (waves_per_block - 1),
                )
            )
            blocks.append(block)
        q_base = ld_inv_i32(q_row_base + Int64(token_idx) * 4)
        clear_words(lds.parts.ptr, 2 * part_words, tid)
        cap = token_cap(top_k, token_idx, num_q_candidates)
        temperature = ld_inv_i32(temperatures + Int64(token_idx) * 4).bitcast(Float32)
        num_blocks = (num_local_tiles + (tiles_per_block - 1)) // tiles_per_block
        # 1. the token's head: its blocks' heads, merged by `CUT_WAVE` while
        # the CTA counts
        _block_heads_out(
            held,
            rest_stats,
            blocks,
            num_blocks,
            share,
            temperature,
            lds.heads.ptr,
            lane,
        )
        words, keys = _tile_key_words(held)
        # the LDS cleared above before any wave counts into it
        gpu.barrier()
        if wave == CUT_WAVE:
            merged = merge_heads(
                lds_heads(lds.heads.ptr), num_blocks, temperature, lane, max_head_blocks
            )
            if lane == 0:
                lds_head_out(merged, lds.token_head.ptr, 0)
        # 2. a counted token's every live key, its reach not awaited; its
        # floor, if sampled, 0 elsewhere
        counted = samples_token(q_base, temperature)
        if counted:
            count_parts(
                words,
                at_or_above(Int32(MASKED_KEY + 1)),
                1,
                lds.parts.ptr,
                MIN_COPIES,
                lane,
            )
        else:
            gpu.barrier()
        head_words = [uniform(word) for word in lds_heads(lds.token_head.ptr)(0)]
        sampled = counted & is_finite(head_words[0].bitcast(Float32))
        floor = Int32(NO_SAMPLE_FLOOR)
        if sampled:
            floor = _floor(
                words,
                head_words[0].bitcast(Float32),
                temperature,
                cap,
                lds.parts.ptr,
                lds.cuts.ptr,
                wave,
                lane,
            )
        # 3. its candidate tiles' words, every token's word w of a tile word
        # together; a token not sampled none
        num_words = num_tile_words(num_local_tiles) * max_num_tokens
        words_rsrc = rsrc(candidate_tiles, num_words * 4)
        block_words = _candidate_words(keys, floor, keys_per_share, lane)
        for i in range_constexpr(blocks_per_wave):
            tile_word = blocks[i] * words_per_block + share * words_per_share + lane
            store_kept(
                sampled.select(block_words[i], Int32(0)),
                words_rsrc,
                num_words,
                tile_word * max_num_tokens + token_idx,
                (lane < words_per_share)
                & (tile_word * TILES_PER_WORD < num_local_tiles),
            )
        # 4. its head and floor (`head_and_floor` reads them)
        head = fx.Vector.from_elements([*head_words, floor], fx.Int32)
        if tid == 0:
            bo.buffer_store(
                head, rsrc(heads_and_floors), token_idx * HEAD_AND_FLOOR_WORDS
            )

    @launcher(name)
    def launch(
        stats: Int64,
        num_local_tiles: Int32,
        temperatures: Int64,
        top_k: Int64,
        q_row_base: Int64,
        num_q_candidates: Int32,
        heads_and_floors: Int64,
        candidate_tiles: Int64,
        max_num_tokens: Int32,
        num_tokens: Int32,
        stream: fx.Stream = _CURRENT_STREAM,
    ):
        kernel(
            stats,
            num_local_tiles,
            temperatures,
            top_k,
            q_row_base,
            num_q_candidates,
            heads_and_floors,
            candidate_tiles,
            max_num_tokens,
        ).launch(grid=(num_tokens, 1, 1), block=(THREADS,), stream=stream)

    return launch


def candidate_tiles_launcher(num_tiles: int):
    """Warmup and launch key the candidate scan by tile count."""
    return build_candidate_tiles(
        tile_keys_per_thread(num_tiles), head_block_limit(num_tiles)
    )


def launch_args(
    stats: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    q_row_base: torch.Tensor,
    num_q_candidates: int,
    heads_and_floors: torch.Tensor,
    candidate_tiles: torch.Tensor,
) -> tuple:
    """`markov_candidate_tiles`' launcher and its arguments but the stream:
    the host side alone. ``stats`` ``[max_num_tokens, num_tiles,
    STAT_WORDS]`` (`markov_logits_and_tile_stats`'), the batch's
    ``temperatures`` / ``top_k`` / ``q_row_base`` ``[num_tokens]``, the
    store's ``num_q_candidates``; ``heads_and_floors`` ``[max_num_tokens,
    HEAD_AND_FLOOR_WORDS]`` and ``candidate_tiles`` ``[num_tile_words,
    max_num_tokens]`` int32."""
    num_tokens = temperatures.shape[0]
    num_tiles = stats.shape[-2]
    max_num_tokens = heads_and_floors.shape[0]
    assert num_tokens <= max_num_tokens, (num_tokens, max_num_tokens)
    assert heads_and_floors.shape == (max_num_tokens, HEAD_AND_FLOOR_WORDS)
    assert candidate_tiles.shape == (num_tile_words(num_tiles), max_num_tokens)
    return (
        candidate_tiles_launcher(num_tiles),
        stats.data_ptr(),
        num_tiles,
        temperatures.data_ptr(),
        top_k.data_ptr(),
        q_row_base.data_ptr(),
        num_q_candidates,
        heads_and_floors.data_ptr(),
        candidate_tiles.data_ptr(),
        max_num_tokens,
        num_tokens,
    )
