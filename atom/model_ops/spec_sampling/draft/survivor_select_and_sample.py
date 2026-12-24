# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The sampled DSpark draft's selection and sampling: the last of the
``survivors`` form's four launches (`dspark_markov_sample`), a FlyDSL kernel
of 1024-thread CTAs, a CTA a token. A sampled token's survivors -- its keys
at or above its floor (`markov_candidate_tiles`), each in a candidate tile
-- hold its n largest keys within reach: the floor is its reach, or at most
its cap-th largest key with at least cap keys at or above it. So the n
largest survivors from the floor, equal keys lowest id first, are the n a
``fused`` token selects, and step 4 and 5 (`weigh_cut_store_and_sample`)
take the same entries in the same slots. Its head and floor are read off
``heads_and_floors``; a token not sampled stores its point mass as a
``fused`` one does.

1. A thread's `survivor_tiles_per_thread` tiles: each candidate tile's record
   (`markov_survivors`), its survivors counted; one block scan gives each
   thread its first survivor's place, in id order, and the token's count.
2. Within `MAX_NUM_SURVIVORS`: each survivor's plane id and ``key << 16 |
   low`` into LDS at its place -- a record's first two from it, the rest
   read from the planes where `markov_survivors` stored them -- then
   `SURVIVOR_KEYS_PER_THREAD` places a thread selected from the floor.
3. Past it (a token of many equal keys, rare): the thread's tiles of the
   token's key plane row written whole, each survivor's key and 0
   elsewhere, a record's first two survivors' low halves into the low plane
   row; then the row selected a segment at a time (`PlaneSegments`), as a
   ``fused`` token's run maxima past its held ones are.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import gpu, range_constexpr
from flydsl.expr.typing import Float32, Int32, Int64, T

from atom.model_ops.spec_sampling.draft.kernel_symbols import survivor_sample_symbol
from atom.model_ops.spec_sampling.draft.markov_candidate_tiles import (
    HEAD_AND_FLOOR_WORDS,
    NO_SAMPLE_FLOOR,
    TILES_PER_WORD,
    head_and_floor,
    num_tile_words,
)
from atom.model_ops.spec_sampling.draft.markov_survivors import (
    SURVIVOR_RECORD_WORDS,
    lowest_id,
    survivor_entry,
)
from atom.model_ops.spec_sampling.draft.markov_tile_gemv import tile_ids
from atom.model_ops.spec_sampling.draft.q_sample_device import (
    FUSED_SEGMENT_KEYS,
    MASS_WORDS,
    RACE_SLOTS,
    clear_selection_lds,
    fused_lds_share,
    hist_copies,
    selected_entry,
    step_row_stores,
    store_point_mass,
    token_cap,
    token_sampling_inputs,
    weigh_cut_store_and_sample,
)
from atom.model_ops.spec_sampling.draft.top_k_radix_select import (
    MIN_COPIES,
    NUM_CUT_SLOTS,
    PARTS,
    HeldEntries,
    PlaneEntries,
    PlaneSegments,
    cta_waves,
    high_byte_cut_shared,
    high_pass,
    hist_words,
    low_byte_cut_shared,
    low_pass,
    low_span,
    max_copies,
    plane_row,
    select_top_n,
    write_selected_slots,
)
from atom.model_ops.spec_sampling.draft.unit_plan import (
    MAX_NUM_SURVIVORS,
    SURVIVORS_PER_RECORD,
    THREADS,
)
from atom.mono.device.ops import (
    ballot,
    block_excl_scan,
    byte_perm,
    i64_of,
    i64_words,
    launcher,
    popcount,
    rsrc,
    traced,
    uniform,
    uniform_below,
    unlikely,
    wave_of,
)
from atom.mono.device.pointers import g_st_i16, ld_inv_i32

#: A thread's survivors of the token's held in LDS: its places
#: ``SURVIVOR_KEYS_PER_THREAD tid`` on, two key words.
SURVIVOR_KEYS_PER_THREAD = MAX_NUM_SURVIVORS // THREADS
#: `ops.byte_perm`'s selector of two entries' keys (their high halves) as
#: one key word, the first entry's its low half.
_KEY_HALVES = 0x07060302
_CURRENT_STREAM = fx.Stream(None)


def survivor_tiles_per_thread(num_tiles: int) -> int:
    """A thread's tiles of a token's ``num_tiles`` (at most
    `markov_candidate_tiles.MAX_NUM_TILES`), whose records it reads: the
    fewest the CTA's threads cover them with."""
    return -(-num_tiles // THREADS)


def _tile_records(record_sources, token_idx, first_tile, tiles_per_thread: int):
    """The token's records of the thread's tiles ``first_tile`` .. +
    ``tiles_per_thread``, each (its survivor mask, an Int64; its first and
    second survivor's entry): a tile no candidate of the token, or past its
    tiles, all 0 -- its record read past the row's end. A thread's tiles lie
    in at most two candidate words."""
    candidate_tiles, max_num_tokens, survivor_records, num_tiles = record_sources
    num_words = num_tile_words(num_tiles) * max_num_tokens
    candidate_rsrc = rsrc(candidate_tiles, num_words * 4)
    word_idx = (
        first_tile // TILES_PER_WORD,
        (first_tile + tiles_per_thread - 1) // TILES_PER_WORD,
    )
    words = [
        Int32(
            bo.buffer_load(
                candidate_rsrc, w * max_num_tokens + token_idx, vec_width=1, dtype=T.i32
            )
        )
        for w in word_idx
    ]
    row_words = num_tiles * SURVIVOR_RECORD_WORDS
    records_rsrc = rsrc(
        survivor_records + Int64(token_idx) * Int64(row_words) * 4, row_words * 4
    )
    records = []
    for j in range_constexpr(tiles_per_thread):
        tile = first_tile + j
        word = ((tile // TILES_PER_WORD) == word_idx[0]).select(words[0], words[1])
        is_candidate = ((word >> (tile % TILES_PER_WORD)) & 1) != 0
        record = fx.Vector(
            bo.buffer_load(
                records_rsrc,
                is_candidate.select(tile, num_tiles) * SURVIVOR_RECORD_WORDS,
                vec_width=4,
                dtype=T.i32,
            )
        )
        records.append((i64_of(record[0], record[1]), record[2], record[3]))
    return records


def _num_survivors(records):
    """The survivors of the thread's ``records``."""
    count = popcount(records[0][0])
    for mask, _, _ in records[1:]:
        count = count + popcount(mask)
    return count


def _slot_of(has_survivor, slot):
    """``slot`` where ``has_survivor``, else the spare one past the
    survivors' (`MAX_NUM_SURVIVORS`), which nothing reads."""
    return has_survivor.select(slot, Int32(MAX_NUM_SURVIVORS))


def _survivor_out(slots, slot, plane_id, entry):
    """A survivor's plane id and entry into the LDS ``slots`` (ids, entries)
    at ``slot``."""
    survivor_ids, survivor_entries = slots
    fx.ptr_store(Int32(plane_id), survivor_ids + slot)
    fx.ptr_store(Int32(entry), survivor_entries + slot)


def _any_survivor(overflow_masks):
    """Whether any of the survivor masks ``overflow_masks`` holds one."""
    pending = overflow_masks[0]
    for overflow_mask in overflow_masks[1:]:
        pending = pending | overflow_mask
    return pending != Int64(0)


def _overflow_survivor(overflow_mask, slot, tile_first_id, plane_rows):
    """The lowest of a tile's survivors ``overflow_mask`` (past its
    record's, which `markov_survivors` stored in the planes), its key and
    low words read off the planes' rows -- past the row where it has none,
    0: (its slot, the spare where none (`_slot_of`); its plane id; its
    entry)."""
    key_row, low_row, row_words = plane_rows
    has_survivor = overflow_mask != Int64(0)
    plane_id = tile_first_id + lowest_id(overflow_mask)
    word_idx = has_survivor.select(plane_id >> 1, row_words)
    key_word = Int32(bo.buffer_load(key_row, word_idx, vec_width=1, dtype=T.i32))
    low_word = Int32(bo.buffer_load(low_row, word_idx, vec_width=1, dtype=T.i32))
    entry = survivor_entry(key_word, low_word, (plane_id & 1) != 0)
    return _slot_of(has_survivor, slot), plane_id, entry


@traced
def _overflow_out(overflow_masks, next_slots, tile_first_ids, plane_rows, slots):
    """Each tile's survivors past its record's (``overflow_masks`` their
    masks) into the LDS ``slots`` at their places from ``next_slots``, in id
    order: the lowest two survivors of every tile a trip, their words read
    at once."""
    while ballot(_any_survivor(overflow_masks)) != 0:
        seconds = [
            overflow_mask & (overflow_mask - 1) for overflow_mask in overflow_masks
        ]
        loaded = [
            _overflow_survivor(bits, slot + k, tile_first_id, plane_rows)
            for overflow_mask, second, slot, tile_first_id in zip(
                overflow_masks, seconds, next_slots, tile_first_ids
            )
            for k, bits in enumerate((overflow_mask, second))
        ]
        for survivor_slot, plane_id, entry in loaded:
            _survivor_out(slots, survivor_slot, plane_id, entry)
        overflow_masks = [second & (second - 1) for second in seconds]
        next_slots = [slot + 2 for slot in next_slots]


def _survivors_to_lds(records, first_slot, tile_first_ids, plane_rows, slots):
    """The thread's survivors into the LDS ``slots`` (ids, entries) at their
    places from ``first_slot``, in id order: each tile's record's first
    `SURVIVORS_PER_RECORD` from it, then the rest (`_overflow_out`)."""
    slot = first_slot
    overflow_masks, next_slots = [], []
    for (mask, first_entry, second_entry), tile_first_id in zip(
        records, tile_first_ids
    ):
        num_tile_survivors = popcount(mask)
        second = mask & (mask - 1)
        for k, (bits, entry) in enumerate(
            ((mask, first_entry), (second, second_entry))
        ):
            survivor_slot = _slot_of(num_tile_survivors > k, slot + k)
            _survivor_out(slots, survivor_slot, tile_first_id + lowest_id(bits), entry)
        overflow_masks.append(second & (second - 1))
        next_slots.append(slot + SURVIVORS_PER_RECORD)
        slot = slot + num_tile_survivors
    _overflow_out(overflow_masks, next_slots, tile_first_ids, plane_rows, slots)


def _held_survivor_words(survivor_entries, num_survivors, tid):
    """Thread ``tid``'s survivors' keys, its `SURVIVOR_KEYS_PER_THREAD`
    places two a word in id order; 0 past the token's ``num_survivors``
    (below every floor)."""
    first = SURVIVOR_KEYS_PER_THREAD * tid
    entries = fx.Vector(
        fx.ptr_load(
            survivor_entries + first,
            result_type=fx.Vector.make_type(SURVIVOR_KEYS_PER_THREAD, fx.Int32),
        )
    )
    held = [
        (first + i < num_survivors).select(entries[i], Int32(0))
        for i in range(SURVIVOR_KEYS_PER_THREAD)
    ]
    return [
        byte_perm(held[2 * i + 1], held[2 * i], _KEY_HALVES)
        for i in range(SURVIVOR_KEYS_PER_THREAD // 2)
    ]


def _held_survivor_entries(slots, vocab_start, tid):
    """Thread ``tid``'s survivors' global ids and entries (`HeldEntries`),
    its places of the LDS ``slots`` (ids, entries) read at once; a place
    past the token's survivors holds a key below every floor, never
    taken."""
    first = SURVIVOR_KEYS_PER_THREAD * tid
    place_type = fx.Vector.make_type(SURVIVOR_KEYS_PER_THREAD, fx.Int32)
    plane_ids, entries = (
        fx.Vector(fx.ptr_load(slot + first, result_type=place_type)) for slot in slots
    )
    return HeldEntries(
        [vocab_start + plane_ids[i] for i in range(SURVIVOR_KEYS_PER_THREAD)],
        [entries[i] for i in range(SURVIVOR_KEYS_PER_THREAD)],
    )


def _select_from_survivors(records, scan, token_selection, plane_rows):
    """Step 2: the token's survivors in LDS, then its n largest from the
    floor, each cut taken by one wave (`high_byte_cut_shared`,
    `low_byte_cut_shared`), each selected slot its survivor's global id and
    entry (`_held_survivor_entries`) -> [thread tid's selected entry's
    global id, key and low half; n]."""
    first_slot, num_survivors = scan
    floor, cap, radix, thread_context, vocab_start, tile_first_ids = token_selection
    lane, wave, lds, tid = thread_context
    slots = (lds.survivor_ids.ptr, lds.survivor_entries.ptr)
    _survivors_to_lds(records, first_slot, tile_first_ids, plane_rows, slots)
    # every survivor in place before a thread reads its own
    gpu.barrier()
    words = _held_survivor_words(slots[1], num_survivors, tid)
    high_pass(words, floor, radix, lane, tid)
    hists, cut_slots = radix.partial_hists, lds.cuts.ptr
    high_cut = high_byte_cut_shared(hists, PARTS, floor, cap, cut_slots, wave, lane)
    low_bound, span = low_span(high_cut[0], floor)
    low_pass(words, low_bound, span, radix, lane, tid)
    cut, need = low_byte_cut_shared(
        hists, PARTS, high_cut, floor, cap, cut_slots, wave, lane
    )
    # no first id: each held survivor carries its global id
    selection_context = (lane, wave, lds, None)
    held = _held_survivor_entries(slots, vocab_start, tid)
    num_selected, _, _ = write_selected_slots(words, cut, need, selection_context, held)
    global_id, key, low_half = selected_entry(lds, tid)
    return [global_id, key, low_half, num_selected]


def _kept_halves(pair_bits):
    """A plane word's halves whose ids' bits are set in ``pair_bits``' low
    two (the even id's the low half), as a mask."""
    low = ((pair_bits & 1) != 0).select(Int32(0xFFFF), Int32(0))
    high = ((pair_bits & 2) != 0).select(Int32(-0x10000), Int32(0))
    return low | high


def _placed_key(entry_id, entry, tile_word):
    """The key of ``entry`` (a record's survivor, tile id ``entry_id``) at
    its half of the tile's plane word ``tile_word``; 0 in any other word."""
    key = (entry >> 16) & 0xFFFF
    is_here = (entry_id >> 1) == tile_word
    return is_here.select(key << ((entry_id & 1) * 16), Int32(0))


def _row_quad(key_row, row_words, tile_row, quad: int):
    """Quad ``quad`` of a tile of the token's key plane row written: each
    survivor's key, 0 elsewhere -- those past the record's kept from the row
    (``tile_row``'s their mask words; a quad of none read past the row, 0),
    the record's placed."""
    tile_first_word, rest_words, placed = tile_row
    first_bit = 8 * quad
    quad_bits = (rest_words[first_bit // 32] >> (first_bit % 32)) & 0xFF
    word_offset = tile_first_word + 4 * quad
    kept = fx.Vector(
        bo.buffer_load(
            key_row,
            (quad_bits != 0).select(word_offset, row_words),
            vec_width=4,
            dtype=T.i32,
        )
    )
    words = []
    for i in range_constexpr(4):
        word = kept[i] & _kept_halves(quad_bits >> (2 * i))
        for entry_id, entry in placed:
            word = word | _placed_key(entry_id, entry, 4 * quad + i)
        words.append(word)
    bo.buffer_store(fx.Vector.from_elements(words, fx.Int32), key_row, word_offset)


@traced
def _rows_out(records, tile_first_ids, plane_rows, low_row):
    """Step 3's rows: each of the thread's tiles of the token's key plane
    row its survivors' keys and 0 elsewhere (`_row_quad`; a tile past the
    row's dropped), its record's survivors' low halves into the low plane
    row at ``low_row`` (a 64-bit address)."""
    key_row, _, row_words = plane_rows
    for (mask, first_entry, second_entry), tile_first_id in zip(
        records, tile_first_ids
    ):
        second = mask & (mask - 1)
        placed = ((lowest_id(mask), first_entry), (lowest_id(second), second_entry))
        tile_row = (tile_first_id >> 1, i64_words(second & (second - 1)), placed)
        for quad in range_constexpr(tile_ids() // 8):
            _row_quad(key_row, row_words, tile_row, quad)
        for entry_id, entry in placed:
            if entry_id < tile_ids():
                g_st_i16(low_row + Int64(tile_first_id + entry_id) * 2, entry)


def _select_from_rows(records, token_selection, plane_rows, plane_row_context):
    """Step 3: the token's plane rows written, then its n largest keys from
    the floor a segment at a time -> [thread tid's selected entry's global
    id, key and low half; n]."""
    floor, cap, radix, thread_context, vocab_start, tile_first_ids = token_selection
    lane, wave, lds, tid = thread_context
    key_plane, low_plane, token_idx, plane_ids = plane_row_context
    low_row = low_plane + Int64(token_idx) * Int64(plane_ids) * 2
    _rows_out(records, tile_first_ids, plane_rows, low_row)
    # every thread's stores seen by the CTA's reads: the target's waits and
    # invalidations of a workgroup-scope release and acquire (LLVM's memory
    # model) about the barrier
    fx.memory_fence(ordering=fx.AtomicOrdering.Release, syncscope="workgroup")
    gpu.barrier()
    fx.memory_fence(ordering=fx.AtomicOrdering.Acquire, syncscope="workgroup")
    keys = PlaneSegments(
        key_plane, token_idx, plane_ids, Int32(0), FUSED_SEGMENT_KEYS, tid
    )
    high_pass(keys, floor, radix, lane, tid)
    selection_context = (lane, wave, lds, vocab_start + FUSED_SEGMENT_KEYS * tid)
    num_selected = select_top_n(
        keys,
        floor,
        cap,
        radix,
        selection_context,
        PlaneEntries(low_plane, token_idx, plane_ids, vocab_start),
    )
    global_id, key, low_half = selected_entry(lds, tid)
    return [global_id, key, low_half, num_selected]


@functools.cache
def build_survivor_sample(int64_out: bool, tiles_per_thread: int):
    """Int64 output ids if ``int64_out``, int32 otherwise. A thread handles
    ``tiles_per_thread`` tiles of a token (`survivor_tiles_per_thread`)."""
    assert 0 < tiles_per_thread <= TILES_PER_WORD, tiles_per_thread
    lanes, waves = wave_of(None), cta_waves()

    def lds_layout(copies: int):
        @fx.struct
        class LdsLayout:
            red: fx.Array[Int32, RACE_SLOTS * waves, 16]
            scan: fx.Array[Int32, 2 * waves, 16]
            hist: fx.Array[Int32, hist_words(copies), 16]
            mass: fx.Array[Int32, MASS_WORDS, 16]
            ids: fx.Array[Int32, THREADS, 16]
            entries: fx.Array[Int32, THREADS, 16]
            # the token's survivors at their places, then the spare slot
            survivor_ids: fx.Array[Int32, MAX_NUM_SURVIVORS + 1, 16]
            survivor_entries: fx.Array[Int32, MAX_NUM_SURVIVORS + 1, 16]
            # step 2's cuts (`high_byte_cut_shared`, `low_byte_cut_shared`)
            cuts: fx.Array[Int32, NUM_CUT_SLOTS, 16]

        return LdsLayout

    copies = hist_copies(lds_layout, max_copies(), MIN_COPIES, fused_lds_share())
    LdsLayout = lds_layout(copies)
    name = survivor_sample_symbol(int64_out, tiles_per_thread)

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        key_plane: Int64,
        low_plane: Int64,
        plane_ids: Int32,
        heads_and_floors: Int64,
        candidate_tiles: Int64,
        max_num_tokens: Int32,
        survivor_records: Int64,
        num_tiles: Int32,
        temperatures: Int64,
        top_k: Int64,
        top_p: Int64,
        q_row_base: Int64,
        seed: Int64,
        out: Int64,
        out_stride: Int32,
        q_ids: Int64,
        q_probs: Int64,
        q_meta: Int64,
        num_q_candidates: Int32,
        position: Int32,
        noise_offset: Int64,
        vocab_size: Int32,
        vocab_start: Int32,
    ):
        token_idx = fx.block_idx.x
        tid = fx.thread_idx.x
        lane = tid % lanes
        wave = uniform_below(tid // lanes, waves)
        lds = fx.SharedAllocator().allocate(LdsLayout).peek()
        max_logit, argmax, z, floor = head_and_floor(heads_and_floors, token_idx)
        q_base = ld_inv_i32(q_row_base + Int64(token_idx) * 4)
        temperature = ld_inv_i32(temperatures + Int64(token_idx) * 4).bitcast(Float32)
        radix = clear_selection_lds(lds, hist_words(copies), copies, tid)
        cap = token_cap(top_k, token_idx, num_q_candidates)
        q_row_stores = (
            step_row_stores(
                (q_ids, q_probs, q_meta, num_q_candidates),
                out,
                out_stride,
                q_base,
                position,
                token_idx,
                int64_out,
            ),
        )
        sampling_inputs = token_sampling_inputs(
            seed, noise_offset, vocab_size, top_p, token_idx
        )
        thread_context = (lane, wave, lds, tid)
        first_tile = tiles_per_thread * tid
        tile_first_ids = [
            (first_tile + j) * tile_ids() for j in range_constexpr(tiles_per_thread)
        ]
        plane_rows = (
            plane_row(key_plane, token_idx, plane_ids),
            plane_row(low_plane, token_idx, plane_ids),
            plane_ids >> 1,
        )
        token_selection = (
            floor,
            cap,
            radix,
            thread_context,
            vocab_start,
            tile_first_ids,
        )
        if floor != NO_SAMPLE_FLOOR:
            # 1. the thread's records, its survivors' first place and the count
            records = _tile_records(
                (candidate_tiles, max_num_tokens, survivor_records, num_tiles),
                token_idx,
                first_tile,
                tiles_per_thread,
            )
            first_slot, num_survivors = block_excl_scan(
                _num_survivors(records), lane, wave, lds.scan.ptr, waves=waves
            )
            num_survivors = uniform(num_survivors)
            selected = [Int32(0), Int32(0), Int32(0), Int32(0)]
            if unlikely(num_survivors > MAX_NUM_SURVIVORS):
                # 3. past the LDS: the rows written, selected a segment a trip
                selected = _select_from_rows(
                    records,
                    token_selection,
                    plane_rows,
                    (key_plane, low_plane, token_idx, plane_ids),
                )
            else:
                # 2. the survivors in LDS
                selected = _select_from_survivors(
                    records, (first_slot, num_survivors), token_selection, plane_rows
                )
            # A branch's results come out as plain values: typed again.
            global_id, key, low_half, num_selected = (
                Int32(value) for value in selected
            )
            weigh_cut_store_and_sample(
                (global_id, key, low_half),
                num_selected,
                (max_logit, z, temperature, argmax, q_base, token_idx),
                sampling_inputs,
                q_row_stores,
                int64_out,
                thread_context,
            )
        else:
            # a deterministic token
            store_point_mass(argmax, q_base, q_row_stores, int64_out, tid)

    @launcher(name)
    def launch(
        key_plane: Int64,
        low_plane: Int64,
        plane_ids: Int32,
        heads_and_floors: Int64,
        candidate_tiles: Int64,
        max_num_tokens: Int32,
        survivor_records: Int64,
        num_tiles: Int32,
        temperatures: Int64,
        top_k: Int64,
        top_p: Int64,
        q_row_base: Int64,
        seed: Int64,
        out: Int64,
        out_stride: Int32,
        q_ids: Int64,
        q_probs: Int64,
        q_meta: Int64,
        num_q_candidates: Int32,
        position: Int32,
        noise_offset: Int64,
        vocab_size: Int32,
        vocab_start: Int32,
        num_tokens: Int32,
        stream: fx.Stream = _CURRENT_STREAM,
    ):
        kernel(
            key_plane,
            low_plane,
            plane_ids,
            heads_and_floors,
            candidate_tiles,
            max_num_tokens,
            survivor_records,
            num_tiles,
            temperatures,
            top_k,
            top_p,
            q_row_base,
            seed,
            out,
            out_stride,
            q_ids,
            q_probs,
            q_meta,
            num_q_candidates,
            position,
            noise_offset,
            vocab_size,
            vocab_start,
        ).launch(grid=(num_tokens, 1, 1), block=(THREADS,), stream=stream)

    return launch


def survivor_sample_launcher(num_tiles: int, out_dtype: torch.dtype):
    """Warmup and launch key the final draw by tile count and output dtype."""
    return build_survivor_sample(
        out_dtype == torch.int64, survivor_tiles_per_thread(num_tiles)
    )


def launch_args(
    planes: tuple,
    heads_and_floors: torch.Tensor,
    candidate_tiles: torch.Tensor,
    survivor_records: torch.Tensor,
    out_dtype: torch.dtype,
    token_args: tuple,
    num_tokens: int,
) -> tuple:
    """`survivor_select_and_sample`'s launcher and its arguments but the
    stream: the host side alone. ``planes`` (keys, lows) ``[max_num_tokens,
    plane_ids]`` int16, ``heads_and_floors`` ``[max_num_tokens,
    HEAD_AND_FLOOR_WORDS]``, ``candidate_tiles`` ``[num_tile_words,
    max_num_tokens]`` and ``survivor_records`` ``[max_num_tokens, num_tiles,
    SURVIVOR_RECORD_WORDS]`` int32 (the ``survivors`` form's hand-offs),
    output ids of ``out_dtype`` (int64 or int32); ``token_args`` a sampling
    launch's arguments past its buffers (`dspark_markov_sample`'s: the
    filters, out, the store, the position, the noise and the vocabulary),
    of ``num_tokens`` tokens."""
    keys, lows = planes
    max_num_tokens, num_tiles, _ = survivor_records.shape
    assert num_tokens <= max_num_tokens, (num_tokens, max_num_tokens)
    assert keys.shape == lows.shape and keys.shape[0] == max_num_tokens
    assert heads_and_floors.shape == (max_num_tokens, HEAD_AND_FLOOR_WORDS)
    assert candidate_tiles.shape == (num_tile_words(num_tiles), max_num_tokens)
    assert survivor_records.shape[-1] == SURVIVOR_RECORD_WORDS
    return (
        survivor_sample_launcher(num_tiles, out_dtype),
        keys.data_ptr(),
        lows.data_ptr(),
        keys.shape[1],
        heads_and_floors.data_ptr(),
        candidate_tiles.data_ptr(),
        max_num_tokens,
        survivor_records.data_ptr(),
        num_tiles,
        *token_args,
        num_tokens,
    )
