# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The sampled DSpark draft's survivors: the third of the ``survivors``
form's four launches (`dspark_markov_sample`), a FlyDSL kernel on the grid
of `cta_grid` (a wave a tile, the tokens over token CTAs). A wave
recomputes its tile's logits of the tokens whose
candidate tiles (`markov_candidate_tiles`) hold it, and of no other, by the
GEMV of `markov_logits_and_tile_stats` (`markov_tile_gemv`: the same
operands, each accumulator's products in the same order, so every logit the
same bits), and stores each such (token, tile)'s survivors -- its keys at or
above the token's floor (``heads_and_floors``) -- for
`survivor_select_and_sample`:

- ``survivor_records`` ``[max_num_tokens, num_tiles, SURVIVOR_RECORD_WORDS]``
  int32: the tile's survivor mask (bit i its id i, two words) and its first
  `unit_plan.SURVIVORS_PER_RECORD` survivors in id order, each ``key << 16
  | low`` (the key and the low half of `markov_logits_and_tile_stats`'
  planes);
- the survivors past those in place in the key and low planes: a lane
  holding one stores its two runs' keys and lows whole, a 16-byte store
  each (rare, a token's survivors few of a tile).

The CTA's waves walk its tokens together, `BLOCK_TOKENS` a block, a CTA
barrier a turn (`_walk_blocks`): a block's tokens that are a candidate of
any of the CTA's tiles -- its union -- have their ``W1[prev]`` rows copied
into LDS once, by async copies spread over the waves, into one of
`NUM_BLOCK_BUFFERS` block buffers while the waves read the other. A wave
keeps its own tile's candidates in a ring of their rows (`RING_SIZE`),
in token order, and takes them `GROUP_TOKENS` a group (the MFMAs' columns),
a token a lane group's lane: the group's B quads off its rows, its base
logits copied into the wave's LDS stage a group ahead, read at the lane's
token, each row 16-byte aligned (`base_rows_aligned`): a quad past the
vocabulary clamped to the row's last, whose ids past it the epilogue takes
to -inf as `markov_logits_and_tile_stats`' does
(`nan_and_past_vocab_as_neg_inf`). A batch takes the form where its CTA
walks so on the target -- contiguous rows, the 16-byte global LDS DMA, the
blocks held in its LDS (`shares_rows`) -- else another form
(`survivors_batch_unsupported`). The rows and token copies go by the buffer LDS
DMA where the target has it (gfx950), else by the global one (gfx1250's
async copies).

The file runs past the 800-line soft ceiling: the ring, the walk, the
survivors' records and overflow are stages of this one kernel, read by no
other. Keeping them together makes the LDS lifetimes and the barriers
between reuse of the same storage visible beside the consuming stages.
The host eligibility checks and argument packing stay with this kernel
because they depend on its exact record layout and tile limits.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import Float32, Int32, Int64

from atom.model_ops.spec_sampling.draft.kernel_symbols import survivors_symbol
from atom.model_ops.spec_sampling.draft.markov_candidate_tiles import (
    FLOOR_WORD,
    HEAD_AND_FLOOR_WORDS,
    MAX_NUM_TILES,
    TILES_PER_WORD,
    num_tile_words,
)
from atom.model_ops.spec_sampling.draft.markov_logits_and_tile_stats import (
    GROUP_TOKENS,
    copy_w1_row,
    cta_grid,
    plane_ids,
    tile_count,
)
from atom.model_ops.spec_sampling.draft.markov_tile_gemv import (
    LANE_IDS,
    TABLE_DTYPES,
    TABLE_OFFSET_BYTES,
    k_steps,
    k_tail_masks,
    lane_logits_and_rare,
    lane_plane_words,
    matrix_tiles_per_wave,
    nan_and_past_vocab_as_neg_inf,
    prev_id_words,
    resident,
    resident_gemv,
    row_layout,
    span_bytes,
    tables_of,
    tile_elements,
    tile_ids,
    tile_ids_of_lane,
    w2_operands,
    widened,
)
from atom.model_ops.spec_sampling.draft.unit_plan import SURVIVORS_PER_RECORD
from atom.model_ops.spec_sampling.verify.layout import LogitFormat, logit_format
from atom.mono.device import target
from atom.mono.device.halves import add2, splat, sub_sat_u2, umin2
from atom.mono.device.ops import (
    ballot,
    bpermute_i32,
    byte_perm,
    close_dma_group,
    i64_of,
    i64_words,
    intrinsic_ordered_barrier,
    lanes_below,
    launcher,
    lds_dma,
    lds_dma_landed,
    lds_reads_returned,
    permlane_swap,
    pin_s,
    popcount,
    readlane,
    rsrc,
    traced,
    uniform,
    uniform_below,
    unlikely,
    wave_of,
)
from atom.mono.device.pointers import g_st_words, global_lds_dma
from atom.mono.runtime.code_objects import compute_units

#: Words of a (token, tile)'s ``survivor_records`` entry: its survivor mask
#: (ids 0 .. 31, then 32 .. 63), then its first
#: `unit_plan.SURVIVORS_PER_RECORD` survivors in id order, ``key << 16 |
#: low`` each.
SURVIVOR_RECORD_WORDS = 2 + SURVIVORS_PER_RECORD
assert SURVIVOR_RECORD_WORDS == 4  # One 16-byte vector store.
#: A block's tokens, the CTA's waves taking its tokens a block a turn
#: (`_walk_blocks`).
BLOCK_TOKENS = 128
#: The block buffers of ``W1[prev]`` rows in LDS: a turn copies the next
#: block's rows into one while the waves read the other.
NUM_BLOCK_BUFFERS = 2
#: The wave's rows of the next block's union a group of the turn copies
#: (`_copy_row_chunk`): its first groups' a chunk each, the chunks past
#: them copied at the turn's end.
_ROWS_PER_GROUP = 4
#: A wave's priority (``s_setprio``) for a group of the turn: its groups
#: left of the turn, the group's own among them, at most the highest
#: (`_set_group_priority`); past its groups, the launch's own.
_HIGHEST_PRIORITY = 3
_PAST_GROUPS_PRIORITY = 0
#: A wave's ring of its candidates' row slots: two blocks' at most, the
#: rest of a block taken in its own turn; the entry past them the one a lane
#: of no candidate stores to.
RING_SIZE = NUM_BLOCK_BUFFERS * BLOCK_TOKENS
#: The arrays a block's token copies take: its candidate words, floors and
#: previous ids.
_NUM_TOKEN_ARRAYS = 3
#: A token copy's tokens, of one array, a word each (`_copy_block_tokens`):
#: a wave64's lanes, a wave32's twice.
_TOKENS_PER_TOKEN_COPY = 64
#: A block row's words past its ``W1[prev]`` row (`_append_block`'s): the
#: token's floor less one in both halves (`_survivor_bits`' operand), the
#: previous id, the token's first record, then the token (`_PAD_TOKEN_WORD`);
#: the next row's banks moved by them
#: (`markov_logits_and_tile_stats._embedding_row_lds_words`' pitch).
_ROW_PAD_WORDS = 4
_PAD_TOKEN_WORD = _ROW_PAD_WORDS - 1
#: A base quad's async copy (`target.has_global_lds_dma`): 16 bytes a lane.
_BASE_COPY_BYTES = 16
#: A floor above every 16-bit key: a lane past its group's tokens has no
#: survivor, so stores nothing.
_PAST_EVERY_KEY = 1 << 16
#: A record's word offset where it is not kept (`_survivor_record`): an
#: inline constant, so no register holds a drop offset for the select. As a
#: byte offset it is 2^32 - 64, past any records buffer (less than 2^31
#: bytes, `survivor_buffers_unsupported`), and the record's 16 bytes past it end
#: below 2^32: the store does not wrap around to the buffer's start, so the
#: hardware's offset bounds check drops it.
_DROPPED_RECORD_WORD = -16
#: `_survivor_bits`' bits past the lane's elements, set: a lane's lowest
#: survivor element is `LANE_IDS` where it has none (`_entry_at` takes any
#: of its entries), and LLVM sees the bits never 0, no count of trailing
#: zeros of 0 to define.
_PAST_ELEMENT_BITS = -(1 << LANE_IDS)
#: `ops.byte_perm` selectors of an element's ``key << 16 | low`` off its key
#: and low words (`lane_plane_words`): an even element's low halves, an odd
#: one's high halves.
_EVEN_ENTRY = 0x05040100
_ODD_ENTRY = 0x07060302
_CURRENT_STREAM = fx.Stream(None)


def _row_words(markov_rank: int) -> int:
    """A block row's words in LDS: its ``W1[prev]`` row's, then its pad."""
    return markov_rank // 2 + _ROW_PAD_WORDS


def _row_copy_bytes(markov_rank: int) -> int:
    """The bytes a lane one async copy of a ``W1[prev]`` row moves: a word
    by the buffer LDS DMA (`target.has_lds_dma`), else the widest global
    one (`target.has_global_lds_dma`) whose bytes divide the lane's share
    of the row."""
    if target.has_lds_dma(4):
        return 4
    lane_bytes = markov_rank * 2 // wave_of(None)
    return max(
        size
        for size in (4, 8, 16)
        if lane_bytes % size == 0 and target.has_global_lds_dma(size)
    )


def _num_token_copies() -> int:
    """A block's token copies (`_copy_block_tokens`), a wave each."""
    return _NUM_TOKEN_ARRAYS * BLOCK_TOKENS // _TOKENS_PER_TOKEN_COPY


def _num_token_copy_issues() -> int:
    """The async copies a wave's token copy issues (`_copy_block_tokens`: a
    word a lane, a wave32's two issues), a turn's only ones before its
    groups."""
    return _TOKENS_PER_TOKEN_COPY // wave_of(None)


def _num_base_copies(logits: LogitFormat) -> int:
    """A lane's base quads a group: a run's 8 logits a quad (16-bit), or
    two (fp32)."""
    return 2 * (8 * logits.bytes // 16)


def _base_stage_words(logits: LogitFormat) -> int:
    """A wave's base stage in LDS: a group's base quads, a quad a lane."""
    return _num_base_copies(logits) * wave_of(None) * 4


def _lds_words(markov_rank: int, logits: LogitFormat, num_waves: int) -> tuple:
    """A CTA's LDS words: (the waves' rings, two blocks' token copies, the
    block buffers' rows and the pad a lane past the union stores to, the
    waves' base stages)."""
    return (
        num_waves * (RING_SIZE + 1),
        2 * _NUM_TOKEN_ARRAYS * BLOCK_TOKENS,
        NUM_BLOCK_BUFFERS * BLOCK_TOKENS * _row_words(markov_rank) + _ROW_PAD_WORDS,
        num_waves * _base_stage_words(logits),
    )


def shares_rows(
    markov_rank: int, layout: str, logits: LogitFormat, num_waves: int
) -> bool:
    """Whether a CTA of ``num_waves`` waves walks its tokens on shared
    ``W1[prev]`` rows (`_walk_blocks`) on the target: contiguous rows
    (``c``) copied whole, a word or more a lane (`_row_copy_bytes`), a 16-byte
    global LDS DMA for the base quads (`_BASE_COPY_BYTES`), a wave a block's
    token copy (`_num_token_copies`), and the CTA's LDS (`_lds_words`)
    held."""
    return (
        layout == "c"
        and markov_rank % (2 * wave_of(None)) == 0
        and target.arch() in SURVIVORS_ARCHS
        and num_waves >= _num_token_copies()
        and 4 * sum(_lds_words(markov_rank, logits, num_waves))
        <= target.cta_lds_bytes()
    )


def _first_row_quad_addresses(
    base, tile_first_id, vocab_size, lane, logits: LogitFormat
):
    """The addresses in ``base``'s first row of the lane's base logits (its
    lane group's 8 ids of each run, `tile_ids_of_lane`) as 16-byte quads: a
    run's quad (16-bit logits) or two (fp32), in run order; a quad past the
    vocabulary clamped to the row's last. Every row's the first's past the
    row's offset (`_base_quad_addresses`): the wave's, taken once."""
    element_bytes = logits.bytes
    last_quad = ((vocab_size - 1) * element_bytes) & -16
    addresses = []
    for run in range_constexpr(2):
        first_id = tile_first_id + 8 * (lane // 16) + run * (tile_ids() // 2)
        for quad_idx in range_constexpr(8 * element_bytes // 16):
            offset = fx.min(first_id * element_bytes + 16 * quad_idx, last_quad)
            addresses.append(base + Int64(fx.Uint32(offset)))
    return addresses


def _base_quad_addresses(base_row_sources, token_idx):
    """The addresses of the lane's base quads of token ``token_idx``: the
    first row's (`_first_row_quad_addresses`) past the row's offset, one
    multiply-add of 32-bit factors a quad (`survivor_buffers_unsupported`: rows
    less than 2^32 bytes apart)."""
    base_stride_bytes, first_row_quads = base_row_sources
    row_offset = Int64(fx.Uint32(token_idx)) * Int64(base_stride_bytes)
    return [row_offset + quad for quad in first_row_quads]


def _copy_base(base_row_sources, token_idx, base_stage):
    """A group's base quads (`_base_quad_addresses`) into the wave's LDS
    stage ``base_stage`` by async global copies, a quad a lane each."""
    lanes = wave_of(None)
    addresses = _base_quad_addresses(base_row_sources, token_idx)
    for quad_idx in range_constexpr(len(addresses)):
        global_lds_dma(
            addresses[quad_idx], base_stage + quad_idx * lanes * 4, _BASE_COPY_BYTES
        )


def _base_quads(base_stage, lane, logits: LogitFormat):
    """The lane's base quads of a group off the wave's stage (`_copy_base`)."""
    lanes = wave_of(None)
    vector_type = fx.Vector.make_type(4, fx.Int32)
    return [
        fx.Vector(
            fx.ptr_load(
                base_stage + (quad_idx * lanes + lane) * 4, result_type=vector_type
            )
        )
        for quad_idx in range(_num_base_copies(logits))
    ]


def _base_accumulators(quads, logits: LogitFormat):
    """Every matrix tile's initial C values off `_base_quads`' ``quads``: a
    16-bit run's quad widened (`widened`), an fp32 run's two its values."""
    if const_expr(logits.bytes == 4):
        words = [quad[i] for quad in quads for i in range(4)]
        return [
            fx.Vector.from_elements(
                [
                    words[element].bitcast(Float32)
                    for element in tile_elements(matrix_tile)
                ],
                fx.Float32,
            )
            for matrix_tile in range(matrix_tiles_per_wave())
        ]
    return widened(quads, logits)


def _cta_tile_bits(tile, wave, num_tiles, num_waves: int):
    """(the CTA's tiles' bits of their candidate word, the wave's tile's):
    a tile past ``num_tiles`` none (its wave walks the CTA's tokens with
    the rest, its candidates none)."""
    cta_first_tile = tile - wave
    num_cta_tiles = fx.max(fx.min(num_tiles - cta_first_tile, Int32(num_waves)), 0)
    cta_mask = ((Int32(1) << num_cta_tiles) - 1) << (cta_first_tile % TILES_PER_WORD)
    own_bit = (tile < num_tiles).select(Int32(1) << (tile % TILES_PER_WORD), Int32(0))
    return cta_mask, own_bit


def _group_size(group_start, end):
    """The tokens of the group from ring entry ``group_start``: a whole
    group of the entries before ``end``, or what is left of them."""
    return fx.min(end - group_start, Int32(GROUP_TOKENS))


def _group_row(ring, block_rows, group_start, num_group_tokens, lane, row_words: int):
    """(row slot, token) of the lane's token of the group of
    ``num_group_tokens`` ring entries from ``group_start`` (``lane % 16``'s),
    the token off its row's pad (`_append_block`'s): a lane past them the
    first entry's row and token 0; no entry live, row 0."""
    slot = lane % 16
    is_live = slot < num_group_tokens
    entry_idx = (group_start + is_live.select(slot, Int32(0))) & (RING_SIZE - 1)
    row_slot = (num_group_tokens > 0).select(
        Int32(fx.ptr_load(ring + entry_idx)), Int32(0)
    )
    pad = block_rows + row_slot * row_words + (row_words - _ROW_PAD_WORDS)
    token_idx = is_live.select(Int32(fx.ptr_load(pad + _PAD_TOKEN_WORD)), Int32(0))
    return row_slot, token_idx


def _group_lanes(block_rows, group_row, num_group_tokens, lane, row_words: int):
    """(token, its floor less one in both halves, first record, whether
    live) of the lane's token of a group of ``num_group_tokens`` ring
    entries off its `_group_row` ``group_row``, the rest off the row's pad:
    a lane past them a floor past every key."""
    row_slot, token_idx = group_row
    is_live = lane % 16 < num_group_tokens
    pad = block_rows + row_slot * row_words + (row_words - _ROW_PAD_WORDS)
    below_floor = is_live.select(
        Int32(fx.ptr_load(pad)), splat(Int32(_PAST_EVERY_KEY - 1))
    )
    first_record = Int32(fx.ptr_load(pad + 2))
    return token_idx, below_floor, first_record, is_live


def _copy_block_tokens(token_sources, token_copy, block_first, copy_shape, lane):
    """The candidate words, floors and previous ids of the block of tokens
    from ``block_first`` (clamped into the CTA's) into ``token_copy`` by
    async copies, a token's word a lane: copy c a chunk's array (c % 3 the
    array, c // 3 the chunk of `_TOKENS_PER_TOKEN_COPY`), a wave's
    ``copy_idx`` (waves past the copies copying one again: the same words to
    the same place), one copy a wave, a wave32's two issues. By the buffer
    LDS DMA where the target has it, else by the global one at each lane's
    own address: a token's floor and previous id are not beside the next
    token's (a floor every `HEAD_AND_FLOOR_WORDS`, a previous id every
    ``prev_ids_stride``), so no lane copies two."""
    (
        candidate_tiles,
        max_num_tokens,
        heads_and_floors,
        prev_ids,
        prev_ids_stride,
        int64_prev_ids,
        end_token,
    ) = token_sources
    copy_idx, tile_word = copy_shape
    lanes = wave_of(None)
    array = copy_idx % _NUM_TOKEN_ARRAYS
    for issue in range_constexpr(_num_token_copy_issues()):
        issue_lane = lane if issue == 0 else lane + issue * lanes
        clamped = fx.min(
            block_first
            + (copy_idx // _NUM_TOKEN_ARRAYS) * _TOKENS_PER_TOKEN_COPY
            + issue_lane,
            end_token - 1,
        )
        is_word = array == 0
        is_floor = array == 1
        source = is_word.select(
            candidate_tiles, is_floor.select(heads_and_floors, prev_ids)
        )
        word_offset = is_word.select(
            tile_word * max_num_tokens + clamped,
            is_floor.select(
                clamped * HEAD_AND_FLOOR_WORDS + FLOOR_WORD,
                prev_id_words(clamped, prev_ids_stride, int64_prev_ids),
            ),
        )
        if const_expr(target.has_lds_dma(4)):
            lds_dma(
                rsrc(source),
                word_offset * 4,
                _token_copy_issue_lds(token_copy, copy_idx, issue),
                4,
            )
        else:
            global_lds_dma(
                source + Int64(fx.Uint32(word_offset * 4)),
                _token_copy_issue_lds(token_copy, copy_idx, issue),
                4,
            )


def _token_copy_issue_lds(token_copy, copy_idx, issue: int):
    """Where token copy ``copy_idx``'s issue ``issue`` lands in
    ``token_copy`` (`_copy_block_tokens`): `_TOKENS_PER_TOKEN_COPY` words a
    copy, a wave's lanes an issue."""
    copy_words = token_copy + _TOKENS_PER_TOKEN_COPY * copy_idx
    return copy_words if issue == 0 else copy_words + issue * wave_of(None)


def _append_block(token_copy, block_first, ring, ring_end, lane, append_context):
    """The block of tokens from ``block_first`` off its copy
    (`_copy_block_tokens`): the CTA's union -- its tokens before the CTA's
    end a candidate of any of its tiles (``cta_mask``) -- given the rows
    from ``first_row_slot`` in token order, each row's pad its floor less
    one in both halves, previous id, first record (its tile 0's of
    ``survivor_records``, a token ``num_tiles`` of them) and token (every
    wave storing the same; a lane past the union into the sink pad), and
    the wave's tile's candidates' row slots into its ring from
    ``ring_end``. -> (the ring's end, the union's rows)."""
    block_rows, first_row_slot, row_words, sink_word, end_token, num_tiles = (
        append_context[0]
    )
    cta_mask, own_bit = append_context[1]
    lanes = wave_of(None)
    num_union_rows = Int32(0)
    for chunk in range_constexpr(BLOCK_TOKENS // lanes):
        copy_chunk, token_in_copy = divmod(chunk * lanes, _TOKENS_PER_TOKEN_COPY)
        chunk_word = (
            _NUM_TOKEN_ARRAYS * _TOKENS_PER_TOKEN_COPY * copy_chunk + token_in_copy
        )
        words = token_copy + chunk_word + lane
        candidate_word = Int32(fx.ptr_load(words))
        floor = Int32(fx.ptr_load(words + _TOKENS_PER_TOKEN_COPY))
        prev_id = Int32(fx.ptr_load(words + 2 * _TOKENS_PER_TOKEN_COPY))
        token_idx = block_first + chunk * lanes + lane
        in_range = token_idx < end_token
        is_union = in_range & ((candidate_word & cta_mask) != 0)
        is_candidate = in_range & ((candidate_word & own_bit) != 0)
        union_lanes = ballot(is_union)
        row_slot = first_row_slot + num_union_rows + lanes_below(union_lanes, lane)
        fx.ptr_store(
            fx.Vector.from_elements(
                [splat(floor - 1), prev_id, token_idx * num_tiles, token_idx],
                fx.Int32,
            ),
            block_rows
            + is_union.select(
                row_slot * row_words + (row_words - _ROW_PAD_WORDS), sink_word
            ),
        )
        candidates = ballot(is_candidate)
        slot = (ring_end + lanes_below(candidates, lane)) & (RING_SIZE - 1)
        fx.ptr_store(row_slot, ring + is_candidate.select(slot, Int32(RING_SIZE)))
        ring_end = ring_end + popcount(candidates)
        num_union_rows = num_union_rows + popcount(union_lanes)
    return ring_end, num_union_rows


def _row_prev_ids(block_rows, row_shape, num_union_rows, wave, lane):
    """Lane i's: the previous id of the wave's row i of the block's union of
    ``num_union_rows`` rows (``wave + num_waves * i``; a lane past the
    wave's rows its last's), off the row's pad (`_append_block`'s); a row
    past the union, whose pad no append of this block wrote, the table's
    row 0."""
    row_words, _, num_waves, rows_per_wave, _ = row_shape
    lane_row = wave + num_waves * fx.min(lane, Int32(rows_per_wave - 1))
    prev_id = Int32(
        fx.ptr_load(
            block_rows + lane_row * row_words + (row_words - _ROW_PAD_WORDS + 1)
        )
    )
    return (lane_row < num_union_rows).select(prev_id, Int32(0))


def _row_chunks(num_union_rows, wave, num_waves: int):
    """The chunks of `_ROWS_PER_GROUP` rows the wave's rows of a block's
    union of ``num_union_rows`` rows (``wave``, + ``num_waves``, ..) take."""
    wave_rows = (fx.max(num_union_rows - wave, 0) + num_waves - 1) // num_waves
    return (wave_rows + _ROWS_PER_GROUP - 1) // _ROWS_PER_GROUP


def _copy_rows(
    block_rows, first_row, num_rows, lane_prev_ids, copy_context, wave, lane
):
    """The wave's rows ``first_row`` .. + ``num_rows`` - 1 of the block's
    union (row i the union's ``wave + num_waves * i``) into their LDS rows
    from ``block_rows`` by async copies of ``copy_bytes`` a lane
    (`_row_copy_bytes`), row i's previous id lane i's of ``lane_prev_ids``
    (`_row_prev_ids`: a row past the union the table's row 0, copied into
    an LDS row no reader takes). By the buffer LDS DMA (``w1_source`` the
    table's resource) the id's row is the copies' scalar offset
    (`markov_logits_and_tile_stats.copy_w1_row`); by the global one
    (``w1_source`` the table's address) each lane's address is its own."""
    w1_source, row_shape = copy_context
    row_words, w1_row_bytes, num_waves, _, copy_bytes = row_shape
    lanes = wave_of(None)
    copies = (row_words - _ROW_PAD_WORDS) * 4 // (copy_bytes * lanes)
    lane_byte = lane * copy_bytes
    for i in range_constexpr(num_rows):
        row_idx = first_row + i
        row = wave + num_waves * row_idx
        row_base = readlane(lane_prev_ids, row_idx) * w1_row_bytes
        if const_expr(target.has_lds_dma(4)):
            copy_w1_row(
                w1_source, row_base, block_rows + row * row_words, lane_byte, copies
            )
        else:
            for copy_idx in range_constexpr(copies):
                copy_byte = copy_bytes * lanes * copy_idx
                global_lds_dma(
                    w1_source + Int64(fx.Uint32(row_base + lane_byte + copy_byte)),
                    block_rows + row * row_words + copy_byte // 4,
                    copy_bytes,
                )


@traced
def _copy_row_chunk(block, chunk, copy_context, wave, lane):
    """Copy one group of ``_ROWS_PER_GROUP`` rows starting at
    ``chunk * _ROWS_PER_GROUP`` in the current or prefetched block
    (`_copy_rows`) if the wave's union reaches this chunk (`_row_chunks`).
    Return the next chunk."""
    block_rows, lane_prev_ids, num_chunks = block
    if chunk < num_chunks:
        _copy_rows(
            block_rows,
            chunk * _ROWS_PER_GROUP,
            _ROWS_PER_GROUP,
            lane_prev_ids,
            copy_context,
            wave,
            lane,
        )
        close_dma_group()
    return chunk + 1


def _survivor_bits(keys, below_floor):
    """Whether each of the lane's elements survives -- its key at or above
    the token's floor (>= 1; ``below_floor`` the floor less one in both
    halves, `_group_lanes`') -- element e bit e, the bits past the elements
    set (`_PAST_ELEMENT_BITS`): a word's two keys 0 / 1 by one packed min
    with the floor and one packed saturating subtract of ``below_floor`` (a
    floor past every key is 0 in 16 bits: every key capped at 0, none
    survives), word k's shifted to bits 2k and 16 + 2k and or-ed in, the odd
    elements' moved down to bit 2k + 1 once."""
    floor = add2(below_floor, splat(Int32(1)))
    pairs = sub_sat_u2(umin2(keys[0], floor), below_floor)
    for k in range_constexpr(1, len(keys)):
        pairs = (sub_sat_u2(umin2(keys[k], floor), below_floor) << (2 * k)) | pairs
    return (pairs & 0xFFFF) | (pairs >> 15) | Int32(_PAST_ELEMENT_BITS)


def _tile_mask(survivor_bits):
    """The token's survivor mask of the tile, bit i its id i (an Int64), off
    each lane's ``survivor_bits`` (`_survivor_bits`; lane group g's ids 8g
    .. of each half of the tile, `tile_ids_of_lane`): the lane's two runs'
    bytes placed at bytes 0 and 2 by one byte select (``0x0c`` a zero byte),
    each pair of lane groups' both taken by every lane of the pair by one
    swap and interleaved by one shift-or (run r's at byte 2r + g % 2); a
    wave64's pairs of lane groups then traded by one swap, the mask's words
    a byte select each off the two."""
    placed = byte_perm(survivor_bits, survivor_bits, 0x0C010C00)
    even_groups, odd_groups = permlane_swap(16, placed, placed)
    pairs = (odd_groups << 8) | even_groups
    if const_expr(tile_ids() == 32):
        return i64_of(pairs, Int32(0))
    low_pairs, high_pairs = permlane_swap(32, pairs, pairs)
    return i64_of(
        byte_perm(high_pairs, low_pairs, 0x05040100),
        byte_perm(high_pairs, low_pairs, 0x07060302),
    )


def survivor_entry(key_word, low_word, is_odd_id):
    """An id's ``key << 16 | low`` off its words of the key and low planes
    (two ids a word, the even id's halves the low ones): one byte select."""
    selector = is_odd_id.select(Int32(_ODD_ENTRY), Int32(_EVEN_ENTRY))
    return byte_perm(key_word, low_word, selector)


def _entry_at(keys, lows, element):
    """The lane's element ``element`` (a lane value below `LANE_IDS`; past
    them one of its entries) as ``key << 16 | low``: its word's halves by one
    byte select (`survivor_entry`), the word by a select tree over its
    index's bits, the top one a compare (an index past the words its upper
    half's)."""
    is_odd = (element & 1) != 0
    entries = [
        survivor_entry(key_word, low_word, is_odd)
        for key_word, low_word in zip(keys, lows)
    ]
    word_idx = element >> 1
    num_levels = (len(entries) - 1).bit_length()
    for level in range_constexpr(num_levels):
        if const_expr(level == num_levels - 1):
            is_set = word_idx >= (1 << level)
        else:
            is_set = ((word_idx >> level) & 1) != 0
        entries = [
            is_set.select(entries[2 * i + 1], entries[2 * i])
            for i in range(len(entries) // 2)
        ]
    return entries[0]


def lowest_id(mask):
    """The lowest id of the Int64 survivor ``mask`` (bit i id i; 64 where
    none)."""
    return i64_words(fx.cttz(mask))[0]


def _owner_byte_offset(tile_id, lane):
    """The byte offset (`bpermute_i32`'s) of the lane holding id ``tile_id``
    of the tile of lane ``lane``'s token (`tile_ids_of_lane`: lane group g's
    ids 8g .. of each half of the tile; past the tile, a lane of the token):
    its lane group, ``tile_id / 8`` modulo the groups, at 64 bytes a group,
    plus the lane's own offset in its group -- the id's group bits masked,
    then shifted into place and or-ed over the lane's offset."""
    num_lane_groups = tile_ids() // 16
    return ((tile_id & ((num_lane_groups - 1) * 8)) << 3) | ((lane % 16) * 4)


def _survivor_record(keys, lows, survivor_bits, mask, record_context):
    """The token's record of the tile (`SURVIVOR_RECORD_WORDS`): the mask
    and its first two survivors, each its owner lane's first or second
    survivor (the lowest ids of a lane are its lowest of the tile's), read
    across lanes, a `bpermute_i32` each (`_owner_byte_offset`): the second's
    owner offers its second where it owns the first too, else its first; its
    word offset in ``survivor_records`` (the token's ``first_record``,
    `_append_block`'s, and the tile past it) a live token's first lane
    group's lane's alone, elsewhere `_DROPPED_RECORD_WORD`. -> ([record,
    word offset], the mask of the survivors past the record's)."""
    first_record, is_live, lane, tile = record_context
    own_first = _entry_at(keys, lows, Int32(fx.cttz(survivor_bits)))
    own_second = _entry_at(
        keys, lows, Int32(fx.cttz(survivor_bits & (survivor_bits - 1)))
    )
    second = mask & (mask - 1)
    first_owner = _owner_byte_offset(lowest_id(mask), lane)
    second_owner = _owner_byte_offset(lowest_id(second), lane)
    offered_second = (second_owner == first_owner).select(own_second, own_first)
    first_entry = bpermute_i32(first_owner, own_first)
    second_entry = bpermute_i32(second_owner, offered_second)
    mask_lo, mask_hi = i64_words(mask)
    record = fx.Vector.from_elements(
        [mask_lo, mask_hi, first_entry, second_entry], fx.Int32
    )
    is_kept = (lane < 16) & is_live
    word_offset = is_kept.select(
        (first_record + tile) * SURVIVOR_RECORD_WORDS, Int32(_DROPPED_RECORD_WORD)
    )
    return [record, word_offset], second & (second - 1)


@traced
def _store_overflow(keys, lows, overflow, token_idx, lane, overflow_context):
    """The lane's survivors past the tile's first
    `unit_plan.SURVIVORS_PER_RECORD` (``overflow`` the token's mask of them,
    `_survivor_record`'s) into the key and low planes in place: a lane
    holding any stores both its runs' key and low words whole
    (`tile_ids_of_lane`: a run's 8 ids contiguous), a 16-byte store each,
    each of its ids the token's own key and low half; skipped by a wave none
    of whose tokens has one. The lane group's offset one multiply-add of
    32-bit factors: a plane row less than 2^32 bytes (its tiles at most
    `MAX_NUM_TILES`, `survivors_batch_unsupported`)."""
    if unlikely(ballot(overflow != 0) != 0):
        keys_out, lows_out, num_plane_ids, tile_first_id = overflow_context
        lane_group_first_id = 8 * (lane // 16)
        lane_overflow = Int32(0)
        for run in range_constexpr(2):
            shift = Int64(run * (tile_ids() // 2) + lane_group_first_id)
            lane_overflow = lane_overflow | (i64_words(overflow >> shift)[0] & 0xFF)
        if lane_overflow != 0:
            lane_group_offset = Int64(fx.Uint32(token_idx)) * Int64(
                fx.Uint32(num_plane_ids * 2)
            ) + Int64(fx.Uint32((tile_first_id + lane_group_first_id) * 2))
            for run in range_constexpr(2):
                run_offset = lane_group_offset + run * tile_ids()
                g_st_words(keys_out + run_offset, keys[4 * run : 4 * run + 4])
                g_st_words(lows_out + run_offset, lows[4 * run : 4 * run + 4])


@traced
def _survivor_values(accumulators, lane_token, epilogue_context):
    """A group's survivors of the tile off its ``accumulators``, up to their
    stores: the lane's logits fixed as `markov_logits_and_tile_stats`' rare
    arm fixes them where it is taken (a lane's max NaN, or the vocabulary's
    last tile, `nan_and_past_vocab_as_neg_inf`), their keys and lows
    (`lane_plane_words`), the survivors at or above the token's floor and
    its record (`_survivor_record`, at the token's first record):
    ``lane_token`` the lane's token, `_group_lanes`'. ->
    the record (its words, its word offset), the mask past it, the keys,
    the lows and the token, one flat list (`_store_survivors`', carried
    over the walk's next group)."""
    token_idx, below_floor, first_record, is_live = lane_token
    lane, tile, tile_first_id, partial, vocab_size, _ = epilogue_context
    lane_logits, _, rare = lane_logits_and_rare(accumulators, partial)
    if rare:
        # the past-vocabulary compares built here, in the rare branch, not
        # hoisted out of the walk as lane masks held across it
        lane_logits = nan_and_past_vocab_as_neg_inf(
            lane_logits, tile_ids_of_lane(lane), tile_first_id, pin_s(vocab_size)
        )
    # A branch's results come out as plain values: typed again.
    keys, lows = lane_plane_words([Float32(value) for value in lane_logits])
    survivor_bits = _survivor_bits(keys, below_floor)
    mask = _tile_mask(survivor_bits)
    record_context = (first_record, is_live, lane, tile)
    record, overflow = _survivor_record(keys, lows, survivor_bits, mask, record_context)
    return [*record, overflow, *keys, *lows, token_idx]


def _store_survivors(values, epilogue_context):
    """`_survivor_values`' ``values`` (fresh, or carried by a loop: plain
    values, typed again) stored: the record into ``survivor_records``
    (``record_buffer``: its base and words), then the survivors past it
    (`_store_overflow`)."""
    lane, _, tile_first_id, _, _, outputs = epilogue_context
    keys_out, lows_out, record_buffer, num_tiles = outputs
    plane_words = LANE_IDS // 2
    record_words, record_offset = fx.Vector(values[0]), Int32(values[1])
    overflow = Int64(values[2])
    keys = [Int32(value) for value in values[3 : 3 + plane_words]]
    lows = [Int32(value) for value in values[3 + plane_words : 3 + 2 * plane_words]]
    token_idx = Int32(values[3 + 2 * plane_words])
    survivor_records, num_record_words = record_buffer
    bo.buffer_store(
        record_words, rsrc(survivor_records, num_record_words * 4), record_offset
    )
    overflow_context = (keys_out, lows_out, num_tiles * tile_ids(), tile_first_id)
    _store_overflow(keys, lows, overflow, token_idx, lane, overflow_context)


def _take_group(group_context, group, ends, lane):
    """The turn's group, its base quads landed (``group``: its start, its
    `_group_row`, its ``num_group_tokens`` ring entries; the row fresh, or
    carried by the walk's loop from the group before it: plain values,
    typed again): them read off the wave's base stage, its following
    group's -- this turn's next, else the next turn's first (``ends``: the
    turn's ready end, then the ring's end; none, token 0's) -- copied into
    it (`_copy_base`), the GEMV off the group's block rows (`resident_gemv`
    over the W2 operands held in registers), then its survivors up to their
    stores, no vector-memory op past the following base. -> (its stores'
    values, `_survivor_values`'; the next group's start, its entries this
    turn: 0 past the turn's last; the following group's `_group_row`: the
    next group's while it has entries)."""
    (
        ring,
        block_rows,
        base_stage,
        row_words,
        base_row_sources,
        resident_w2,
        tables,
        logits,
        tail,
        epilogue_context,
    ) = group_context
    group_start, group_row, num_group_tokens = group
    group_row = [Int32(value) for value in group_row]
    ready_end, ring_end = ends
    next_group_start = group_start + num_group_tokens
    num_next = _group_size(next_group_start, ready_end)
    num_following = (num_next > 0).select(
        num_next, _group_size(next_group_start, ring_end)
    )
    lane_token = _group_lanes(block_rows, group_row, num_group_tokens, lane, row_words)
    base_quads = _base_quads(base_stage, lane, logits)
    following_row = _group_row(
        ring, block_rows, next_group_start, num_following, lane, row_words
    )
    # the stage read out before the following group's copy overwrites it
    lds_reads_returned()
    accumulators = _base_accumulators(base_quads, logits)
    close_dma_group()
    _copy_base(base_row_sources, following_row[1], base_stage)
    close_dma_group()
    token_row = block_rows + group_row[0] * row_words
    accumulators = resident_gemv(
        resident_w2, accumulators, token_row, lane, tables, tail, True
    )
    values = _survivor_values(accumulators, lane_token, epilogue_context)
    return values, next_group_start, num_next, following_row


def _lower_priority_from(ready_end):
    """The turn's first ring entry whose group has fewer than
    `_HIGHEST_PRIORITY` groups left of the turn (to ``ready_end``), the
    group's own among them."""
    return ready_end - (_HIGHEST_PRIORITY - 1) * GROUP_TOKENS


@traced
def _set_group_priority(group_start, lower_priority_from):
    """The wave's priority for its group from ring entry ``group_start``: its
    groups left of the turn, the group's own among them, at most
    `_HIGHEST_PRIORITY`, below it from ring entry ``lower_priority_from``
    (`_lower_priority_from`). A SIMD issues its wave with more groups left
    first, so its two waves end their turn's groups together rather than
    one computing its last alone (``s_setprio`` an immediate: a branch a
    priority)."""
    if group_start < lower_priority_from:
        rocdl.s_setprio(_HIGHEST_PRIORITY)
    else:
        if group_start < lower_priority_from + GROUP_TOKENS:
            rocdl.s_setprio(_HIGHEST_PRIORITY - 1)
        else:
            rocdl.s_setprio(_HIGHEST_PRIORITY - 2)


@traced
def _walk_blocks(walk_context, w2_sources, tables, logits, tail, lane, block_context):
    """The CTA's waves over its tokens a block a turn, in step: turn t (past
    the barrier that published block t's rows) appends block t + 1 off its
    token copy (`_append_block`), then copies block t + 2's tokens into the
    token copy block t's left (`_copy_block_tokens`); then the wave's groups
    of the entries before block t + 1's (block t's rows overwritten next
    turn), each group's base copied a group ahead (`_take_group`; the
    group's row and token read for that copy, `_group_row`, carried to it,
    the turn's first group's read at its start) and, ahead
    of it, a chunk of the wave's rows of block t + 1 into the other block
    buffer (`_copy_row_chunk`), the chunks its groups leave copied past
    them; then its copies landed and the barrier. A group runs at its
    wave's priority by the groups the wave has left of the turn
    (`_set_group_priority`: set at the turn's first group, then again only
    for a group from `_lower_priority_from`'s entry, the groups before it
    keeping the highest), the rest of the turn at `_PAST_GROUPS_PRIORITY`.
    A prologue copies blocks 0 and 1's tokens, loads the wave's W2 operands
    (``w2_sources``, `w2_operands`) once they have landed, appends block 0
    and copies its rows and its first group's base.

    A wait counts the wave's async copies alone, each where the code puts
    it, none behind a flag: the turn's first group's base landed past the
    turn's token copy (`_num_token_copy_issues`); a later group's once the
    group before it has computed and before its stores; every copy of the turn
    before the last group's stores, or, a turn of no group, before the next
    turn's first base (`lds_dma_landed`: gfx9's one vector-memory counter,
    where a store or a load between them only makes a wait longer, loads and
    stores counted down in issue order; gfx1250's async copies' own
    counter). The W2 loads land before the prologue's rows on gfx9, at its
    last wait; on gfx1250 at LLVM's own wait before their first use."""
    ring, first_token, token_sources, operand_sources, epilogue_context, tile = (
        walk_context
    )
    wave_context, block_rows, base_stage = block_context
    token_copies, wave, num_waves, num_tiles, cta_mask, own_bit = wave_context
    w1_source, base_row_sources = operand_sources
    end_token = token_sources[-1]
    row_words = _row_words(tables.markov_rank)
    copy_words = _NUM_TOKEN_ARRAYS * BLOCK_TOKENS
    num_base_copies = _num_base_copies(logits)
    rows_per_wave = BLOCK_TOKENS // num_waves
    copy_shape = (wave % _num_token_copies(), tile // TILES_PER_WORD)
    row_shape = (
        row_words,
        tables.w1_stride * 2,
        num_waves,
        rows_per_wave,
        _row_copy_bytes(tables.markov_rank),
    )
    copy_context = (w1_source, row_shape)
    sink_word = NUM_BLOCK_BUFFERS * BLOCK_TOKENS * row_words
    num_turns = fx.max((end_token - first_token + BLOCK_TOKENS - 1) // BLOCK_TOKENS, 0)

    def append_context(block):
        first_row_slot = (block % NUM_BLOCK_BUFFERS) * BLOCK_TOKENS
        return (
            (block_rows, first_row_slot, row_words, sink_word, end_token, num_tiles),
            (cta_mask, own_bit),
        )

    def copy_group_base(group_start, end):
        _, token_idx = _group_row(
            ring,
            block_rows,
            group_start,
            _group_size(group_start, end),
            lane,
            row_words,
        )
        _copy_base(base_row_sources, token_idx, base_stage)
        close_dma_group()

    _copy_block_tokens(token_sources, token_copies, first_token, copy_shape, lane)
    _copy_block_tokens(
        token_sources,
        token_copies + copy_words,
        first_token + BLOCK_TOKENS,
        copy_shape,
        lane,
    )
    close_dma_group()
    lds_dma_landed(0)
    resident_w2 = w2_operands(
        *w2_sources, lane, tables, tail, range(k_steps(tables.markov_rank))
    )
    intrinsic_ordered_barrier()
    ring_end, num_union_rows = _append_block(
        token_copies, first_token, ring, Int32(0), lane, append_context(Int32(0))
    )
    first_block = (
        block_rows,
        _row_prev_ids(block_rows, row_shape, num_union_rows, wave, lane),
        _row_chunks(num_union_rows, wave, num_waves),
    )
    for chunk_idx in range_constexpr(rows_per_wave // _ROWS_PER_GROUP):
        _copy_row_chunk(first_block, Int32(chunk_idx), copy_context, wave, lane)
    copy_group_base(Int32(0), ring_end)
    lds_dma_landed(num_base_copies)
    lds_reads_returned()
    intrinsic_ordered_barrier()
    group_context = (
        ring,
        block_rows,
        base_stage,
        row_words,
        base_row_sources,
        resident_w2,
        tables,
        logits,
        tail,
        epilogue_context,
    )
    turn = Int32(0)
    group_start = Int32(0)
    while turn < num_turns:
        ready_end = ring_end
        block = turn + 1
        next_rows = block_rows + (block % NUM_BLOCK_BUFFERS) * BLOCK_TOKENS * row_words
        ring_end, num_union_rows = _append_block(
            token_copies + (block % 2) * copy_words,
            first_token + block * BLOCK_TOKENS,
            ring,
            ring_end,
            lane,
            append_context(block),
        )
        num_chunks = _row_chunks(num_union_rows, wave, num_waves)
        next_block = (
            next_rows,
            _row_prev_ids(next_rows, row_shape, num_union_rows, wave, lane),
            num_chunks,
        )
        _copy_block_tokens(
            token_sources,
            token_copies + (turn % 2) * copy_words,
            first_token + (turn + 2) * BLOCK_TOKENS,
            copy_shape,
            lane,
        )
        close_dma_group()
        ends = (ready_end, ring_end)
        chunk = Int32(0)
        num_group_tokens = _group_size(group_start, ready_end)
        if num_group_tokens > 0:
            lds_dma_landed(_num_token_copy_issues())
            lower_priority_from = _lower_priority_from(ready_end)
            _set_group_priority(group_start, lower_priority_from)
            chunk = _copy_row_chunk(next_block, chunk, copy_context, wave, lane)
            group_row = _group_row(
                ring, block_rows, group_start, num_group_tokens, lane, row_words
            )
            values, group_start, num_group_tokens, group_row = _take_group(
                group_context, (group_start, group_row, num_group_tokens), ends, lane
            )
            while num_group_tokens > 0:
                lds_dma_landed(0)
                _store_survivors(values, epilogue_context)
                if group_start >= lower_priority_from:
                    _set_group_priority(group_start, lower_priority_from)
                chunk = _copy_row_chunk(next_block, chunk, copy_context, wave, lane)
                values, group_start, num_group_tokens, group_row = _take_group(
                    group_context,
                    (group_start, group_row, num_group_tokens),
                    ends,
                    lane,
                )
            rocdl.s_setprio(_PAST_GROUPS_PRIORITY)
            while chunk < num_chunks:
                chunk = _copy_row_chunk(next_block, chunk, copy_context, wave, lane)
            lds_dma_landed(0)
            _store_survivors(values, epilogue_context)
        else:
            while chunk < num_chunks:
                chunk = _copy_row_chunk(next_block, chunk, copy_context, wave, lane)
            copy_group_base(group_start, ring_end)
            lds_dma_landed(num_base_copies)
        lds_reads_returned()
        intrinsic_ordered_barrier()
        turn = turn + 1
    # the last base copy landed before the LDS is the next CTA's
    lds_dma_landed(0)


@functools.cache
def build_survivors(
    markov_rank: int,
    int64_prev_ids: bool,
    logits: LogitFormat,
    table_dtype: str,
    num_waves: int,
):
    """The launcher of a `resident` Markov rank ``markov_rank`` and the
    rest of the GEMV parameters of a `markov_logits_and_tile_stats` build
    (its ``build_tile_stats``) but the row layout and the 64-bit bases: contiguous
    rows, the W1 rows' copies at 32-bit offsets off one resource or address
    (`survivors_batch_unsupported`); ``num_waves`` a CTA's waves, a tile each
    (`cta_grid`), walking its tokens on shared rows (`shares_rows`)."""
    assert resident(markov_rank), markov_rank
    assert table_dtype in TABLE_DTYPES.values(), table_dtype
    assert shares_rows(markov_rank, "c", logits, num_waves), (
        markov_rank,
        logits.name,
        num_waves,
    )
    wave_size = wave_of(None)
    threads = wave_size * num_waves
    # a CTA's tiles in one candidate word; a block's rows over the waves, a
    # row's previous id on a lane each, a wave's rows whole chunks
    assert TILES_PER_WORD % num_waves == 0, num_waves
    assert BLOCK_TOKENS % num_waves == 0, num_waves
    assert BLOCK_TOKENS // num_waves <= wave_size, num_waves
    assert BLOCK_TOKENS // num_waves % _ROWS_PER_GROUP == 0, num_waves
    rings_words, copies_words, rows_words, stages_words = _lds_words(
        markov_rank, logits, num_waves
    )

    @fx.struct
    class LdsLayout:
        token_rings: fx.Array[Int32, rings_words, 16]
        token_copies: fx.Array[Int32, copies_words, 16]
        block_rows: fx.Array[Int32, rows_words, 16]
        base_stages: fx.Array[Int32, stages_words, 16]

    name = survivors_symbol(
        markov_rank, int64_prev_ids, logits.name, table_dtype, num_waves
    )

    @flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    def kernel(
        base: Int64,
        base_stride: Int64,
        prev_ids: Int64,
        prev_ids_stride: Int32,
        w1: Int64,
        w2: Int64,
        w2_rows: Int32,
        heads_and_floors: Int64,
        candidate_tiles: Int64,
        max_num_tokens: Int32,
        keys_out: Int64,
        lows_out: Int64,
        survivor_records: Int64,
        num_tokens: Int32,
        vocab_size: Int32,
        vocab_start: Int32,
        num_tiles: Int32,
        groups_per_cta: Int32,
    ):
        tid = fx.thread_idx.x
        lane = tid % wave_size
        wave = uniform_below(tid // wave_size, num_waves)
        tile = uniform(fx.block_idx.x * num_waves + wave)
        lds = fx.SharedAllocator().allocate(LdsLayout).peek()
        # contiguous rows: each stride the Markov rank, a build constant
        tables = tables_of(
            markov_rank, "c", (markov_rank, markov_rank), table_dtype, False
        )
        first_token = uniform(fx.block_idx.y * groups_per_cta) * GROUP_TOKENS
        end_token = fx.min(first_token + groups_per_cta * GROUP_TOKENS, num_tokens)
        tile_first_id = tile * tile_ids()
        token_sources = (
            candidate_tiles,
            max_num_tokens,
            heads_and_floors,
            prev_ids,
            prev_ids_stride,
            int64_prev_ids,
            end_token,
        )
        w1_bytes = tables.table_bytes(w2_rows, tables.w1_stride)
        base_row_sources = (
            fx.Uint32(base_stride * logits.bytes),
            _first_row_quad_addresses(base, tile_first_id, vocab_size, lane, logits),
        )
        operand_sources = (
            rsrc(w1, w1_bytes) if target.has_lds_dma(4) else w1,
            base_row_sources,
        )
        record_buffer = (
            survivor_records,
            max_num_tokens * num_tiles * SURVIVOR_RECORD_WORDS,
        )
        epilogue_context = (
            lane,
            tile,
            tile_first_id,
            tile_first_id + tile_ids() > vocab_size,
            vocab_size,
            (keys_out, lows_out, record_buffer, num_tiles),
        )
        walk_context = (
            lds.token_rings.ptr + wave * (RING_SIZE + 1),
            first_token,
            token_sources,
            operand_sources,
            epilogue_context,
            tile,
        )
        block_context = (
            (
                lds.token_copies.ptr,
                wave,
                num_waves,
                num_tiles,
                *_cta_tile_bits(tile, wave, num_tiles, num_waves),
            ),
            lds.block_rows.ptr,
            lds.base_stages.ptr + wave * _base_stage_words(logits),
        )
        # every wave of the CTA walks its tokens in step, one past the tiles
        # too (no candidates, its W2 rows read 0)
        tail = k_tail_masks(lane, markov_rank)
        w2_sources = (w2, w2_rows, vocab_start + tile_first_id)
        _walk_blocks(
            walk_context, w2_sources, tables, logits, tail, lane, block_context
        )

    @launcher(name)
    def launch(
        base: Int64,
        base_stride: Int64,
        prev_ids: Int64,
        prev_ids_stride: Int32,
        w1: Int64,
        w2: Int64,
        w2_rows: Int32,
        heads_and_floors: Int64,
        candidate_tiles: Int64,
        max_num_tokens: Int32,
        keys_out: Int64,
        lows_out: Int64,
        survivor_records: Int64,
        num_tokens: Int32,
        vocab_size: Int32,
        vocab_start: Int32,
        num_tiles: Int32,
        groups_per_cta: Int32,
        token_ctas: Int32,
        stream: fx.Stream = _CURRENT_STREAM,
    ):
        kernel(
            base,
            base_stride,
            prev_ids,
            prev_ids_stride,
            w1,
            w2,
            w2_rows,
            heads_and_floors,
            candidate_tiles,
            max_num_tokens,
            keys_out,
            lows_out,
            survivor_records,
            num_tokens,
            vocab_size,
            vocab_start,
            num_tiles,
            groups_per_cta,
        ).launch(
            grid=((num_tiles + num_waves - 1) // num_waves, token_ctas, 1),
            block=(threads,),
            stream=stream,
        )

    return launch


def _base_stride_bytes(base_logits: torch.Tensor) -> int:
    return base_logits.stride(0) * base_logits.element_size()


def base_rows_aligned(base_logits: torch.Tensor) -> bool:
    """Whether every row of ``base_logits`` starts 16-byte aligned: the rows
    `markov_survivors` reads a quad at a lane's own address."""
    row_bytes = _base_stride_bytes(base_logits)
    return base_logits.data_ptr() % 16 == 0 and row_bytes % 16 == 0


SURVIVORS_ARCHS = tuple(
    arch
    for arch, sizes in target.GLOBAL_LDS_DMA_BYTES.items()
    if _BASE_COPY_BYTES in sizes
)


def survivors_batch_unsupported(
    num_tokens: int,
    vocab_size: int,
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
    logits_dtype: torch.dtype,
    num_compute_units: int,
) -> str | None:
    """Why the ``survivors`` form's launches cannot take a batch of
    ``num_tokens`` tokens of ``vocab_size`` ids over the tables
    ``markov_w1`` / ``markov_w2``, its base logits ``logits_dtype``, on a GPU
    of ``num_compute_units`` CUs, or None: a Markov rank not `resident`, more
    tiles than a candidate word's a thread
    (`markov_candidate_tiles.MAX_NUM_TILES`), tables past 32-bit offsets
    (`TABLE_OFFSET_BYTES`), or a CTA of the batch's (`cta_grid`) that does
    not walk its tokens on shared rows on the target (`shares_rows`). What
    the batch's shape, tables and target decide, ahead of its base logits'
    rows and its hand-offs (`survivor_buffers_unsupported`)."""
    markov_rank = markov_w2.shape[1]
    layout = row_layout(markov_rank, markov_w1.stride(0), markov_w2.stride(0))
    if not resident(markov_rank, layout):
        return f"Markov rank {markov_rank} ({layout} rows) is not resident"
    num_tiles = tile_count(vocab_size)
    if num_tiles > MAX_NUM_TILES:
        return f"{num_tiles} tiles are more than {MAX_NUM_TILES}"
    if max(span_bytes(markov_w1), span_bytes(markov_w2)) >= TABLE_OFFSET_BYTES:
        return f"the Markov tables span {TABLE_OFFSET_BYTES} bytes or more"
    logits = logit_format(logits_dtype)
    _, num_waves, _ = cta_grid(
        num_tokens, num_tiles, markov_rank, num_compute_units, logits, layout
    )
    if not shares_rows(markov_rank, layout, logits, num_waves):
        return (
            f"a {num_waves}-wave CTA of Markov rank {markov_rank} ({layout} "
            f"rows, {logits.name} logits) does not share rows on {target.arch()}"
        )
    return None


def survivor_buffers_unsupported(
    base_logits: torch.Tensor, hand_offs: tuple
) -> str | None:
    """Require contiguous ids, 16-byte aligned rows at 32-bit byte strides,
    and enough addressable rows in all three hand-offs."""
    num_tokens = base_logits.shape[0]
    if base_logits.stride(1) != 1:
        return "base_logits must have contiguous ids"
    if not base_rows_aligned(base_logits):
        return "base_logits rows are not 16-byte aligned"
    if _base_stride_bytes(base_logits) >= 2**32:
        return "base_logits rows are 2^32 bytes apart or more"
    heads_and_floors, candidate_tiles, survivor_records = hand_offs
    num_rows = (
        heads_and_floors.shape[0],
        candidate_tiles.shape[1],
        survivor_records.shape[0],
    )
    if min(num_rows) < num_tokens:
        return f"the hand-offs hold {num_rows} tokens' rows, fewer than {num_tokens}"
    if survivor_records.numel() * 4 >= 2**31:
        return f"survivor_records {tuple(survivor_records.shape)} is too large"
    return None


def survivors_launcher(
    markov_w2: torch.Tensor,
    prev_id_dtype: torch.dtype,
    logits: LogitFormat,
    num_waves: int,
):
    """Warmup and launch key recomputation by table, id and logit formats,
    Markov rank and CTA width."""
    return build_survivors(
        markov_w2.shape[1],
        prev_id_dtype == torch.int64,
        logits,
        TABLE_DTYPES[markov_w2.dtype],
        num_waves,
    )


def launch_args(
    base_logits: torch.Tensor,
    prev_ids: torch.Tensor,
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
    heads_and_floors: torch.Tensor,
    candidate_tiles: torch.Tensor,
    keys: torch.Tensor,
    lows: torch.Tensor,
    survivor_records: torch.Tensor,
    vocab_start: int = 0,
) -> tuple:
    """`markov_survivors`' launcher and its arguments but the stream: the host
    side alone. ``base_logits`` ``[num_tokens, vocab_size]`` of a
    `markov_tile_gemv.LOGIT_DTYPES` dtype, rows 16-byte aligned
    (`base_rows_aligned`), W1 and W2 of one `TABLE_DTYPES` dtype at a
    `resident` Markov rank; ``heads_and_floors`` ``[max_num_tokens,
    HEAD_AND_FLOOR_WORDS]`` and ``candidate_tiles`` ``[num_tile_words,
    max_num_tokens]`` int32 (`markov_candidate_tiles`'), ``keys`` / ``lows``
    the planes ``[max_num_tokens, plane_ids]`` int16, ``survivor_records``
    ``[max_num_tokens, num_tiles, SURVIVOR_RECORD_WORDS]`` int32: inputs
    accepted by `survivors_batch_unsupported` and `survivor_buffers_unsupported`."""
    num_tokens, vocab_size = base_logits.shape
    markov_rank = markov_w2.shape[1]
    assert markov_w1.stride(1) == 1 and markov_w2.stride(1) == 1
    layout = row_layout(markov_rank, markov_w1.stride(0), markov_w2.stride(0))
    # the build's tables: contiguous rows at 32-bit offsets (`build_survivors`)
    assert layout == "c" and resident(markov_rank), (markov_rank, layout)
    assert max(span_bytes(markov_w1), span_bytes(markov_w2)) < TABLE_OFFSET_BYTES
    assert base_logits.stride(1) == 1 and base_rows_aligned(base_logits)
    assert _base_stride_bytes(base_logits) < 2**32, "base_logits row stride"
    num_tiles = tile_count(vocab_size)
    assert num_tiles <= MAX_NUM_TILES, "candidate tile count"
    max_num_tokens = heads_and_floors.shape[0]
    assert num_tokens <= max_num_tokens, (num_tokens, max_num_tokens)
    assert heads_and_floors.shape == (max_num_tokens, HEAD_AND_FLOOR_WORDS)
    assert candidate_tiles.shape == (num_tile_words(num_tiles), max_num_tokens)
    assert survivor_records.shape == (
        max_num_tokens,
        num_tiles,
        SURVIVOR_RECORD_WORDS,
    )
    # the records' one resource, at 32-bit offsets
    assert survivor_records.numel() * 4 < 2**31, survivor_records.shape
    for tensor in (heads_and_floors, candidate_tiles, survivor_records):
        assert tensor.dtype == torch.int32 and tensor.is_contiguous()
    for plane in (keys, lows):
        assert plane.dtype == torch.int16 and plane.is_contiguous()
        assert plane.shape == (max_num_tokens, plane_ids(vocab_size)), plane.shape
    logits = logit_format(base_logits.dtype)
    groups_per_cta, num_waves, token_ctas = cta_grid(
        num_tokens,
        num_tiles,
        markov_rank,
        compute_units(base_logits.device.index),
        logits,
        layout,
    )
    return (
        survivors_launcher(markov_w2, prev_ids.dtype, logits, num_waves),
        base_logits.data_ptr(),
        base_logits.stride(0),
        prev_ids.data_ptr(),
        prev_ids.stride(0),
        markov_w1.data_ptr(),
        markov_w2.data_ptr(),
        markov_w2.shape[0],
        heads_and_floors.data_ptr(),
        candidate_tiles.data_ptr(),
        max_num_tokens,
        keys.data_ptr(),
        lows.data_ptr(),
        survivor_records.data_ptr(),
        num_tokens,
        vocab_size,
        vocab_start,
        num_tiles,
        groups_per_cta,
        token_ctas,
    )
