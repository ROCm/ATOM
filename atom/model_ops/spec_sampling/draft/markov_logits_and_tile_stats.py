# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The sampled DSpark draft's first launch (`dspark_markov_sample`), a FlyDSL
kernel: the Markov logits ``l = base + W1[prev] @ W2^T`` of every token, each
written as the two 16-bit halves of its fp32 bits, and each (token, tile)'s
softmax statistics, for the selection and sampling
(`q_select_and_sample`).

A wave a `tile_ids`-id tile (its width: 64 ids, four 16-row MFMA tiles, on a
wave64; 32, two WMMA tiles, on a wave32 -- `ops.mma_bf16`): the tile's W2
rows stream once into the matrix operands and stay in registers while the
CTA walks its tokens, `GROUP_TOKENS` a group, a group's MFMAs under the
previous group's epilogue (`_is_pipelined`); two waves a SIMD where the W2
operands fit (`max_cta_waves`) -- a narrower CTA where the tiles are too few
to fill the CUs or a CTA's LDS does not hold the widest (`cta_grid`), or
where a narrower one's busiest CU moves fewer bytes, by the CTAs a CU holds
(`balanced_cta_grid`). A lane holds `LANE_IDS` ids of a token on either wave, and so
the W2 rows' registers ``markov_rank / 2`` VGPRs. A group's ``W1[prev]`` rows
(the MFMAs' B operand, every wave's), its base logits (the MFMAs'
accumulators' first value; raw DMA for in-bounds copies in gfx1250 planes
builds with that route enabled, or a buffer resource for each token's CTA
tiles, the tokens shared out over the
waves as the W1 rows are: the first two groups' over every wave, a later
group's over the older wave of each SIMD, the younger's GEMV beside its
copies, `_num_copy_waves`) and its tokens' temperatures (the epilogue's
exp2 scale, `sampling_request.exp2_scale`; one copy, the last wave's) land
in LDS by async copies one group ahead, into the other of two buffers, as do
the W1 rows' previous ids two groups ahead (the first group's by scalar
loads). The kernel's arguments are
read at its entry, one table (`KERNEL_ARGS`, `kernargs.stage_args`), so one
scalar wait goes ahead of the first group's copies: its tokens' base logits
and temperatures, the next group's ids, its own ids' scalar loads, the W2
stream's head (`_w2_head_steps`) in flight while they land, its W1 rows, then
the rest of the stream; its MFMAs wait for the copies and follow the rest as
it lands.

That is a `resident` Markov rank's GEMV (`markov_tile_gemv.resident_gemv`,
its B quads off the LDS rows). Any other Markov rank (past
`markov_tile_gemv.RESIDENT_MARKOV_RANK`, or odd) streams a group's K
instead: both operands from memory, pass by pass (`_gemv_streamed`), the
copies carrying the base and temperatures alone. A Markov rank short of a
whole K step masks the last step's columns past it on both operands
(`k_tail_masks`).

A build is a dtype each of the base logits (bf16, fp16 or fp32,
`LOGIT_DTYPES`) and of the tables (bf16 or fp16, `TABLE_DTYPES`): the MFMAs
of the tables' dtype, the base widened to fp32 exactly, so l is fp32 in every
build and everything past the GEMV reads it alike. Tables of
`TABLE_OFFSET_BYTES` or more are read from 64-bit bases
(``tables_int64_base``). A W1 copy uses its row address directly where raw
DMA is enabled and the row is whole and contiguous, or through its own
resource otherwise. A tile's W2 rows use their own resource, and a streamed
group's ``W1[prev]`` quads use per-lane global loads (`b_quad`). The lanes' ids
and K columns are `markov_tile_gemv`'s.

Per (token, id), each ``[num_tokens, plane_ids]`` int16 (`plane_ids` the
tiles' ids, a multiple of `tile_ids`), where a build stores them
(``has_planes``; one without stores no run maxima either):

- ``keys``: the top 16 bits of the monotone u32 order key of l (the bf16 key
  the selection ranks by); NaN, -inf and ids past the vocabulary are
  -inf's, `MASKED_KEY`, below every live key;
- ``lows``: the low 16 bits of l's fp32 bits, so a key and its low half are l.

Per (token, run of `RUN_IDS` ids), ``run_max_keys`` ``[num_tokens, plane_ids /
RUN_IDS]`` int16, where the sampling reads them (a build's
``has_run_maxima``): the largest key of the run (a lane's run of 8 ids), so
a sampling CTA that holds a whole token picks its candidates from the runs
and reads only theirs of the key plane (`q_select_and_sample`). A lane holds two runs of a token; it and its
lane group's neighbour swap one, so each stores the run maxima of two
adjacent runs, a word, and a token's lane groups store its tile's run
maxima as one contiguous row (16 bytes on a wave64).

Per (token, tile), ``stats`` ``[num_tokens, num_tiles, 4]``: the largest
logit, ``sum exp2((l - max) log2(e) / T)`` over the tile, the lowest global id
at the largest logit, and 0. Every value is the token's own: it does not
depend on the other tokens or on how many there are.

This file keeps the streamed GEMV, its pipeline and both epilogues together
because they share register and LDS lifetimes. The survivors launch reuses
the tile layout, grid and copy helpers.
"""

import functools
import operator
from typing import NamedTuple

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
import triton
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import Float32, Int32, Int64, T

from atom.model_ops.spec_sampling.draft.kernel_symbols import (
    ROW_LAYOUTS,
    logits_and_tile_stats_symbol,
)
from atom.model_ops.spec_sampling.draft.markov_tile_gemv import (
    K_STEP,
    LANE_IDS,
    NEG_INF,
    TABLE_DTYPES,
    TABLE_OFFSET_BYTES,
    Tables,
    a_quads,
    b_quad,
    k_steps,
    k_tail_masks,
    lane_k_step_words,
    lane_logits_and_rare,
    lane_plane_words,
    masked,
    matrix_tiles_per_wave,
    max_of_lane_values,
    mma_of,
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
    w2_tile,
    widened,
)
from atom.model_ops.spec_sampling.sampling_request import exp2_scale
from atom.model_ops.spec_sampling.verify.layout import (
    LogitFormat,
    logit_format,
)
from atom.model_ops.spec_sampling.verify.logits import shard_resource
from atom.mono.device import target
from atom.mono.device.halves import hi_u, lo_u, umax2
from atom.mono.device.kernargs import arg_fields, stage_args
from atom.mono.device.ops import (
    byte_perm,
    close_dma_group,
    hw_exp2,
    intrinsic_ordered_barrier,
    launcher,
    lds_bytes,
    lds_dma,
    lds_dma_landed,
    lds_reads_returned,
    lds_struct,
    mma_layout,
    permlane_swap,
    pin_s,
    readlane,
    rsrc,
    store_kept,
    traced,
    uniform,
    uniform_below,
    vector_memory_landed,
    wave_of,
    xred,
)
from atom.mono.device.pointers import global_lds_dma, ld128, scalar_load, st128
from atom.mono.runtime.abi import kernarg_fields, python_signature
from atom.mono.runtime.code_objects import compute_units, launcher_ctas_per_cu

#: MFMA K steps (`K_STEP` columns each) a streamed pass: past
#: `markov_tile_gemv.RESIDENT_MARKOV_RANK` a group's K streams, both operands
#: from memory, the next pass's loads ahead of this one's MFMAs
#: (`_gemv_streamed`).
PASS_STEPS = 4
#: Consecutive ids a run: a lane's run, its largest key one entry of
#: ``run_max_keys``.
RUN_IDS = 8
#: Tokens a group (an MFMA tile's columns).
GROUP_TOKENS = 16
#: A CU's SIMDs: a CTA's waves are dispatched to them in turn, so waves ``w``
#: and ``w + SIMDS_PER_CU`` share a SIMD, the older (``w``) issuing first.
SIMDS_PER_CU = 4
#: Words a (token, tile)'s statistics.
STAT_WORDS = 4
#: Words past a CTA's tiles of a token in LDS: a token's slot is 32 words
#: past a multiple of 64 banks, as one 16-bit tile's slot is, so the waves'
#: token reads (`_accumulators`) meet the banks alike.
BASE_TOKEN_SKEW = 32
#: The key of -inf: NaN, -inf and ids past the vocabulary. Every live key is
#: above it.
MASKED_KEY = 0x007F
#: Vector-memory stores a group's epilogue issues a wave with planes (two key
#: quads, two low quads, the statistics), one more with the run maxima' word;
#: without planes the statistics' alone (`_epilogue_stores`): the stores the
#: wait for the next group's inputs leaves in flight.
EPILOGUE_VMEM_STORES = 5
#: The kernel's arguments its entry reads (`kernargs.stage_args`): every one
#: a build reads, so a single scalar wait goes ahead of the first group's
#: copies; the planes (``keys_out``, ``lows_out``) a build with planes alone,
#: the last, ``run_max_keys``, a build with run maxima alone (`_entry_args`).
KERNEL_ARGS = (
    "base",
    "base_stride",
    "prev_ids",
    "prev_ids_stride",
    "w1",
    "w2",
    "w2_rows",
    "temperatures",
    "keys_out",
    "lows_out",
    "stats",
    "num_tokens",
    "vocab_size",
    "vocab_start",
    "num_tiles",
    "groups_per_cta",
    "w1_stride",
    "w2_stride",
    "run_max_keys",
)
_CURRENT_STREAM = fx.Stream(None)


@functools.cache
def _use_async_copy(has_planes: bool) -> bool:
    """Raw DMA is available for gfx1250 plane builds with the async route."""
    return has_planes and target.arch() == "gfx1250"


#: Words past a staged plane row (a token's CTA ids of one plane) in LDS: a
#: lane group's quad stores of 16 tokens' rows meet the banks apart.
STAGE_ROW_SKEW = 4


def _is_staged(markov_rank: int, num_waves: int, use_async_copy: bool) -> bool:
    """Whether a build's planes stage through LDS (`_stage_words`): its
    epilogue's key and low quads land in a group's rows of the CTA's ids,
    a token a row, and the CTA stores each row whole a trip later
    (`flush`) -- in place of each wave's 32-byte pieces of 16 rows, partial
    lines the memory merges slowly. A pipelined build (its trips' barrier
    publishes the rows) on a target with async copies."""
    return use_async_copy and _is_pipelined(markov_rank, num_waves)


def _stage_row_words(num_waves: int) -> int:
    """A staged plane row: the CTA's ids of a token, 16 bits each, then
    `STAGE_ROW_SKEW`."""
    return num_waves * tile_ids() // 2 + STAGE_ROW_SKEW


def _stage_stat_row_words(num_waves: int) -> int:
    """A staged statistics row: a token's statistics of the CTA's tiles, then
    `STAGE_ROW_SKEW`."""
    return num_waves * STAT_WORDS + STAGE_ROW_SKEW


def _stage_row(token_in_group):
    """Keep inactive lanes' LDS accesses inside the stage's token rows."""
    return fx.min(token_in_group, GROUP_TOKENS - 1)


def _stage_plane_word(num_waves: int, plane_index, row, word_in_row):
    """The word offset of a plane entry in an in-range stage row."""
    return (plane_index * GROUP_TOKENS + row) * _stage_row_words(
        num_waves
    ) + word_in_row


def _stage_stat_word(num_waves: int, row, cta_tile):
    """The word offset of a tile's statistics in an in-range stage row."""
    return (
        2 * GROUP_TOKENS * _stage_row_words(num_waves)
        + row * _stage_stat_row_words(num_waves)
        + cta_tile * STAT_WORDS
    )


def _stage_words(num_waves: int) -> int:
    """A group's stage: its keys, then lows, then statistics, `GROUP_TOKENS`
    rows each."""
    return GROUP_TOKENS * (
        2 * _stage_row_words(num_waves) + _stage_stat_row_words(num_waves)
    )


def max_cta_waves(markov_rank: int) -> int:
    """The most waves a CTA: two a SIMD where a wave's W2 operands fit
    beside the rest in half the register file, else one (fewer where its
    tiles leave CUs idle or a CTA's LDS does not hold it, `cta_grid`, or
    where fewer balance the busiest CU's bytes, `balanced_cta_grid`)."""
    return 8 if markov_rank <= 256 else 4


def _is_pipelined(markov_rank: int, num_waves: int) -> bool:
    """Whether a build of ``num_waves`` waves a CTA runs its groups as a
    pipeline: the widest (`max_cta_waves`), the only width whose CTAs can
    hold more than one group -- `cta_grid` and `balanced_cta_grid` take a
    narrower one where every group has a token CTA of its own, so it has no
    next group to overlap, or
    where a CTA's LDS does not hold the widest (`_fitting_wave_counts`),
    whose groups then run one after another. A wave holding a SIMD alone has no other wave's work to hide its
    own; two a SIMD (Markov rank 256) little, as the trip's barrier starts
    both on the same group at once, the older wave's copies their only
    offset (`_num_copy_waves`).
    It then reads a resident group's ``W1[prev]`` operands ahead of its
    MFMAs, and issues the next group's MFMAs before this group's epilogue, so
    the two run together; each accumulator's MFMAs in their order, every bit
    as without."""
    return num_waves == max_cta_waves(markov_rank)


def _entry_args(has_planes: bool, has_run_maxima: bool) -> tuple[str, ...]:
    """The `KERNEL_ARGS` a build's entry reads: the planes only with planes,
    ``run_max_keys`` only with run maxima."""
    unread = () if has_planes else ("keys_out", "lows_out")
    return tuple(
        field
        for field in KERNEL_ARGS[: len(KERNEL_ARGS) - 1 + has_run_maxima]
        if field not in unread
    )


def _epilogue_stores(has_planes: bool, has_run_maxima: bool) -> int:
    """The vector-memory stores a group's `_epilogue` issues a wave:
    `EPILOGUE_VMEM_STORES`, one more with run maxima; without planes the
    statistics' alone."""
    if not has_planes:
        return 1
    return EPILOGUE_VMEM_STORES + int(has_run_maxima)


def _w1_copies(markov_rank: int) -> int:
    """A resident ``W1[prev]`` row's copies into LDS, a wave a copy, a word
    a lane (twice the wave's columns): the last may run past the row (into
    the next, or past the table, read as 0); those columns are past the
    Markov rank, masked (`k_tail_masks`)."""
    return triton.cdiv(markov_rank, 2 * wave_of(None))


def _embedding_row_lds_words(markov_rank: int) -> int:
    """An embedding row's words in LDS: its copies' columns, padded off the
    banks."""
    return (2 * wave_of(None) * _w1_copies(markov_rank) + 8) // 2


def _w1_rows(markov_rank: int, layout: str, num_waves: int) -> int:
    """``W1[prev]`` rows each of ``num_waves`` waves copies into LDS a group,
    the group's shared out over them: none where the group's K streams
    (`_gemv_streamed`)."""
    return GROUP_TOKENS // num_waves if resident(markov_rank, layout) else 0


def _num_copy_waves(num_waves: int) -> int:
    """The waves a later group's copies are shared out over (`copy_next`):
    the older wave of each SIMD, its own share and its SIMD's younger
    wave's, so past the barrier the younger wave's GEMV runs beside the
    older's copies, not two copy streams on one SIMD at once, the younger's
    issued in the older's gaps; every wave where each holds a SIMD alone.
    The copies ahead of the first trip (the first group's and the next's),
    with no GEMV to run beside, every wave's."""
    return min(num_waves, SIMDS_PER_CU)


def _group_token(group, num_tokens, *offsets):
    """Group ``group``'s token ``offsets`` into it, each added to the
    group's first in turn, clamped into the batch."""
    token_idx = GROUP_TOKENS * group
    for offset in offsets:
        token_idx = token_idx + offset
    return fx.min(token_idx, num_tokens - 1)


def _copy_prev_ids(
    sources,
    group,
    destination,
    lane,
    wave,
    num_copy_waves: int,
    tables: Tables,
    use_async_copy: bool,
):
    """The previous ids of this wave's tokens of group ``group``, its share
    of them over ``num_copy_waves`` waves (`_num_copy_waves`), into its LDS
    slot ``destination`` by one async copy, a token a lane: lane ``t`` token
    ``16 group + num_copy_waves t + wave`` (clamped into the batch; lanes
    past the wave's tokens repeat them). A W1 row's copy reads its id off
    lane ``j`` of the slot (`_copy_w1`); the first group's ids are scalar
    loads (`_first_prev_ids`). Through LDS, as the other inputs: an id in a
    scalar register a token holds a register a token across the group, and
    one in a vector register carried to the next group waits for every load
    in flight. No copy where the group's K streams (`_w1_rows`)."""
    prev_ids, prev_ids_stride, int64_prev_ids, num_tokens = sources
    tokens_per_wave = _w1_rows(tables.markov_rank, tables.layout, num_copy_waves)
    if const_expr(tokens_per_wave > 0):
        token_idx = _group_token(
            group, num_tokens, num_copy_waves * (lane % tokens_per_wave), wave
        )
        byte = prev_id_words(token_idx, prev_ids_stride, int64_prev_ids) * 4
        if const_expr(use_async_copy):
            global_lds_dma(prev_ids + fx.Uint32(byte).to(Int64), destination, 4)
        else:
            lds_dma(rsrc(prev_ids), byte, destination, 4)


def _first_prev_ids(sources, group, wave, num_waves: int, tables: Tables) -> list:
    """The previous ids of this wave's tokens of group ``group``, a scalar
    load a token, every one issued here and none read (`_lane_ids`): the
    first group's, counted by lgkmcnt, so its copies follow them without a
    vector load of their own ahead of them in vmcnt's order."""
    prev_ids, prev_ids_stride, int64_prev_ids, num_tokens = sources
    ids = []
    for j in range_constexpr(_w1_rows(tables.markov_rank, tables.layout, num_waves)):
        token_idx = _group_token(group, num_tokens, num_waves * j, wave)
        # Packed and ordinary views both use an unsigned byte displacement.
        byte = prev_id_words(token_idx, prev_ids_stride, int64_prev_ids) * 4
        ids.append(scalar_load(prev_ids + fx.Uint32(byte).to(Int64), Int32))
    # the scheduler moves nothing across: one scalar wait for all, where
    # they are read
    rocdl.sched_barrier(0)
    return ids


def _lane_ids(ids, lane):
    """`_first_prev_ids`' ids as `_copy_prev_ids` lands them, a token a
    lane."""
    lane_prev_ids = Int32(0)
    for j, prev_id in enumerate(ids):
        lane_prev_ids = (lane == j).select(prev_id, lane_prev_ids)
    return lane_prev_ids


@traced
def _copy_w1(
    w1,
    w1_rows,
    lane_prev_ids,
    embedding_buffer,
    tables: Tables,
    lane,
    wave,
    num_copy_waves: int,
    is_unrolled: bool,
    use_async_copy: bool,
):
    """This wave's ``W1[prev]`` rows of a group, its share of them over
    ``num_copy_waves`` waves (``lane_prev_ids`` their ids, a token a lane,
    `_copy_prev_ids`), into the LDS rows ``embedding_buffer`` by async
    copies (`_w1_copies`), a word a lane, row by row: unrolled where
    ``is_unrolled`` (copies a later trip reads), else a runtime loop (copies
    the barrier right behind them waits for). Each row's id comes from its
    lane. Whole contiguous rows use raw DMA when enabled on gfx1250. The
    buffer path uses the row id for its offset, with table bounds for
    ragged or strided rows and a per-row resource for 64-bit bases."""
    whole = (
        tables.layout == "c"
        and 2 * wave_of(None) * _w1_copies(tables.markov_rank) == tables.markov_rank
    )
    has_async_rows = use_async_copy and whole
    w1_rsrc = None
    if const_expr(not tables.tables_int64_base and not has_async_rows):
        w1_rsrc = (
            rsrc(w1)
            if whole
            else rsrc(w1, tables.table_bytes(w1_rows, tables.w1_stride))
        )
    copy_sources = (w1, w1_rsrc, lane_prev_ids, embedding_buffer, has_async_rows)
    rows_per_wave = _w1_rows(tables.markov_rank, tables.layout, num_copy_waves)
    if const_expr(is_unrolled):
        # copies the next trip reads: nothing waits right behind them
        for j in range_constexpr(rows_per_wave):
            _copy_wave_w1_row(copy_sources, j, tables, lane, wave, num_copy_waves)
    else:
        # the barrier right behind them waits for them: unrolled, the wave's
        # wait to issue its loads falls between two rows' copies, so the
        # later row lands late; in a runtime loop it falls on the loads past
        # the rows
        for j in range(Int32(0), Int32(rows_per_wave), 1, unroll=1):
            _copy_wave_w1_row(copy_sources, j, tables, lane, wave, num_copy_waves)


def _copy_wave_w1_row(copy_sources, j, tables: Tables, lane, wave, num_copy_waves: int):
    """`_copy_w1`'s row ``j`` of this wave (slot ``num_copy_waves j +
    wave``), its id lane ``j`` of ``lane_prev_ids``. Copy directly from the
    row address when raw DMA is enabled, or use `copy_w1_row` with the
    table's resource or a per-row resource for 64-bit bases."""
    w1, w1_rsrc, lane_prev_ids, embedding_buffer, has_async_rows = copy_sources
    copies = _w1_copies(tables.markov_rank)
    lane_byte_offset = lane * 4
    prev_id = readlane(lane_prev_ids, j)
    embedding_slot = embedding_buffer + (
        num_copy_waves * j + wave
    ) * _embedding_row_lds_words(tables.markov_rank)
    if const_expr(has_async_rows):
        row_address = w1 + Int64(prev_id) * Int64(tables.w1_stride) * 2
        lane_address = row_address + Int64(lane_byte_offset)
        for copy_idx in range_constexpr(copies):
            global_lds_dma(
                lane_address, embedding_slot, 4, offset=4 * wave_of(None) * copy_idx
            )
    elif const_expr(tables.tables_int64_base):
        w1_row_start = w1 + Int64(prev_id) * Int64(tables.w1_stride) * 2
        w1_row_rsrc = rsrc(w1_row_start, tables.table_bytes(1, tables.w1_stride))
        copy_w1_row(w1_row_rsrc, 0, embedding_slot, lane_byte_offset, copies)
    else:
        row_base = prev_id * (tables.w1_stride * 2)
        copy_w1_row(w1_rsrc, row_base, embedding_slot, lane_byte_offset, copies)


def copy_w1_row(w1_rsrc, row_base, lds_row, lane_byte, num_copies: int):
    """A ``W1[prev]`` row into the LDS row ``lds_row`` by ``num_copies``
    async copies (`_w1_copies`) through ``w1_rsrc`` (the buffer LDS DMA), a
    word a lane at its byte ``lane_byte``, the row ``row_base`` bytes into
    the resource: the copies' scalar offset."""
    copy_bytes = 4 * wave_of(None)
    for copy_idx in range_constexpr(num_copies):
        lds_dma(
            w1_rsrc,
            lane_byte,
            lds_row,
            4,
            offset=copy_bytes * copy_idx,
            base=row_base,
        )


def _base_tile_words(logits: LogitFormat) -> int:
    """A tile's base logits of one token in LDS: `tile_ids` of them."""
    return tile_ids() * logits.bytes // 4


def _base_token_words(num_waves: int, logits: LogitFormat) -> int:
    """A token's slot in a base-logit buffer: the CTA's ``num_waves`` tiles,
    then `BASE_TOKEN_SKEW`."""
    return num_waves * _base_tile_words(logits) + BASE_TOKEN_SKEW


#: The bytes a lane's async copy moves at most (a dword quad); a piece it
#: does not divide uses dword copies in this kernel.
_DMA_PIECE = 16


@traced
def _copy_token_base_logits(
    sources,
    group,
    group_base_address,
    base_buffer,
    slot,
    lane,
    num_waves: int,
    logits: LogitFormat,
    use_async_copy: bool,
):
    """`_copy_base_logits`' token ``slot`` of group ``group``: its base
    logits of the CTA's ``num_waves`` tiles into its slot of
    ``base_buffer``, from ``group_base_address`` (the group's first token's
    at the CTA's first id) ``slot`` strides on, a 64-bit product."""
    _, base_stride_bytes, _, num_tokens, cta_first_id, vocab_size = sources
    wave_size = wave_of(None)
    piece = num_waves * tile_ids() * logits.bytes // wave_size
    lane_copy_bytes = _DMA_PIECE if piece % _DMA_PIECE == 0 else 4
    token_idx = GROUP_TOKENS * group + slot
    address = group_base_address + Int64(slot) * Int64(base_stride_bytes)
    destination_slot = base_buffer + slot * _base_token_words(num_waves, logits)
    num_copies = max(piece // lane_copy_bytes, 1)
    copy_bytes = wave_size * lane_copy_bytes

    def copy_from_buffer():
        base_rsrc = shard_resource(
            address,
            (token_idx < num_tokens).select(vocab_size - cta_first_id, 0),
            logits,
        )
        for piece_idx in range_constexpr(num_copies):
            lds_dma(
                base_rsrc,
                lane * lane_copy_bytes,
                destination_slot,
                lane_copy_bytes,
                offset=copy_bytes * piece_idx,
            )

    if const_expr(use_async_copy):
        # Every lane must stay in bounds. The buffer path also zero-fills
        # a partial vocabulary tile or a token past the end of the batch.
        last_id = cta_first_id + num_copies * copy_bytes // logits.bytes
        if (token_idx < num_tokens) & (last_id <= vocab_size):
            lane_address = address + Int64(lane * lane_copy_bytes)
            for piece_idx in range_constexpr(num_copies):
                global_lds_dma(
                    lane_address,
                    destination_slot,
                    lane_copy_bytes,
                    offset=copy_bytes * piece_idx,
                )
        else:
            copy_from_buffer()
    else:
        copy_from_buffer()


def _copy_base_logits(
    sources,
    group,
    base_buffer,
    lane,
    wave,
    num_waves: int,
    num_copy_waves: int,
    logits: LogitFormat,
    use_async_copy: bool,
):
    """Group ``group``'s base logits into the LDS buffer ``base_buffer`` by
    async copies: each of this wave's tokens of the group, its share of them
    over ``num_copy_waves`` waves (``16 group + num_copy_waves j + wave``),
    a copy of the CTA's ``num_waves`` tiles of it, every lane a piece (in
    copies of `_DMA_PIECE` bytes a lane, or of a dword where the piece is 8
    bytes). On gfx1250, a wholly in-bounds copy can use raw DMA. The buffer
    path uses the token's own resource from the CTA's first id
    (`logits.shard_resource`) and zero-fills tails. Every wave reads the
    result. The group's first token's address is one 64-bit product a
    group, a token's another past it, of the row stride in bytes, a 32-bit
    argument (`launch_args` holds it under 2^31). Tokens past the batch read
    0, ids past the vocabulary 0. Through LDS, not registers: a register
    carried to the next group is copied at the loop's end, and the copy waits
    for every load in flight."""
    base, base_stride_bytes, _, _, cta_first_id, _ = sources
    group_base_address = (
        base
        + Int64(cta_first_id * logits.bytes)
        + Int64(GROUP_TOKENS * group) * Int64(base_stride_bytes)
    )
    for j in range_constexpr(GROUP_TOKENS // num_copy_waves):
        _copy_token_base_logits(
            sources,
            group,
            group_base_address,
            base_buffer,
            num_copy_waves * j + wave,
            lane,
            num_waves,
            logits,
            use_async_copy,
        )


def _copy_temperatures(sources, group, temperature_buffer, lane, use_async_copy: bool):
    """Group ``group``'s temperatures into the LDS buffer
    ``temperature_buffer`` by one async copy, a token a lane (past the
    batch the last token's): one copy a group, every wave reading it."""
    _, _, temperatures, num_tokens, _, _ = sources
    temperature_token_idx = _group_token(group, num_tokens, lane)
    if const_expr(use_async_copy):
        global_lds_dma(
            temperatures + Int64(temperature_token_idx) * 4, temperature_buffer, 4
        )
    else:
        lds_dma(rsrc(temperatures), temperature_token_idx * 4, temperature_buffer, 4)


def _w2_loads_past_copies(markov_rank: int, layout: str) -> int:
    """`w2_operands`' loads a lane issued behind the first group's copies
    (past `_w2_head_steps`): a 16-byte load a matrix tile's quad a K step
    where the W2 rows are resident (4 a step on either wave), none where
    they stream."""
    per_step = matrix_tiles_per_wave() * lane_k_step_words() // 4
    steps = k_steps(markov_rank) - _w2_head_steps(markov_rank)
    return per_step * steps if resident(markov_rank, layout) else 0


def _w2_head_steps(markov_rank: int) -> int:
    """The K steps of the W2 stream issued ahead of the first group's W1
    copies, in flight while the copies' scalar-loaded ids land
    (`_first_prev_ids`): the first half. The prologue's vector-memory wait
    leaves the later W2 loads in flight. Raw DMA, where enabled, has its
    own wait before the barrier."""
    return k_steps(markov_rank) // 2


def _accumulators(
    base_buffer, token_in_group, lane, num_waves: int, logits: LogitFormat
):
    """Every matrix tile's initial C values: the lane's base logits of its
    elements (`tile_elements`) from the wave's tile ``base_buffer`` of
    the LDS tokens, widened to fp32: an fp32 token's C values of a tile are
    contiguous ids, loaded whole; a 16-bit token's a quad of each of the
    lane's two runs (`widened`)."""
    token_slot = base_buffer + token_in_group * _base_token_words(num_waves, logits)
    run = tile_ids() // 2
    if const_expr(logits.bytes == 4):
        float_vector_type = fx.Vector.make_type(mma_layout().c_rows, fx.Float32)
        lane_address = token_slot + 8 * (lane // 16)
        first_elements = [
            tile_elements(matrix_tile)[0]
            for matrix_tile in range(matrix_tiles_per_wave())
        ]
        return [
            fx.Vector(
                fx.ptr_load(
                    lane_address + (element % 8 + run * (element // 8)),
                    result_type=float_vector_type,
                )
            )
            for element in first_elements
        ]
    int_quad_type = fx.Vector.make_type(4, fx.Int32)
    lane_address = token_slot + 4 * (lane // 16)
    quads = [
        fx.Vector(fx.ptr_load(lane_address + run // 2 * j, result_type=int_quad_type))
        for j in range(2)
    ]
    return widened(quads, logits)


def _lane_prev_id(
    prev_ids,
    prev_ids_stride,
    int64_prev_ids: bool,
    num_tokens,
    group,
    token_in_group,
):
    """The previous id of token ``16 group + token_in_group`` (clamped into
    the batch), a lane's load: a streamed group's B operand row
    (`_gemv_streamed`)."""
    token_idx = _group_token(group, num_tokens, token_in_group)
    return fx.Int32(
        bo.buffer_load(
            rsrc(prev_ids),
            prev_id_words(token_idx, prev_ids_stride, int64_prev_ids),
            vec_width=1,
            dtype=T.i32,
        )
    )


def _pass_operands(
    operand_sources, lane, tables: Tables, first_k_step, num_steps: int, tail
):
    """K steps ``first_k_step`` .. + ``num_steps`` - 1 of a streamed group,
    flat: a step's A operands (`a_quads`), then its B operand (`b_quad`),
    ``W1[prev]`` of the lane's token at the same columns; the last step's
    ``tail`` masks applied."""
    w2_rsrc, w1, first_w2_row, prev_id = operand_sources
    column = mma_layout().k_lane * (lane // 16)
    operands = []
    for i in range_constexpr(num_steps):
        masks = tail if i == num_steps - 1 else None
        operands += a_quads(
            w2_rsrc, first_w2_row, lane, tables, first_k_step + i, masks
        )
        step_columns = (K_STEP * (first_k_step + i), column)
        operands.append(
            masked(b_quad(w1, prev_id, step_columns, tables, masks is not None), masks)
        )
    return operands


def _step_operands() -> int:
    """`_pass_operands`' operands a K step: the matrix tiles' A, then B."""
    return matrix_tiles_per_wave() + 1


def _pass_products(operands, accumulators, tables: Tables):
    """The matrix products of `_pass_operands`' steps ``operands`` into
    ``accumulators``."""
    operand_type, mma = mma_of(tables)
    accumulators = list(accumulators)
    num_matrix_tiles, operands_per_step = matrix_tiles_per_wave(), _step_operands()
    for i in range_constexpr(len(operands) // operands_per_step):
        b_operand = fx.Vector(
            operands[operands_per_step * i + num_matrix_tiles]
        ).bitcast(operand_type)
        for matrix_tile in range_constexpr(num_matrix_tiles):
            a_operand = fx.Vector(
                operands[operands_per_step * i + matrix_tile]
            ).bitcast(operand_type)
            accumulators[matrix_tile] = mma(
                a_operand, b_operand, accumulators[matrix_tile]
            )
    return accumulators


def _gemv_streamed(operand_sources, accumulators, lane, tables: Tables, tail):
    """The group's GEMV where the tables are not `resident`: its K from memory
    (`_pass_operands`), every step's loads at once where they are at most
    two passes, else pass by pass (`_gemv_passes`)."""
    steps = k_steps(tables.markov_rank)
    if steps <= 2 * PASS_STEPS:
        operands = _pass_operands(operand_sources, lane, tables, 0, steps, tail)
        return _pass_products(operands, accumulators, tables)
    return _gemv_passes(operand_sources, accumulators, lane, tables, tail)


@traced
def _gemv_passes(operand_sources, accumulators, lane, tables: Tables, tail):
    """A streamed group's K in passes of `PASS_STEPS` steps, the next pass's
    loads issued ahead of this one's MFMAs; the last pass the remaining
    steps, ``tail`` masked."""
    steps = k_steps(tables.markov_rank)
    # (names bound out here must not be rebound in the loop body, or the
    # rewriter carries them as loop state)
    full_passes = (steps - 1) // PASS_STEPS
    operands_per_pass = _step_operands() * PASS_STEPS
    num_matrix_tiles = matrix_tiles_per_wave()
    init = _pass_operands(operand_sources, lane, tables, 0, PASS_STEPS, None) + list(
        accumulators
    )
    for pass_idx, state in range(0, fx.Int64(full_passes - 1), 1, init=init):
        next_k_step = (fx.Int32(pass_idx) + 1) * PASS_STEPS
        ahead = _pass_operands(
            operand_sources, lane, tables, next_k_step, PASS_STEPS, None
        )
        done = _pass_products(
            [state[i] for i in range(operands_per_pass)],
            [
                state[operands_per_pass + matrix_tile]
                for matrix_tile in range(num_matrix_tiles)
            ],
            tables,
        )
        carried = yield ahead + done
    rest = _pass_operands(
        operand_sources,
        lane,
        tables,
        full_passes * PASS_STEPS,
        steps - full_passes * PASS_STEPS,
        tail,
    )
    out = _pass_products(
        [carried[i] for i in range(operands_per_pass)],
        [
            carried[operands_per_pass + matrix_tile]
            for matrix_tile in range(num_matrix_tiles)
        ],
        tables,
    )
    return _pass_products(rest, out, tables)


def _streamed_operands(w1, w2, w2_rows, first_w2_row, tables: Tables):
    """What a streamed group's GEMV reads (`_gemv_streamed`): the tile's W2
    rows' resource and first row in it (`w2_tile`) and W1's resource (as
    tall as W2), or (``tables.tables_int64_base``) its address."""
    w2_rsrc, first_w2_row = w2_tile(w2, w2_rows, first_w2_row, tables)
    if const_expr(tables.tables_int64_base):
        return w2_rsrc, w1, first_w2_row
    return (
        w2_rsrc,
        rsrc(w1, tables.table_bytes(w2_rows, tables.w1_stride)),
        first_w2_row,
    )


def _group_gemv(
    gemv_operands,
    accumulators,
    embedding_buffer,
    prev_id_sources,
    lane,
    tables: Tables,
    tail,
    operands_ahead: bool,
):
    """Group's GEMV of the tile: `resident_gemv` over the resident W2
    operands and the group's ``W1[prev]`` rows in LDS (``operands_ahead``,
    an `_is_pipelined` build: its B quads read its depth of steps ahead of
    their MFMAs), else `_gemv_streamed` (``gemv_operands``
    `_streamed_operands`'), the lane's token's previous id `_lane_prev_id` of
    ``prev_id_sources``."""
    if resident(tables.markov_rank, tables.layout):
        token_row = embedding_buffer + (lane % 16) * _embedding_row_lds_words(
            tables.markov_rank
        )
        return resident_gemv(
            gemv_operands, accumulators, token_row, lane, tables, tail, operands_ahead
        )
    prev_id = _lane_prev_id(*prev_id_sources, lane % 16)
    return _gemv_streamed((*gemv_operands, prev_id), accumulators, lane, tables, tail)


def _lane_tile_id_offsets(lane):
    """(lane ``lane``'s first tile id, its `tile_ids_of_lane` past that one):
    a lane group's ids are the first group's, 8 a group on, so the offsets
    are constants alike in every lane -- a pick among the ids is a constant
    and the lane's first id one register, none held an id across the group
    loop."""
    return tile_ids_of_lane(lane)[0], tile_ids_of_lane(0)


def _token_lane_offsets():
    """The xor offsets from a lane to the other lane groups holding its
    token's tile (16 on, within the wave)."""
    return [lane_offset for lane_offset in (16, 32) if lane_offset < tile_ids()]


def _tile_token_lanes(value, combine):
    """``value`` combined by ``combine`` (symmetric) over the lanes holding one
    token's tile (lanes ``t``, ``t + 16``, .. within the wave), `xred`'s
    moves."""
    for lane_offset in _token_lane_offsets():
        value = xred(value, lane_offset, combine)
    return value


def _tile_stats(lane_logits, lane_top, lane_id_offsets, tile_first_global_id, scale):
    """(largest logit, sum exp2((l - max) scale), lowest global id at the
    largest) of the token's tile, its lane groups' (``lane_top`` the lane's
    largest of ``lane_logits``, ``lane_id_offsets`` its ids,
    `_lane_tile_id_offsets`): a tile of none live has -inf, 0 and its first
    id."""
    lane_first_id, id_offsets = lane_id_offsets
    top = _tile_token_lanes(lane_top, fx.max)
    shift = (top == NEG_INF).select(Float32(0.0), top)
    total = Float32(0.0)
    # past every offset: a lane with none at the largest is never the lowest
    best_offset = Int32(tile_ids())
    for element in range_constexpr(LANE_IDS - 1, -1, -1):
        total = total + hw_exp2((lane_logits[element] - shift) * scale)
        best_offset = (lane_logits[element] == top).select(
            Int32(id_offsets[element]), best_offset
        )
    best = _tile_token_lanes(lane_first_id + best_offset, fx.min)
    total = _tile_token_lanes(total, operator.add)
    return top, total, tile_first_global_id + best


def _run_max_key(run_keys):
    """The largest of a run's keys, its `RUN_IDS` // 2 key words: packed
    maxima of the halves, then the larger half."""
    pair_max = umax2(umax2(run_keys[0], run_keys[1]), umax2(run_keys[2], run_keys[3]))
    return fx.max(lo_u(pair_max), hi_u(pair_max))


def _run_max_word(keys, lane):
    """(the word of two adjacent runs' largest keys, the lower run's id first,
    lane ``lane`` stores; its word index in the token's tile). Lane group G
    holds runs G and G + NG of the tile (`tile_ids_of_lane`, NG lane groups); it and
    lane group G ^ 1 swap one, so an even G stores runs G, G + 1 and an odd
    G runs G - 1 + NG, G + NG: the pair's two words by one lane swap
    (`permlane_swap`, shuffles on a target without it), the even group's and
    the odd one's in every lane of the pair, the halves one byte select
    takes."""
    run_words = LANE_IDS // 2 // 2
    own = _run_max_key(keys[:run_words]) | (_run_max_key(keys[run_words:]) << 16)
    lane_group = lane // 16
    odd = (lane_group & 1) != 0
    word_index = lane_group // 2 + odd.select(Int32(tile_ids() // 16 // 2), Int32(0))
    even_word, odd_word = permlane_swap(16, own, own)
    selector = odd.select(Int32(0x07060302), Int32(0x05040100))
    return byte_perm(odd_word, even_word, selector), word_index


class Staging(NamedTuple):
    """A group's LDS stage and the wave's slice of its rows."""

    stage: object
    wave: object
    num_waves: int


def _group_output_layout(group, num_tokens, num_tiles):
    """The group's first token, live token count, and row widths in words."""
    first_token = GROUP_TOKENS * group
    tokens_in_group = fx.min(num_tokens - first_token, GROUP_TOKENS)
    plane_words_per_token = num_tiles * (tile_ids() // 2)
    stats_words_per_token = num_tiles * STAT_WORDS
    return first_token, tokens_in_group, plane_words_per_token, stats_words_per_token


def _group_output_resource(output, first_token, tokens_in_group, words_per_token):
    """A buffer resource for this group's live rows and its extent in words."""
    num_words = tokens_in_group * words_per_token
    return (
        rsrc(output + Int64(first_token) * Int64(words_per_token * 4), num_words * 4),
        num_words,
    )


def _epilogue(
    lane_logits,
    lane_top,
    epilogue_context,
    outputs,
    fixed: bool,
    staging: Staging | None = None,
):
    """The lane's logits of the group (``lane_logits``, `lane_values`;
    ``lane_top`` their `max_of_lane_values`): its plane words (none where
    ``outputs``' planes are None, at build time), its run maxima' word
    (`_run_max_word`; none where ``outputs``' ``run_max_keys`` is None) and,
    the first lane group's lane, its tile's statistics: `_epilogue_stores`
    stores. ``fixed`` (build time): first NaN to -inf and, in the
    vocabulary's last tile, ids past it to -inf
    (`nan_and_past_vocab_as_neg_inf`) -- the
    rare path, taken where a lane's max is NaN or the tile ends in the
    vocabulary. A staged build writes the planes and statistics into its
    LDS stage for the CTA's subsequent flush."""
    (
        group,
        token_in_group,
        lane,
        tile_first_id,
        vocab_size,
        num_tokens,
        tile,
        scale,
        tile_first_global_id,
    ) = epilogue_context
    keys_out, lows_out, run_max_keys, stats, num_tiles = outputs
    first_token, tokens_in_group, plane_words_per_token, _ = _group_output_layout(
        group, num_tokens, num_tiles
    )
    live = token_in_group < tokens_in_group
    if const_expr(staging is not None):
        stage, wave, num_waves = staging
        row = _stage_row(token_in_group)
    lane_id_offsets = _lane_tile_id_offsets(lane)
    if fixed:
        # the bound pinned in this arm: its id compares stay here, not masks
        # hoisted out of the group loop and held in SGPRs across it
        lane_first_id, id_offsets = lane_id_offsets
        lane_logits = nan_and_past_vocab_as_neg_inf(
            lane_logits, id_offsets, tile_first_id + lane_first_id, pin_s(vocab_size)
        )
        lane_top = max_of_lane_values(lane_logits)
    top, total, best = _tile_stats(
        lane_logits, lane_top, lane_id_offsets, tile_first_global_id, scale
    )
    if const_expr(keys_out is not None):
        keys, lows = lane_plane_words(lane_logits)
        run = tile_ids() // 4
        if const_expr(staging is not None):
            word_in_row = (wave * tile_ids() + 8 * (lane // 16)) // 2
            for plane_idx, half in enumerate((keys, lows)):
                for j in range_constexpr(2):
                    quad = fx.Vector.from_elements(half[4 * j : 4 * j + 4], fx.Int32)
                    word = _stage_plane_word(
                        num_waves, plane_idx, row, word_in_row + run * j
                    )
                    st128(stage + 4 * word, quad)
        else:
            word_offset = (
                token_in_group * plane_words_per_token
                + (tile_first_id + 8 * (lane // 16)) // 2
            )
            for plane, half in ((keys_out, keys), (lows_out, lows)):
                plane_rsrc, num_plane_words = _group_output_resource(
                    plane, first_token, tokens_in_group, plane_words_per_token
                )
                for j in range_constexpr(2):
                    quad = fx.Vector.from_elements(half[4 * j : 4 * j + 4], fx.Int32)
                    store_kept(
                        quad, plane_rsrc, num_plane_words, word_offset + run * j, live
                    )
        if const_expr(run_max_keys is not None):
            run_max, run_max_index = _run_max_word(keys, lane)
            # two run maxima a word: a token's plane_ids / RUN_IDS / 2 words
            run_max_words = num_tiles * (tile_ids() // (2 * RUN_IDS))
            run_max_rsrc, num_run_max_words = _group_output_resource(
                run_max_keys, first_token, tokens_in_group, run_max_words
            )
            store_kept(
                run_max,
                run_max_rsrc,
                num_run_max_words,
                token_in_group * run_max_words
                + tile_first_id // (2 * RUN_IDS)
                + run_max_index,
                live,
            )
    stat = fx.Vector.from_elements(
        [top.bitcast(Int32), total.bitcast(Int32), best, Int32(0)], fx.Int32
    )
    if const_expr(staging is not None):
        word = _stage_stat_word(num_waves, row, wave)
        st128(stage + 4 * word, stat)
    else:
        # Keep the direct store's original extent expression so LLVM can
        # merge the common and rare paths' statistics stores on CDNA.
        num_stats_words = tokens_in_group * num_tiles * STAT_WORDS
        stats_rsrc = rsrc(
            stats + Int64(first_token) * Int64(num_tiles * STAT_WORDS * 4),
            num_stats_words * 4,
        )
        lead = live & (lane < 16)
        store_kept(
            stat,
            stats_rsrc,
            num_stats_words,
            (token_in_group * num_tiles + tile) * STAT_WORDS,
            lead,
        )


def _buffer_words(
    markov_rank: int, layout: str, logits: LogitFormat, num_waves: int
) -> tuple[int, int]:
    """(``W1[prev]`` rows, base logits) words of each of a build's two
    group buffers in LDS: no W1 rows where the group's K streams
    (`_w1_rows`)."""
    embedding_buffer_words = (
        _w1_rows(markov_rank, layout, num_waves)
        * num_waves
        * _embedding_row_lds_words(markov_rank)
    )
    return embedding_buffer_words, GROUP_TOKENS * _base_token_words(num_waves, logits)


def _lds_layout(
    markov_rank: int,
    layout: str,
    logits: LogitFormat,
    num_waves: int,
    use_async_copy: bool,
):
    """A build's LDS, an ``fx.struct`` (`ops.lds_bytes` its bytes): two
    buffers each of a group's ``W1[prev]`` rows and base logits
    (`_buffer_words`), its temperatures (one slot, every wave's) and the
    waves' previous ids. The staged full-planes build also holds two
    groups' output rows."""
    wave_size = wave_of(None)
    embedding_buffer_words, base_buffer_words = _buffer_words(
        markov_rank, layout, logits, num_waves
    )
    # a streamed K keeps no W1 rows in LDS; an array holds a word at least
    embedding_array_words = max(2 * embedding_buffer_words, 1)
    # each wave's previous ids of a group, a slot a buffer (none streamed)
    id_words = 2 * num_waves * wave_size if embedding_buffer_words else 1

    fields = {
        "embedding_buffer": fx.Array[Int32, embedding_array_words, 16],
        "base_buffer": fx.Array[Int32, 2 * base_buffer_words, 16],
        "temperature_buffer": fx.Array[Int32, 2 * wave_size, 16],
        "ids": fx.Array[Int32, id_words, 16],
    }
    if _is_staged(markov_rank, num_waves, use_async_copy):
        fields["stage"] = fx.Array[Int32, 2 * _stage_words(num_waves), 16]
    return lds_struct("LdsLayout", fields)


def _fitting_wave_counts(
    markov_rank: int, layout: str, logits: LogitFormat, use_async_copy: bool = False
) -> tuple[int, ...]:
    """The CTA wave counts a build takes on the target, widest first: those
    of `_cta_wave_counts` whose LDS (`_lds_layout`) a CTA holds
    (`target.cta_lds_bytes`)."""
    wave_counts = tuple(
        num_waves
        for num_waves in _cta_wave_counts(markov_rank)
        if lds_bytes(
            _lds_layout(markov_rank, layout, logits, num_waves, use_async_copy)
        )
        <= target.cta_lds_bytes()
    )
    assert wave_counts, (markov_rank, layout, logits.name)
    return wave_counts


@functools.cache
def build_tile_stats(
    markov_rank: int,
    int64_prev_ids: bool,
    layout: str,
    logits: LogitFormat,
    table_dtype: str,
    tables_int64_base: bool,
    num_waves: int,
    has_run_maxima: bool,
    has_planes: bool,
    *,
    use_async_copy: bool,
    direct_singleton: bool = False,
):
    """The launcher for a Markov rank ``markov_rank`` (any: `resident`, else
    streamed), int64 previous ids where ``int64_prev_ids``; ``layout`` the
    tables' rows (`ROW_LAYOUTS`); ``logits`` the base logits' format,
    ``table_dtype`` the tables' dtype (`TABLE_DTYPES`); ``tables_int64_base``:
    the tables read from 64-bit bases (`TABLE_OFFSET_BYTES`); ``num_waves`` a
    CTA's waves, a tile each (`balanced_cta_grid`); ``has_run_maxima``: it stores
    ``run_max_keys`` too; ``has_planes``: it stores the key and low planes
    (else the statistics alone, and no run maxima). ``direct_singleton``
    uses buffer inputs and direct output stores without LDS staging."""
    assert markov_rank >= 1 and layout in ROW_LAYOUTS, (markov_rank, layout)
    assert table_dtype in TABLE_DTYPES.values(), table_dtype
    assert has_planes or not has_run_maxima
    assert num_waves in _fitting_wave_counts(
        markov_rank, layout, logits, use_async_copy
    ), (
        markov_rank,
        num_waves,
    )
    wave_size = wave_of(None)
    # a token's copy of the CTA's tiles is a dword a lane at least; past the
    # tiles it lands in the token's skew
    assert wave_size <= _base_token_words(num_waves, logits), num_waves
    tile_width = tile_ids()
    threads = wave_size * num_waves
    num_copy_waves = _num_copy_waves(num_waves)
    embedding_buffer_words, base_buffer_words = _buffer_words(
        markov_rank, layout, logits, num_waves
    )
    lds_struct = _lds_layout(markov_rank, layout, logits, num_waves, use_async_copy)

    name = logits_and_tile_stats_symbol(
        markov_rank,
        int64_prev_ids,
        logits.name,
        table_dtype,
        tables_int64_base,
        layout,
        num_waves,
        has_run_maxima,
        has_planes,
        direct_singleton=direct_singleton,
    )
    epilogue_stores = _epilogue_stores(has_planes, has_run_maxima)
    is_staged = _is_staged(markov_rank, num_waves, use_async_copy)

    @flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    def kernel(
        base: Int64,
        base_stride: Int32,
        prev_ids: Int64,
        prev_ids_stride: Int32,
        w1: Int64,
        w2: Int64,
        w2_rows: Int32,
        temperatures: Int64,
        keys_out: Int64,
        lows_out: Int64,
        stats: Int64,
        num_tokens: Int32,
        vocab_size: Int32,
        vocab_start: Int32,
        num_tiles: Int32,
        groups_per_cta: Int32,
        w1_stride: Int32,
        w2_stride: Int32,
        run_max_keys: Int64,
    ):
        # every argument by name, before any other local, then read here
        # (`KERNEL_ARGS`)
        got = locals()
        fields = kernarg_fields(python_signature(kernel))
        params = {field: got[field] for field in fields}
        if const_expr(layout == "c"):
            # contiguous rows: each stride the Markov rank, nothing to read (a
            # load nothing reads still waits ahead of the next into its
            # register)
            params["w1_stride"] = params["w2_stride"] = markov_rank
        stage_context = {
            "args": params,
            "arg_fields": arg_fields(fields, params, params),
        }
        stage_args(stage_context, _entry_args(has_planes, has_run_maxima))
        args = stage_context["args"]
        (
            base,
            base_stride,
            prev_ids,
            prev_ids_stride,
            w1,
            w2,
            w2_rows,
            temperatures,
            keys_out,
            lows_out,
            stats,
            num_tokens,
            vocab_size,
            vocab_start,
            num_tiles,
            groups_per_cta,
            w1_stride,
            w2_stride,
        ) = (args[field] for field in KERNEL_ARGS[:-1])
        tid = fx.thread_idx.x
        lane = tid % wave_size
        wave = uniform_below(tid // wave_size, num_waves)
        # a later group's copies: a copy wave's share (`_num_copy_waves`),
        # every wave one where each holds a SIMD alone
        is_copy_wave = True
        if const_expr(num_copy_waves < num_waves):
            is_copy_wave = wave < num_copy_waves
        # a group's temperatures: the last wave's one copy, a younger wave of
        # its SIMD where two share one (none of the copy waves' share)
        is_temperature_wave = wave == num_waves - 1
        token_in_group = lane % 16
        tables = tables_of(
            markov_rank,
            layout,
            (w1_stride, w2_stride),
            table_dtype,
            tables_int64_base,
        )
        tail = k_tail_masks(lane, markov_rank)
        cta_first_tile = fx.block_idx.x * num_waves
        tile = uniform(cta_first_tile + wave)
        lds = fx.SharedAllocator().allocate(lds_struct).peek()
        # a tile past the vocabulary reads tile 0's W2 rows and stores
        # nothing
        tile_live = tile < num_tiles
        tile_first_id = tile_live.select(tile, 0) * tile_width
        # the vocabulary's last tile, if it ends inside it
        partial = tile_live & (tile_first_id + tile_width > vocab_size)
        # a pipelined build's tile whose every epilogue takes the rare arm
        # (`pipelined_epilogue_of`): one value, made before its loop, for the
        # loop's epilogues and the last
        rare_tile = (tile >= num_tiles) | partial
        num_groups = (num_tokens + GROUP_TOKENS - 1) // GROUP_TOKENS
        first_group = uniform(fx.block_idx.y * groups_per_cta)
        end_group = fx.min(first_group + groups_per_cta, num_groups)
        last_group = end_group - 1
        cta_first_id = cta_first_tile * tile_width
        sources = (
            base,
            base_stride * logits.bytes,
            temperatures,
            num_tokens,
            cta_first_id,
            vocab_size,
        )
        outputs = (
            keys_out if has_planes else None,
            lows_out if has_planes else None,
            args["run_max_keys"] if has_run_maxima else None,
            stats,
            num_tiles,
        )

        def buffers(group):
            """Group ``group``'s buffer of two, its parity's (a group is never
            negative): its W1 rows, base logits (every wave's tiles of them)
            and temperatures (every wave's)."""
            buffer_idx = group & 1
            return (
                lds.embedding_buffer.ptr + buffer_idx * embedding_buffer_words,
                lds.base_buffer.ptr + buffer_idx * base_buffer_words,
                lds.temperature_buffer.ptr + buffer_idx * wave_size,
            )

        def lane_prev_ids_of(group):
            """The lane's word of group ``group``'s previous ids slot (its
            parity's, `copy_ids`; past the first group's next a copy wave's,
            the others' then neither written nor used), off its thread index:
            no wave-uniform slot base held for it; None where the group's K
            streams (no ids copied)."""
            lane_prev_ids = None
            if const_expr(embedding_buffer_words):
                lane_prev_ids = fx.ptr_load(lds.ids.ptr + (group & 1) * threads + tid)
            return lane_prev_ids

        # a wave's share of a group's copies: (its index among the waves
        # sharing them, their count)
        every_wave_share = (wave, num_waves)
        copy_wave_share = (wave, num_copy_waves)

        def copy_ids(group, share):
            """Group ``group``'s previous ids (clamped to the CTA's last
            group), this wave's ``share`` of them (`_copy_prev_ids`), into its
            slot of their parity."""
            id_sources = (prev_ids, prev_ids_stride, int64_prev_ids, num_tokens)
            destination = lds.ids.ptr + ((group & 1) * num_waves + wave) * wave_size
            _copy_prev_ids(
                id_sources,
                fx.min(group, last_group),
                destination,
                lane,
                *share,
                tables,
                use_async_copy,
            )

        def copy_next(group, lane_prev_ids, is_pipelined_trip: bool):
            """Group ``group + 1``'s copies, if the CTA has it, into the
            buffers group ``group`` does not read: this wave's share of its
            base logits, then of its W1 rows off its ids ``lane_prev_ids``
            (`lane_prev_ids_of`, None where the group's K streams), then a
            copy wave's of group ``group + 2``'s ids into the slot group
            ``group``'s were read from; the temperature wave's, its
            temperatures. Every wave reads them past the next trip's barrier,
            which the issuing wave enters only after its own copies landed
            (``lds_dma_landed`` on the raw DMA path, ``vector_memory_landed``
            on the buffer-only path), as every wave reads
            every token's tiles. ``is_pipelined_trip``: a pipelined trip's, the
            SIMD's younger wave's GEMV beside them -- a copy wave's share
            alone (`_num_copy_waves`); else every wave's share, as the copies
            ahead of the first trip, its wait right behind them."""
            has_next = group + 1 < end_group
            embedding_buffer, base_buffer, temperature_buffer = buffers(group + 1)
            share = copy_wave_share if is_pipelined_trip else every_wave_share

            def copy_inputs():
                if has_next:
                    _copy_base_logits(
                        sources,
                        group + 1,
                        base_buffer,
                        lane,
                        share[0],
                        num_waves,
                        share[1],
                        logits,
                        use_async_copy,
                    )
                    if const_expr(embedding_buffer_words):
                        _copy_w1(
                            w1,
                            w2_rows,
                            lane_prev_ids,
                            embedding_buffer,
                            tables,
                            lane,
                            *share,
                            is_unrolled=True,
                            use_async_copy=use_async_copy,
                        )

            if const_expr(not is_pipelined_trip):
                copy_inputs()
            if is_copy_wave:
                if const_expr(is_pipelined_trip):
                    copy_inputs()
                copy_ids(group + 2, copy_wave_share)
            if has_next & is_temperature_wave:
                _copy_temperatures(
                    sources, group + 1, temperature_buffer, lane, use_async_copy
                )
            close_dma_group()

        def gemv(group):
            embedding_buffer, base_buffer, _ = buffers(group)
            wave_tile_base = base_buffer + wave * _base_tile_words(logits)
            accumulators = _accumulators(
                wave_tile_base, token_in_group, lane, num_waves, logits
            )
            prev_id_sources = (
                prev_ids,
                prev_ids_stride,
                int64_prev_ids,
                num_tokens,
                group,
            )
            return _group_gemv(
                operands,
                accumulators,
                embedding_buffer,
                prev_id_sources,
                lane,
                tables,
                tail,
                _is_pipelined(markov_rank, num_waves),
            )

        def group_scale(group):
            """The lane's token's exp2 scale of group ``group``, off its
            temperature buffer."""
            temperature_buffer = buffers(group)[2]
            return exp2_scale(
                fx.ptr_load(temperature_buffer + token_in_group).bitcast(Float32)
            )

        def epilogue_context_of(group, scale, token=token_in_group):
            """`_epilogue`'s context of group ``group``, the lane's token
            ``token`` in it (past the group's: nothing stored)."""
            return (
                group,
                token,
                lane,
                tile_first_id,
                vocab_size,
                num_tokens,
                tile,
                scale,
                vocab_start + tile_first_id,
            )

        def epilogue(group, accumulators):
            epilogue_context = epilogue_context_of(group, group_scale(group))
            # NaN in the lane (its max NaN) or ids past the vocabulary
            lane_logits, top, rare = lane_logits_and_rare(accumulators, partial)
            if rare:
                _epilogue(lane_logits, top, epilogue_context, outputs, True)
            else:
                _epilogue(lane_logits, top, epilogue_context, outputs, False)

        def pipelined_epilogue_of(group, accumulators, scale):
            """Group ``group``'s `_epilogue` inputs off its ``accumulators``
            at its exp2 ``scale`` in a pipelined build, and whether it takes
            the rare arm: one expression for the loop's epilogues and the
            last, so none of it is held through the loop for the last alone.
            A tile past the vocabulary takes the rare arm as a token past the
            group's: it stores nothing."""
            epilogue_context = epilogue_context_of(
                group, scale, tile_live.select(token_in_group, GROUP_TOKENS)
            )
            # NaN in the lane (its max NaN), ids past the vocabulary or a tile
            # past it
            lane_logits, top, rare = lane_logits_and_rare(accumulators, rare_tile)
            return lane_logits, top, epilogue_context, rare

        def gemv_beside_epilogue(group, previous, previous_scale):
            """Group ``group``'s GEMV (`gemv`) and group ``group - 1``'s
            epilogue of its accumulators ``previous`` at its exp2 scale
            ``previous_scale`` (`pipelined_epilogue_of`), each branch both:
            the MFMAs and the epilogue in one block, to run together."""
            lane_logits, top, epilogue_context, rare = pipelined_epilogue_of(
                group - 1, previous, previous_scale
            )
            # bound ahead of the branch, so the rewriter carries its
            # rebinding in every arm out as the branch's results
            staging = staging_of(group - 1)
            accumulators = previous
            if rare:
                accumulators = gemv(group)
                _epilogue(lane_logits, top, epilogue_context, outputs, True, staging)
            else:
                accumulators = gemv(group)
                _epilogue(lane_logits, top, epilogue_context, outputs, False, staging)
            # A branch's results come out as plain values: typed again.
            return [fx.Vector(value) for value in accumulators]

        def stage_of(group):
            """Group ``group``'s stage (`_is_staged`), one of two: its LDS byte
            address."""
            stage_bytes = 4 * _stage_words(num_waves)
            return fx.Int32(fx.ptrtoint(lds.stage.ptr)) + (group % 2) * stage_bytes

        def staging_of(group):
            """`_epilogue`'s staging of group ``group``: its stage, where the
            build stages its planes."""
            if const_expr(is_staged):
                return Staging(stage_of(group), wave, num_waves)
            return None

        def flush(group):
            """Group ``group``'s staged rows (its stage published by a
            barrier past its epilogue) to the planes: this wave's tokens of
            the group: each store covers one token row at eight waves and
            two at four waves. A lane stores a quad of eight IDs. Stores
            outside the batch or plane extent are dropped."""
            stage = stage_of(group)
            (
                first_token,
                tokens_in_group,
                plane_words_per_token,
                stats_words_per_token,
            ) = _group_output_layout(group, num_tokens, num_tiles)
            # a row's quads (8 ids each), a lane each: a store covers
            # ``wave_size / quads_per_row`` rows
            quads_per_row = num_waves * tile_ids() // 8
            rows_per_store = wave_of(None) // quads_per_row
            quad = lane % quads_per_row
            lane_live = cta_first_id + 8 * quad < num_tiles * tile_ids()
            for plane_idx in range_constexpr(2):
                plane = (keys_out, lows_out)[plane_idx]
                plane_rsrc, num_plane_words = _group_output_resource(
                    plane, first_token, tokens_in_group, plane_words_per_token
                )
                for k in range_constexpr(GROUP_TOKENS // num_waves // rows_per_store):
                    token = (
                        num_waves * (rows_per_store * k + lane // quads_per_row) + wave
                    )
                    word = _stage_plane_word(num_waves, plane_idx, token, 4 * quad)
                    words = ld128(stage + 4 * word)
                    store_kept(
                        words,
                        plane_rsrc,
                        num_plane_words,
                        token * plane_words_per_token + cta_first_id // 2 + 4 * quad,
                        lane_live & (token < tokens_in_group),
                    )
            # the statistics: a row a token, a lane a tile of it (lane
            # ``num_waves i + c`` this wave's token i, the CTA's tile c)
            tokens_per_wave = GROUP_TOKENS // num_waves
            stat_token = num_waves * (lane // num_waves) + wave
            cta_tile = lane % num_waves
            word = _stage_stat_word(num_waves, _stage_row(stat_token), cta_tile)
            stat = ld128(stage + 4 * word)
            stats_rsrc, num_stats_words = _group_output_resource(
                stats, first_token, tokens_in_group, stats_words_per_token
            )
            store_kept(
                stat,
                stats_rsrc,
                num_stats_words,
                (stat_token * num_tiles + cta_first_tile + cta_tile) * STAT_WORDS,
                (lane // num_waves < tokens_per_wave)
                & (stat_token < tokens_in_group)
                & (cta_first_tile + cta_tile < num_tiles),
            )

        def flush_previous_trip(next_group, trip):
            # This trip's barrier published the stage written in the preceding trip.
            if fx.Int32(trip) > 0:
                flush(next_group - 2)

        # the first group's base logits and the next group's ids (every
        # wave's share) and temperatures, the first group's ids by scalar
        # loads (`_first_prev_ids`), the W2 stream's head
        # (`_w2_head_steps`) while they land, its W1 rows' copies, then the
        # rest of the stream. The vector-memory wait leaves the W2 tail in
        # flight. On combined-counter targets it covers the buffer copies
        # too. On gfx1250 the raw copies have a separate async counter and
        # wait before the barrier.
        embedding_buffer, base_buffer, temperature_buffer = buffers(first_group)
        _copy_base_logits(
            sources,
            first_group,
            base_buffer,
            lane,
            wave,
            num_waves,
            num_waves,
            logits,
            use_async_copy,
        )
        if is_temperature_wave:
            _copy_temperatures(
                sources, first_group, temperature_buffer, lane, use_async_copy
            )
        copy_ids(first_group + 1, every_wave_share)
        close_dma_group()
        if const_expr(embedding_buffer_words):
            id_sources = (prev_ids, prev_ids_stride, int64_prev_ids, num_tokens)
            ids = _first_prev_ids(id_sources, first_group, wave, num_waves, tables)
            first_w2_row = vocab_start + tile_first_id
            head_steps = range(_w2_head_steps(markov_rank))
            operands = w2_operands(
                w2, w2_rows, first_w2_row, lane, tables, tail, head_steps
            )
            close_dma_group()
            _copy_w1(
                w1,
                w2_rows,
                _lane_ids(ids, lane),
                embedding_buffer,
                tables,
                lane,
                wave,
                num_waves,
                is_unrolled=False,
                use_async_copy=use_async_copy,
            )
            close_dma_group()
            rest_steps = range(len(head_steps), k_steps(markov_rank))
            operands += w2_operands(
                w2, w2_rows, first_w2_row, lane, tables, tail, rest_steps
            )
        else:
            operands = _streamed_operands(
                w1, w2, w2_rows, vocab_start + tile_first_id, tables
            )
        vector_memory_landed(_w2_loads_past_copies(markov_rank, layout))
        if const_expr(use_async_copy):
            lds_dma_landed()
        intrinsic_ordered_barrier()

        # the first group: its GEMV on every path into the loop, so no path
        # enters it with W2 loads in flight (the compiler's waits for them
        # would count the loop's copies); a tile past the vocabulary reads
        # tile 0's W2 rows and a CTA past its groups its last group's
        # inputs, and neither stores. The next group's copies issued past
        # its MFMAs, its epilogue past those
        accumulators = gemv(first_group)
        copy_next(first_group, lane_prev_ids_of(first_group + 1), False)
        if const_expr(_is_pipelined(markov_rank, num_waves)):
            # a group's epilogue beside the next group's MFMAs
            # (`gemv_beside_epilogue`), its accumulators carried a trip; its
            # scale read before the barrier and returned ahead of it, past
            # which the next group's copies land in its buffers
            trips = end_group - first_group - 1
            # not unrolled, no trip peeled off: a trip is a whole group
            for trip, held in range(0, fx.Int64(trips), 1, init=accumulators, unroll=1):
                next_group = first_group + 1 + fx.Int32(trip)
                held_scale = group_scale(next_group - 1)
                # group ``next_group``'s copies and the ids after them landed:
                # past the first trip, the stores of the epilogue issued
                # behind them, if this wave's tile stored any
                if const_expr(use_async_copy):
                    lds_dma_landed()
                elif tile_live & (fx.Int32(trip) > 0):
                    vector_memory_landed(0, epilogue_stores)
                else:
                    vector_memory_landed(0)
                lds_reads_returned()
                # those ids are this wave's own copy: read ahead of the
                # barrier, landing under it
                lane_prev_ids = lane_prev_ids_of(next_group + 1)
                intrinsic_ordered_barrier()
                copy_next(next_group, lane_prev_ids, True)
                if const_expr(is_staged):
                    flush_previous_trip(next_group, trip)
                carried = yield gemv_beside_epilogue(
                    next_group, [fx.Vector(value) for value in held], held_scale
                )
            # the last group's, unguarded: every CTA has a group (`cta_grid`).
            # A loop's results come out as plain values: typed again.
            lane_logits, top, epilogue_context, rare = pipelined_epilogue_of(
                last_group,
                [fx.Vector(value) for value in carried],
                group_scale(last_group),
            )

            staging = staging_of(last_group)
            if const_expr(is_staged):
                # Finish reading the stage before the final epilogue reuses it.
                lds_reads_returned()
                intrinsic_ordered_barrier()
            if rare:
                _epilogue(lane_logits, top, epilogue_context, outputs, True, staging)
            else:
                _epilogue(lane_logits, top, epilogue_context, outputs, False, staging)
            if const_expr(is_staged):
                lds_reads_returned()
                intrinsic_ordered_barrier()
                if last_group > first_group:
                    flush(last_group - 1)
                flush(last_group)
        else:
            if tile_live & (first_group < end_group):
                epilogue(first_group, accumulators)
            for group in range(first_group + 1, end_group):
                # group ``group``'s copies and group ``group + 1``'s ids
                # landed: only the last group's stores, if this wave's tile
                # stored any, are issued behind them
                if const_expr(use_async_copy):
                    lds_dma_landed()
                elif tile_live:
                    vector_memory_landed(0, epilogue_stores)
                else:
                    vector_memory_landed(0)
                lane_prev_ids = lane_prev_ids_of(group + 1)
                intrinsic_ordered_barrier()
                copy_next(group, lane_prev_ids, False)
                if tile_live:
                    epilogue(group, gemv(group))

    @launcher(name)
    def launch(
        base: Int64,
        base_stride: Int32,
        prev_ids: Int64,
        prev_ids_stride: Int32,
        w1: Int64,
        w2: Int64,
        w2_rows: Int32,
        temperatures: Int64,
        keys_out: Int64,
        lows_out: Int64,
        stats: Int64,
        num_tokens: Int32,
        vocab_size: Int32,
        vocab_start: Int32,
        num_tiles: Int32,
        groups_per_cta: Int32,
        token_ctas: Int32,
        w1_stride: Int32,
        w2_stride: Int32,
        run_max_keys: Int64,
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
            temperatures,
            keys_out,
            lows_out,
            stats,
            num_tokens,
            vocab_size,
            vocab_start,
            num_tiles,
            groups_per_cta,
            w1_stride,
            w2_stride,
            run_max_keys,
        ).launch(
            grid=((num_tiles + num_waves - 1) // num_waves, token_ctas, 1),
            block=(threads,),
            stream=stream,
        )

    return launch


def tile_count(vocab_size: int) -> int:
    """The `tile_ids`-id tiles of ``vocab_size`` ids on the target."""
    return triton.cdiv(vocab_size, tile_ids())


def plane_ids(vocab_size: int) -> int:
    """A plane's ids a token, the tiles'."""
    return tile_count(vocab_size) * tile_ids()


def _cta_wave_counts(markov_rank: int) -> tuple[int, ...]:
    """A CTA's wave counts a build takes, widest first: `max_cta_waves` and
    its halvings, each a divisor of `GROUP_TOKENS` (a group's tokens shared
    out over the waves)."""
    return tuple(
        max_cta_waves(markov_rank) >> i
        for i in range(max_cta_waves(markov_rank).bit_length())
    )


def _group_bytes(base_bytes: int) -> int:
    """The bytes a wave's group moves (`GROUP_TOKENS` tokens of its tile): its
    base logits (``base_bytes`` an element) read, its planes, run maxima and
    statistics written."""
    plane_bytes = 2 * 2 + 2 / RUN_IDS
    return GROUP_TOKENS * (tile_ids() * (base_bytes + plane_bytes) + STAT_WORDS * 4)


def _w2_tile_bytes(markov_rank: int) -> int:
    """The bytes of a wave's W2 rows: its tile's, ``markov_rank`` 16-bit
    columns each."""
    return tile_ids() * markov_rank * 2


def _token_ctas(
    num_groups: int,
    tile_ctas: int,
    markov_rank: int,
    base_bytes: int,
    num_compute_units: int,
) -> int:
    """The token CTAs of a grid of ``tile_ctas`` tile CTAs that end its
    groups first, a CTA a CU: CTA rounds times a CTA's bytes -- its W2 rows
    streamed (again in every token CTA) and its groups' (`_group_bytes`). So
    the tokens fill the CUs, and past them split further only where a last
    round on few CUs costs more than the W2 rows it streams again."""
    w2_bytes = _w2_tile_bytes(markov_rank)
    group_bytes = _group_bytes(base_bytes)

    def cost(token_ctas: int) -> float:
        rounds = triton.cdiv(tile_ctas * token_ctas, num_compute_units)
        groups = triton.cdiv(num_groups, token_ctas)
        return rounds * (w2_bytes + groups * group_bytes)

    return min(
        range(1, num_groups + 1), key=lambda token_ctas: (cost(token_ctas), token_ctas)
    )


@functools.cache
def cta_grid(
    num_tokens: int,
    num_tiles: int,
    markov_rank: int,
    num_compute_units: int,
    logits: LogitFormat,
    layout: str,
    *,
    use_async_copy: bool = False,
) -> tuple[int, int, int]:
    """(groups a CTA, its waves, token CTAs) for ``num_tokens`` tokens of
    ``logits`` base logits and ``layout`` tables (`ROW_LAYOUTS`): of the CTA
    widths whose LDS the target holds (`_fitting_wave_counts`) the one with
    the most waves at work, then the most CUs, with the tokens over as many
    token CTAs as fill the CUs a CTA a CU: the widest of them unless its
    tiles leave CUs idle -- a narrower CTA puts a tile's W2 stream on a CU of
    its own (a wave a tile whatever the width, so every width's planes are
    alike, bit for bit). The width's token CTAs then `_token_ctas`'s. This
    kernel's launch takes it, or a narrower width where that balances the
    busiest CU's bytes (`balanced_cta_grid`)."""
    num_groups = triton.cdiv(num_tokens, GROUP_TOKENS)
    wave_counts = _fitting_wave_counts(markov_rank, layout, logits, use_async_copy)
    best = None
    for num_waves in wave_counts:
        tile_ctas = triton.cdiv(num_tiles, num_waves)
        if num_waves < wave_counts[0] and tile_ctas > num_compute_units:
            break
        token_ctas = min(num_groups, max(1, num_compute_units // tile_ctas))
        work = (num_tiles * token_ctas, tile_ctas * token_ctas)
        if best is None or work > best[0]:
            best = (work, num_waves, tile_ctas)
    _, num_waves, tile_ctas = best
    groups_per_cta = triton.cdiv(
        num_groups,
        _token_ctas(
            num_groups, tile_ctas, markov_rank, logits.bytes, num_compute_units
        ),
    )
    # every token CTA has a group: a pipelined build's last epilogue is
    # unguarded
    return groups_per_cta, num_waves, triton.cdiv(num_groups, groups_per_cta)


def _cta_bytes(
    markov_rank: int, layout: str, base_bytes: int, num_waves: int, num_groups: int
) -> float:
    """The bytes a CTA of ``num_waves`` waves and ``num_groups`` groups
    moves: each wave's W2 rows (`_w2_tile_bytes`) and its groups'
    (`_group_bytes`), and the CTA's one copy of each group's ``W1[prev]``
    rows into LDS (`_w1_rows` a wave; none where they stream)."""
    w1_rows = _w1_rows(markov_rank, layout, num_waves) * num_waves
    w1_copy_bytes = w1_rows * markov_rank * 2
    wave_bytes = _w2_tile_bytes(markov_rank) + num_groups * _group_bytes(base_bytes)
    return num_waves * wave_bytes + num_groups * w1_copy_bytes


def _num_busiest_cu_ctas(
    num_tiles: int, num_waves: int, token_ctas: int, num_compute_units: int
) -> int:
    """A grid's CTAs on its busiest CU: its CTAs dealt over the CUs."""
    tile_ctas = triton.cdiv(num_tiles, num_waves)
    return triton.cdiv(tile_ctas * token_ctas, num_compute_units)


class _NarrowerGrid(NamedTuple):
    """A CTA width narrower than `cta_grid`'s widest that a launch may take
    instead, a token CTA a group (`balanced_cta_grid`): ``num_waves`` its
    waves, ``num_busiest_cu_ctas`` its CTAs on the busiest CU,
    ``lds_ctas_per_cu`` the most of its CTAs a CU's LDS holds (the CTAs a CU
    holds, HIP's answer, are never more)."""

    num_waves: int
    num_busiest_cu_ctas: int
    lds_ctas_per_cu: int


@functools.cache
def _narrower_grids(
    num_tokens: int,
    num_tiles: int,
    markov_rank: int,
    num_compute_units: int,
    logits: LogitFormat,
    layout: str,
    use_async_copy: bool,
) -> tuple[tuple[int, int, int], int, tuple[_NarrowerGrid, ...]]:
    """`cta_grid`'s grid, its CTAs on its busiest CU (`_num_busiest_cu_ctas`)
    and, where it takes the widest fitting width (`_fitting_wave_counts`),
    the narrower ones whose busiest CU moves fewer bytes than its
    (`_cta_bytes`), a token CTA a group, fewest bytes first, a tie to the
    wider; none where it takes a narrower width already."""
    grid = cta_grid(
        num_tokens,
        num_tiles,
        markov_rank,
        num_compute_units,
        logits,
        layout,
        use_async_copy=use_async_copy,
    )
    groups_per_cta, widest, token_ctas = grid
    num_busiest_cu_ctas = _num_busiest_cu_ctas(
        num_tiles, widest, token_ctas, num_compute_units
    )
    wave_counts = _fitting_wave_counts(markov_rank, layout, logits, use_async_copy)
    if widest != wave_counts[0]:
        return grid, num_busiest_cu_ctas, ()
    num_groups = triton.cdiv(num_tokens, GROUP_TOKENS)
    widest_cta_bytes = _cta_bytes(
        markov_rank, layout, logits.bytes, widest, groups_per_cta
    )
    narrower = []
    for num_waves in wave_counts[1:]:
        ctas = _num_busiest_cu_ctas(num_tiles, num_waves, num_groups, num_compute_units)
        busiest_cu_bytes = ctas * _cta_bytes(
            markov_rank, layout, logits.bytes, num_waves, 1
        )
        if busiest_cu_bytes < num_busiest_cu_ctas * widest_cta_bytes:
            cta_lds = lds_bytes(
                _lds_layout(markov_rank, layout, logits, num_waves, use_async_copy)
            )
            narrower_grid = _NarrowerGrid(
                num_waves, ctas, target.cta_lds_bytes() // cta_lds
            )
            narrower.append((busiest_cu_bytes, -num_waves, narrower_grid))
    return (
        grid,
        num_busiest_cu_ctas,
        tuple(narrower_grid for _, _, narrower_grid in sorted(narrower)),
    )


def balanced_cta_grid(
    num_tokens: int,
    num_tiles: int,
    markov_rank: int,
    num_compute_units: int,
    logits: LogitFormat,
    layout: str,
    ctas_per_cu,
    *,
    use_async_copy: bool = False,
) -> tuple[int, int, int]:
    """(groups a CTA, its waves, token CTAs) of this kernel's launch over
    ``num_tokens`` tokens: `cta_grid`'s, or, where it takes the widest width
    W, the first of `_narrower_grids` (fewest bytes on the busiest CU
    first) whose CTAs a CU holds -- ``ctas_per_cu(num_waves)``, HIP's answer
    on the device (`code_objects.launcher_ctas_per_cu`), c(w) of width w --
    meet both:

    - c(w) * w >= c(W) * W: a round of its CTAs runs as many waves on a CU
      at once as a round of the widest, so their entries, barriers,
      epilogues and tails overlap one another as one wide CTA's waves' do,
      not paid one CTA after another, W / w times over;
    - cdiv(its CTAs on the busiest CU, c(w)) <= the widest's: no more
      rounds on the busiest CU, so a round's fixed cost paid no more times.

    A narrower width takes a token CTA a group (its build runs no pipeline,
    `_is_pipelined`). One whose CTAs a CU's LDS holds too few to meet both
    is passed over unasked (``lds_ctas_per_cu``): no build compiled that
    cannot be taken. A wave a tile whatever the width, so every width's
    planes and statistics are alike, bit for bit."""
    grid, num_busiest_cu_ctas, narrower = _narrower_grids(
        num_tokens,
        num_tiles,
        markov_rank,
        num_compute_units,
        logits,
        layout,
        use_async_copy,
    )
    if not narrower:
        return grid
    widest = grid[1]
    widest_ctas_per_cu = ctas_per_cu(widest)
    widest_rounds = triton.cdiv(num_busiest_cu_ctas, widest_ctas_per_cu)

    def meets_both(narrower_grid: _NarrowerGrid, narrower_ctas_per_cu: int) -> bool:
        return (
            narrower_ctas_per_cu * narrower_grid.num_waves
            >= widest_ctas_per_cu * widest
            and triton.cdiv(narrower_grid.num_busiest_cu_ctas, narrower_ctas_per_cu)
            <= widest_rounds
        )

    for narrower_grid in narrower:
        if meets_both(narrower_grid, narrower_grid.lds_ctas_per_cu) and meets_both(
            narrower_grid, ctas_per_cu(narrower_grid.num_waves)
        ):
            return 1, narrower_grid.num_waves, triton.cdiv(num_tokens, GROUP_TOKENS)
    return grid


def tile_stats_launcher(
    markov_w1,
    markov_w2,
    id_dtype,
    logits,
    num_waves,
    has_run_maxima,
    has_planes,
    *,
    use_async_copy: bool = False,
    direct_singleton=False,
):
    """Construct the same specialization for occupancy, precompile and launch."""
    rank = markov_w2.shape[1]
    return build_tile_stats(
        rank,
        id_dtype == torch.int64,
        row_layout(rank, markov_w1.stride(0), markov_w2.stride(0)),
        logits,
        TABLE_DTYPES[markov_w2.dtype],
        max(span_bytes(markov_w1), span_bytes(markov_w2)) >= TABLE_OFFSET_BYTES,
        num_waves,
        has_run_maxima,
        has_planes,
        use_async_copy=use_async_copy,
        direct_singleton=direct_singleton,
    )


def launch_args(
    base_logits: torch.Tensor,
    prev_ids: torch.Tensor,
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
    temperatures: torch.Tensor,
    keys: torch.Tensor | None,
    lows: torch.Tensor | None,
    run_max_keys: torch.Tensor | None,
    stats: torch.Tensor,
    vocab_start: int = 0,
) -> tuple:
    """`markov_logits_and_tile_stats`' launcher and its arguments but the
    stream: the host side alone. ``base_logits``' tokens at any stride under
    2^31 bytes, of a `LOGIT_DTYPES` dtype; W1 and W2 of one `TABLE_DTYPES` dtype.
    ``temperatures`` ``[max_num_tokens]`` fp32, each token's (its exp2 scale
    `sampling_request.exp2_scale`'s). ``keys`` and ``lows``
    ``[max_num_tokens, plane_ids]`` int16 (both None: a sampling that reads
    the statistics alone, no planes stored), ``run_max_keys``
    ``[max_num_tokens, plane_ids / RUN_IDS]`` int16 (None: a sampling that
    reads no run maxima, none stored; planes stored with them), ``stats``
    ``[max_num_tokens, num_tiles, 4]`` fp32, ``max_num_tokens`` >=
    ``num_tokens``: a batch of ``num_tokens`` fills the leading tokens of
    each. The Markov tables' rows at any stride (`row_layout`)."""
    num_tokens, vocab_size = base_logits.shape
    markov_rank = markov_w2.shape[1]
    assert markov_w1.stride(1) == 1 and markov_w2.stride(1) == 1
    layout = row_layout(markov_rank, markov_w1.stride(0), markov_w2.stride(0))
    num_tiles = tile_count(vocab_size)
    num_plane_ids = plane_ids(vocab_size)
    assert base_logits.stride(1) == 1
    has_planes = keys is not None
    has_run_maxima = run_max_keys is not None
    # The rank-256 singleton is faster with direct stores. The measured
    # rank-512 singleton benefits from the async and staged path.
    capable = _use_async_copy(has_planes)
    direct_singleton = num_tokens == 1 and markov_rank == 256 and capable
    use_async_copy = capable and not direct_singleton
    assert (lows is not None) == has_planes and (has_planes or not has_run_maxima)
    planes = [(keys, num_plane_ids), (lows, num_plane_ids)] if has_planes else []
    if has_run_maxima:
        planes.append((run_max_keys, num_plane_ids // RUN_IDS))
    for plane, plane_width in planes:
        assert plane.dtype == torch.int16 and plane.is_contiguous()
        assert plane.shape[1] == plane_width and plane.shape[0] >= num_tokens
    assert stats.shape[1:] == (num_tiles, STAT_WORDS) and stats.is_contiguous()
    assert stats.shape[0] >= num_tokens
    # a group's plane stores, one resource from its first token
    assert GROUP_TOKENS * num_plane_ids * 2 < 2**31, num_plane_ids
    # the base logits' row stride in bytes a 32-bit argument: no high word
    # loaded that nothing reads (its register then reused by a later
    # argument's load waits for it)
    assert base_logits.stride(0) * base_logits.element_size() < 2**31
    logits = logit_format(base_logits.dtype)

    def on_grid(groups_per_cta: int, num_waves: int, token_ctas: int) -> tuple:
        return (
            tile_stats_launcher(
                markov_w1,
                markov_w2,
                prev_ids.dtype,
                logits,
                num_waves,
                has_run_maxima,
                has_planes,
                use_async_copy=use_async_copy,
                direct_singleton=direct_singleton,
            ),
            base_logits.data_ptr(),
            base_logits.stride(0),
            prev_ids.data_ptr(),
            prev_ids.stride(0) if num_tokens > 1 else 0,
            markov_w1.data_ptr(),
            markov_w2.data_ptr(),
            markov_w2.shape[0],
            temperatures.data_ptr(),
            keys.data_ptr() if has_planes else 0,
            lows.data_ptr() if has_planes else 0,
            stats.data_ptr(),
            num_tokens,
            vocab_size,
            vocab_start,
            num_tiles,
            groups_per_cta,
            token_ctas,
            markov_w1.stride(0),
            markov_w2.stride(0),
            run_max_keys.data_ptr() if has_run_maxima else 0,
        )

    def ctas_per_cu(num_waves: int) -> int:
        launch, *args = on_grid(1, num_waves, 1)
        return launcher_ctas_per_cu(launch, (*args, torch.cuda.current_stream()))

    return on_grid(
        *balanced_cta_grid(
            num_tokens,
            num_tiles,
            markov_rank,
            compute_units(base_logits.device.index),
            logits,
            layout,
            ctas_per_cu,
            use_async_copy=use_async_copy,
        )
    )


def markov_logits_and_tile_stats(
    base_logits: torch.Tensor,
    prev_ids: torch.Tensor,
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
    temperatures: torch.Tensor,
    keys: torch.Tensor | None,
    lows: torch.Tensor | None,
    run_max_keys: torch.Tensor | None,
    stats: torch.Tensor,
    vocab_start: int = 0,
) -> None:
    """Launch over ``base_logits`` ``[num_tokens, vocab_size]`` (`LOGIT_DTYPES`,
    ids ``vocab_start`` on of W2) into ``keys``, ``lows``, ``run_max_keys``
    and ``stats`` (`launch_args`). The caller keeps the live previous IDs
    within the sampled op's 4 GiB byte-offset limit."""
    _run_compiled(
        *launch_args(
            base_logits,
            prev_ids,
            markov_w1,
            markov_w2,
            temperatures,
            keys,
            lows,
            run_max_keys,
            stats,
            vocab_start,
        ),
        torch.cuda.current_stream(),
    )
