# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The Markov GEMV of a wave's tile, as the sampled DSpark draft's kernels
compute it: ``l = base + W1[prev] @ W2^T`` of one `tile_ids`-id tile for 16
tokens -- the tables as a build addresses them (`Tables`), the tile's W2
rows as the MFMAs' A operands held in registers (`w2_operands`), a K step's
B quad of a token's ``W1[prev]`` row (`b_quad`), the products in K order
(`resident_gemv`, its B quads off the token's row in LDS), and the lane's
logits of the result (`lane_values`, `lane_logits_and_rare`) and their
plane words (`lane_plane_words`). `markov_logits_and_tile_stats`
computes every token's logits with it; a kernel that recomputes some of
them with the same operands gets every logit bit for bit alike.

Lane group G (``lane // 16``) of a wave holds ids ``8 G ..`` + 7 and
``tile_ids() / 2 + 8 G ..`` + 7 of the tile for token ``lane % 16``
(`tile_ids_of_lane`): a store of a token's lane groups is `tile_ids`
contiguous bytes, and so is a W2 load's of an id row. K step s of lane group
G is W2 / W1 columns ``32 s + k G`` .. + k - 1 on both sides, k the
`ops.MmaLayout.k_lane` (8 on a wave64, 16 on a wave32).
"""

from typing import NamedTuple

import flydsl.expr as fx
import torch
import triton
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir.dialects import arith
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import Float32, Int32, Int64, T

from atom.model_ops.spec_sampling.verify.layout import LogitFormat
from atom.model_ops.spec_sampling.verify.logits import is_nan_bits
from atom.mono.device import target
from atom.mono.device.halves import ashr2
from atom.mono.device.ops import (
    LOADS_STAY,
    WAVE64,
    ballot,
    bf_hi,
    bf_lo,
    byte_perm,
    mma_bf16,
    mma_f16,
    mma_layout,
    rsrc,
    wave_of,
)
from atom.mono.device.pointers import g_ld_words, raw

#: The widest Markov rank (W2's K) the resident GEMV is written for: a wave
#: holds the tile's W2 rows in registers whole (``markov_rank / 2`` VGPRs a
#: lane), the ``W1[prev]`` rows in LDS (`resident`). A target whose lanes hold
#: fewer VGPRs keeps W2 to half of them (`_resident_markov_rank`). Past it
#: `markov_logits_and_tile_stats` streams a group's K: both operands from
#: memory, pass by pass, the next pass's loads ahead of this one's MFMAs.
RESIDENT_MARKOV_RANK = 512
#: Columns a K step: a Markov rank not a multiple of it has its last step's
#: columns past the Markov rank masked to 0 on both operands (`k_tail_masks`).
K_STEP = 32
#: Ids a lane holds of its token's tile: two runs of 8 (`tile_ids_of_lane`).
LANE_IDS = 16
#: The base logits' dtypes the kernel reads, a build each
#: (`layout.logit_format`): each widened to fp32 exactly, the MFMAs'
#: first value.
LOGIT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
#: The Markov tables' dtypes (W1 and W2 alike), by the name its build
#: carries: the MFMA operands, whose products the fp32 accumulator holds
#: exactly.
TABLE_DTYPES = {torch.bfloat16: "bf16", torch.float16: "f16"}
#: Table bytes (`Tables.table_bytes` of its rows) from which a build reads W1
#: and W2 from 64-bit bases (``tables_int64_base``), not at 32-bit offsets
#: from the table's.
TABLE_OFFSET_BYTES = 2**31
NEG_INF = float("-inf")


def tile_ids() -> int:
    """Ids a wave's tile: the target's wave width, 16 tokens of `LANE_IDS`
    ids a lane (`ops.mma_layout`)."""
    return wave_of(None)


def matrix_tiles_per_wave() -> int:
    """The 16-row matrix tiles of a wave's tile: 4 on a wave64, 2 on a
    wave32."""
    return tile_ids() // 16


def _matrix_tiles_per_run() -> int:
    """The matrix tiles a lane's run of 8 ids spans: its C rows ``c_rows`` a
    tile (`ops.MmaLayout`), 2 on a wave64, 1 on a wave32."""
    return 8 // mma_layout().c_rows


def _element(matrix_tile, i):
    """The `tile_ids_of_lane` element of C value i of matrix tile
    ``matrix_tile``."""
    tile_c_rows, matrix_tiles_per_run = (
        mma_layout().c_rows,
        _matrix_tiles_per_run(),
    )
    return (
        8 * (matrix_tile // matrix_tiles_per_run)
        + tile_c_rows * (matrix_tile % matrix_tiles_per_run)
        + i
    )


def tile_ids_of_lane(lane):
    """The 16 tile ids (from the tile's first) lane ``lane`` holds of token
    ``lane % 16``: element ``element`` (`_element`) of the lane group
    ``lane // 16``'s two runs of 8, the second ``tile_ids() / 2`` ids past the
    first."""
    lane_group = lane // 16
    run = tile_ids() // 2
    return [
        8 * lane_group + element % 8 + run * (element // 8)
        for element in range(LANE_IDS)
    ]


def _mfma_a_row_tile_id(a_row, matrix_tile):
    """The tile id matrix tile ``matrix_tile``'s A row ``a_row`` stands for
    (`tile_ids_of_lane`): C row ``a_row`` is C value ``a_row % c_rows`` of
    lane group ``a_row // c_rows``."""
    tile_c_rows, matrix_tiles_per_run = (
        mma_layout().c_rows,
        _matrix_tiles_per_run(),
    )
    return (
        8 * (a_row // tile_c_rows)
        + tile_c_rows * (matrix_tile % matrix_tiles_per_run)
        + a_row % tile_c_rows
        + tile_ids() // 2 * (matrix_tile // matrix_tiles_per_run)
    )


def k_steps(markov_rank: int) -> int:
    """MFMA K steps a GEMV: the last one's columns past ``markov_rank``
    masked."""
    return triton.cdiv(markov_rank, K_STEP)


class Tables(NamedTuple):
    """The Markov tables as a build addresses them: ``markov_rank`` columns,
    each table's row stride in elements (``w1_stride`` / ``w2_stride``: the
    Markov rank itself where the rows are contiguous, else the launch's
    argument), whether every row starts on a word (``aligned``), the build's
    `ROW_LAYOUTS` entry, its `TABLE_DTYPES` name (``dtype_name``) and whether
    they are read from 64-bit bases (``tables_int64_base``,
    `TABLE_OFFSET_BYTES`)."""

    markov_rank: int
    w1_stride: object
    w2_stride: object
    aligned: bool
    layout: str
    dtype_name: str
    tables_int64_base: bool

    def table_bytes(self, num_rows, stride):
        """A table resource's bytes: the span of ``num_rows`` rows of
        ``stride`` (the last row ends at its ``markov_rank``-th element),
        rounded up to whole words where it can end mid-word -- the hardware
        drops a word that straddles a resource's end whole, the table's last
        bf16 with it (`logits.shard_resource` rounds alike)."""
        if self.layout == "c" and self.markov_rank % 2 == 0:
            return num_rows * self.markov_rank * 2
        if self.layout == "c":
            return (num_rows * self.markov_rank * 2 + 3) // 4 * 4
        return (((num_rows - 1) * stride + self.markov_rank) * 2 + 3) // 4 * 4


def row_layout(markov_rank: int, w1_stride: int, w2_stride: int) -> str:
    """The `ROW_LAYOUTS` entry of tables of ``markov_rank`` columns at these
    row strides (elements)."""
    if w1_stride == markov_rank and w2_stride == markov_rank:
        return "c"
    return "e" if w1_stride % 2 == 0 and w2_stride % 2 == 0 else "o"


def tables_of(
    markov_rank: int,
    layout: str,
    strides,
    dtype_name: str,
    tables_int64_base: bool,
) -> Tables:
    """A build's `Tables` at the (W1, W2) row ``strides`` the kernel reads
    (the Markov rank itself, fixed by the build, where the rows are
    contiguous)."""
    aligned = _aligned(markov_rank, layout)
    return Tables(markov_rank, *strides, aligned, layout, dtype_name, tables_int64_base)


def _aligned(markov_rank: int, layout: str) -> bool:
    """Whether every row of a build's tables starts on a word."""
    return markov_rank % 2 == 0 if layout == "c" else layout == "e"


def _resident_markov_rank() -> int:
    """The widest resident Markov rank on the target: `RESIDENT_MARKOV_RANK`,
    its W2 rows (``markov_rank / 2`` VGPRs a lane) at most half the lane's
    VGPRs (`target.vgprs_per_lane`)."""
    return min(RESIDENT_MARKOV_RANK, target.vgprs_per_lane())


def resident(markov_rank: int, layout: str = "c") -> bool:
    """Whether a wave holds the tile's W2 rows in registers and the group's
    ``W1[prev]`` rows sit in LDS, copied a word a lane: up to
    `_resident_markov_rank`, and only where every row starts on a word (an
    even Markov rank or stride; a copy cannot shift a row by half a word).
    Else `markov_logits_and_tile_stats` streams the group's K."""
    return markov_rank <= _resident_markov_rank() and _aligned(markov_rank, layout)


def lane_k_step_words(wave_size: int | None = None) -> int:
    """Words of a lane's K step operand (`ops.MmaLayout.k_lane` bf16) on a
    wave of ``wave_size`` lanes (the target's by default): 4 on a wave64, 8
    on a wave32."""
    return mma_layout(wave_size).k_lane // 2


#: `byte_perm` selectors of a word from two neighbours (lo, then hi): lo
#: itself, or its top half then hi's bottom half.
_WORD_ITSELF = 0x03020100
_WORD_PAST_HALF = 0x05040302


def _k_quad(table_rsrc, element_offset, aligned: bool):
    """The `lane_k_step_words` words (two bf16 each) from element
    ``element_offset`` of a table through ``table_rsrc``: 16-byte loads where
    every row starts on a word (``aligned``); else one word more from the one
    ``element_offset`` falls in, each word then taken from its two neighbours
    (the hardware's 16-byte loads want 4-byte aligned addresses)."""
    k_step_words = lane_k_step_words()
    word_offset = element_offset // 2
    quads = [
        fx.Vector(
            bo.buffer_load(
                table_rsrc,
                word_offset if quad_idx == 0 else word_offset + 4 * quad_idx,
                vec_width=4,
                dtype=T.i32,
            )
        )
        for quad_idx in range(k_step_words // 4)
    ]
    if aligned and k_step_words == 4:
        return quads[0]
    words = [quad[i] for quad in quads for i in range(4)]
    if aligned:
        return fx.Vector.from_elements(words, fx.Int32)
    words.append(
        fx.Int32(
            bo.buffer_load(
                table_rsrc, word_offset + k_step_words, vec_width=1, dtype=T.i32
            )
        )
    )
    selector = ((element_offset & 1) != 0).select(
        Int32(_WORD_PAST_HALF), Int32(_WORD_ITSELF)
    )
    return fx.Vector.from_elements(
        [byte_perm(words[i + 1], words[i], selector) for i in range(k_step_words)],
        fx.Int32,
    )


def k_tail_masks(lane, markov_rank: int):
    """The word masks of the last K step's operand of lane ``lane``
    (columns ``32 s + k G`` .. + k - 1, G its lane group and k the
    `ops.MmaLayout.k_lane`, both operands alike): a bf16 at a column past
    ``markov_rank`` cleared, the rest kept; None where the Markov rank fills
    its last step."""
    if markov_rank % K_STEP == 0:
        return None
    k_lane = mma_layout().k_lane
    columns = markov_rank - (
        K_STEP * (k_steps(markov_rank) - 1) + k_lane * (lane // 16)
    )
    return [
        (columns >= 2 * word_idx + 2).select(
            Int32(-1),
            (columns >= 2 * word_idx + 1).select(Int32(0xFFFF), Int32(0)),
        )
        for word_idx in range(k_lane // 2)
    ]


def masked(quad, masks):
    """``quad`` with its words ``& masks`` (None: as is)."""
    if masks is None:
        return quad
    return fx.Vector.from_elements(
        [quad[word_idx] & masks[word_idx] for word_idx in range(len(masks))],
        fx.Int32,
    )


def lane_values(accumulators):
    """The lane's 16 logits from its C values, in `tile_ids_of_lane` order."""
    tile_c_rows, matrix_tiles_per_run = (
        mma_layout().c_rows,
        _matrix_tiles_per_run(),
    )
    return [
        accumulators[
            matrix_tiles_per_run * (element // 8) + (element % 8) // tile_c_rows
        ][element % tile_c_rows]
        for element in range(LANE_IDS)
    ]


def max_of_lane_values(lane_logits):
    """The largest of the lane's ``lane_logits``, NaN if any is
    (``v_maximum3_f32``)."""
    top = lane_logits[0]
    for value in lane_logits[1:]:
        top = fx.max(top, value)
    return top


def lane_logits_and_rare(accumulators, rare_tile):
    """(the lane's logits off its ``accumulators``, `lane_values`; their
    largest, `max_of_lane_values`; whether the wave takes the rare arm,
    `nan_and_past_vocab_as_neg_inf`: ``rare_tile`` -- its tile ends inside
    the vocabulary or past it -- or a lane's largest NaN)."""
    lane_logits = lane_values(accumulators)
    top = max_of_lane_values(lane_logits)
    return lane_logits, top, rare_tile | (ballot(is_nan_bits(top.bitcast(Int32))) != 0)


def _nan_as_neg_inf(value):
    """-inf where ``value`` is NaN (``v_max_f32`` with -inf): no NaN is a
    tile's largest or adds to its sum, and its key is -inf's."""
    return Float32(arith.maxnumf(raw(value), raw(Float32(NEG_INF))))


def nan_and_past_vocab_as_neg_inf(
    lane_logits, lane_tile_ids, tile_first_id, vocab_size
):
    """Every one of the lane's ``lane_logits`` (its ids ``lane_tile_ids`` of
    the tile from ``tile_first_id``, `tile_ids_of_lane`), NaN and those of
    ids past ``vocab_size`` -inf: the rare arm, taken where a lane's largest
    is NaN or the tile ends inside the vocabulary; elsewhere it changes no
    bit."""
    return [
        (tile_first_id + lane_tile_id < vocab_size).select(
            _nan_as_neg_inf(value), Float32(NEG_INF)
        )
        for lane_tile_id, value in zip(lane_tile_ids, lane_logits)
    ]


def store_kept(value, buffer_rsrc, num_words, word_offset, keep):
    """Word(s) ``word_offset`` of the ``num_words``-word buffer resource
    ``buffer_rsrc`` <- ``value`` where ``keep``; elsewhere at word
    ``num_words``, past the buffer, where the hardware drops the store (no
    branch, no exec mask to hold)."""
    bo.buffer_store(value, buffer_rsrc, keep.select(word_offset, num_words))


def prev_id_words(token_idx, prev_ids_stride, int64_prev_ids: bool):
    """The word offset of token ``token_idx``'s previous id (two words an
    int64 id)."""
    return token_idx * prev_ids_stride * (2 if int64_prev_ids else 1)


def a_quads(w2_rsrc, first_w2_row, lane, tables: Tables, k_step, masks):
    """K step ``k_step``'s A operands of the matrix tiles of the tile's W2
    rows (``first_w2_row`` the tile's first), ``masks`` applied
    (`masked`)."""
    a_row = lane % 16
    column = mma_layout().k_lane * (lane // 16)
    return [
        masked(
            _k_quad(
                w2_rsrc,
                (first_w2_row + _mfma_a_row_tile_id(a_row, matrix_tile))
                * tables.w2_stride
                + K_STEP * k_step
                + column,
                tables.aligned,
            ),
            masks,
        )
        for matrix_tile in range(matrix_tiles_per_wave())
    ]


def w2_tile(w2, w2_rows, first_w2_row, tables: Tables):
    """The resource the tile's W2 rows (``first_w2_row`` the tile's first)
    are read through, rows past the table 0, and the tile's first row in it:
    the table's at 32-bit offsets, or (``tables.tables_int64_base``) the
    tile's own, its 64-bit base at ``first_w2_row``."""
    if const_expr(tables.tables_int64_base):
        tile_w2_rows = fx.max(fx.min(w2_rows - first_w2_row, tile_ids()), 0)
        tile_w2_address = w2 + Int64(first_w2_row) * Int64(tables.w2_stride) * 2
        # a strided span of no rows is no bytes, not one row short
        nbytes = (tile_w2_rows > 0).select(
            tables.table_bytes(tile_w2_rows, tables.w2_stride), 0
        )
        return rsrc(tile_w2_address, nbytes), 0
    return rsrc(w2, tables.table_bytes(w2_rows, tables.w2_stride)), first_w2_row


def w2_operands(w2, w2_rows, first_w2_row, lane, tables: Tables, tail, steps: range):
    """The tile's W2 rows as the matrix A operands of K steps ``steps``:
    ``[k_step][matrix_tile]``, rows past the table read 0 (`w2_tile`), the
    last step's ``tail`` masks (`k_tail_masks`) applied."""
    w2_rsrc, first_w2_row = w2_tile(w2, w2_rows, first_w2_row, tables)
    last_step = k_steps(tables.markov_rank) - 1
    return [
        a_quads(
            w2_rsrc,
            first_w2_row,
            lane,
            tables,
            k_step,
            tail if k_step == last_step else None,
        )
        for k_step in steps
    ]


def tile_elements(matrix_tile):
    """The `tile_ids_of_lane` elements of matrix tile ``matrix_tile``'s C
    values (`_element`)."""
    return [_element(matrix_tile, i) for i in range(mma_layout().c_rows)]


def widened(quads, logits: LogitFormat):
    """Every matrix tile's initial C values from a lane's 16-bit base logit
    words (two quads, a run's quad each: the lane group's ids ``8 G ..`` + 7
    of each run), bf16 by its bits, fp16 converted."""
    if const_expr(logits.name == "f16"):
        wide = [word_quad.bitcast(fx.Float16).to(fx.Float32) for word_quad in quads]
        return [
            fx.Vector.from_elements(
                [
                    wide[element // 8][element % 8]
                    for element in tile_elements(matrix_tile)
                ],
                fx.Float32,
            )
            for matrix_tile in range(matrix_tiles_per_wave())
        ]
    accumulators = []
    for matrix_tile in range_constexpr(matrix_tiles_per_wave()):
        lane_logits = []
        for i in range_constexpr(mma_layout().c_rows):
            element = _element(matrix_tile, i)
            word = quads[element // 8][(element % 8) // 2]
            lane_logits.append(bf_lo(word) if i % 2 == 0 else bf_hi(word))
        accumulators.append(fx.Vector.from_elements(lane_logits, fx.Float32))
    return accumulators


def mma_of(tables: Tables):
    """The matrix products' operand element type and the tile product of
    the tables' dtype (`ops.mma_bf16` / `ops.mma_f16`)."""
    if const_expr(tables.dtype_name == "f16"):
        return fx.Float16, mma_f16
    return fx.BFloat16, mma_bf16


def resident_gemv(
    operands, accumulators, token_row, lane, tables: Tables, tail, operands_ahead
):
    """``base + W1[prev] @ W2^T`` of the tile for 16 tokens, a C a matrix
    tile: ``accumulators`` their first values (the base logits), the tile's
    resident W2 ``operands`` (`w2_operands`) and each K step's B quad off
    the lane's token's ``W1[prev]`` row in LDS from ``token_row`` (its lane
    group's columns, the last step's ``tail`` masks applied, `masked`);
    ``operands_ahead``: the B quads ``depth`` steps ahead of their MFMAs, a
    step's next one read right after its MFMAs (as `key_walk` keeps keys in
    flight) and held there (`ops.LOADS_STAY`: else the scheduler hoists
    them as far as the occupancy's registers reach, past the tuple
    alignment the allocator then needs), ``depth`` the steps whose quads
    fill the registers a wave64's whole K does: every step on a wave64, half
    on a wave32, whose lane holds twice a step's words
    (`lane_k_step_words`); else each step's ahead of its own. Each
    accumulator's MFMAs in K order, so every kernel computing a logit here
    gets the same bits."""
    operand_type, mma = mma_of(tables)
    steps = k_steps(tables.markov_rank)
    depth = (
        max(1, steps * lane_k_step_words(WAVE64) // lane_k_step_words())
        if operands_ahead
        else 1
    )
    k_step_words = lane_k_step_words()
    vector_type = fx.Vector.make_type(k_step_words, fx.Int32)
    lane_row = token_row + k_step_words * (lane // 16)

    def b_operand_of(k_step):
        quad = fx.Vector(
            fx.ptr_load(lane_row + (K_STEP // 2) * k_step, result_type=vector_type)
        )
        return masked(quad, tail if k_step == steps - 1 else None).bitcast(operand_type)

    ahead = [b_operand_of(k_step) for k_step in range(depth)]
    for k_step in range_constexpr(steps):
        for matrix_tile in range_constexpr(matrix_tiles_per_wave()):
            accumulators[matrix_tile] = mma(
                operands[k_step][matrix_tile].bitcast(operand_type),
                ahead[k_step],
                accumulators[matrix_tile],
            )
        if const_expr(k_step + depth < steps):
            ahead.append(b_operand_of(k_step + depth))
            if const_expr(operands_ahead):
                rocdl.sched_barrier(LOADS_STAY)
    return accumulators


def b_quad(w1, prev_id, step_columns, tables: Tables, past_markov_rank: bool):
    """A K step's B operand from memory: ``W1[prev_id]``'s
    `ops.MmaLayout.k_lane` columns from the step's first plus the lane
    group's (``step_columns``), through the table's resource (``w1``), or
    (``tables.tables_int64_base``) by the lane's global loads from its row's
    64-bit base (``w1`` the table's address), where a step whose columns run
    past the Markov rank (``past_markov_rank``) reads each word past the
    row's last from that one instead: no load past the table, those columns
    masked."""
    k_step_column, column = step_columns
    if const_expr(not tables.tables_int64_base):
        return _k_quad(
            w1, prev_id * tables.w1_stride + k_step_column + column, tables.aligned
        )
    w1_row_address = w1 + Int64(prev_id) * Int64(tables.w1_stride) * 2
    address = w1_row_address + Int64((k_step_column + column) * 2)
    last_word_address = (
        (w1_row_address + (tables.markov_rank * 2 - 1)) & Int64(-4)
        if past_markov_rank
        else None
    )
    return _global_quad(address, tables.aligned, last_word_address)


def _global_quad(address, aligned: bool, last_word_address):
    """`_k_quad` by a lane's global loads from its 64-bit ``address``: its
    `lane_k_step_words` words themselves where they start on a word
    (``aligned``), else the one word more they span, recombined, the last the
    word of their last byte (words that start on a word span no more: the
    last is the one before it again, never a word past it);
    ``last_word_address`` (or None) the word a word past it is read from
    instead."""
    k_step_words = lane_k_step_words()
    word_address = address & Int64(-4)
    if const_expr(last_word_address is not None):
        spanned_words = k_step_words if aligned else k_step_words + 1
        words = [
            g_ld_words(fx.min(word_address + 4 * word_idx, last_word_address), 1, 4)
            for word_idx in range(spanned_words)
        ]
    else:
        words = []
        for quad_idx in range(k_step_words // 4):
            quad = g_ld_words(
                word_address if quad_idx == 0 else word_address + 16 * quad_idx, 4, 4
            )
            words += [quad[i] for i in range(4)]
        if const_expr(not aligned):
            words.append(
                g_ld_words((address + (4 * k_step_words - 1)) & Int64(-4), 1, 4)
            )
    if const_expr(aligned):
        return fx.Vector.from_elements(words, fx.Int32)
    selector = ((address & Int64(2)) != 0).select(
        Int32(_WORD_PAST_HALF), Int32(_WORD_ITSELF)
    )
    return fx.Vector.from_elements(
        [byte_perm(words[i + 1], words[i], selector) for i in range(k_step_words)],
        fx.Int32,
    )


def lane_plane_words(lane_logits):
    """The lane's 16 values as plane words, id 2k the low half of word k:
    (8 words of keys, 8 of the low halves). A pair's keys are the top halves
    of its fp32 bits, each flipped to its order (all bits of a negative's,
    the sign of the rest)."""
    keys, lows = [], []
    for k in range_constexpr(LANE_IDS // 2):
        even_bits = lane_logits[2 * k].bitcast(Int32)
        odd_bits = lane_logits[2 * k + 1].bitcast(Int32)
        top_halves = byte_perm(odd_bits, even_bits, 0x07060302)
        keys.append(top_halves ^ (ashr2(top_halves, 15) | Int32(-0x7FFF8000)))
        lows.append(byte_perm(odd_bits, even_bits, 0x05040100))
    return keys, lows


def span_bytes(table: torch.Tensor) -> int:
    """The bytes a table's rows span at its row stride (`Tables.table_bytes`
    before its rounding)."""
    rows, markov_rank = table.shape
    return ((rows - 1) * table.stride(0) + markov_rank) * table.element_size()
