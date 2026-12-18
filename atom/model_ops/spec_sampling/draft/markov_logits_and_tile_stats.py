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
to fill the CUs or a CTA's LDS does not hold the widest (`cta_grid`). A lane holds `LANE_IDS` ids of a token on either wave, and so
the W2 rows' registers ``markov_rank / 2`` VGPRs. A group's ``W1[prev]`` rows
(the MFMAs' B operand, every wave's), its base logits (the MFMAs'
accumulators' first value; a token's CTA tiles one copy through the token's
own resource, whatever the token stride, the tokens shared out over the
waves as the W1 rows are) and its tokens' temperatures (the epilogue's exp2
scale, `sampling_request.exp2_scale`) land in LDS by async copies one group
ahead, into the other of two buffers, as do the W1 rows' previous ids two
groups ahead (the first group's by scalar loads). The kernel's arguments are
read at its entry, one table (`KERNEL_ARGS`, `kernargs.stage_args`), so one
scalar wait goes ahead of the first group's copies: its tokens' base logits
and temperatures, the next group's ids, its own ids' scalar loads, the W2
stream's head (`_w2_head_steps`) in flight while they land, its W1 rows, then
the rest of the stream; its MFMAs wait for the copies and follow the rest as
it lands.

On gfx1250 (`ASYNC_LDS_ARCHS`) ``ops.lds_dma`` has no buffer DMA and copies
through registers, each copy landed before the next: the group's copies are
``global_load_async_to_lds`` there (`_async_copy`, landed at
``s_wait_asynccnt``), those of a token past the batch or of ids past the
vocabulary still through registers (their zeros). A pipelined build there
stages its planes and statistics in LDS (`_staged`): a group's epilogue
writes its tokens' rows, and the CTA stores each row whole a trip later
(``flush``), not each wave's 32-byte pieces of 16 rows.

That is a `resident` Markov rank's GEMV. Any other Markov rank (past
`_resident_markov_rank`, or odd) streams a group's K instead: both operands
from memory, pass by pass (`_gemv_streamed`), the copies carrying the base
and temperatures alone. A Markov rank short of a whole K step masks the last
step's columns past it on both operands (`_k_tail_masks`).

A build is a dtype each of the base logits (bf16, fp16 or fp32,
`LOGIT_DTYPES`) and of the tables (bf16 or fp16, `TABLE_DTYPES`): the MFMAs
of the tables' dtype, the base widened to fp32 exactly, so l is fp32 in every
build and everything past the GEMV reads it alike. Tables of
`TABLE_OFFSET_BYTES` or more are read from 64-bit bases
(``tables_int64_base``), not at 32-bit offsets from the table's: a W1 row's
copy and a tile's W2 rows through their own resources, a streamed group's
``W1[prev]`` quads by each lane's global loads (`_b_quad`).

Lane group G (``lane // 16``) of a wave holds ids ``8 G ..`` + 7 and
``tile_ids() / 2 + 8 G ..`` + 7 of the tile for token ``lane % 16``
(`_lane_tile_ids`): a store of a token's lane groups is `tile_ids` contiguous bytes,
and so is a W2 load's of an id row. K step s of lane group G is W2 / W1
columns ``32 s + k G`` .. + k - 1 on both sides, k the
`ops.MmaLayout.k_lane` (8 on a wave64, 16 on a wave32).

Per (token, id), each ``[num_tokens, plane_ids]`` int16 (`plane_ids` the
tiles' ids, a multiple of `tile_ids`):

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

The file runs past the 800-line soft ceiling: the GEMV's resident and
streamed forms, the planes and the tile statistics are stages of this one
kernel, read by no other, so they stay beside it.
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
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Float32, Int32, Int64, T, as_ir_value

from atom.model_ops.spec_sampling.draft.kernel_symbols import (
    ROW_LAYOUTS,
    planes_symbol,
)
from atom.model_ops.spec_sampling.sampling_request import exp2_scale
from atom.model_ops.spec_sampling.verify.layout import (
    LogitFormat,
    logit_format,
)
from atom.model_ops.spec_sampling.verify.logits import is_nan_bits, shard_resource
from atom.mono.device import target
from atom.mono.device.halves import ashr2, hi_u, lo_u, umax2
from atom.mono.device.kernargs import arg_fields, stage_args
from atom.mono.device.ops import (
    ballot,
    byte_perm,
    close_dma_group,
    hw_exp2,
    launcher,
    lds_bytes,
    lds_dma,
    mma_bf16,
    mma_f16,
    mma_layout,
    ordered_barrier,
    readlane,
    rsrc,
    traced,
    uniform,
    uniform_below,
    vector_memory_landed,
    wave_of,
    xshfl,
)
from atom.mono.device.pointers import g_ld_words, raw, scalar_load
from atom.mono.runtime.abi import kernarg_fields, python_signature
from atom.mono.runtime.code_objects import compute_units

#: The widest Markov rank (W2's K) the resident GEMV is written for: a wave
#: holds the tile's W2 rows in registers whole (``markov_rank / 2`` VGPRs a
#: lane), the ``W1[prev]`` rows in LDS (`resident`). A target whose lanes hold
#: fewer VGPRs keeps W2 to half of them (`_resident_markov_rank`). Past it a
#: group's K streams: both operands from memory, `PASS_STEPS` K steps a
#: pass, the next pass's loads ahead of this one's MFMAs (`_gemv_streamed`).
RESIDENT_MARKOV_RANK = 512
#: MFMA K steps (32 columns each) a streamed pass.
PASS_STEPS = 4
#: Columns a K step: a Markov rank not a multiple of it has its last step's
#: columns past the Markov rank masked to 0 on both operands (`_k_tail_masks`).
K_STEP = 32
#: Ids a lane holds of its token's tile: two runs of `RUN_IDS`.
LANE_IDS = 16
#: Consecutive ids a run: a lane's run, its largest key one entry of
#: ``run_max_keys``.
RUN_IDS = 8
#: Tokens a group (an MFMA tile's columns).
GROUP_TOKENS = 16
#: Words a (token, tile)'s statistics.
STAT_WORDS = 4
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
#: Words past a CTA's tiles of a token in LDS: a token's slot is 32 words
#: past a multiple of 64 banks, as one 16-bit tile's slot is, so the waves'
#: token reads (`_accumulators`) meet the banks alike.
BASE_TOKEN_SKEW = 32
#: The key of -inf: NaN, -inf and ids past the vocabulary. Every live key is
#: above it.
MASKED_KEY = 0x007F
#: Vector-memory stores a group's epilogue issues a wave (two key quads, two
#: low quads, the statistics), one more with the run maxima' word: the stores
#: the wait for the next group's inputs leaves in flight.
EPILOGUE_VMEM_STORES = 5
#: The kernel's arguments its entry reads (`kernargs.stage_args`): every one,
#: so a single scalar wait goes ahead of the first group's copies; the last,
#: ``run_max_keys``, a build with run maxima alone.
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
NEG_INF = float("-inf")
_CURRENT_STREAM = fx.Stream(None)


#: The targets whose group copies are gfx1250's ``global_load_async_to_lds``
#: (ASYNCcnt): ``ops.lds_dma`` has no buffer DMA there and copies through
#: registers, landed on return -- every copy a round trip, the group's
#: copies one after another.
ASYNC_LDS_ARCHS = frozenset({"gfx1250"})
_ASYNC_LDS_INTRINSICS = {
    4: "llvm.amdgcn.global.load.async.to.lds.b32",
    8: "llvm.amdgcn.global.load.async.to.lds.b64",
    16: "llvm.amdgcn.global.load.async.to.lds.b128",
}


def _async_lds() -> bool:
    """Whether the target's copies are async loads to LDS (`ASYNC_LDS_ARCHS`)."""
    return target.arch() in ASYNC_LDS_ARCHS


def _async_copy(address, lds, size: int, offset: int = 0):
    """``lds_dma``'s copy as gfx1250's async load to LDS: the lane's ``size``
    bytes at its own 64-bit global ``address`` + ``offset`` into ``lds`` +
    lane ``size`` + ``offset``, unchecked (the caller's source is in bounds),
    landed at ``s_wait_asynccnt`` (`_copies_landed`)."""
    lds_at = fx.Int32(fx.ptrtoint(lds)) + fx.Int32(gpu.lane_id()) * size + offset
    llvm.call_intrinsic(
        None,
        _ASYNC_LDS_INTRINSICS[size],
        [
            llvm.IntToPtrOp(
                ir.Type.parse("!llvm.ptr<1>"), as_ir_value(Int64(address) + offset)
            ).result,
            llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<3>"), as_ir_value(lds_at)).result,
            as_ir_value(Int32(0)),
            as_ir_value(Int32(0)),
        ],
        [],
        [],
    )


def _copies_landed():
    """This wave's async copies (`_async_copy`) landed, where the target
    has them."""
    if const_expr(_async_lds()):
        rocdl.s_wait_asynccnt(0)


#: Words past a staged plane row (a token's CTA ids of one plane) in LDS: a
#: lane group's quad stores of 16 tokens' rows meet the banks apart.
STAGE_ROW_SKEW = 4


def _staged(markov_rank: int, num_waves: int) -> bool:
    """Whether a build's planes stage through LDS (`_stage_words`): its
    epilogue's key and low quads land in a group's rows of the CTA's ids,
    a token a row, and the CTA stores each row whole a trip later
    (`flush`) -- in place of each wave's 32-byte pieces of 16 rows, partial
    lines the memory merges slowly. A pipelined build (its trips' barrier
    publishes the rows) on a target with async copies."""
    return _async_lds() and _is_pipelined(markov_rank, num_waves)


def _stage_row_words(num_waves: int) -> int:
    """A staged plane row: the CTA's ids of a token, 16 bits each, then
    `STAGE_ROW_SKEW`."""
    return num_waves * tile_ids() // 2 + STAGE_ROW_SKEW


def _stage_stat_row_words(num_waves: int) -> int:
    """A staged statistics row: a token's statistics of the CTA's tiles, then
    `STAGE_ROW_SKEW`."""
    return num_waves * STAT_WORDS + STAGE_ROW_SKEW


def _stage_words(num_waves: int) -> int:
    """A group's stage: its keys, then lows, then statistics, `GROUP_TOKENS`
    rows each."""
    return GROUP_TOKENS * (
        2 * _stage_row_words(num_waves) + _stage_stat_row_words(num_waves)
    )


def _lds_quad_store(lds, word, quad):
    """``quad`` (4 words) at word ``word`` of the LDS words ``lds``."""
    at = fx.Int32(fx.ptrtoint(lds)) + fx.Int32(word) * 4
    llvm.store(
        as_ir_value(quad),
        llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<3>"), as_ir_value(at)).result,
        alignment=16,
    )


def _lds_quad_load(lds, word):
    """The 4 words at word ``word`` of the LDS words ``lds``."""
    at = fx.Int32(fx.ptrtoint(lds)) + fx.Int32(word) * 4
    return fx.Vector(
        llvm.load(
            T.vec(4, T.i32),
            llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<3>"), as_ir_value(at)).result,
            alignment=16,
        )
    )


def max_cta_waves(markov_rank: int) -> int:
    """The most waves a CTA: two a SIMD where a wave's W2 operands fit
    beside the rest in half the register file, else one (fewer where its
    tiles leave CUs idle or a CTA's LDS does not hold it, `cta_grid`)."""
    return 8 if markov_rank <= 256 else 4


def _is_pipelined(markov_rank: int, num_waves: int) -> bool:
    """Whether a build of ``num_waves`` waves a CTA runs its groups as a
    pipeline: the widest (`max_cta_waves`), the only width whose CTAs can
    hold more than one group -- `cta_grid` takes a narrower one where every
    group has a token CTA of its own, so it has no next group to overlap, or
    where a CTA's LDS does not hold the widest (`_fitting_wave_counts`),
    whose groups then run one after another. A wave holding a SIMD alone has no other wave's work to hide its
    own; two a SIMD (Markov rank 256) neither, as the trip's barrier puts
    them in the same phase, their MFMAs never under each other's epilogue.
    It then reads a resident group's ``W1[prev]`` operands ahead of its
    MFMAs, and issues the next group's MFMAs before this group's epilogue, so
    the two run together; each accumulator's MFMAs in their order, every bit
    as without."""
    return num_waves == max_cta_waves(markov_rank)


def tile_ids() -> int:
    """Ids a wave's tile: the target's wave width, 16 tokens of `LANE_IDS`
    ids a lane (`ops.mma_layout`)."""
    return wave_of(None)


def _num_matrix_tiles() -> int:
    """The 16-row matrix tiles of a wave's tile: 4 on a wave64, 2 on a
    wave32."""
    return tile_ids() // 16


def _matrix_tiles_per_run() -> int:
    """The matrix tiles a lane's run of 8 ids spans: its C rows ``c_rows`` a
    tile (`ops.MmaLayout`), 2 on a wave64, 1 on a wave32."""
    return 8 // mma_layout().c_rows


def _element(matrix_tile, i):
    """The `_lane_tile_ids` element of C value i of matrix tile ``matrix_tile``."""
    tile_c_rows, matrix_tiles_per_run = (
        mma_layout().c_rows,
        _matrix_tiles_per_run(),
    )
    return (
        8 * (matrix_tile // matrix_tiles_per_run)
        + tile_c_rows * (matrix_tile % matrix_tiles_per_run)
        + i
    )


def _lane_tile_ids(lane):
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
    (`_lane_tile_ids`): C row ``a_row`` is C value ``a_row % c_rows`` of lane group
    ``a_row // c_rows``."""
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


def _k_steps(markov_rank: int) -> int:
    """MFMA K steps a group's GEMV: the last one's columns past
    ``markov_rank`` masked."""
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

    def table_bytes(self, rows, stride):
        """A table resource's bytes: the span of ``rows`` rows of ``stride``
        (the last row ends at its ``markov_rank``-th element), rounded up to
        whole words where it can end mid-word -- the hardware drops a word
        that straddles a resource's end whole, the table's last bf16 with it
        (`logits.shard_resource` rounds alike)."""
        if self.layout == "c" and self.markov_rank % 2 == 0:
            return rows * self.markov_rank * 2
        if self.layout == "c":
            return (rows * self.markov_rank * 2 + 3) // 4 * 4
        return (((rows - 1) * stride + self.markov_rank) * 2 + 3) // 4 * 4


def row_layout(markov_rank: int, w1_stride: int, w2_stride: int) -> str:
    """The `ROW_LAYOUTS` entry of tables of ``markov_rank`` columns at these
    row strides (elements)."""
    if w1_stride == markov_rank and w2_stride == markov_rank:
        return "c"
    return "e" if w1_stride % 2 == 0 and w2_stride % 2 == 0 else "o"


def _tables(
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
    Else the group's K streams (`_gemv_streamed`)."""
    return markov_rank <= _resident_markov_rank() and _aligned(markov_rank, layout)


def _w1_copies(markov_rank: int) -> int:
    """A resident ``W1[prev]`` row's copies into LDS, a wave a copy, a word
    a lane (twice the wave's columns): the last may run past the row (into
    the next, or past the table, read as 0); those columns are past the
    Markov rank, masked (`_k_tail_masks`)."""
    return triton.cdiv(markov_rank, 2 * wave_of(None))


def _embedding_row_lds_words(markov_rank: int) -> int:
    """An embedding row's words in LDS: its copies' columns, padded off the
    banks."""
    return (2 * wave_of(None) * _w1_copies(markov_rank) + 8) // 2


def _k_step_words() -> int:
    """Words of a lane's K step operand (`ops.MmaLayout.k_lane` bf16): 4 on
    a wave64, 8 on a wave32."""
    return mma_layout().k_lane // 2


#: `byte_perm` selectors of a word from two neighbours (lo, then hi): lo
#: itself, or its top half then hi's bottom half.
_WORD_ITSELF = 0x03020100
_WORD_PAST_HALF = 0x05040302


def _k_quad(table_rsrc, element_offset, aligned: bool):
    """The `_k_step_words` words (two bf16 each) from element
    ``element_offset`` of a table through ``table_rsrc``: 16-byte loads where
    every row starts on a word (``aligned``); else one word more from the one
    ``element_offset`` falls in, each word then taken from its two neighbours
    (the hardware's 16-byte loads want 4-byte aligned addresses)."""
    k_step_words = _k_step_words()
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


def _k_tail_masks(lane, markov_rank: int):
    """The word masks of the last K step's operand of lane ``lane``
    (columns ``32 s + k G`` .. + k - 1, G its lane group and k the
    `ops.MmaLayout.k_lane`, both operands alike): a bf16 at a column past
    ``markov_rank`` cleared, the rest kept; None where the Markov rank fills
    its last step."""
    if markov_rank % K_STEP == 0:
        return None
    k_lane = mma_layout().k_lane
    columns = markov_rank - (
        K_STEP * (_k_steps(markov_rank) - 1) + k_lane * (lane // 16)
    )
    return [
        (columns >= 2 * word_idx + 2).select(
            Int32(-1),
            (columns >= 2 * word_idx + 1).select(Int32(0xFFFF), Int32(0)),
        )
        for word_idx in range(k_lane // 2)
    ]


def _masked(quad, masks):
    """``quad`` with its words ``& masks`` (None: as is)."""
    if masks is None:
        return quad
    return fx.Vector.from_elements(
        [quad[word_idx] & masks[word_idx] for word_idx in range(len(masks))],
        fx.Int32,
    )


def _token_lane_offsets():
    """The xor offsets from a lane to the other lane groups holding its
    token's tile (16 on, within the wave)."""
    return [lane_offset for lane_offset in (16, 32) if lane_offset < tile_ids()]


def _tile_token_lanes(value, combine):
    """``value`` combined by ``combine`` over the lanes holding one token's
    tile (lanes ``t``, ``t + 16``, .. within the wave)."""
    for lane_offset in _token_lane_offsets():
        value = combine(value, xshfl(value, lane_offset))
    return value


def _lane_values(accumulators):
    """The lane's 16 logits from its C values, in `_lane_tile_ids` order."""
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


def _max_of_lane_values(lane_logits):
    """The largest of the lane's ``lane_logits``, NaN if any is
    (``v_maximum3_f32``)."""
    top = lane_logits[0]
    for value in lane_logits[1:]:
        top = fx.max(top, value)
    return top


def _nan_as_neg_inf(value):
    """-inf where ``value`` is NaN (``v_max_f32`` with -inf): no NaN is a
    tile's largest or adds to its sum, and its key is -inf's."""
    return Float32(arith.maxnumf(raw(value), raw(Float32(NEG_INF))))


def _store(value, buffer_rsrc, num_words, word_offset, keep):
    """Word(s) ``word_offset`` of the ``num_words``-word buffer resource
    ``buffer_rsrc`` <- ``value`` where ``keep``; elsewhere the store is aimed
    past the buffer, where the hardware drops it (no branch, no exec mask to
    hold)."""
    bo.buffer_store(value, buffer_rsrc, keep.select(word_offset, num_words))


def _w1_rows(markov_rank: int, layout: str, num_waves: int) -> int:
    """``W1[prev]`` rows a wave copies into LDS a group: none where the
    group's K streams (`_gemv_streamed`)."""
    return GROUP_TOKENS // num_waves if resident(markov_rank, layout) else 0


def _group_token(group, num_tokens, *offsets):
    """Group ``group``'s token ``offsets`` into it, each added to the
    group's first in turn, clamped into the batch."""
    token_idx = GROUP_TOKENS * group
    for offset in offsets:
        token_idx = token_idx + offset
    return fx.min(token_idx, num_tokens - 1)


def _prev_id_words(token_idx, prev_ids_stride, int64_prev_ids: bool):
    """The word offset of token ``token_idx``'s previous id (two words an
    int64 id)."""
    return token_idx * prev_ids_stride * (2 if int64_prev_ids else 1)


def _copy_prev_ids(
    sources, group, destination, lane, wave, num_waves: int, tables: Tables
):
    """The previous ids of this wave's tokens of group ``group`` into its LDS
    slot ``destination`` by one async copy, a token a lane: lane ``t`` token
    ``16 group + num_waves t + wave`` (clamped into the batch; lanes past the
    wave's tokens repeat them). A W1 row's copy reads its id off lane ``j``
    of the slot (`_copy_w1`); the first group's ids are scalar loads
    (`_first_prev_ids`). Through LDS, as the other inputs: an id in a scalar
    register a token holds a register a token across the group, and one in a
    vector register carried to the next group waits for every load in
    flight. No copy where the group's K streams (`_w1_rows`)."""
    prev_ids, prev_ids_stride, int64_prev_ids, num_tokens = sources
    tokens_per_wave = _w1_rows(tables.markov_rank, tables.layout, num_waves)
    if const_expr(tokens_per_wave > 0):
        token_idx = _group_token(
            group, num_tokens, num_waves * (lane % tokens_per_wave), wave
        )
        byte = _prev_id_words(token_idx, prev_ids_stride, int64_prev_ids) * 4
        if const_expr(_async_lds()):
            # the token clamped into the batch: in bounds
            _async_copy(prev_ids + Int64(byte), destination, 4)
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
        word_offset = _prev_id_words(token_idx, prev_ids_stride, int64_prev_ids)
        ids.append(scalar_load(prev_ids + Int64(word_offset * 4), Int32))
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
    num_waves: int,
):
    """This wave's ``W1[prev]`` rows of a group (``lane_prev_ids`` their ids,
    a token a lane, `_copy_prev_ids`) into the LDS rows ``embedding_buffer``
    by async copies (`_w1_copies`), a word a lane, a loop over the rows (no
    row's offsets held past its copy), each row's id read off its lane as the
    copy's scalar offset; where the last copy runs past the row, or the rows
    are strided, the table bounds the resource (``w1_rows`` rows); from
    64-bit bases (``tables.tables_int64_base``) each row's own resource
    bounds it."""
    w1_rsrc = None
    whole = (
        tables.layout == "c"
        and 2 * wave_of(None) * _w1_copies(tables.markov_rank) == tables.markov_rank
    )
    # gfx1250's async copies (`_async_copy`) where a row's copies end at its
    # end: no copy past the table, so no resource need bound them
    async_rows = whole and _async_lds()
    if const_expr(not tables.tables_int64_base and not async_rows):
        w1_rsrc = (
            rsrc(w1)
            if whole
            else rsrc(w1, tables.table_bytes(w1_rows, tables.w1_stride))
        )
    # not unrolled: an unrolled loop holds every row's offsets at once
    for j in range(
        Int32(0),
        Int32(_w1_rows(tables.markov_rank, tables.layout, num_waves)),
        1,
        unroll=1,
    ):
        _copy_w1_row(
            (w1, w1_rsrc, lane_prev_ids, embedding_buffer, async_rows),
            j,
            tables,
            lane,
            wave,
            num_waves,
        )


def _copy_w1_row(copy_sources, j, tables: Tables, lane, wave, num_waves: int):
    """`_copy_w1`'s row ``j`` of this wave (slot ``num_waves j + wave``), its
    id lane ``j`` of ``lane_prev_ids``: async copies from its row's address
    (``async_rows``), the table's resource ``w1_rsrc`` its id's row as the
    copies' scalar offset, or from 64-bit bases its own resource."""
    w1, w1_rsrc, lane_prev_ids, embedding_buffer, async_rows = copy_sources
    copies = _w1_copies(tables.markov_rank)
    copy_bytes = 4 * wave_of(None)
    lane_byte_offset = lane * 4
    prev_id = readlane(lane_prev_ids, j)
    embedding_slot = embedding_buffer + (
        num_waves * j + wave
    ) * _embedding_row_lds_words(tables.markov_rank)
    if const_expr(async_rows):
        row_address = (
            w1 + Int64(prev_id) * Int64(tables.w1_stride * 2) + Int64(lane_byte_offset)
        )
        for copy_idx in range_constexpr(copies):
            _async_copy(row_address, embedding_slot, 4, offset=copy_bytes * copy_idx)
    elif const_expr(tables.tables_int64_base):
        w1_row_start = w1 + Int64(prev_id) * Int64(tables.w1_stride) * 2
        w1_row_rsrc = rsrc(w1_row_start, tables.table_bytes(1, tables.w1_stride))
        for copy_idx in range_constexpr(copies):
            lds_dma(
                w1_row_rsrc,
                lane_byte_offset,
                embedding_slot,
                4,
                offset=copy_bytes * copy_idx,
            )
    else:
        for copy_idx in range_constexpr(copies):
            lds_dma(
                w1_rsrc,
                lane_byte_offset,
                embedding_slot,
                4,
                offset=copy_bytes * copy_idx,
                base=prev_id * (tables.w1_stride * 2),
            )


def _base_tile_words(logits: LogitFormat) -> int:
    """A tile's base logits of one token in LDS: `tile_ids` of them."""
    return tile_ids() * logits.bytes // 4


def _base_token_words(num_waves: int, logits: LogitFormat) -> int:
    """A token's slot in a base-logit buffer: the CTA's ``num_waves`` tiles,
    then `BASE_TOKEN_SKEW`."""
    return num_waves * _base_tile_words(logits) + BASE_TOKEN_SKEW


#: The bytes a lane's async copy moves at most (a dword quad); a piece it
#: does not divide moves a dword a copy (no copy of two dwords exists).
_DMA_PIECE = 16


@traced
def _copy_token_base_logits(
    sources, group, base_buffer, j, lane, wave, num_waves: int, logits: LogitFormat
):
    """`_copy_inputs`' token ``j`` of this wave (slot ``num_waves j + wave``):
    its base logits of the CTA's tiles into its slot of ``base_buffer``."""
    base, base_stride, _, num_tokens, cta_first_id, vocab_size = sources
    wave_size = wave_of(None)
    element_bytes = logits.bytes
    piece = num_waves * tile_ids() * element_bytes // wave_size
    lane_copy_bytes = _DMA_PIECE if piece % _DMA_PIECE == 0 else 4
    slot = num_waves * j + wave
    token_idx = GROUP_TOKENS * group + slot
    token_base_address = (
        base
        + Int64(token_idx) * base_stride * element_bytes
        + Int64(cta_first_id * element_bytes)
    )
    base_rsrc = shard_resource(
        token_base_address,
        (token_idx < num_tokens).select(vocab_size - cta_first_id, 0),
        logits,
    )
    destination_slot = base_buffer + slot * _base_token_words(num_waves, logits)
    pieces = max(piece // lane_copy_bytes, 1)
    if const_expr(_async_lds()):
        # async where the token is in the batch and the CTA's ids in the
        # vocabulary (the copy's every byte in bounds); else through
        # registers, its range check the zeros
        in_bounds = (token_idx < num_tokens) & (
            cta_first_id + pieces * wave_size * lane_copy_bytes // element_bytes
            <= vocab_size
        )
        if in_bounds:
            for piece_idx in range_constexpr(pieces):
                _async_copy(
                    token_base_address + Int64(lane * lane_copy_bytes),
                    destination_slot,
                    lane_copy_bytes,
                    offset=wave_size * lane_copy_bytes * piece_idx,
                )
        else:
            for piece_idx in range_constexpr(pieces):
                lds_dma(
                    base_rsrc,
                    lane * lane_copy_bytes,
                    destination_slot,
                    lane_copy_bytes,
                    offset=wave_size * lane_copy_bytes * piece_idx,
                )
    else:
        # a token of fewer bytes than a dword a lane (one bf16 tile a CTA)
        # copies a dword a lane, its tail into the token's skew
        for piece_idx in range_constexpr(pieces):
            lds_dma(
                base_rsrc,
                lane * lane_copy_bytes,
                destination_slot,
                lane_copy_bytes,
                offset=wave_size * lane_copy_bytes * piece_idx,
            )


@traced
def _copy_inputs(
    sources, group, destination, lane, wave, num_waves: int, logits: LogitFormat
):
    """Group ``group``'s inputs into the LDS buffers ``destination`` (base
    logits, temperatures) by async copies: each of this wave's tokens of the
    group (``16 group + num_waves j + wave``, a loop over them: no token's
    resource held past its copy) a copy of the CTA's tiles of it, every lane a
    piece (in copies of `_DMA_PIECE` bytes a lane, or of a dword where the
    piece is 8 bytes), through the token's own resource from the CTA's first
    id (`logits.shard_resource`), so no offset grows with the token
    stride or the batch, and every wave reads it; this wave's temperatures
    of the group, a token a lane. Tokens past the batch read 0 (base) or the
    last token (temperature), ids past the vocabulary 0. Through LDS, not
    registers: a register carried to the next group is copied at the loop's
    end, and the copy waits for every load in flight."""
    temperatures, num_tokens = sources[2], sources[3]
    base_buffer, temperature_buffer = destination
    for j in range(Int32(0), Int32(GROUP_TOKENS // num_waves), 1, unroll=1):
        _copy_token_base_logits(
            sources, group, base_buffer, j, lane, wave, num_waves, logits
        )
    temperature_token_idx = _group_token(group, num_tokens, lane)
    if const_expr(_async_lds()):
        # the token clamped into the batch: in bounds
        _async_copy(
            temperatures + Int64(temperature_token_idx * 4), temperature_buffer, 4
        )
    else:
        lds_dma(rsrc(temperatures), temperature_token_idx * 4, temperature_buffer, 4)


def _w2_loads_past_copies(markov_rank: int, layout: str) -> int:
    """`_w2_operands`' loads a lane issued behind the first group's copies
    (past `_w2_head_steps`): a 16-byte load a matrix tile's quad a K step
    where the W2 rows are resident (4 a step on either wave), none where
    they stream."""
    per_step = _num_matrix_tiles() * _k_step_words() // 4
    steps = _k_steps(markov_rank) - _w2_head_steps(markov_rank)
    return per_step * steps if resident(markov_rank, layout) else 0


def _a_quads(w2_rsrc, first_w2_row, lane, tables: Tables, k_step, masks):
    """K step ``k_step``'s A operands of the matrix tiles of the tile's W2
    rows (``first_w2_row`` the tile's first), ``masks`` applied
    (`_masked`)."""
    a_row = lane % 16
    column = mma_layout().k_lane * (lane // 16)
    return [
        _masked(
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
        for matrix_tile in range(_num_matrix_tiles())
    ]


def _w2_tile(w2, w2_rows, first_w2_row, tables: Tables):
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


def _w2_operands(w2, w2_rows, first_w2_row, lane, tables: Tables, tail, steps: range):
    """The tile's W2 rows as the matrix A operands of K steps ``steps``:
    ``[k_step][matrix_tile]``, rows past the table read 0 (`_w2_tile`), the
    last step's ``tail`` masks (`_k_tail_masks`) applied."""
    w2_rsrc, first_w2_row = _w2_tile(w2, w2_rows, first_w2_row, tables)
    last_step = _k_steps(tables.markov_rank) - 1
    return [
        _a_quads(
            w2_rsrc,
            first_w2_row,
            lane,
            tables,
            k_step,
            tail if k_step == last_step else None,
        )
        for k_step in steps
    ]


def _w2_head_steps(markov_rank: int) -> int:
    """The K steps of the W2 stream issued ahead of the first group's W1
    copies, in flight while the copies' scalar-loaded ids land
    (`_first_prev_ids`): the first half. vmcnt retires in order, so the
    barrier past the copies waits for them too; the rest, behind the copies,
    the first group's MFMAs follow as it lands."""
    return _k_steps(markov_rank) // 2


def _tile_elements(matrix_tile):
    """The `_lane_tile_ids` elements of matrix tile ``matrix_tile``'s C values
    (`_element`)."""
    return [_element(matrix_tile, i) for i in range(mma_layout().c_rows)]


def _accumulators(
    base_buffer, token_in_group, lane, num_waves: int, logits: LogitFormat
):
    """Every matrix tile's initial C values: the lane's base logits of its
    elements (`_tile_elements`) from the wave's tile ``base_buffer`` of
    the LDS tokens, widened to fp32: an fp32 token's C values of a tile are
    contiguous ids, loaded whole; a 16-bit token's a quad of each of the
    lane's two runs."""
    token_slot = base_buffer + token_in_group * _base_token_words(num_waves, logits)
    run = tile_ids() // 2
    if const_expr(logits.bytes == 4):
        float_vector_type = fx.Vector.make_type(mma_layout().c_rows, fx.Float32)
        lane_address = token_slot + 8 * (lane // 16)
        first_elements = [
            _tile_elements(matrix_tile)[0] for matrix_tile in range(_num_matrix_tiles())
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
    return _widened(quads, logits)


def _widened(quads, logits: LogitFormat):
    """Every matrix tile's initial C values from a lane's 16-bit base logit
    words (two quads, `_accumulators`): bf16 by its bits, fp16
    converted."""
    if const_expr(logits.name == "f16"):
        wide = [word_quad.bitcast(fx.Float16).to(fx.Float32) for word_quad in quads]
        return [
            fx.Vector.from_elements(
                [
                    wide[element // 8][element % 8]
                    for element in _tile_elements(matrix_tile)
                ],
                fx.Float32,
            )
            for matrix_tile in range(_num_matrix_tiles())
        ]
    accumulators = []
    for matrix_tile in range_constexpr(_num_matrix_tiles()):
        lane_logits = []
        for i in range_constexpr(mma_layout().c_rows):
            element = _element(matrix_tile, i)
            word = quads[element // 8][(element % 8) // 2]
            bits = (word << 16) if i % 2 == 0 else (word & Int32(-65536))
            lane_logits.append(bits.bitcast(Float32))
        accumulators.append(fx.Vector.from_elements(lane_logits, fx.Float32))
    return accumulators


def _mma(tables: Tables):
    """The matrix products' operand element type and the tile product of
    the tables' dtype (`ops.mma_bf16` / `ops.mma_f16`)."""
    if const_expr(tables.dtype_name == "f16"):
        return fx.Float16, mma_f16
    return fx.BFloat16, mma_bf16


def _gemv(
    operands,
    accumulators,
    embedding_buffer,
    token_in_group,
    lane,
    tables: Tables,
    tail,
    operands_ahead: bool,
):
    """The group's ``base + W1[prev] @ W2^T`` of the tile: a C a matrix
    tile, the group's embedding rows from LDS, the last step's ``tail`` masks
    applied; ``operands_ahead`` (an `_is_pipelined` build): every step's
    ``W1[prev]`` operands read ahead of its MFMAs."""
    operand_type, mma = _mma(tables)
    k_step_words = _k_step_words()
    k_step_vector_type = fx.Vector.make_type(k_step_words, fx.Int32)
    token_embedding = (
        embedding_buffer
        + token_in_group * _embedding_row_lds_words(tables.markov_rank)
        + k_step_words * (lane // 16)
    )
    steps = _k_steps(tables.markov_rank)

    def b_operand_of(k_step):
        return _masked(
            fx.Vector(
                fx.ptr_load(
                    token_embedding + 16 * k_step, result_type=k_step_vector_type
                )
            ),
            tail if k_step == steps - 1 else None,
        ).bitcast(operand_type)

    # a pipelined wave's every step's operands read ahead of its MFMAs, one
    # wait; else each step's ahead of its own
    ahead = (
        [b_operand_of(k_step) for k_step in range(steps)] if operands_ahead else None
    )
    for k_step in range_constexpr(steps):
        b_operand = ahead[k_step] if ahead else b_operand_of(k_step)
        for matrix_tile in range_constexpr(_num_matrix_tiles()):
            accumulators[matrix_tile] = mma(
                operands[k_step][matrix_tile].bitcast(operand_type),
                b_operand,
                accumulators[matrix_tile],
            )
    return accumulators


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
            _prev_id_words(token_idx, prev_ids_stride, int64_prev_ids),
            vec_width=1,
            dtype=T.i32,
        )
    )


def _pass_operands(
    operand_sources, lane, tables: Tables, first_k_step, num_steps: int, tail
):
    """K steps ``first_k_step`` .. + ``num_steps`` - 1 of a streamed group,
    flat: a step's A operands (`_a_quads`), then its B operand, ``W1[prev]``
    of the lane's token at the same columns; the last step's ``tail`` masks
    applied."""
    w2_rsrc, w1, first_w2_row, prev_id = operand_sources
    column = mma_layout().k_lane * (lane // 16)
    operands = []
    for i in range_constexpr(num_steps):
        masks = tail if i == num_steps - 1 else None
        operands += _a_quads(
            w2_rsrc, first_w2_row, lane, tables, first_k_step + i, masks
        )
        step_columns = (K_STEP * (first_k_step + i), column)
        operands.append(
            _masked(
                _b_quad(w1, prev_id, step_columns, tables, masks is not None), masks
            )
        )
    return operands


def _step_operands() -> int:
    """`_pass_operands`' operands a K step: the matrix tiles' A, then B."""
    return _num_matrix_tiles() + 1


def _b_quad(w1, prev_id, step_columns, tables: Tables, past_markov_rank: bool):
    """A streamed step's B operand: ``W1[prev_id]``'s `ops.MmaLayout.k_lane`
    columns from the step's first plus the lane group's (``step_columns``),
    through the table's resource (``w1``, `_streamed_operands`), or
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
    `_k_step_words` words themselves where they start on a word
    (``aligned``), else the one word more they span, recombined, the last the
    word of their last byte (words that start on a word span no more: the
    last is the one before it again, never a word past it);
    ``last_word_address`` (or None) the word a word past it is read from
    instead."""
    k_step_words = _k_step_words()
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


def _pass_products(operands, accumulators, tables: Tables):
    """The matrix products of `_pass_operands`' steps ``operands`` into
    ``accumulators``."""
    operand_type, mma = _mma(tables)
    accumulators = list(accumulators)
    num_matrix_tiles, operands_per_step = _num_matrix_tiles(), _step_operands()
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
    """`_gemv` where the tables are not `resident`: the group's K from memory
    (`_pass_operands`), every step's loads at once where they are at most
    two passes, else pass by pass (`_gemv_passes`)."""
    steps = _k_steps(tables.markov_rank)
    if steps <= 2 * PASS_STEPS:
        operands = _pass_operands(operand_sources, lane, tables, 0, steps, tail)
        return _pass_products(operands, accumulators, tables)
    return _gemv_passes(operand_sources, accumulators, lane, tables, tail)


@traced
def _gemv_passes(operand_sources, accumulators, lane, tables: Tables, tail):
    """A streamed group's K in passes of `PASS_STEPS` steps, the next pass's
    loads issued ahead of this one's MFMAs; the last pass the remaining
    steps, ``tail`` masked."""
    steps = _k_steps(tables.markov_rank)
    # (names bound out here must not be rebound in the loop body, or the
    # rewriter carries them as loop state)
    full_passes = (steps - 1) // PASS_STEPS
    operands_per_pass = _step_operands() * PASS_STEPS
    num_matrix_tiles = _num_matrix_tiles()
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
    rows' resource and first row in it (`_w2_tile`) and W1's resource (as
    tall as W2), or (``tables.tables_int64_base``) its address."""
    w2_rsrc, first_w2_row = _w2_tile(w2, w2_rows, first_w2_row, tables)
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
    """Group's GEMV of the tile: `_gemv` over the resident W2 operands and
    LDS ``W1[prev]`` rows, else `_gemv_streamed` (``gemv_operands``
    `_streamed_operands`'), the lane's token's previous id `_lane_prev_id` of
    ``prev_id_sources``."""
    if resident(tables.markov_rank, tables.layout):
        return _gemv(
            gemv_operands,
            accumulators,
            embedding_buffer,
            lane % 16,
            lane,
            tables,
            tail,
            operands_ahead,
        )
    prev_id = _lane_prev_id(*prev_id_sources, lane % 16)
    return _gemv_streamed((*gemv_operands, prev_id), accumulators, lane, tables, tail)


def _tile_stats(lane_logits, lane_top, lane_tile_ids, tile_first_global_id, scale):
    """(largest logit, sum exp2((l - max) scale), lowest global id at the
    largest) of the token's tile, its lane groups' (``lane_top`` the lane's
    largest of ``lane_logits``): a tile of none live has -inf, 0 and its
    first id."""
    top = _tile_token_lanes(lane_top, fx.max)
    shift = (top == NEG_INF).select(Float32(0.0), top)
    total = Float32(0.0)
    best = Int32(tile_ids())
    for element in range_constexpr(LANE_IDS - 1, -1, -1):
        total = total + hw_exp2((lane_logits[element] - shift) * scale)
        best = (lane_logits[element] == top).select(lane_tile_ids[element], best)
    best = _tile_token_lanes(best, fx.min)
    total = _tile_token_lanes(total, operator.add)
    return top, total, tile_first_global_id + best


def _plane_words(lane_logits):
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


def _run_max_key(run_keys):
    """The largest of a run's keys, its `RUN_IDS` // 2 key words: packed
    maxima of the halves, then the larger half."""
    pair_max = umax2(umax2(run_keys[0], run_keys[1]), umax2(run_keys[2], run_keys[3]))
    return fx.max(lo_u(pair_max), hi_u(pair_max))


def _run_max_word(keys, lane):
    """(the word of two adjacent runs' largest keys, the lower run's id first,
    lane ``lane`` stores; its word index in the token's tile). Lane group G
    holds runs G and G + NG of the tile (`_lane_tile_ids`, NG lane groups); it and
    lane group G ^ 1 swap one, so an even G stores runs G, G + 1 and an odd
    G runs G - 1 + NG, G + NG."""
    run_words = LANE_IDS // 2 // 2
    own = _run_max_key(keys[:run_words]) | (_run_max_key(keys[run_words:]) << 16)
    other = xshfl(own, 16)
    lane_group = lane // 16
    lane_groups = tile_ids() // 16
    odd = (lane_group & 1) != 0
    word = odd.select(
        byte_perm(own, other, 0x07060302), byte_perm(other, own, 0x05040100)
    )
    word_index = lane_group // 2 + odd.select(Int32(lane_groups // 2), Int32(0))
    return word, word_index


def _epilogue(
    lane_logits, lane_top, epilogue_context, outputs, fixed: bool, staging=None
):
    """The lane's logits of the group (``lane_logits``, `_lane_values`;
    ``lane_top`` their `_max_of_lane_values`): its plane words, its run
    maxima' word (`_run_max_word`; none where ``outputs``' ``run_max_keys`` is
    None, at build time) and, the first lane group's lane, its tile's
    statistics: `EPILOGUE_VMEM_STORES` stores, one more with the run maxima.
    ``fixed`` (build time): first NaN to -inf and, in the vocabulary's last
    tile, ids past it to -inf -- the rare path, taken where a lane's max is
    NaN or the tile ends in the vocabulary. ``staging`` (the group's stage,
    the wave and the CTA's waves; `_staged`): the plane quads and the
    statistics land in the stage's rows instead, stored by the kernel's
    ``flush``."""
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
    # a token's plane words: two ids a word of the tiles' (`plane_ids`)
    plane_words_per_token = num_tiles * (tile_ids() // 2)
    first_token = GROUP_TOKENS * group
    tokens_in_group = fx.min(num_tokens - first_token, GROUP_TOKENS)
    live = token_in_group < tokens_in_group
    lane_tile_ids = _lane_tile_ids(lane)
    if fixed:
        lane_logits = [
            (tile_first_id + lane_tile_id < vocab_size).select(
                _nan_as_neg_inf(value), Float32(NEG_INF)
            )
            for lane_tile_id, value in zip(lane_tile_ids, lane_logits)
        ]
        lane_top = _max_of_lane_values(lane_logits)
    top, total, best = _tile_stats(
        lane_logits, lane_top, lane_tile_ids, tile_first_global_id, scale
    )
    keys, lows = _plane_words(lane_logits)
    # a plane's words of the group's tokens, one resource: past them the
    # hardware drops the stores
    num_plane_words = tokens_in_group * plane_words_per_token
    word_offset = (
        token_in_group * plane_words_per_token + (tile_first_id + 8 * (lane // 16)) // 2
    )
    run = tile_ids() // 4
    if const_expr(staging is not None):
        # the group's stage (`_staged`): the token's row of each plane, the
        # wave's tile of it; the CTA stores the rows (`flush`)
        stage, wave, num_waves = staging
        row_words = _stage_row_words(num_waves)
        # a tile past the vocabulary (token past the group's) writes the last
        # row's ids of its own, past the planes: `flush` stores none of them
        row = fx.min(token_in_group, GROUP_TOKENS - 1)
        row_word = row * row_words + (wave * tile_ids() + 8 * (lane // 16)) // 2
        for plane_idx, half in enumerate((keys, lows)):
            for j in range_constexpr(2):
                quad = fx.Vector.from_elements(half[4 * j : 4 * j + 4], fx.Int32)
                _lds_quad_store(
                    stage,
                    plane_idx * GROUP_TOKENS * row_words + row_word + run * j,
                    quad,
                )
    for plane, half in (
        () if staging is not None else ((keys_out, keys), (lows_out, lows))
    ):
        plane_rsrc = rsrc(
            plane + Int64(first_token) * Int64(plane_words_per_token) * 4,
            num_plane_words * 4,
        )
        for j in range_constexpr(2):
            quad = fx.Vector.from_elements(half[4 * j : 4 * j + 4], fx.Int32)
            _store(quad, plane_rsrc, num_plane_words, word_offset + run * j, live)
    if const_expr(run_max_keys is not None):
        run_max, run_max_index = _run_max_word(keys, lane)
        # two run maxima a word: a token's plane_ids / RUN_IDS / 2 words
        run_max_words = num_tiles * (tile_ids() // (2 * RUN_IDS))
        num_run_max_words = tokens_in_group * run_max_words
        run_max_rsrc = rsrc(
            run_max_keys + Int64(first_token) * Int64(run_max_words) * 4,
            num_run_max_words * 4,
        )
        _store(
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
    num_stats_words = tokens_in_group * num_tiles * STAT_WORDS
    stats_rsrc = rsrc(
        stats + Int64(first_token) * Int64(num_tiles * STAT_WORDS) * 4,
        num_stats_words * 4,
    )
    if const_expr(staging is not None):
        # both lane groups hold the token's statistics: each writes them
        # (one value a word), to its token's row of the stage's statistics
        _lds_quad_store(
            stage,
            2 * GROUP_TOKENS * row_words
            + row * _stage_stat_row_words(num_waves)
            + wave * STAT_WORDS,
            stat,
        )
    else:
        lead = live & (lane < 16)
        _store(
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


def _lds_layout(markov_rank: int, layout: str, logits: LogitFormat, num_waves: int):
    """A build's LDS, an ``fx.struct`` (`ops.lds_bytes` its bytes): two
    buffers each of a group's ``W1[prev]`` rows and base logits
    (`_buffer_words`), its temperatures and the waves' previous ids."""
    wave_size = wave_of(None)
    embedding_buffer_words, base_buffer_words = _buffer_words(
        markov_rank, layout, logits, num_waves
    )
    # a streamed K keeps no W1 rows in LDS; an array holds a word at least
    embedding_array_words = max(2 * embedding_buffer_words, 1)
    # each wave's previous ids of a group, a slot a buffer (none streamed)
    id_words = 2 * num_waves * wave_size if embedding_buffer_words else 1
    # two groups' staged planes (`_staged`), a word at least
    stage_words = 2 * _stage_words(num_waves) if _staged(markov_rank, num_waves) else 1

    @fx.struct
    class LdsLayout:
        embedding_buffer: fx.Array[Int32, embedding_array_words, 16]
        base_buffer: fx.Array[Int32, 2 * base_buffer_words, 16]
        temperature_buffer: fx.Array[Int32, 2 * num_waves * wave_size, 16]
        ids: fx.Array[Int32, id_words, 16]
        stage: fx.Array[Int32, stage_words, 16]

    return LdsLayout


def _fitting_wave_counts(
    markov_rank: int, layout: str, logits: LogitFormat
) -> tuple[int, ...]:
    """The CTA wave counts a build takes on the target, widest first: those
    of `_cta_wave_counts` whose LDS (`_lds_layout`) a CTA holds
    (`target.cta_lds_bytes`)."""
    wave_counts = tuple(
        num_waves
        for num_waves in _cta_wave_counts(markov_rank)
        if lds_bytes(_lds_layout(markov_rank, layout, logits, num_waves))
        <= target.cta_lds_bytes()
    )
    assert wave_counts, (markov_rank, layout, logits.name)
    return wave_counts


@functools.cache
def _build(
    markov_rank: int,
    int64_prev_ids: bool,
    layout: str,
    logits: LogitFormat,
    table_dtype: str,
    tables_int64_base: bool,
    num_waves: int,
    has_run_maxima: bool,
):
    """The launcher for a Markov rank ``markov_rank`` (any: `resident`, else
    streamed), int64 previous ids where ``int64_prev_ids``; ``layout`` the
    tables' rows (`ROW_LAYOUTS`); ``logits`` the base logits' format,
    ``table_dtype`` the tables' dtype (`TABLE_DTYPES`); ``tables_int64_base``:
    the tables read from 64-bit bases (`TABLE_OFFSET_BYTES`); ``num_waves`` a
    CTA's waves, a tile each (`cta_grid`); ``has_run_maxima``: it stores
    ``run_max_keys`` too."""
    assert markov_rank >= 1 and layout in ROW_LAYOUTS, (markov_rank, layout)
    assert table_dtype in TABLE_DTYPES.values(), table_dtype
    assert num_waves in _fitting_wave_counts(markov_rank, layout, logits), (
        markov_rank,
        num_waves,
    )
    wave_size = wave_of(None)
    # a token's copy of the CTA's tiles is a dword a lane at least; past the
    # tiles it lands in the token's skew
    assert wave_size <= _base_token_words(num_waves, logits), num_waves
    tile_width = tile_ids()
    threads = wave_size * num_waves
    embedding_buffer_words, base_buffer_words = _buffer_words(
        markov_rank, layout, logits, num_waves
    )
    lds_struct = _lds_layout(markov_rank, layout, logits, num_waves)

    name = planes_symbol(
        markov_rank,
        int64_prev_ids,
        logits.name,
        table_dtype,
        tables_int64_base,
        layout,
        num_waves,
        has_run_maxima,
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
        stage_args(stage_context, KERNEL_ARGS[: len(KERNEL_ARGS) - 1 + has_run_maxima])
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
        token_in_group = lane % 16
        tables = _tables(
            markov_rank,
            layout,
            (w1_stride, w2_stride),
            table_dtype,
            tables_int64_base,
        )
        tail = _k_tail_masks(lane, markov_rank)
        tile = uniform(fx.block_idx.x * num_waves + wave)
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
        cta_first_id = fx.block_idx.x * (num_waves * tile_width)
        sources = (
            base,
            base_stride,
            temperatures,
            num_tokens,
            cta_first_id,
            vocab_size,
        )
        outputs = (
            keys_out,
            lows_out,
            args["run_max_keys"] if has_run_maxima else None,
            stats,
            num_tiles,
        )

        def buffers(buffer_idx):
            """Buffer ``buffer_idx``'s W1 rows, base logits (every wave's
            tiles of them) and this wave's temperatures."""
            return (
                lds.embedding_buffer.ptr + buffer_idx * embedding_buffer_words,
                lds.base_buffer.ptr + buffer_idx * base_buffer_words,
                lds.temperature_buffer.ptr
                + (buffer_idx * num_waves + wave) * wave_size,
            )

        def id_slot(buffer_idx):
            """This wave's previous ids slot of buffer ``buffer_idx``."""
            return lds.ids.ptr + (buffer_idx * num_waves + wave) * wave_size

        def copy_ids(group):
            """Group ``group``'s previous ids (clamped to the CTA's last
            group) into the slot group ``group`` reads (`_copy_prev_ids`)."""
            id_sources = (prev_ids, prev_ids_stride, int64_prev_ids, num_tokens)
            destination = id_slot(group % 2)
            _copy_prev_ids(
                id_sources,
                fx.min(group, last_group),
                destination,
                lane,
                wave,
                num_waves,
                tables,
            )

        def copy_next(group):
            """Group ``group + 1``'s copies, if the CTA has it, into the
            buffers group ``group`` does not read: its base logits and
            temperatures, then its W1 rows off the ids its slot holds; then
            group ``group + 2``'s ids into the slot group ``group``'s were
            read from."""
            if group + 1 < end_group:
                buffer_idx = (group + 1) % 2
                embedding_buffer, base_buffer, temperature_buffer = buffers(buffer_idx)
                if const_expr(embedding_buffer_words):
                    # the lane's word of `id_slot`, off its thread index: no
                    # wave-uniform slot base held for it
                    lane_prev_ids = fx.ptr_load(
                        lds.ids.ptr + buffer_idx * threads + tid
                    )
                _copy_inputs(
                    sources,
                    group + 1,
                    (base_buffer, temperature_buffer),
                    lane,
                    wave,
                    num_waves,
                    logits,
                )
                if const_expr(embedding_buffer_words):
                    _copy_w1(
                        w1,
                        w2_rows,
                        lane_prev_ids,
                        embedding_buffer,
                        tables,
                        lane,
                        wave,
                        num_waves,
                    )
            copy_ids(group + 2)
            close_dma_group()

        def gemv(group):
            embedding_buffer, base_buffer, _ = buffers(group % 2)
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
            temperature_buffer = buffers(group % 2)[2]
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
            lane_logits = _lane_values(accumulators)
            top = _max_of_lane_values(lane_logits)
            # NaN in the lane (its max NaN) or ids past the vocabulary
            if partial | (ballot(is_nan_bits(top.bitcast(Int32))) != 0):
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
            lane_logits = _lane_values(accumulators)
            top = _max_of_lane_values(lane_logits)
            # NaN in the lane (its max NaN), ids past the vocabulary or a tile
            # past it
            rare = rare_tile | (ballot(is_nan_bits(top.bitcast(Int32))) != 0)
            return lane_logits, top, epilogue_context, rare

        def gemv_beside_epilogue(group, previous, previous_scale):
            """Group ``group``'s GEMV (`gemv`) and group ``group - 1``'s
            epilogue of its accumulators ``previous`` at its exp2 scale
            ``previous_scale`` (`pipelined_epilogue_of`), each branch both:
            the MFMAs and the epilogue in one block, to run together."""
            lane_logits, top, epilogue_context, rare = pipelined_epilogue_of(
                group - 1, previous, previous_scale
            )
            staging = staging_of(group - 1)
            # bound ahead of the branch, so the rewriter carries its
            # rebinding in every arm out as the branch's results
            accumulators = previous
            if rare:
                accumulators = gemv(group)
                _epilogue(lane_logits, top, epilogue_context, outputs, True, staging)
            else:
                accumulators = gemv(group)
                _epilogue(lane_logits, top, epilogue_context, outputs, False, staging)
            # A branch's results come out as plain values: typed again.
            return [fx.Vector(value) for value in accumulators]

        staged = _staged(markov_rank, num_waves)

        def stage_of(group):
            """Group ``group``'s stage (`_staged`): one of two."""
            return lds.stage.ptr + (group % 2) * _stage_words(num_waves)

        def staging_of(group):
            """`_epilogue`'s staging of group ``group``: its stage, where the
            build stages its planes."""
            if const_expr(staged):
                return (stage_of(group), wave, num_waves)
            return None

        def flush(group):
            """Group ``group``'s staged rows (its stage published by a
            barrier past its epilogue) to the planes: this wave's tokens of
            the group (``num_waves i + wave``) a row a store of each plane,
            a lane's quad 8 ids; tokens past the batch, ids past the planes
            dropped."""
            stage = stage_of(group)
            row_words = _stage_row_words(num_waves)
            first_token = GROUP_TOKENS * group
            tokens_in_group = fx.min(num_tokens - first_token, GROUP_TOKENS)
            plane_words_per_token = num_tiles * (tile_ids() // 2)
            num_plane_words = tokens_in_group * plane_words_per_token
            # a row's quads (8 ids each), a lane each: a store covers
            # ``wave_size / row_quads`` rows
            row_quads = num_waves * tile_ids() // 8
            rows_a_store = wave_of(None) // row_quads
            quad = lane % row_quads
            lane_live = cta_first_id + 8 * quad < num_tiles * tile_ids()
            for plane_idx in range_constexpr(2):
                plane = (keys_out, lows_out)[plane_idx]
                plane_rsrc = rsrc(
                    plane + Int64(first_token) * Int64(plane_words_per_token) * 4,
                    num_plane_words * 4,
                )
                for k in range_constexpr(GROUP_TOKENS // num_waves // rows_a_store):
                    token = num_waves * (rows_a_store * k + lane // row_quads) + wave
                    words = _lds_quad_load(
                        stage,
                        (plane_idx * GROUP_TOKENS + token) * row_words + 4 * quad,
                    )
                    _store(
                        words,
                        plane_rsrc,
                        num_plane_words,
                        token * plane_words_per_token + cta_first_id // 2 + 4 * quad,
                        lane_live & (token < tokens_in_group),
                    )
            # the statistics: a row a token, a lane a tile of it (lane
            # ``num_waves i + c`` this wave's token i, the CTA's tile c)
            stat_rows = GROUP_TOKENS // num_waves
            stat_token = num_waves * (lane // num_waves) + wave
            cta_tile = lane % num_waves
            first_tile = fx.block_idx.x * num_waves
            stat = _lds_quad_load(
                stage,
                2 * GROUP_TOKENS * row_words
                + fx.min(stat_token, GROUP_TOKENS - 1)
                * _stage_stat_row_words(num_waves)
                + cta_tile * STAT_WORDS,
            )
            num_stats_words = tokens_in_group * num_tiles * STAT_WORDS
            stats_rsrc = rsrc(
                stats + Int64(first_token) * Int64(num_tiles * STAT_WORDS) * 4,
                num_stats_words * 4,
            )
            _store(
                stat,
                stats_rsrc,
                num_stats_words,
                (stat_token * num_tiles + first_tile + cta_tile) * STAT_WORDS,
                (lane // num_waves < stat_rows)
                & (stat_token < tokens_in_group)
                & (first_tile + cta_tile < num_tiles),
            )

        def stage_landed():
            """This wave's stage stores landed, ahead of the barrier that
            publishes them, where the build stages its planes."""
            if const_expr(staged):
                llvm.inline_asm(
                    None, [], "s_wait_dscnt 0", "~{memory}", has_side_effects=True
                )

        # the first group's base logits and temperatures, the next group's ids
        # into their slot, the first group's ids by scalar loads
        # (`_first_prev_ids`), the W2 stream's head (`_w2_head_steps`) while
        # they land, its W1 rows' copies, then the rest of the stream: vmcnt
        # retires in order, so the barrier waits for the copies and the head
        # alone, and the first group's MFMAs follow the rest as it lands
        embedding_buffer, base_buffer, temperature_buffer = buffers(first_group % 2)
        _copy_inputs(
            sources,
            first_group,
            (base_buffer, temperature_buffer),
            lane,
            wave,
            num_waves,
            logits,
        )
        copy_ids(first_group + 1)
        close_dma_group()
        if const_expr(embedding_buffer_words):
            id_sources = (prev_ids, prev_ids_stride, int64_prev_ids, num_tokens)
            ids = _first_prev_ids(id_sources, first_group, wave, num_waves, tables)
            first_w2_row = vocab_start + tile_first_id
            head_steps = range(_w2_head_steps(markov_rank))
            operands = _w2_operands(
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
            )
            close_dma_group()
            rest_steps = range(len(head_steps), _k_steps(markov_rank))
            operands += _w2_operands(
                w2, w2_rows, first_w2_row, lane, tables, tail, rest_steps
            )
        else:
            operands = _streamed_operands(
                w1, w2, w2_rows, vocab_start + tile_first_id, tables
            )
        vector_memory_landed(_w2_loads_past_copies(markov_rank, layout))
        _copies_landed()
        ordered_barrier()

        # the first group: its GEMV on every path into the loop, so no path
        # enters it with W2 loads in flight (the compiler's waits for them
        # would count the loop's copies); a tile past the vocabulary reads
        # tile 0's W2 rows and a CTA past its groups its last group's
        # inputs, and neither stores. The next group's copies issued past
        # its MFMAs, its epilogue past those
        accumulators = gemv(first_group)
        copy_next(first_group)
        if const_expr(_is_pipelined(markov_rank, num_waves)):
            # a group's epilogue beside the next group's MFMAs
            # (`gemv_beside_epilogue`), its accumulators carried a trip; its
            # scale read before the barrier, past which the next group's
            # copies land in its buffers
            trips = end_group - first_group - 1
            for trip, held in range(0, fx.Int64(trips), 1, init=accumulators):
                next_group = first_group + 1 + fx.Int32(trip)
                held_scale = group_scale(next_group - 1)
                # group ``next_group``'s copies and the ids after them landed:
                # past the first trip, the stores of the epilogue issued
                # behind them, if this wave's tile stored any
                if const_expr(_async_lds()):
                    # the copies count apart from the stores: the epilogues'
                    # stores stay in flight, no trip waits for them
                    _copies_landed()
                    stage_landed()
                elif tile_live & (fx.Int32(trip) > 0):
                    vector_memory_landed(0, EPILOGUE_VMEM_STORES + int(has_run_maxima))
                else:
                    vector_memory_landed(0)
                ordered_barrier()
                copy_next(next_group)
                if const_expr(staged):  # noqa: SIM102
                    # the group staged two trips back, published by this
                    # trip's barrier
                    if fx.Int32(trip) > 0:
                        flush(next_group - 2)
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
            if const_expr(staged):
                # the last trip's flush read this group's stage: every wave
                # past it before any writes it again
                ordered_barrier()
            if rare:
                _epilogue(lane_logits, top, epilogue_context, outputs, True, staging)
            else:
                _epilogue(lane_logits, top, epilogue_context, outputs, False, staging)
            if const_expr(staged):
                # the last two groups' stages, published together
                stage_landed()
                ordered_barrier()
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
                if const_expr(_async_lds()):
                    _copies_landed()
                elif tile_live:
                    vector_memory_landed(0, EPILOGUE_VMEM_STORES + int(has_run_maxima))
                else:
                    vector_memory_landed(0)
                ordered_barrier()
                copy_next(group)
                if tile_live:
                    epilogue(group, gemv(group))

    @launcher(name)
    def launch(
        base: Int64,
        base_stride: Int64,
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
    w2_bytes = tile_ids() * markov_rank * 2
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
) -> tuple[int, int, int]:
    """(groups a CTA, its waves, token CTAs) for ``num_tokens`` tokens of
    ``logits`` base logits and ``layout`` tables (`ROW_LAYOUTS`): of the CTA
    widths whose LDS the target holds (`_fitting_wave_counts`) the one with
    the most waves at work, then the most CUs, with the tokens over as many
    token CTAs as fill the CUs a CTA a CU: the widest of them unless its
    tiles leave CUs idle -- a narrower CTA puts a tile's W2 stream on a CU of
    its own (a wave a tile whatever the width, so every width's planes are
    alike, bit for bit). The width's token CTAs then `_token_ctas`'s."""
    num_groups = triton.cdiv(num_tokens, GROUP_TOKENS)
    wave_counts = _fitting_wave_counts(markov_rank, layout, logits)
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


def _span_bytes(table: torch.Tensor) -> int:
    """The bytes a table's rows span at its row stride (`Tables.table_bytes`
    before its rounding)."""
    rows, markov_rank = table.shape
    return ((rows - 1) * table.stride(0) + markov_rank) * table.element_size()


def launch_args(
    base_logits: torch.Tensor,
    prev_ids: torch.Tensor,
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
    temperatures: torch.Tensor,
    keys: torch.Tensor,
    lows: torch.Tensor,
    run_max_keys: torch.Tensor | None,
    stats: torch.Tensor,
    vocab_start: int = 0,
) -> tuple:
    """`markov_logits_and_tile_stats`' launcher and its arguments but the
    stream: the host side alone. ``base_logits``' tokens at any stride, of a
    `LOGIT_DTYPES` dtype; W1 and W2 of one `TABLE_DTYPES` dtype.
    ``temperatures`` ``[max_num_tokens]`` fp32, each token's (its exp2 scale
    `sampling_request.exp2_scale`'s). ``keys`` and ``lows``
    ``[max_num_tokens, plane_ids]`` int16, ``run_max_keys`` ``[max_num_tokens,
    plane_ids / RUN_IDS]`` int16 (None: a sampling that reads no run maxima,
    none stored), ``stats`` ``[max_num_tokens, num_tiles, 4]`` fp32,
    ``max_num_tokens`` >= ``num_tokens``: a batch of ``num_tokens`` fills the
    leading tokens of each. The Markov tables' rows at any stride
    (`row_layout`)."""
    num_tokens, vocab_size = base_logits.shape
    markov_rank = markov_w2.shape[1]
    assert markov_w1.stride(1) == 1 and markov_w2.stride(1) == 1
    layout = row_layout(markov_rank, markov_w1.stride(0), markov_w2.stride(0))
    num_tiles = tile_count(vocab_size)
    num_plane_ids = plane_ids(vocab_size)
    assert base_logits.stride(1) == 1
    has_run_maxima = run_max_keys is not None
    planes = [(keys, num_plane_ids), (lows, num_plane_ids)]
    if has_run_maxima:
        planes.append((run_max_keys, num_plane_ids // RUN_IDS))
    for plane, plane_width in planes:
        assert plane.dtype == torch.int16 and plane.is_contiguous()
        assert plane.shape[1] == plane_width and plane.shape[0] >= num_tokens
    assert stats.shape[1:] == (num_tiles, STAT_WORDS) and stats.is_contiguous()
    assert stats.shape[0] >= num_tokens
    # a group's plane stores, one resource from its first token
    assert GROUP_TOKENS * num_plane_ids * 2 < 2**31, num_plane_ids
    num_compute_units = compute_units(base_logits.device.index)
    logits = logit_format(base_logits.dtype)
    groups_per_cta, num_waves, token_ctas = cta_grid(
        num_tokens, num_tiles, markov_rank, num_compute_units, logits, layout
    )
    return (
        _build(
            markov_rank,
            prev_ids.dtype == torch.int64,
            layout,
            logits,
            TABLE_DTYPES[markov_w2.dtype],
            max(_span_bytes(markov_w1), _span_bytes(markov_w2)) >= TABLE_OFFSET_BYTES,
            num_waves,
            has_run_maxima,
        ),
        base_logits.data_ptr(),
        base_logits.stride(0),
        prev_ids.data_ptr(),
        prev_ids.stride(0),
        markov_w1.data_ptr(),
        markov_w2.data_ptr(),
        markov_w2.shape[0],
        temperatures.data_ptr(),
        keys.data_ptr(),
        lows.data_ptr(),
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


def markov_logits_and_tile_stats(
    base_logits: torch.Tensor,
    prev_ids: torch.Tensor,
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
    temperatures: torch.Tensor,
    keys: torch.Tensor,
    lows: torch.Tensor,
    run_max_keys: torch.Tensor | None,
    stats: torch.Tensor,
    vocab_start: int = 0,
) -> None:
    """Launch over ``base_logits`` ``[num_tokens, vocab_size]`` (`LOGIT_DTYPES`,
    ids ``vocab_start`` on of W2) into ``keys``, ``lows``, ``run_max_keys``
    and ``stats`` (`launch_args`)."""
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
