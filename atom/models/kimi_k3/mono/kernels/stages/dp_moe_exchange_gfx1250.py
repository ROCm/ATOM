# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The two exchanges of a TP-sliced MoE under DP attention, inside gfx1250
kernels, over the ranks' symmetric (torch.symm_mem, MORI) receive banks.

Under DP attention every rank holds its own ``rows`` tokens. A TP-sliced MoE
needs every token on every rank, and gives back to each token's rank one
partial a rank. So the MoE section runs between two exchanges:

* ``build_row_gather``: every rank's packed rows -- the latent's MXFP4 words
  and E8M0 bytes, the 16 routes and their weights -- to every rank, unpacked
  there into the step's ``[ranks * rows, ...]`` arrays the fused MoE reads;
* ``build_scatter_reduce``: each rank's AITER ``moe_gather_reduce`` of its
  slice's expert rows, a token at a time, pushed to the token's own rank
  only, which sums the ranks' copies in rank order in fp32 (aiter's custom
  all-reduce's order) and rounds to bf16.

Lines are LL lines as in ``k2_allreduce_gfx1250``: 16 B with the launch's
epoch in them, so a poll needs no flag. The gather's carry three payload words
and the whole epoch; the reduce's seven bf16 and the epoch's low 16 bits.
Epochs count launches in ``MAX_CTAS`` counters per kernel, banks alternate by
the epoch's parity, and every rank launches the same kernels in the same order
(the K2 all-reduce's scheme): a bank is written again two launches on, after
every peer read it.

A kernel's CTAs either push or poll, never both: a CU with remote stores in
flight holds its loads back behind them, so a poll on the pushing CU would wait
out its own stores' round trip. The pollers each take a CU of their own (their
LDS reservation keeps a second CTA off it).
"""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Int32, Int64, T

from atom.models.kimi_k3.mono.config import LATENT, TOPK
from atom.models.kimi_k3.mono.kernels.stages.k2_allreduce_gfx1250 import (
    LINE7_ELEMENTS,
    LINE_WORDS,
    MAX_CTAS,
    PAYLOAD_WORDS,
    _pack,
    _poll_lines,
    _poll_lines7,
    _seven,
    _store_line_sys,
)
from atom.mono.device.ops import bf2_f32, bf16_round, load_ptr64, rsrc, traced
from atom.mono.runtime.abi import KernelAbi

THREADS = 256
# A poller CTA's LDS: more than half a CU's 320 KB, so no other CTA shares its CU.
POLLER_LDS_WORDS = 42 * 1024

# A packed row, in 3-word lines, each section starting on a line:
# the latent's FP4 (LATENT / 8 words), its E8M0 bytes (LATENT / 128 words),
# the routes (TOPK i32) and their weights (TOPK f32).
LATENT_WORDS = LATENT // 8
SCALE_WORDS = LATENT // 128
SECTIONS = (LATENT_WORDS, SCALE_WORDS, TOPK, TOPK)


def _lines(words: int) -> int:
    return -(-words // PAYLOAD_WORDS)


SECTION_LINES = tuple(_lines(w) for w in SECTIONS)
ROW_LINES = sum(SECTION_LINES)
ROW_WORDS = ROW_LINES * PAYLOAD_WORDS
# the first line of each section, and the end
SECTION_START = tuple(sum(SECTION_LINES[:i]) for i in range(len(SECTIONS) + 1))

# The scatter-reduce's lines: seven bf16 of a token's routed row.
REDUCE_LINES = LATENT // LINE7_ELEMENTS
assert LATENT % LINE7_ELEMENTS == 0

ROW_GATHER_ABI = KernelAbi(
    ("packed", "latent", "scales", "ids", "weights", "peers", "epochs", "rank")
)
SCATTER_REDUCE_ABI = KernelAbi(
    ("grouped", "ids", "weights", "routed", "peers", "epochs", "rank")
)


def packed_offset(section: int) -> int:
    """Word offset of ``section`` (0 latent, 1 scales, 2 ids, 3 weights) in a
    packed row."""
    return SECTION_START[section] * PAYLOAD_WORDS


def gather_bank_bytes(ranks: int, rows: int) -> int:
    """One rank's two gather banks: ``[bank][source][row][line]`` 16 B lines."""
    return 2 * ranks * rows * ROW_LINES * LINE_WORDS * 4


def scatter_bank_bytes(ranks: int, rows: int) -> int:
    """One rank's two scatter-reduce banks: ``[bank][source][row][line]``."""
    return 2 * ranks * rows * REDUCE_LINES * LINE_WORDS * 4


@dataclass(frozen=True)
class ExchangeKernel:
    name: str
    launcher: object
    grid: tuple[int]
    ctas: int
    abi: KernelAbi


def _epoch_of(epochs, bid):
    return fx.Int32(bo.buffer_load(rsrc(epochs), bid, vec_width=1, dtype=T.i32)) + 1


@traced
def _store_epochs(epochs, epoch, bid, tid, ctas):
    """Every counter congruent to this CTA modulo the grid takes the epoch: a
    launch with more CTAs reads the rest."""
    counter = bid + tid * ctas
    if counter < MAX_CTAS:
        bo.buffer_store(epoch, rsrc(epochs), counter)


def build_row_gather(ranks: int, rows: int) -> ExchangeKernel:
    """Every rank's ``rows`` packed rows (``ROW_WORDS`` words each: see
    ``packed_offset``) to every rank, unpacked into ``latent``
    ``[ranks * rows, LATENT_WORDS]``, ``scales`` ``[.., SCALE_WORDS]``, ``ids``
    and ``weights`` ``[.., TOPK]``, token ``source * rows + row``.

    Pusher CTAs each serve one destination (its peer base is wave-uniform),
    a line a thread, the line's words loaded before its store; poller CTAs a
    line a thread."""
    if ranks < 1 or rows < 1:
        raise ValueError("a row gather needs ranks and rows")
    own_lines = rows * ROW_LINES
    dest_ctas = -(-own_lines // THREADS)
    push_ctas = ranks * dest_ctas
    polls = ranks * own_lines
    poll_ctas = -(-polls // THREADS)
    ctas = push_ctas + poll_ctas
    if ctas > MAX_CTAS:
        raise ValueError(f"a row gather of {ranks} x {rows} rows takes {ctas} CTAs")
    bank_words = ranks * own_lines * LINE_WORDS
    name = f"k3_dp_moe_row_gather_r{ranks}_s{rows}"

    @fx.struct
    class Lds:
        hold: fx.Array[fx.Int32, POLLER_LDS_WORDS, 16]

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        packed: Int64,
        latent: Int64,
        scales: Int64,
        ids: Int64,
        weights: Int64,
        peers: Int64,
        epochs: Int64,
        rank: Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(fx.block_idx.x)
        epoch = _epoch_of(epochs, bid)
        bank = (epoch & 1) * bank_words
        if bid < push_ctas:
            destination = bid // dest_ctas
            line = (bid % dest_ctas) * THREADS + tid
            if line < own_lines:
                local = rsrc(packed)
                words = [
                    fx.Int32(
                        bo.buffer_load(
                            local, line * PAYLOAD_WORDS + w, vec_width=1, dtype=T.i32
                        )
                    )
                    for w in range_constexpr(PAYLOAD_WORDS)
                ]
                out = fx.Vector.from_elements(words + [epoch], fx.Int32)
                base = load_ptr64(peers, destination)
                at = fx.Int64(bank + (rank * own_lines + line) * LINE_WORDS) * 4
                _store_line_sys(base + at, out)
        else:
            lds = fx.SharedAllocator().allocate(Lds).peek()
            # the reservation is touched, so it is kept
            fx.ptr_store(fx.Int32(0), lds.hold.ptr + tid)
            index = (bid - push_ctas) * THREADS + tid
            if index < polls:
                mine = rsrc(load_ptr64(peers, rank))
                got = _poll_lines(mine, [bank + index * LINE_WORDS], epoch)
                token = index // ROW_LINES
                line = index % ROW_LINES
                _unpack(got, token, line, latent, scales, ids, weights)
        gpu.barrier()
        _store_epochs(epochs, epoch, bid, tid, ctas)

    @flyc.jit
    def launch(
        packed: Int64,
        latent: Int64,
        scales: Int64,
        ids: Int64,
        weights: Int64,
        peers: Int64,
        epochs: Int64,
        rank: Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kernel(packed, latent, scales, ids, weights, peers, epochs, rank).launch(
            grid=(ctas,), block=(THREADS,), stream=stream
        )

    ROW_GATHER_ABI.check(kernel, launch)
    return ExchangeKernel(name, launch, (ctas,), ctas, ROW_GATHER_ABI)


@traced
def _unpack(got, token, line, latent, scales, ids, weights):
    """A polled line's three words into its section's array: section ``s``
    holds lines ``SECTION_START[s] ..``, its last line's words past the
    section's width dropped."""
    for section, (target, width) in enumerate(
        zip((latent, scales, ids, weights), SECTIONS)
    ):
        first = SECTION_START[section]
        if (line >= first) & (line < SECTION_START[section + 1]):
            out = rsrc(target)
            for w in range_constexpr(PAYLOAD_WORDS):
                word = (line - first) * PAYLOAD_WORDS + w
                if word < width:
                    bo.buffer_store(fx.Int32(got[w]), out, token * width + word)


def build_scatter_reduce(
    ranks: int, rows: int, group: tuple[int, int] | None = None
) -> ExchangeKernel:
    """This rank's partial of every step token's routed row -- the fused MoE's
    ``grouped[token * TOPK + k]`` rows (BF16) weighted by ``weights[token]``
    (f32) and summed in route order in fp32 from zero, rounded to bf16:
    ``moe_gather_reduce`` -- pushed to the token's rank (token ``source * rows
    + row``), which sums every rank's copy of its own rows in rank order into
    ``routed[rows, LATENT]`` bf16.

    ``group`` (first expert, count): this rank's experts under an
    expert-parallel split (``build_moe``'s): a route to any other expert
    (``ids``) adds zero and its ``grouped`` row is not read into the sum.

    Pusher CTAs take a line of a token a thread (a CTA within one token's row,
    whose routes it stages in LDS); poller CTAs a line of an own row a
    thread."""
    tokens = ranks * rows
    pushes = tokens * REDUCE_LINES
    if REDUCE_LINES % THREADS:
        raise ValueError("a routed row's lines must fill whole CTAs")
    push_ctas = pushes // THREADS
    polls = rows * REDUCE_LINES
    poll_ctas = -(-polls // THREADS)
    ctas = push_ctas + poll_ctas
    if ctas > MAX_CTAS:
        raise ValueError(f"a scatter-reduce of {ranks} x {rows} rows takes {ctas} CTAs")
    own_lines = rows * REDUCE_LINES
    bank_words = ranks * own_lines * LINE_WORDS
    name = f"k3_dp_moe_scatter_reduce_r{ranks}_s{rows}" + (
        "" if group is None else f"_e{group[0]}x{group[1]}"
    )

    @fx.struct
    class Lds:
        routes: fx.Array[fx.Float32, TOPK, 16]
        mine: fx.Array[fx.Float32, TOPK, 16]
        hold: fx.Array[fx.Int32, POLLER_LDS_WORDS, 16]

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        grouped: Int64,
        ids: Int64,
        weights: Int64,
        routed: Int64,
        peers: Int64,
        epochs: Int64,
        rank: Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(fx.block_idx.x)
        lds = fx.SharedAllocator().allocate(Lds).peek()
        epoch = _epoch_of(epochs, bid)
        tag = epoch & fx.Int32(0xFFFF)
        bank = (epoch & 1) * bank_words
        if bid < push_ctas:
            # a CTA's lines lie in one token's row
            token = bid * THREADS // REDUCE_LINES
            if tid < TOPK:
                weight = fx.Float32(
                    bo.buffer_load(
                        rsrc(weights), token * TOPK + tid, vec_width=1, dtype=T.f32
                    )
                )
                if const_expr(group is not None):
                    expert = fx.Int32(
                        bo.buffer_load(
                            rsrc(ids), token * TOPK + tid, vec_width=1, dtype=T.i32
                        )
                    )
                    theirs = (expert < group[0]) | (expert >= group[0] + group[1])
                    # a NaN-free zero: the weight is the mask
                    weight = theirs.select(fx.Float32(0.0), weight)
                    fx.ptr_store(
                        theirs.select(fx.Int32(0), fx.Int32(1)).bitcast(fx.Float32),
                        lds.mine.ptr + tid,
                    )
                fx.ptr_store(weight, lds.routes.ptr + tid)
            gpu.barrier()
            line = (bid * THREADS + tid) % REDUCE_LINES
            column = line * LINE7_ELEMENTS
            source = rsrc(grouped)
            picks = [
                _seven(source, (token * TOPK + k) * LATENT + column)
                for k in range(TOPK)
            ]
            route_weights = [fx.ptr_load(lds.routes.ptr + k) for k in range(TOPK)]
            if const_expr(group is not None):
                # another group's row holds whatever it held: never summed
                mine = [
                    fx.ptr_load(lds.mine.ptr + k).bitcast(fx.Int32) != 0
                    for k in range(TOPK)
                ]
                picks = [
                    [m.select(v, fx.Float32(0.0)) for v in pick]
                    for m, pick in zip(mine, picks)
                ]
            sums = []
            for j in range_constexpr(LINE7_ELEMENTS):
                total = fx.Float32(0.0)
                for pick, weight in zip(picks, route_weights):
                    total = total + weight * (fx.Float32(0.0) + pick[j])
                sums.append(bf16_round(total))
            words = [_pack(sums[2 * w], sums[2 * w + 1]) for w in range(3)]
            words.append(
                (_pack(sums[6], fx.Float32(0.0)) & fx.Int32(0xFFFF)) | (tag << 16)
            )
            out = fx.Vector.from_elements(words, fx.Int32)
            owner = token // rows
            row = token % rows
            base = load_ptr64(peers, owner)
            at = (
                fx.Int64(
                    bank + (rank * own_lines + row * REDUCE_LINES + line) * LINE_WORDS
                )
                * 4
            )
            _store_line_sys(base + at, out)
        else:
            fx.ptr_store(fx.Int32(0), lds.hold.ptr + tid)
            index = (bid - push_ctas) * THREADS + tid
            if index < polls:
                mine = rsrc(load_ptr64(peers, rank))
                got = _poll_lines7(
                    mine,
                    [bank + (p * own_lines + index) * LINE_WORDS for p in range(ranks)],
                    tag,
                )
                reduced = None
                for p in range_constexpr(ranks):
                    copy = []
                    for w in range_constexpr(3):
                        copy.extend(bf2_f32(fx.Int32(got[p * LINE_WORDS + w])))
                    copy.append(bf2_f32(fx.Int32(got[p * LINE_WORDS + 3]))[0])
                    reduced = copy if p == 0 else [a + b for a, b in zip(reduced, copy)]
                _store_line7(rsrc(routed), index * LINE7_ELEMENTS, reduced)
        gpu.barrier()
        _store_epochs(epochs, epoch, bid, tid, ctas)

    @flyc.jit
    def launch(
        grouped: Int64,
        ids: Int64,
        weights: Int64,
        routed: Int64,
        peers: Int64,
        epochs: Int64,
        rank: Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kernel(grouped, ids, weights, routed, peers, epochs, rank).launch(
            grid=(ctas,), block=(THREADS,), stream=stream
        )

    SCATTER_REDUCE_ABI.check(kernel, launch)
    return ExchangeKernel(name, launch, (ctas,), ctas, SCATTER_REDUCE_ABI)


@traced
def _store_line7(out, element, values):
    """Seven fp32 values rounded to bf16 at bf16 ``element`` of ``out``: the
    whole pairs as words, the odd end alone (``k2_allreduce``'s
    ``_store_seven``, from fp32)."""
    rounded = [bf16_round(v) for v in values]
    if element % 2 == 0:
        for w in range_constexpr(3):
            bo.buffer_store(
                _pack(rounded[2 * w], rounded[2 * w + 1]), out, element // 2 + w
            )
        bo.buffer_store(
            rounded[6].to(fx.BFloat16), out, element + 6, offset_is_bytes=False
        )
    else:
        bo.buffer_store(rounded[0].to(fx.BFloat16), out, element, offset_is_bytes=False)
        for w in range_constexpr(3):
            bo.buffer_store(
                _pack(rounded[2 * w + 1], rounded[2 * w + 2]),
                out,
                (element + 1) // 2 + w,
            )
