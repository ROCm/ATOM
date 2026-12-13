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
epoch in them, so a poll needs no flag. Builds of several widths share one set
of banks and counters (``bank_rows``: the widest step's rows): a bank's offset
is its parity times the widest step's bank, so a narrower step's bank 1 never
lands in a wider step's bank 0 that a slower rank may still be reading. The gather's carry three payload words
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
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int32, Int64, T, as_ir_value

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

ROW_PACK_ABI = KernelAbi(("latent", "ids", "weights", "packed"))
ROW_GATHER_ABI = KernelAbi(
    ("packed", "latent", "scales", "ids", "weights", "peers", "epochs", "rank")
)
# A row pack's CTA: a thread an MXFP4 block of the latent, then a thread a route.
PACK_BLOCKS = LATENT // 32
PACK_THREADS = PACK_BLOCKS + TOPK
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


def build_row_pack(rows: int) -> ExchangeKernel:
    """A rank's ``rows`` rows packed for ``build_row_gather`` (``packed``
    ``[rows, ROW_WORDS]`` i32): the latent (``latent`` BF16 ``[rows, LATENT]``,
    contiguous) as MXFP4 by Kimi's rule, the K3 mono front's -- a 32-value
    block's E8M0 code ``ceil(amax / 6)`` capped at 254
    (``moe_gfx1250._e8m0_roundup``), its values by ``2^(127 - code)`` to E2M1
    (``k2_front_tdm_gfx1250._fp4_word``: the hardware conversion, the software
    one at code 254) -- and the row's routes (``ids`` ``[rows, TOPK]`` i32, a
    pad row's -1) and their weights (``weights`` f32). A CTA a row."""
    from atom.models.kimi_k3.mono.kernels.stages.k2_front_tdm_gfx1250 import (
        _fp4_word,
    )
    from atom.models.kimi_k3.mono.kernels.stages.moe_gfx1250 import _e8m0_roundup

    name = f"k3_dp_moe_row_pack_s{rows}"
    scales_byte = packed_offset(1) * 4

    @flyc.kernel(name=name, known_block_size=[PACK_THREADS, 1, 1])
    def kernel(latent: Int64, ids: Int64, weights: Int64, packed: Int64):
        tid = fx.Int32(fx.thread_idx.x)
        row = fx.Int32(fx.block_idx.x)
        out = rsrc(packed)
        base = row * ROW_WORDS
        if tid < PACK_BLOCKS:
            source = rsrc(latent)
            words = []
            for q in range_constexpr(4):
                loaded = fx.Vector(
                    bo.buffer_load(
                        source,
                        row * (LATENT // 2) + tid * 16 + q * 4,
                        vec_width=4,
                        dtype=T.i32,
                    )
                )
                words.extend(fx.Int32(loaded[i]) for i in range(4))
            maximum_bits = fx.Int32(0)
            for word in words:
                maximum_bits = fx.max(maximum_bits, word & 0x7FFF)
                maximum_bits = fx.max(maximum_bits, (word >> 16) & 0x7FFF)
            code = _e8m0_roundup((maximum_bits << 16).bitcast(fx.Float32))
            reciprocal = ((fx.Int32(254) - code) << 23).bitcast(fx.Float32)
            for q in range_constexpr(4):
                bo.buffer_store(
                    _fp4_word(words[4 * q : 4 * q + 4], code, reciprocal),
                    out,
                    base + tid * 4 + q,
                )
            bo.buffer_store(fx.Int8(code), out, base * 4 + scales_byte + tid)
        if tid >= PACK_BLOCKS:
            k = tid - PACK_BLOCKS
            route = bo.buffer_load(rsrc(ids), row * TOPK + k, vec_width=1, dtype=T.i32)
            weight = bo.buffer_load(
                rsrc(weights), row * TOPK + k, vec_width=1, dtype=T.i32
            )
            bo.buffer_store(fx.Int32(route), out, base + packed_offset(2) + k)
            bo.buffer_store(fx.Int32(weight), out, base + packed_offset(3) + k)

    @flyc.jit
    def launch(
        latent: Int64,
        ids: Int64,
        weights: Int64,
        packed: Int64,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kernel(latent, ids, weights, packed).launch(
            grid=(rows,), block=(PACK_THREADS,), stream=stream
        )

    ROW_PACK_ABI.check(kernel, launch)
    return ExchangeKernel(name, launch, (rows,), rows, ROW_PACK_ABI)


def _fit(push_items: int, poll_items: int, push_groups: int = 1) -> tuple[int, ...]:
    """Items a thread (pushers, pollers) and the CTA counts that put a launch
    within ``MAX_CTAS`` CTAs, the fewest items a thread first: one each while
    that fits. ``push_groups``: pushers split into that many equal groups (a
    gather's destinations), each its own CTAs. Returns (push items a thread,
    push CTAs a group, poll items a thread, poll CTAs)."""
    options = sorted(
        ((per, poll_per) for per in range(1, 65) for poll_per in range(1, 65)),
        key=lambda pair: (max(pair), sum(pair)),
    )
    for per, poll_per in options:
        group_ctas = -(-push_items // (push_groups * THREADS * per))
        poll_ctas = -(-poll_items // (THREADS * poll_per))
        if push_groups * group_ctas + poll_ctas <= MAX_CTAS:
            return per, group_ctas, poll_per, poll_ctas
    raise ValueError(f"{push_items} pushes and {poll_items} polls do not fit")


def build_row_gather(
    ranks: int, rows: int, bank_rows: int | None = None
) -> ExchangeKernel:
    """Every rank's ``rows`` packed rows (``ROW_WORDS`` words each: see
    ``packed_offset``) to every rank, unpacked into ``latent``
    ``[ranks * rows, LATENT_WORDS]``, ``scales`` ``[.., SCALE_WORDS]``, ``ids``
    and ``weights`` ``[.., TOPK]``, token ``source * rows + row``.
    ``bank_rows``: the widest step's rows of the banks this build shares
    (``gather_bank_bytes(ranks, bank_rows)``); ``rows`` by default.

    Pusher CTAs each serve one destination (its peer base is wave-uniform),
    each thread loading all its lines' words before it stores the first: a
    load issued behind a remote store waits for that store's round trip.
    Poller CTAs take their lines in turn."""
    if ranks < 1 or rows < 1:
        raise ValueError("a row gather needs ranks and rows")
    own_lines = rows * ROW_LINES
    polls = ranks * own_lines
    per, dest_ctas, poll_per, poll_ctas = _fit(ranks * own_lines, polls, ranks)
    push_ctas = ranks * dest_ctas
    ctas = push_ctas + poll_ctas
    poll_stride = poll_ctas * THREADS
    bank_rows = rows if bank_rows is None else bank_rows
    if bank_rows < rows:
        raise ValueError(f"banks of {bank_rows} rows cannot take {rows}")
    bank_words = ranks * bank_rows * ROW_LINES * LINE_WORDS
    name = f"k3_dp_moe_row_gather_r{ranks}_s{rows}" + (
        "" if bank_rows == rows else f"_b{bank_rows}"
    )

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
            first = (bid % dest_ctas) * (THREADS * per) + tid
            local = rsrc(packed)
            lines = [first + i * THREADS for i in range_constexpr(per)]
            words = [
                [
                    fx.Int32(
                        bo.buffer_load(
                            local,
                            fx.min(line, own_lines - 1) * PAYLOAD_WORDS + w,
                            vec_width=1,
                            dtype=T.i32,
                        )
                    )
                    for w in range_constexpr(PAYLOAD_WORDS)
                ]
                for line in lines
            ]
            base = load_ptr64(peers, destination)
            for i in range_constexpr(per):
                if lines[i] < own_lines:
                    at = fx.Int64(bank + (rank * own_lines + lines[i]) * LINE_WORDS) * 4
                    _store_line_sys(
                        base + at, fx.Vector.from_elements(words[i] + [epoch], fx.Int32)
                    )
        else:
            lds = fx.SharedAllocator().allocate(Lds).peek()
            # the reservation is touched, so it is kept
            fx.ptr_store(fx.Int32(0), lds.hold.ptr + tid)
            mine = rsrc(load_ptr64(peers, rank))
            for i in range_constexpr(poll_per):
                index = (bid - push_ctas) * THREADS + tid + i * poll_stride
                if index < polls:
                    got = _poll_lines(mine, [bank + index * LINE_WORDS], epoch)
                    _unpack(
                        got,
                        index // ROW_LINES,
                        index % ROW_LINES,
                        latent,
                        scales,
                        ids,
                        weights,
                    )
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


ROW_GATHER_ROUTED_ABI = KernelAbi(
    (
        "own_latent",
        "logits",
        "bias",
        "valid",
        "latent",
        "scales",
        "ids",
        "weights",
        "peers",
        "epochs",
        "rank",
    )
)
# A routed gather's pusher: a group of four MXFP4 blocks a thread (one packed
# scale word), a row of the latent's groups.
PACK_GROUPS = LATENT // 128


def build_row_gather_routed(
    ranks: int, rows: int, bank_rows: int | None = None
) -> ExchangeKernel:
    """D's routing, ``build_row_pack`` and ``build_row_gather`` in one launch:
    every pusher CTA routes the own rows its lines cover (a wave a row,
    ``k2_dp_route_gfx1250.dp_route_row``: bit for bit D's production
    ``biased_grouped_topk``, a row at or past ``valid[0]`` ids -1 and weights
    0) and packs them (MXFP4 by Kimi's rule, ``build_row_pack``'s) into LDS,
    then pushes its lines from there as ``build_row_gather`` does; the pollers
    are ``build_row_gather``'s. A row is routed and packed by every
    destination's pushers alike: no hand-off between CTAs, no launch between
    the router and the exchange. ``own_latent`` BF16 ``[rows, LATENT]``,
    ``logits`` BF16 ``[rows, EXPERTS]``, ``bias`` FP32 ``[EXPERTS]``, ``valid``
    one i32 (the step's real rows)."""
    from atom.models.kimi_k3.mono.kernels.stages import k2_dp_route_gfx1250 as route
    from atom.models.kimi_k3.mono.kernels.stages.k2_front_tdm_gfx1250 import (
        _fp4_word,
    )
    from atom.models.kimi_k3.mono.kernels.stages.moe_gfx1250 import _e8m0_roundup

    if ranks < 1 or rows < 1:
        raise ValueError("a row gather needs ranks and rows")
    own_lines = rows * ROW_LINES
    polls = ranks * own_lines
    per, dest_ctas, poll_per, poll_ctas = _fit(ranks * own_lines, polls, ranks)
    push_ctas = ranks * dest_ctas
    ctas = push_ctas + poll_ctas
    poll_stride = poll_ctas * THREADS
    bank_rows = rows if bank_rows is None else bank_rows
    if bank_rows < rows:
        raise ValueError(f"banks of {bank_rows} rows cannot take {rows}")
    bank_words = ranks * bank_rows * ROW_LINES * LINE_WORDS
    # the own rows a pusher CTA's lines touch, at most
    cta_rows = min(rows, -(-(THREADS * per) // ROW_LINES) + 1)
    waves = THREADS // 32
    if cta_rows > waves:
        raise ValueError(f"{cta_rows} rows a pusher CTA: more than its waves")
    packed_words = cta_rows * ROW_WORDS
    if packed_words > POLLER_LDS_WORDS:
        raise ValueError("a routed gather's pusher LDS does not fit")
    sort_words = waves * route.ROUTE_WORDS
    # the packers: the waves past the routing ones (all of them when the
    # routing takes every wave), a thread a group of four MXFP4 blocks
    pack_waves = waves - cta_rows if cta_rows < waves else waves
    pack_first = cta_rows * 32 if cta_rows < waves else 0
    pack_items = cta_rows * PACK_GROUPS
    pack_rounds = -(-pack_items // (pack_waves * 32))
    name = f"k3_dp_moe_row_gather_routed_r{ranks}_s{rows}" + (
        "" if bank_rows == rows else f"_b{bank_rows}"
    )
    scales_word = packed_offset(1)

    @fx.struct
    class Lds:
        hold: fx.Array[fx.Int32, POLLER_LDS_WORDS, 16]
        # the routing waves' sort slots (``_ranked`` keeps f32 there)
        sort: fx.Array[fx.Float32, sort_words, 16]

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        own_latent: Int64,
        logits: Int64,
        bias: Int64,
        valid: Int64,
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
        lane = tid % 32
        wave = tid // 32
        epoch = _epoch_of(epochs, bid)
        bank = (epoch & 1) * bank_words
        lds = fx.SharedAllocator().allocate(Lds).peek()
        if bid < push_ctas:
            destination = bid // dest_ctas
            line0 = (bid % dest_ctas) * (THREADS * per)
            row0 = line0 // ROW_LINES
            packed = lds.hold.ptr
            red = lds.sort.ptr
            real = fx.Int32(
                bo.buffer_load(rsrc(valid), fx.Int32(0), vec_width=1, dtype=T.i32)
            )
            # the routes: a wave a row
            if wave < cta_rows:
                row = row0 + wave
                if row < rows:
                    expert = fx.Int32(-1)
                    weight = fx.Float32(0.0)
                    if row < real:
                        expert, weight = route.dp_route_row(
                            logits, bias, row, lane, red + wave * route.ROUTE_WORDS
                        )
                    if lane < TOPK:
                        at = packed + wave * ROW_WORDS
                        fx.ptr_store(expert, at + packed_offset(2) + lane)
                        fx.ptr_store(
                            weight.bitcast(fx.Int32), at + packed_offset(3) + lane
                        )
            # the latent, beside the routing (on its own waves where there are
            # any): a thread four MXFP4 blocks (128 values, a scale word)
            for g in range_constexpr(pack_rounds):
                item = tid - pack_first + g * (pack_waves * 32)
                local_row = item // PACK_GROUPS
                group = item % PACK_GROUPS
                row = row0 + local_row
                if (tid >= pack_first) & (item < pack_items) & (row < rows):
                    source = rsrc(own_latent)
                    codes = fx.Int32(0)
                    at = packed + local_row * ROW_WORDS
                    for b in range_constexpr(4):
                        block = group * 4 + b
                        words = []
                        for q in range_constexpr(4):
                            loaded = fx.Vector(
                                bo.buffer_load(
                                    source,
                                    row * (LATENT // 2) + block * 16 + q * 4,
                                    vec_width=4,
                                    dtype=T.i32,
                                )
                            )
                            words.extend(fx.Int32(loaded[i]) for i in range(4))
                        maximum_bits = fx.Int32(0)
                        for word in words:
                            maximum_bits = fx.max(maximum_bits, word & 0x7FFF)
                            maximum_bits = fx.max(maximum_bits, (word >> 16) & 0x7FFF)
                        code = _e8m0_roundup((maximum_bits << 16).bitcast(fx.Float32))
                        reciprocal = ((fx.Int32(254) - code) << 23).bitcast(fx.Float32)
                        for q in range_constexpr(4):
                            fx.ptr_store(
                                _fp4_word(words[4 * q : 4 * q + 4], code, reciprocal),
                                at + block * 4 + q,
                            )
                        codes = codes | ((code & 0xFF) << (8 * b))
                    fx.ptr_store(codes, at + scales_word + group)
            gpu.barrier()
            base = load_ptr64(peers, destination)
            for i in range_constexpr(per):
                line = line0 + tid + i * THREADS
                if line < own_lines:
                    local = line - row0 * ROW_LINES
                    words = [
                        fx.ptr_load(packed + local * PAYLOAD_WORDS + w)
                        for w in range_constexpr(PAYLOAD_WORDS)
                    ]
                    at = fx.Int64(bank + (rank * own_lines + line) * LINE_WORDS) * 4
                    _store_line_sys(
                        base + at, fx.Vector.from_elements(words + [epoch], fx.Int32)
                    )
        else:
            # the reservation is touched, so it is kept
            fx.ptr_store(fx.Int32(0), lds.hold.ptr + tid)
            mine = rsrc(load_ptr64(peers, rank))
            for i in range_constexpr(poll_per):
                index = (bid - push_ctas) * THREADS + tid + i * poll_stride
                if index < polls:
                    got = _poll_lines(mine, [bank + index * LINE_WORDS], epoch)
                    _unpack(
                        got,
                        index // ROW_LINES,
                        index % ROW_LINES,
                        latent,
                        scales,
                        ids,
                        weights,
                    )
        gpu.barrier()
        _store_epochs(epochs, epoch, bid, tid, ctas)

    @flyc.jit
    def launch(
        own_latent: Int64,
        logits: Int64,
        bias: Int64,
        valid: Int64,
        latent: Int64,
        scales: Int64,
        ids: Int64,
        weights: Int64,
        peers: Int64,
        epochs: Int64,
        rank: Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kernel(
            own_latent, logits, bias, valid, latent, scales, ids, weights, peers,
            epochs, rank,
        ).launch(grid=(ctas,), block=(THREADS,), stream=stream)  # fmt: skip

    ROW_GATHER_ROUTED_ABI.check(kernel, launch)
    return ExchangeKernel(name, launch, (ctas,), ctas, ROW_GATHER_ROUTED_ABI)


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


@traced
def _routed_line(grouped, ids, weights, token, line, group):
    """This rank's partial of ``token``'s routed line ``line`` (seven bf16):
    ``moe_gather_reduce``'s weighted route sum in route order in fp32 from
    zero, each sum rounded to bf16. With ``group``, another group's route adds
    zero and its ``grouped`` row's value is not taken. Returns the line's
    payload words (three pairs and the seventh value's bits)."""
    column = line * LINE7_ELEMENTS
    source = rsrc(grouped)
    picks = [_seven(source, (token * TOPK + k) * LATENT + column) for k in range(TOPK)]
    route_weights = [
        fx.Float32(
            bo.buffer_load(rsrc(weights), token * TOPK + k, vec_width=1, dtype=T.f32)
        )
        for k in range(TOPK)
    ]
    if const_expr(group is not None):
        for k in range_constexpr(TOPK):
            expert = fx.Int32(
                bo.buffer_load(rsrc(ids), token * TOPK + k, vec_width=1, dtype=T.i32)
            )
            mine = (expert >= group[0]) & (expert < group[0] + group[1])
            # a NaN-free zero: another group's row holds whatever it held
            route_weights[k] = mine.select(route_weights[k], fx.Float32(0.0))
            picks[k] = [mine.select(v, fx.Float32(0.0)) for v in picks[k]]
    sums = []
    for j in range_constexpr(LINE7_ELEMENTS):
        total = fx.Float32(0.0)
        for pick, weight in zip(picks, route_weights):
            total = total + weight * (fx.Float32(0.0) + pick[j])
        sums.append(bf16_round(total))
    words = [_pack(sums[2 * w], sums[2 * w + 1]) for w in range(3)]
    words.append(_pack(sums[6], fx.Float32(0.0)) & fx.Int32(0xFFFF))
    return words


def _live(ids, token):
    """Whether ``token`` is a scheduled row: a pad row's routes are all -1."""
    first = fx.Int32(bo.buffer_load(rsrc(ids), token * TOPK, vec_width=1, dtype=T.i32))
    return first >= 0


def build_scatter_reduce(
    ranks: int,
    rows: int,
    group: tuple[int, int] | None = None,
    bank_rows: int | None = None,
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

    A pad row (routes all -1: rows at or past a rank's scheduled count) is
    neither pushed nor polled; its ``routed`` row is zero. ``bank_rows``: as
    ``build_row_gather``'s (``scatter_bank_bytes(ranks, bank_rows)``).

    Pushers take their (token, line) items in turn, computing every item's
    words before the first remote store; pollers their own rows' lines."""
    tokens = ranks * rows
    pushes = tokens * REDUCE_LINES
    own_lines = rows * REDUCE_LINES
    per, push_ctas, poll_per, poll_ctas = _fit(pushes, own_lines)
    ctas = push_ctas + poll_ctas
    push_stride = push_ctas * THREADS
    poll_stride = poll_ctas * THREADS
    bank_rows = rows if bank_rows is None else bank_rows
    if bank_rows < rows:
        raise ValueError(f"banks of {bank_rows} rows cannot take {rows}")
    bank_words = ranks * bank_rows * REDUCE_LINES * LINE_WORDS
    name = (
        f"k3_dp_moe_scatter_reduce_r{ranks}_s{rows}"
        + ("" if group is None else f"_e{group[0]}x{group[1]}")
        + ("" if bank_rows == rows else f"_b{bank_rows}")
    )

    @fx.struct
    class Lds:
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
            items = [bid * THREADS + tid + i * push_stride for i in range(per)]
            tokens_of = [fx.min(q, pushes - 1) // REDUCE_LINES for q in items]
            live = [(q < pushes) & _live(ids, t) for q, t in zip(items, tokens_of)]
            words = []
            for i in range_constexpr(per):
                # a pad row's grouped rows were never written: not read
                w0 = w1 = w2 = w3 = fx.Int32(0)
                if live[i]:
                    w0, w1, w2, w3 = _routed_line(
                        grouped, ids, weights, tokens_of[i], items[i] % REDUCE_LINES,
                        group,
                    )  # fmt: skip
                words.append([w0, w1, w2, w3])
            for i in range_constexpr(per):
                if live[i]:
                    token = tokens_of[i]
                    line = items[i] % REDUCE_LINES
                    out = words[i][:3] + [words[i][3] | (tag << 16)]
                    at = (
                        fx.Int64(
                            bank
                            + (rank * own_lines + (token % rows) * REDUCE_LINES + line)
                            * LINE_WORDS
                        )
                        * 4
                    )
                    _store_line_sys(
                        load_ptr64(peers, token // rows) + at,
                        fx.Vector.from_elements(out, fx.Int32),
                    )
        else:
            fx.ptr_store(fx.Int32(0), lds.hold.ptr + tid)
            mine = rsrc(load_ptr64(peers, rank))
            for i in range_constexpr(poll_per):
                index = (bid - push_ctas) * THREADS + tid + i * poll_stride
                if index < own_lines:
                    row = index // REDUCE_LINES
                    reduced = [fx.Float32(0.0)] * LINE7_ELEMENTS
                    if _live(ids, rank * rows + row):
                        got = _poll_lines7(
                            mine,
                            [
                                bank + (p * own_lines + index) * LINE_WORDS
                                for p in range(ranks)
                            ],
                            tag,
                        )
                        reduced = _rank_sum(got, ranks)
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


def _rank_sum(got, ranks):
    """Every source's copy of a seven-element line summed in rank order in
    fp32 from rank 0's (aiter's custom all-reduce's order)."""
    reduced = None
    for p in range_constexpr(ranks):
        copy = []
        for w in range_constexpr(3):
            copy.extend(bf2_f32(fx.Int32(got[p * LINE_WORDS + w])))
        copy.append(bf2_f32(fx.Int32(got[p * LINE_WORDS + 3]))[0])
        reduced = copy if p == 0 else [a + b for a, b in zip(reduced, copy)]
    return reduced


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


# ---------------------------------------------------------------------------
# The scatter-reduce in bulk: dense partial rows and one flag a source.
#
# The LL scatter-reduce moves 16 B lines that each carry the epoch, so its
# receiver needs no flag -- but a line is all a store moves, and at 16 ranks a
# rank's 3.6 MB of lines take ~25 us (0.15 TB/s). Dense rows written by plain
# 16 B stores, waited out (``s_wait_storecnt``) and announced by one flag a
# (source, destination) move 0.35 TB/s (``tools/kimi_k3_fabric_push_bench.py``).
# The arithmetic is the LL kernel's: each partial rounded to bf16, the ranks'
# partials summed in rank order in fp32 and rounded once.

ROW_WORDS8 = LATENT // 8  # 16 B words of a dense bf16 row
SCATTER_BULK_ABI = KernelAbi(
    ("grouped", "ids", "weights", "routed", "peers", "counters", "epochs", "rank")
)
SCOPE_SYS_LOAD = 3 << 3  # gfx12 CPol scope bits: loads see the peers' stores


def scatter_bulk_bank_bytes(ranks: int, rows: int) -> int:
    """One rank's bulk scatter-reduce banks: ``[bank][source][row]`` dense bf16
    rows, two banks, then one i32 flag a source (16 B aligned)."""
    return 2 * ranks * rows * LATENT * 2 + -(-ranks * 4 // 16) * 16


def _store16_sys(address, words):
    """One 16 B word to a peer (``global_store_b128``); its scope does not
    change the fabric rate, so it is the LL lines' store."""
    _store_line_sys(address, fx.Vector.from_elements(words, fx.Int32))


def _store32_sys(address, value):
    llvm.InlineAsmOp(
        None,
        [as_ir_value(fx.Int64(address)), as_ir_value(fx.Int32(value))],
        "global_store_b32 $0, $1, off scope:SCOPE_SYS",
        "v,v",
        has_side_effects=True,
    )


def _load32_sys(address):
    return fx.Int32(
        llvm.InlineAsmOp(
            T.i32,
            [as_ir_value(fx.Int64(address))],
            "global_load_b32 $0, $1, off scope:SCOPE_SYS\ns_wait_loadcnt 0x0",
            "=v,v",
            has_side_effects=True,
        ).result
    )


def _eight(source, element, cache_modifier=0):
    """BF16 ``element .. element + 8`` (``element`` a multiple of 8) as fp32:
    one 16 B load."""
    words = fx.Vector(
        bo.buffer_load(
            source,
            element // 2,
            vec_width=4,
            dtype=T.i32,
            cache_modifier=cache_modifier,
        )
    )
    values = []
    for w in range(4):
        values.extend(bf2_f32(fx.Int32(words[w])))
    return values


@traced
def _routed_word8(grouped, ids, weights, token, word, group):
    """``_routed_line`` for eight columns, ``8 word ..``: this rank's partial
    of ``token``'s routed row, the weighted route sum in route order in fp32
    from zero, rounded to bf16; four words of bf16 pairs."""
    column = word * 8
    source = rsrc(grouped)
    picks = [_eight(source, (token * TOPK + k) * LATENT + column) for k in range(TOPK)]
    route_weights = [
        fx.Float32(
            bo.buffer_load(rsrc(weights), token * TOPK + k, vec_width=1, dtype=T.f32)
        )
        for k in range(TOPK)
    ]
    if const_expr(group is not None):
        for k in range_constexpr(TOPK):
            expert = fx.Int32(
                bo.buffer_load(rsrc(ids), token * TOPK + k, vec_width=1, dtype=T.i32)
            )
            mine = (expert >= group[0]) & (expert < group[0] + group[1])
            route_weights[k] = mine.select(route_weights[k], fx.Float32(0.0))
            picks[k] = [mine.select(v, fx.Float32(0.0)) for v in picks[k]]
    sums = []
    for j in range_constexpr(8):
        total = fx.Float32(0.0)
        for pick, weight in zip(picks, route_weights):
            total = total + weight * (fx.Float32(0.0) + pick[j])
        sums.append(bf16_round(total))
    return [_pack(sums[2 * w], sums[2 * w + 1]) for w in range(4)]


@traced
def _bulk_push(
    grouped, ids, weights, peers, counters, rank, rows, bank_rows, group, epoch,
    bank, flags_at, bid, tid, ranks, chunks, words_a_chunk,
):  # fmt: skip
    """CTA ``bid``'s share of the push: destination ``bid % ranks``'s rows,
    words ``chunk * words_a_chunk ..`` of each, then its count on the
    destination's counter; the last of the destination's CTAs stores the
    epoch into the destination's flag for this rank.

    A thread's items load everything first -- each route's weight, expert and
    eight values, at clamped indices, a dead item's masked to zero -- and only
    then sum and store, so its loads are one memory round trip, not one an
    item."""
    dest = bid % ranks
    chunk = bid // ranks
    base = load_ptr64(peers, dest)
    items = rows * words_a_chunk
    per = -(-items // THREADS)
    source = rsrc(grouped)
    last_token = dest * rows + rows - 1
    plan = []
    for i in range_constexpr(per):
        item = tid + i * THREADS
        row = fx.min(item // words_a_chunk, rows - 1)
        word = chunk * words_a_chunk + item % words_a_chunk
        token = fx.min(dest * rows + row, last_token)
        first = fx.Int32(
            bo.buffer_load(rsrc(ids), token * TOPK, vec_width=1, dtype=T.i32)
        )
        live = (item < items) & (first >= 0)
        experts = [
            fx.Int32(
                bo.buffer_load(rsrc(ids), token * TOPK + k, vec_width=1, dtype=T.i32)
            )
            for k in range(TOPK)
        ]
        route_weights = [
            fx.Float32(
                bo.buffer_load(
                    rsrc(weights), token * TOPK + k, vec_width=1, dtype=T.f32
                )
            )
            for k in range(TOPK)
        ]
        picks = [
            _eight(source, (token * TOPK + k) * LATENT + word * 8) for k in range(TOPK)
        ]
        plan.append((live, row, word, experts, route_weights, picks))
    for live, row, word, experts, route_weights, picks in plan:
        sums = []
        for j in range_constexpr(8):
            total = fx.Float32(0.0)
            for k in range_constexpr(TOPK):
                take = live
                if const_expr(group is not None):
                    take = (
                        take
                        & (experts[k] >= group[0])
                        & (experts[k] < group[0] + group[1])
                    )
                weight = take.select(route_weights[k], fx.Float32(0.0))
                value = take.select(picks[k][j], fx.Float32(0.0))
                total = total + weight * (fx.Float32(0.0) + value)
            sums.append(bf16_round(total))
        if live:
            at = bank + ((rank * bank_rows + row) * LATENT + word * 8) * 2
            _store16_sys(
                base + fx.Int64(at),
                [_pack(sums[2 * w], sums[2 * w + 1]) for w in range(4)],
            )
    rocdl.s_wait_storecnt(0)
    gpu.barrier()
    if tid == 0:
        counter = fx.inttoptr(
            fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4),
            counters + fx.Int64(dest * 4),
        )
        old = fx.llvm.atomic_add(counter, fx.Int32(1), syncscope="agent")
        if old == epoch * chunks - 1:
            _store32_sys(base + fx.Int64(flags_at + rank * 4), epoch)


@traced
def _bulk_reduce(
    ids, routed, peers, rank, rows, bank_rows, ranks, epoch, bank, flags_at, bid,
    tid, ctas,
):  # fmt: skip
    """Every source's flag at ``epoch`` or past it (a source runs at most one
    launch ahead: its next push waits on this rank's), then this CTA's share
    of the own rows' 16 B words: the ranks' partials summed in rank order in
    fp32 and rounded to bf16, a pad row's zero."""
    mine = load_ptr64(peers, rank)
    if tid < ranks:
        at = mine + fx.Int64(flags_at + tid * 4)
        flag = _load32_sys(at)
        while flag < epoch:
            rocdl.s_sleep(1)
            flag = _load32_sys(at)
    gpu.barrier()
    local = rsrc(mine)
    out = rsrc(routed)
    words = rows * ROW_WORDS8
    for i in range_constexpr(-(-words // (ctas * THREADS))):
        index = bid * THREADS + tid + i * ctas * THREADS
        if index < words:
            row = index // ROW_WORDS8
            word = index % ROW_WORDS8
            reduced = [fx.Float32(0.0)] * 8
            if _live(ids, rank * rows + row):
                copies = [
                    _eight(
                        local,
                        bank // 2 + (p * bank_rows + row) * LATENT + word * 8,
                        SCOPE_SYS_LOAD,
                    )
                    for p in range(ranks)
                ]
                reduced = copies[0]
                for copy in copies[1:]:
                    reduced = [a + b for a, b in zip(reduced, copy)]
            rounded = [bf16_round(v) for v in reduced]
            for w in range_constexpr(4):
                bo.buffer_store(
                    _pack(rounded[2 * w], rounded[2 * w + 1]),
                    out,
                    (row * LATENT + word * 8) // 2 + w,
                )


def build_scatter_bulk(
    ranks: int,
    rows: int,
    group: tuple[int, int] | None = None,
    bank_rows: int | None = None,
) -> ExchangeKernel:
    """``build_scatter_reduce``'s result (each token's partial pushed to its
    rank, summed there in rank order) over dense banks
    (``scatter_bulk_bank_bytes(ranks, bank_rows)``): every CTA pushes its
    share of one destination's rows as 16 B words, counts itself in on the
    destination's ``counters`` word (agent scope, monotonic), and the last of
    the destination's ``MAX_CTAS / ranks`` CTAs stores the epoch into the
    destination's flag for this rank; then every CTA waits on the rank's
    sources' flags and reduces its share of the own rows. ``counters``:
    ``ranks`` i32, zeroed once, shared by the builds of every width (as the
    epochs)."""
    if MAX_CTAS % ranks:
        raise ValueError(f"{ranks} ranks do not divide {MAX_CTAS} CTAs")
    chunks = MAX_CTAS // ranks
    if ROW_WORDS8 % chunks:
        raise ValueError(f"a row's {ROW_WORDS8} words do not split in {chunks}")
    words_a_chunk = ROW_WORDS8 // chunks
    ctas = MAX_CTAS
    bank_rows = rows if bank_rows is None else bank_rows
    if bank_rows < rows:
        raise ValueError(f"banks of {bank_rows} rows cannot take {rows}")
    bank_bytes = ranks * bank_rows * LATENT * 2
    flags_at = 2 * bank_bytes
    name = (
        f"k3_dp_moe_scatter_bulk_r{ranks}_s{rows}"
        + ("" if group is None else f"_e{group[0]}x{group[1]}")
        + ("" if bank_rows == rows else f"_b{bank_rows}")
    )

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        grouped: Int64,
        ids: Int64,
        weights: Int64,
        routed: Int64,
        peers: Int64,
        counters: Int64,
        epochs: Int64,
        rank: Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(fx.block_idx.x)
        epoch = _epoch_of(epochs, bid)
        bank = (epoch & 1) * bank_bytes
        _bulk_push(
            grouped, ids, weights, peers, counters, rank, rows, bank_rows, group,
            epoch, bank, flags_at, bid, tid, ranks, chunks, words_a_chunk,
        )  # fmt: skip
        _bulk_reduce(
            ids, routed, peers, rank, rows, bank_rows, ranks, epoch, bank,
            flags_at, bid, tid, ctas,
        )  # fmt: skip
        gpu.barrier()
        _store_epochs(epochs, epoch, bid, tid, ctas)

    @flyc.jit
    def launch(
        grouped: Int64,
        ids: Int64,
        weights: Int64,
        routed: Int64,
        peers: Int64,
        counters: Int64,
        epochs: Int64,
        rank: Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kernel(grouped, ids, weights, routed, peers, counters, epochs, rank).launch(
            grid=(ctas,), block=(THREADS,), stream=stream
        )

    SCATTER_BULK_ABI.check(kernel, launch)
    return ExchangeKernel(name, launch, (ctas,), ctas, SCATTER_BULK_ABI)
