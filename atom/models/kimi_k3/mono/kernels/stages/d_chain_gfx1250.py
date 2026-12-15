# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The D chain on one rank of Kimi-K3's decode instance D (DP attention at TP
1): the dense launches around a KDA layer's attention kernel, fused into two
resident launches of 256 CTAs whose weights stream through rings of large TDM
items.

    ``build_head2``   MoE combine -> routed norm -> latent up (7168 x 3584
                      BF16) -> attention AttnRes -> per_1x128 E8M0 FP8 quant ->
                      merged in_proj (49408 x 7168 FP8): four production
                      launches (three where the AttnRes writes the quant
                      itself, ``ATOM_KIMI_ATTN_RES_GROUP_QUANT``)
    ``build_tail2``   the KDA output's per_1x128 E8M0 FP8 quant -> o_proj
                      (7168 x 12288 FP8) -> MLP AttnRes -> K2-DP's front
                      (router + latent down, BF16) -> routing: five
                      production launches (four where o_norm leaves the
                      rows quantized, ``ATOM_KIMI_KDA_ONORM_FUSION``: the
                      tail then takes them, ``phases`` without ``q``)

Every output is the production kernels' arithmetic: the FP8 projections and
the quant bit for bit, the BF16 projections in ``gemv_tdm.project``'s K
partition, the AttnRes and the routing ``d_tail_gfx1250``'s.

The two engines (``_fp8_parts``, ``_front_parts``): a CTA owns output rows and
walks K. An item is the CTA's 16-row weight groups of a K part -- one TDM
copy of 32-65 KB -- and the step's rows of the same K, row-padded so a WMMA
operand's 16 rows land two an LDS bank; ``ring`` items are resident, so
``ring - 1`` are in flight while one is multiplied, and the ring is filled
before the CTA waits on what it reads. Every wave multiplies: K is split
over the waves, each on the rows' operand it read once, and a group's eight
partial sums are added in wave order at the end. A step's rows are 16-row
token tiles (``rows_max`` 16 or 32).

Why items this large: an item costs one LDS barrier and its TDM issues
whatever its size (~0.3 us a CTA), so 8-16 KB slabs cap a CTA at ~30 KB/us
(``gemv_tdm.project``: 6.5 TB/s on the o_proj) where the copies of 256 CTAs
together move ~24 TB/s.

Between phases (``build_tail2`` / ``build_head2``): a reader sets the rows it
will read to a sentinel and says so; the writers store at device scope and go
on; the reader loads its words until none is the sentinel's. A flag where
the rows go on by TDM (a copy of rows under their writers keeps the lines its
cache already holds).

``build_oproj`` / ``build_fp8``: the FP8 engine alone
(``tools/kimi_k3_d_chain_check.py``).
"""

from dataclasses import dataclass
from types import SimpleNamespace

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.quant_utils import emit_mx_e8m0_scale
from aiter.utility.mx_types import MxDtypeInt
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import Int32, Int64, T

from atom.models.kimi_k3.mono.kernels.stages import d_tail_gfx1250 as dt
from atom.models.kimi_k3.mono.kernels.stages import gemv_gfx1250
from atom.models.kimi_k3.mono.kernels.stages import gemv_tdm_gfx1250 as gemv_tdm
from atom.models.kimi_k3.mono.kernels.stages import k2_dp_route_gfx1250 as dp_route
from atom.models.kimi_k3.mono.kernels.stages.moe_tdm_gfx1250 import (
    _lds_barrier,
    _realtime,
)
from atom.models.kimi_k3.mono.sources import SOURCES
from atom.mono.device.ops import (
    CM_DEV,
    bf2_f32,
    bf_hi,
    bf_lo,
    butterfly,
    lane_gather,
    ld_dev,
    ld_i32,
    mma_bf16,
    readlane,
    rsrc,
    st_dev,
    traced,
    uniform,
)
from atom.mono.plan.architecture import GFX1250
from atom.mono.runtime.abi import KernelAbi

HIDDEN = 7168
PROJ = 12288
THREADS = 256
WAVES = 8
WAVE = GFX1250.wave_size
GROUP = 16  # weight rows a WMMA
CTA_GROUPS = 2
O_CTAS = HIDDEN // (CTA_GROUPS * GROUP)  # 224
BLOCK = 128  # K a WMMA, and an E8M0 block
BLOCK_BYTES = GROUP * BLOCK  # a group's block in AITER's preshuffle
WEIGHT_ISSUER = WAVES - 1
TOKEN_ISSUER = WAVES - 2
RIDER_ISSUER = 1  # wave 0: the rows' scales, a TDM store
RIDER_BLOCKS = WAVES // 2  # a rider's K blocks an item: half the part's
RIDER_PASSES = 2  # the sets whose items carry them
# a gathered row: 4 pad dwords after every 256 (8 blocks), so the 16 rows of a
# WMMA operand sit 4 or 8 words past a multiple of the 64 banks apart
PAD_EVERY = 256
PAD_DWORDS = 4
ACC = gemv_gfx1250.ACCUMULATOR_ELEMENTS
E4M3 = 0  # V_WMMA_SCALE_F32_16X16X128_F8F6F4 operand format
# the weights' TDM cache policy: non-temporal, each byte read once a launch
# (the regular policy: the in_proj 1.8 us slower)
TH_NT = 1

O_ABI = KernelAbi(("x", "x_scale", "w", "w_scale", "out", "rows"))


@dataclass(frozen=True)
class ChainKernel:
    name: str
    launcher: object
    grid: tuple[int]
    abi: KernelAbi = O_ABI


def _wmma8(a, b, acc, scale_a, scale_b):
    return fx.Vector(
        rocdl.wmma_scale_f32_16x16x128_f8f6f4(
            T.vec(8, T.f32),
            a,
            b,
            acc,
            fx.Int32(scale_a).ir_value(),
            fx.Int32(scale_b).ir_value(),
            fmtA=E4M3,
            fmtB=E4M3,
        )
    )


def _row_words(partials, row0, count, token, bits=False):
    """``count`` (4 or 8) BF16 of a token's 16 rows of a group, rows ``[row0, +
    count)``, as ``count / 2`` words: the group's eight partial sums added in
    wave order (``gemv_gfx1250.row_sum``'s adds), read 16 bytes a load.
    ``row0``: a multiple of ``count``; ``bits``: the sums are in an i32 LDS
    array."""
    at = token + GROUP * (row0 // ACC)
    kind = fx.Int32 if bits else fx.Float32
    totals = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(count // 4)]
    for wave in range(WAVES):
        first = partials + gemv_gfx1250.accumulator_offset(wave, at) + row0 % ACC
        for part in range(count // 4):
            loaded = fx.Vector(
                fx.ptr_load(first + 4 * part, result_type=fx.Vector.make_type(4, kind))
            )
            if bits:
                loaded = loaded.bitcast(fx.Float32)
            totals[part] = totals[part] + loaded
    return [
        fx.Vector.from_elements([total[2 * pair], total[2 * pair + 1]], fx.Float32)
        .to(fx.BFloat16)
        .bitcast(fx.Int32)[0]
        for total in totals
        for pair in range(2)
    ]


def _operand(first, pitch_words):
    """A lane's E4M3 operand: its four 16-byte chunks ``pitch_words`` apart
    from ``first``."""
    parts = []
    for j in range_constexpr(4):
        v = fx.Vector(
            fx.ptr_load(
                first + j * pitch_words,
                result_type=fx.Vector.make_type(4, fx.Int32),
            )
        )
        parts.extend([v[e] for e in range_constexpr(4)])
    return fx.Vector.from_elements(parts, fx.Int32)


def fp8_lds_bytes(
    rows_max: int,
    ki_blocks: int,
    ring: int,
    passes: int,
    k_blocks: int,
    item_groups: int = CTA_GROUPS,
    tok_ring: int | None = None,
    rider: bool = False,
) -> int:
    tok_ring = ring if tok_ring is None else tok_ring
    tok_stride = ki_blocks * 32 + ki_blocks // 8 * PAD_DWORDS
    return 4 * (
        ring * (item_groups * ki_blocks * BLOCK_BYTES // 4)
        + tok_ring * rows_max * tok_stride
        + passes * k_blocks
        + rows_max * k_blocks // 4
        + 2
        + (
            ring * RIDER_BLOCKS * BLOCK_BYTES // 4
            + k_blocks
            + (rows_max + GROUP - 1) // GROUP * WAVES * WAVE * ACC
            if rider
            else 12
        )
    )


def _fp8_parts(
    n_rows: int,
    k: int,
    ctas: int,
    rows_max: int,
    ki_blocks: int,
    ring: int,
    out_cm: int,
    item_groups: int = CTA_GROUPS,
    tok_ring: int | None = None,
    rider: bool = False,
):
    """A per_1x128 FP8 projection's LDS struct, its body for a CTA ``b <
    ctas`` and the build's name suffix: ``out[t, :] = x[t, :] @ w^T`` for ``t
    < rows <= rows_max`` (16-row token tiles: a gather and an accumulator a
    tile, against the same weight operands), ``w`` ``[n_rows, k]`` in
    AITER's 16x16 preshuffle. ``x``: FP8 rows ``k`` bytes apart; ``x_scale``:
    their E8M0 codes, block-major -- byte ``q * rows + t`` is row ``t``'s
    block ``q`` -- as ATOM's activation quant leaves them
    (``transpose_scale``: a ``[rows, K / 128]`` shape over that order);
    ``w_scale``: the weight's ``[n_rows / 128, k / 128]`` codes; ``out``: BF16
    ``[rows, n_rows]`` (cache policy ``out_cm``).

    CTA ``b`` owns ``n_rows / ctas`` output rows: ``passes`` sets of
    ``item_groups`` (2 or 4) 16-row groups. It walks K once, ``ki_blocks``
    blocks a part, and each part once a set: an item is a set's groups of the
    part (one 2-D copy), on a ring ``ring`` deep; the part's rows are
    gathered once for all its items, on a ring of their own (``tok_ring``).
    Wave ``w`` multiplies the item's K blocks ``w`` (+ 8): every group of
    them on the rows' operand it read once. Past the walk every accumulator
    goes to the ring's LDS at once, and a group's eight partial sums are
    added in wave order into the CTA's rows. (At once, each LDS word written
    once: a round a set through one area stored a set's rows with the next
    set's sums -- a wave done with its own rows wrote the next set's under
    the waves still adding.)

    The waves leave the body one by one -- a wave with no row of its own to
    add (tokens 12..15's, at 28 rows) is out first -- so a CTA that runs
    another stage on the same LDS puts a barrier between the two
    (``build_tail2``, ``build_head2``): without it the next stage's first
    copies landed on the sums under the waves still adding them.

    What bounds it (measured): the copies of all CTAs together move about
    24.5 TB/s, rows and weights alike (19-21 TB/s of weights), so the rows are
    fetched once a part, not once an item -- and a CTA alone about 128 KB/us
    (each byte crosses its LDS twice), so a stream wants every CU.

    ``rider``: a CTA may carry one more 16-row group (``rider_group``) along
    its first two sets -- with a part's item of set 0 the group's K blocks
    ``[0, 4)`` of the part's eight (waves 0..3, one block each, on the rows'
    operand they hold), with set 1's the blocks ``[4, 8)`` (waves 4..7). For
    rows no even deal covers: the group rides in the CTA's own stream (an 8
    KB copy an item), where items of its own are walked alone past the
    others' end."""
    if rows_max not in (8, 16, 32, 48):
        raise ValueError("rows_max: 8, or 16-row token tiles (16, 32, 48)")
    tiles = (rows_max + GROUP - 1) // GROUP
    red_words = WAVES * WAVE * ACC
    k_blocks = k // BLOCK
    cta_rows = n_rows // ctas
    if item_groups not in (2, 4):
        raise ValueError("item_groups: 2 or 4 groups an item")
    if n_rows % (ctas * item_groups * GROUP) or k % BLOCK:
        raise ValueError("a CTA owns whole sets of 16-row groups, K whole blocks")
    if ki_blocks not in (8, 16) or k_blocks % ki_blocks:
        raise ValueError("ki_blocks: 8 or 16 K blocks a part, dividing K")
    if not 2 <= ring <= 8:
        raise ValueError("ring: 2..8 items resident")
    passes = cta_rows // (item_groups * GROUP)
    tok_ring = ring if tok_ring is None else tok_ring
    if not 2 <= tok_ring <= ring:
        raise ValueError("tok_ring: 2..ring parts' rows resident")
    if rider and (ki_blocks != WAVES or passes < RIDER_PASSES):
        raise ValueError("a rider: 8-block parts, two sets or more")
    rider_words = RIDER_BLOCKS * BLOCK_BYTES // 4
    lds_bytes = fp8_lds_bytes(
        rows_max, ki_blocks, ring, passes, k_blocks, item_groups, tok_ring, rider
    )
    if lds_bytes > GFX1250.max_workgroup_lds_bytes:
        raise ValueError(f"{lds_bytes} B of LDS: more than a CU holds")
    group_threads = THREADS // item_groups
    token_threads = group_threads // 16
    # a token's rows of a group a thread stores: four on each of its four
    # threads, or eight on the first two of its eight
    out_rows = 4 if token_threads == 4 else 8
    parts = k_blocks // ki_blocks
    items = parts * passes
    if items < ring or parts < tok_ring:
        raise ValueError("the items fill the rings")
    if passes * tiles * 4 > ring * ki_blocks:
        raise ValueError("the ring's LDS holds every accumulator past the walk")
    group_bytes = GROUP * k
    group_item_words = ki_blocks * BLOCK_BYTES // 4
    item_words = item_groups * group_item_words
    tok_stride = ki_blocks * 32 + ki_blocks // 8 * PAD_DWORDS
    tok_slot_words = rows_max * tok_stride
    # where a CTA asks whether its output rows are armed: the last part's
    # first item, under the stream still and long after the reader's stores
    armed_part, armed_step = parts - 1, 0

    @fx.struct
    class Lds:
        stages: fx.Array[fx.Int32, ring * item_words, 16]
        toks: fx.Array[fx.Int32, tok_ring * tok_slot_words, 16]
        wsc: fx.Array[fx.Int32, passes * k_blocks, 16]
        xraw: fx.Array[fx.Int32, rows_max * k_blocks // 4 + 2, 16]
        # ``rider``: its half-item of weights a ring slot, its scale words,
        # its partial sums
        rstages: fx.Array[fx.Int32, ring * rider_words if rider else 4, 16]
        rsc: fx.Array[fx.Int32, k_blocks if rider else 4, 16]
        rsums: fx.Array[fx.Int32, tiles * red_words if rider else 4, 16]

    suffix = (
        f"n{n_rows}_k{k}_c{ctas}_m{rows_max}_i{ki_blocks}_r{ring}"
        + (f"_g{item_groups}" if item_groups != CTA_GROUPS else "")
        + (f"_t{tok_ring}" if tok_ring != ring else "")
        + ("_rd" if rider else "")
        + (f"_cm{out_cm}" if out_cm else "")
    )

    @traced
    def body(
        smem,
        x,
        x_scale,
        w,
        w_scale,
        out,
        rows,
        stamp=None,
        armed=None,
        wait=None,
        x_cm=0,
        out_cols=n_rows,
        rider_group=None,
    ):
        """``wait`` (with ``x_cm``, the scope ``x`` and ``x_scale`` are read
        at): called once the first items' weights are issued and before any
        of ``x`` is read, so ``x`` may be written by other CTAs meanwhile.
        ``x_scale``: in a buffer readable to ``rows_max * K / 128`` bytes --
        one TDM copy takes that many. ``out_cols``: ``out``'s row length when
        it holds more than ``n_rows``. ``rider_group`` (a ``rider`` build):
        the CTA's rider group, or a negative number. A set's groups lie in
        one 128-row block of the weight's scales."""
        tid = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(fx.block_idx.x)
        if const_expr(stamp is not None):
            stamp(0)
        lane = tid % WAVE
        # the wave in an SGPR: a test of it is a scalar branch, so a copy or a
        # wait under it is its wave's alone (under a lane-mask ``if`` a wait
        # loses its EXEC-empty skip)
        wave = fx.Int32(rocdl.wave_id())
        rows = fx.Int32(rows)
        stages = smem.stages.ptr
        toks = smem.toks.ptr
        wsc = smem.wsc.ptr
        xraw = smem.xraw.ptr
        rstages = smem.rstages.ptr
        rsc = smem.rsc.ptr
        rsums = smem.rsums.ptr
        g0 = bid * (passes * item_groups)
        riding = fx.Int32(0)
        if const_expr(rider and rider_group is not None):
            riding = (fx.Int32(rider_group) >= 0).select(fx.Int32(1), fx.Int32(0))

        def issue_weights(item, slot):
            # item = part * passes + set
            part = item // passes
            step = item % passes
            if wave == WEIGHT_ISSUER:
                gemv_tdm.load_rows(
                    w
                    + fx.Int64(g0 + step * item_groups) * fx.Int64(group_bytes)
                    + fx.Int64(part) * fx.Int64(ki_blocks * BLOCK_BYTES),
                    group_bytes // 2,
                    stages + slot * item_words,
                    item_groups,
                    item_groups,
                    padded=False,
                    cache_policy=TH_NT,
                    whole=True,
                    width=ki_blocks * BLOCK_BYTES // 2,
                )
            if const_expr(rider and rider_group is not None):  # noqa: SIM102
                if (wave == RIDER_ISSUER) & (riding != 0) & (step < RIDER_PASSES):
                    gemv_tdm.load_rows(
                        w
                        + fx.Int64(rider_group) * fx.Int64(group_bytes)
                        + fx.Int64(part * ki_blocks + step * RIDER_BLOCKS)
                        * fx.Int64(BLOCK_BYTES),
                        group_bytes // 2,
                        rstages + slot * rider_words,
                        1,
                        1,
                        padded=False,
                        cache_policy=TH_NT,
                        whole=True,
                        width=RIDER_BLOCKS * BLOCK_BYTES // 2,
                    )

        def issue_tokens(part, slot):
            # a tile's rows of the part: one gather, its own wave's
            for tile in range_constexpr(tiles):
                if wave == TOKEN_ISSUER - tile:
                    gemv_tdm.gather_rows(
                        x + fx.Int64(part) * fx.Int64(ki_blocks * BLOCK),
                        k // 4,
                        toks + slot * tok_slot_words + tile * GROUP * tok_stride,
                        [fx.Int32(tile * GROUP + r) for r in range(16)],
                        rows - tile * GROUP,
                        ki_blocks * BLOCK // 4,
                        rows_max,
                        pad_every=PAD_EVERY,
                        pad_dwords=PAD_DWORDS,
                        cache_policy=x_cm,
                    )

        def wait_at_most(count):
            """Until this wave has ``count`` copies or fewer in flight."""
            count = uniform(count)
            if count <= 0:
                rocdl.s_wait_tensorcnt(0)
            for n in range_constexpr(1, ring):
                if count == n:
                    rocdl.s_wait_tensorcnt(n)

        def wait_copies(i, part, first_step):
            """This wave's copies of item ``i`` (at a part's first item: of
            the part's rows) in; those past it may still be in flight --
            every ring slot is filled ahead of item 0, then item ``i + ring -
            1`` is issued at item ``i``, the rows likewise a part."""
            issued = fx.min(
                items - 1 - i, (i == 0).select(fx.Int32(ring - 1), fx.Int32(ring - 2))
            )
            if wave == WEIGHT_ISSUER:
                wait_at_most(issued)
            if const_expr(rider and rider_group is not None):
                # of the items past i, the rider's: those of its two sets
                riders = fx.Int32(0)
                for d in range_constexpr(1, ring):
                    riders = riders + (
                        (issued >= d) & ((i + d) % passes < RIDER_PASSES)
                    ).select(fx.Int32(1), fx.Int32(0))
                if wave == RIDER_ISSUER:
                    wait_at_most(riders)
            if const_expr(first_step):  # noqa: SIM102
                if (wave <= TOKEN_ISSUER) & (wave > TOKEN_ISSUER - tiles):
                    wait_at_most(
                        fx.min(
                            parts - 1 - part,
                            (part == 0).select(
                                fx.Int32(tok_ring - 1), fx.Int32(tok_ring - 2)
                            ),
                        )
                    )

        for first in range_constexpr(ring):
            issue_weights(fx.Int32(first), first)

        # the scales, a word a block (the E8M0 code in each byte: one code for
        # the block's four 32-K quarters), behind the first copies; a set's
        # groups lie in one 128-row block of the weight's
        for r in range_constexpr((passes * k_blocks + THREADS - 1) // THREADS):
            at = tid + r * THREADS
            if at < passes * k_blocks:
                block_row = (g0 + at // k_blocks * item_groups) * GROUP // 128
                byte = block_row * k_blocks + at % k_blocks
                word = bo.buffer_load(
                    rsrc(w_scale), byte // 4, vec_width=1, dtype=T.i32
                )
                code = (fx.Int32(word) >> ((byte % 4) * 8)) & 0xFF
                fx.ptr_store(code * 0x01010101, wsc + at)
        if const_expr(rider and rider_group is not None):  # noqa: SIM102
            if (riding != 0) & (tid < k_blocks):
                byte = fx.Int32(rider_group) * GROUP // 128 * k_blocks + tid
                word = bo.buffer_load(
                    rsrc(w_scale), byte // 4, vec_width=1, dtype=T.i32
                )
                code = (fx.Int32(word) >> ((byte % 4) * 8)) & 0xFF
                fx.ptr_store(code * 0x01010101, rsc + tid)
        if const_expr(wait is not None):
            wait()
        if const_expr(stamp is not None):
            stamp(19)
        for first in range_constexpr(tok_ring):
            issue_tokens(fx.Int32(first), first)
        # the rows' codes: one copy, wave 0's (it issues nothing else), in
        # LDS before item 0's barrier -- 256 threads' own loads of them at
        # device scope take 0.4 us a round, 4 to 12 rounds
        if wave == 0:
            gemv_tdm.load_rows(
                x_scale,
                rows_max * k_blocks // 2,
                xraw,
                1,
                1,
                padded=False,
                cache_policy=x_cm,
                whole=True,
                width=rows_max * k_blocks // 2,
            )
            rocdl.s_wait_tensorcnt(0)
        if const_expr(stamp is not None):
            stamp(20)

        def token_scale(k_block, row):
            """Row ``row``'s code of K block ``k_block``, in each byte of a word."""
            byte = k_block * rows + row
            word = fx.Int32(fx.ptr_load(xraw + byte // 4))
            return ((word >> ((byte % 4) * 8)) & 0xFF) * 0x01010101

        # set s's group g's tile t at (s * item_groups + g) * tiles + t
        accs = [
            fx.Vector.filled(ACC, 0.0, fx.Float32)
            for _ in range(passes * item_groups * tiles)
        ]
        # the rider's, a tile each
        raccs = [fx.Vector.filled(ACC, 0.0, fx.Float32) for _ in range(tiles)]
        token = lane % GROUP
        half = lane // GROUP
        for part in range(fx.Int32(0), fx.Int32(parts), unroll=1):
            for step in range_constexpr(passes):
                i = part * passes + step
                wait_copies(i, part, step == 0)
                _lds_barrier()
                if const_expr(stamp is not None and step == 0):  # noqa: SIM102
                    if part == 0:
                        stamp(1)
                if const_expr(armed is not None and step == armed_step):  # noqa: SIM102
                    # the rows' reader has set them to the sentinel
                    if part == armed_part:
                        armed()
                if (i > 0) & (i + (ring - 1) < items):
                    issue_weights(i + (ring - 1), (i + (ring - 1)) % ring)
                if const_expr(step == 0):  # noqa: SIM102
                    if (part > 0) & (part + (tok_ring - 1) < parts):
                        issue_tokens(
                            part + (tok_ring - 1), (part + (tok_ring - 1)) % tok_ring
                        )
                slot = i % ring
                weights = stages + slot * item_words + lane * 4
                tokens = (
                    toks
                    + (part % tok_ring) * tok_slot_words
                    + token * tok_stride
                    + half * 4
                )
                scales = wsc + step * k_blocks + part * ki_blocks
                for jj in range_constexpr(ki_blocks // WAVES):
                    block = wave + WAVES * jj
                    scale_a = fx.ptr_load(scales + block)
                    bs = [
                        (
                            _operand(
                                tokens
                                + tile * GROUP * tok_stride
                                + block * 32
                                + jj * PAD_DWORDS,
                                8,
                            ),
                            token_scale(part * ki_blocks + block, tile * GROUP + token),
                        )
                        for tile in range(tiles)
                    ]
                    for g in range_constexpr(item_groups):
                        a = _operand(
                            weights + g * group_item_words + block * (BLOCK_BYTES // 4),
                            128,
                        )
                        for tile in range_constexpr(tiles):
                            index = (step * item_groups + g) * tiles + tile
                            accs[index] = _wmma8(
                                a, bs[tile][0], accs[index], scale_a, bs[tile][1]
                            )
                    if const_expr(
                        rider and rider_group is not None and step < RIDER_PASSES
                    ):
                        # this wave's block of the rider's half-item: the
                        # block it multiplied above, on the rows' operand it
                        # holds (a name a runtime ``if`` assigns is defined
                        # before it)
                        ra = bs[0][0]
                        if (riding != 0) & (wave // RIDER_BLOCKS == step):
                            ra = _operand(
                                rstages
                                + slot * rider_words
                                + (wave % RIDER_BLOCKS) * (BLOCK_BYTES // 4)
                                + lane * 4,
                                128,
                            )
                            for tile in range_constexpr(tiles):
                                raccs[tile] = _wmma8(
                                    ra,
                                    bs[tile][0],
                                    raccs[tile],
                                    fx.ptr_load(rsc + part * ki_blocks + block),
                                    bs[tile][1],
                                )
        if const_expr(stamp is not None):
            stamp(2)

        # the CTA's rows: every accumulator's bits to the ring's LDS (the
        # rider's to its own), then a token's 16 rows of a group, ``out_rows``
        # a thread
        # (a lane holds its token's sums: the live rows' lanes alone store)
        mine = gemv_gfx1250.accumulator_offset(wave, lane)
        for tile in range_constexpr(tiles):
            if tile * GROUP + token < rows:
                for group in range_constexpr(passes * item_groups):
                    index = group * tiles + tile
                    fx.ptr_store(
                        accs[index].bitcast(fx.Int32), stages + index * red_words + mine
                    )
                if const_expr(rider and rider_group is not None):
                    fx.ptr_store(
                        raccs[tile].bitcast(fx.Int32), rsums + tile * red_words + mine
                    )
        if const_expr(stamp is not None):
            stamp(22)
        _lds_barrier()
        if const_expr(stamp is not None):
            stamp(23)
        out_group = tid // group_threads
        out_token = tid % group_threads // token_threads
        quad = tid % token_threads
        writes = quad * out_rows < GROUP
        for step in range_constexpr(passes):
            for tile in range_constexpr(tiles):
                if (tile * GROUP + out_token < rows) & writes:
                    partials = (
                        stages
                        + ((step * item_groups + out_group) * tiles + tile) * red_words
                    )
                    bo.buffer_store(
                        fx.Vector.from_elements(
                            _row_words(
                                partials, quad * out_rows, out_rows, out_token, True
                            ),
                            fx.Int32,
                        ),
                        rsrc(out),
                        (
                            (tile * GROUP + out_token) * out_cols
                            + (g0 + step * item_groups + out_group) * GROUP
                            + quad * out_rows
                        )
                        // 2,
                        cache_modifier=out_cm,
                    )
        if const_expr(rider and rider_group is not None):
            for tile in range_constexpr(tiles):
                if (
                    (riding != 0)
                    & (tile * GROUP + out_token < rows)
                    & writes
                    & (out_group == 0)
                ):
                    bo.buffer_store(
                        fx.Vector.from_elements(
                            _row_words(
                                rsums + tile * red_words,
                                quad * out_rows,
                                out_rows,
                                out_token,
                                True,
                            ),
                            fx.Int32,
                        ),
                        rsrc(out),
                        (
                            (tile * GROUP + out_token) * out_cols
                            + fx.Int32(rider_group) * GROUP
                            + quad * out_rows
                        )
                        // 2,
                        cache_modifier=out_cm,
                    )
        if const_expr(stamp is not None):
            stamp(3)

    return Lds, body, suffix


def _oproj_parts(
    rows_max: int, ki_blocks: int, ring: int, out_cm: int, tok_ring: int | None = None
):
    """The o_proj's parts (``_fp8_parts``): 7168 x 12288 on ``O_CTAS`` CTAs,
    each its 32 rows in one set."""
    return _fp8_parts(
        HIDDEN, PROJ, O_CTAS, rows_max, ki_blocks, ring, out_cm, tok_ring=tok_ring
    )


IN_PROJ = 49152  # the KDA in_proj at TP 1: q / k / v / g of 96 heads x 128


def build_fp8(
    n_rows: int,
    k: int,
    ctas: int = THREADS,
    rows_max: int = 16,
    ki_blocks: int = 8,
    ring: int = 4,
    out_cm: int = 0,
    item_groups: int = CTA_GROUPS,
    tok_ring: int | None = None,
) -> ChainKernel:
    """A per_1x128 FP8 projection alone on the streaming engine
    (``_fp8_parts``), e.g. the KDA in_proj: ``build_fp8(IN_PROJ, HIDDEN)``."""
    Lds, body, suffix = _fp8_parts(
        n_rows, k, ctas, rows_max, ki_blocks, ring, out_cm, item_groups, tok_ring
    )
    name = f"k3_gfx1250_d_fp8_{suffix}"
    sources = SOURCES

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        x: Int64, x_scale: Int64, w: Int64, w_scale: Int64, out: Int64, rows: Int32
    ):
        _ = sources
        body(
            fx.SharedAllocator().allocate(Lds).peek(), x, x_scale, w, w_scale, out, rows
        )

    @flyc.jit
    def launch(
        x: Int64,
        x_scale: Int64,
        w: Int64,
        w_scale: Int64,
        out: Int64,
        rows: Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _ = sources
        kernel(x, x_scale, w, w_scale, out, rows).launch(
            grid=(ctas,), block=(THREADS,), stream=stream
        )

    return ChainKernel(name, launch, (ctas,))


def build_oproj(
    rows_max: int = 16, ki_blocks: int = 16, ring: int = 3, out_cm: int = 0
) -> ChainKernel:
    """The streaming o_proj alone, in ``O_CTAS`` resident CTAs (``_oproj_parts``)."""
    Lds, body, suffix = _oproj_parts(rows_max, ki_blocks, ring, out_cm)
    name = f"k3_gfx1250_d_oproj_{suffix}"
    sources = SOURCES

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        x: Int64, x_scale: Int64, w: Int64, w_scale: Int64, out: Int64, rows: Int32
    ):
        _ = sources
        body(
            fx.SharedAllocator().allocate(Lds).peek(), x, x_scale, w, w_scale, out, rows
        )

    @flyc.jit
    def launch(
        x: Int64,
        x_scale: Int64,
        w: Int64,
        w_scale: Int64,
        out: Int64,
        rows: Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _ = sources
        kernel(x, x_scale, w, w_scale, out, rows).launch(
            grid=(O_CTAS,), block=(THREADS,), stream=stream
        )

    return ChainKernel(name, launch, (O_CTAS,))


# --- the front (router + latent down, BF16) on the same ring -----------------

LATENT = 3584
EXPERTS = 896
TOPK = dp_route.TOPK
F_ITEM_K = 1024  # K columns an item: two of K2-DP's 512-column slabs
F_ITEMS = HIDDEN // F_ITEM_K  # 7
ROUTER_CTAS = EXPERTS // GROUP  # 56: a router group a CTA
LATENT_PAIRS = LATENT // (CTA_GROUPS * GROUP)  # 112: two latent groups a CTA
F_CTAS = ROUTER_CTAS + LATENT_PAIRS  # 168: CTAs [0, 168), past their o_proj
ACC_WORDS = WAVES * WAVE * ACC
TOKEN_CTA0 = O_CTAS  # token t's AttnRes on CTA 224 + t: no o_proj, no front


def _bf16_operand(first):
    """A lane's v16 BF16 WMMA operand: its two 16-byte packs, 32 bytes apart."""
    words = []
    for pack in range_constexpr(2):
        v = fx.Vector(
            fx.ptr_load(first + pack * 8, result_type=fx.Vector.make_type(4, fx.Int32))
        )
        words.extend([v[e] for e in range_constexpr(4)])
    return fx.Vector.from_elements(words, fx.Int32).bitcast(fx.BFloat16)


def _front_parts(
    rows_max: int,
    ring: int,
    groups: int = CTA_GROUPS,
    k: int = HIDDEN,
    item_k: int = F_ITEM_K,
    out_cm: int = CM_DEV,
    tok_ring: int | None = None,
):
    """A BF16 projection's LDS struct and its body for a CTA: ``out[t, 16
    group0 .. + 16 groups) = y[t, :] @ w[16 group0 .. + 16 groups, :]^T``,
    ``groups`` (1 or 2) 16-row groups a CTA, an item ``item_k`` (512 or 1024)
    columns of them (a TDM gather a group) and of the rows (a gather a 16-row
    tile), 4 pad dwords after every 256 so a WMMA operand's 16 rows land two
    an LDS bank. The weights' ring (``ring`` items) is full before the CTA
    waits on the rows (``wait``); the rows' ring has its own depth
    (``tok_ring``): rows another CTA has just written take a microsecond to
    fetch, and the items go at that over the gathers in flight. Wave ``w``
    multiplies columns ``[64 w, + 64)`` of each 512-column half, in K order,
    as ``gemv_tdm.project``'s slabs do; a group's eight partial sums are
    added in wave order."""
    if rows_max not in (8, 16, 32, 48):
        raise ValueError("rows_max: 8, or 16-row token tiles (16, 32, 48)")
    tiles = (rows_max + GROUP - 1) // GROUP
    if item_k not in (512, 1024) or k % item_k:
        raise ValueError("an item: 512 or 1024 columns, dividing K")
    k_items = k // item_k
    chunks = item_k // 512
    tok_ring = ring if tok_ring is None else tok_ring
    if groups not in (1, 2) or not 2 <= ring <= 8 or not 2 <= tok_ring <= 14:
        raise ValueError("the front: 1 or 2 groups a CTA, rings of 2..8 and 2..14")
    half_words = 260
    row_words = chunks * half_words
    group_words = GROUP * row_words
    slot_words = groups * group_words
    tok_slot_words = rows_max * row_words
    lds_bytes = 4 * (
        ring * slot_words + tok_ring * tok_slot_words + groups * tiles * ACC_WORDS
    )
    if lds_bytes > GFX1250.max_workgroup_lds_bytes:
        raise ValueError(f"{lds_bytes} B of LDS: more than a CU holds")
    if k_items < ring or k_items < tok_ring:
        raise ValueError("the items fill the rings")

    @fx.struct
    class FLds:
        fstages: fx.Array[fx.Int32, ring * slot_words, 16]
        ftoks: fx.Array[fx.Int32, tok_ring * tok_slot_words, 16]
        fred: fx.Array[fx.Float32, groups * tiles * ACC_WORDS, 16]

    @traced
    def body(
        smem, y, w, w_rows, group0, out, out_rows, rows, wait, stamp=None, armed=None
    ):
        tid = fx.Int32(fx.thread_idx.x)
        lane = tid % WAVE
        # the wave in an SGPR (``_fp8_parts``)
        wave = fx.Int32(rocdl.wave_id())
        rows = fx.Int32(rows)
        stages = smem.fstages.ptr
        toks = smem.ftoks.ptr
        red = smem.fred.ptr

        def issue_weights(item, slot):
            for gi in range_constexpr(groups):
                # waves 7 and 3: the rows' tiles are waves 6, 5, 4's
                if wave == (WEIGHT_ISSUER, WEIGHT_ISSUER - 4)[gi]:
                    gemv_tdm.gather_rows(
                        w + fx.Int64(item) * fx.Int64(item_k * 2),
                        k // 2,
                        stages + slot * slot_words + gi * group_words,
                        [(group0 + gi) * GROUP + r for r in range(16)],
                        16,
                        item_k // 2,
                        w_rows,
                        pad_every=PAD_EVERY,
                        pad_dwords=PAD_DWORDS,
                        cache_policy=TH_NT,
                    )

        def issue_tokens(item, slot):
            for tile in range_constexpr(tiles):
                if wave == TOKEN_ISSUER - tile:
                    gemv_tdm.gather_rows(
                        y + fx.Int64(item) * fx.Int64(item_k * 2),
                        k // 2,
                        toks + slot * tok_slot_words + tile * GROUP * row_words,
                        [fx.Int32(tile * GROUP + r) for r in range(16)],
                        rows - tile * GROUP,
                        item_k // 2,
                        rows_max,
                        pad_every=PAD_EVERY,
                        pad_dwords=PAD_DWORDS,
                        cache_policy=CM_DEV,
                    )

        def wait_at_most(count):
            """Until this wave has ``count`` copies or fewer in flight."""
            count = uniform(count)
            if count <= 0:
                rocdl.s_wait_tensorcnt(0)
            for n in range_constexpr(1, max(ring, tok_ring)):
                if count == n:
                    rocdl.s_wait_tensorcnt(n)

        def wait_copies(i):
            """This wave's copies of item ``i`` in; those past it may still
            be in flight -- every slot of a ring is filled ahead of item 0,
            then the item a ring's depth - 1 ahead is issued at item ``i``."""
            left = k_items - 1 - i
            if (wave == WEIGHT_ISSUER) | (wave == WEIGHT_ISSUER - 4):
                wait_at_most(
                    fx.min(
                        left, (i == 0).select(fx.Int32(ring - 1), fx.Int32(ring - 2))
                    )
                )
            if (wave <= TOKEN_ISSUER) & (wave > TOKEN_ISSUER - tiles):
                wait_at_most(
                    fx.min(
                        left,
                        (i == 0).select(fx.Int32(tok_ring - 1), fx.Int32(tok_ring - 2)),
                    )
                )

        for first in range_constexpr(ring):
            issue_weights(fx.Int32(first), first)
        if const_expr(stamp is not None):
            stamp(10)
        wait()
        if const_expr(stamp is not None):
            stamp(11)
        for first in range_constexpr(tok_ring):
            issue_tokens(fx.Int32(first), first)

        # group g's tile t at g * tiles + t
        accs = [fx.Vector.filled(ACC, 0.0, fx.Float32) for _ in range(groups * tiles)]
        row = lane % GROUP
        half = lane // GROUP
        for i in range(fx.Int32(0), fx.Int32(k_items), unroll=1):
            wait_copies(i)
            _lds_barrier()
            if const_expr(stamp is not None):  # noqa: SIM102
                if i == 0:
                    stamp(12)
            if const_expr(armed is not None):  # noqa: SIM102
                if i == 1:
                    armed()
            if (i > 0) & (i + (ring - 1) < k_items):
                issue_weights(i + (ring - 1), (i + (ring - 1)) % ring)
            if (i > 0) & (i + (tok_ring - 1) < k_items):
                issue_tokens(i + (tok_ring - 1), (i + (tok_ring - 1)) % tok_ring)
            weights = stages + (i % ring) * slot_words + row * row_words + half * 4
            tokens = toks + (i % tok_ring) * tok_slot_words + row * row_words + half * 4
            for chunk in range_constexpr(chunks):
                for step in range_constexpr(2):
                    at = chunk * half_words + wave * 32 + step * 16
                    a = [
                        _bf16_operand(weights + gi * group_words + at)
                        for gi in range(groups)
                    ]
                    for tile in range_constexpr(tiles):
                        b = _bf16_operand(tokens + tile * GROUP * row_words + at)
                        for gi in range_constexpr(groups):
                            accs[gi * tiles + tile] = mma_bf16(
                                a[gi], b, accs[gi * tiles + tile], GFX1250
                            )

        if const_expr(stamp is not None):
            stamp(13)
        for index in range_constexpr(groups * tiles):
            gemv_gfx1250.store_accumulator(
                accs[index], red + index * ACC_WORDS, wave, lane
            )
        _lds_barrier()
        # a token's 16 rows of a group: two 16-byte stores (the first two of
        # the token's eight threads), not eight 4-byte ones
        out_group = tid // 128
        out_token = tid % 128 // 8
        quad = tid % 8
        for tile in range_constexpr(tiles):
            partials = red + (out_group * tiles + tile) * ACC_WORDS
            if (tile * GROUP + out_token < rows) & (out_group < groups) & (quad < 2):
                words = _row_words(partials, 8 * quad, 8, out_token)
                bo.buffer_store(
                    fx.Vector.from_elements(words, fx.Int32),
                    rsrc(out),
                    (
                        (tile * GROUP + out_token) * out_rows
                        + (group0 + out_group) * GROUP
                    )
                    // 2
                    + 4 * quad,
                    cache_modifier=out_cm,
                )
        if const_expr(stamp is not None):
            stamp(14)

    return FLds, body


STAMPS = 24  # a profile build's clock words a CTA (``build_tail2``)

# A hand-off without a flag: the reader sets the rows it will read to this
# BF16 pair (a NaN no f32 -> BF16 conversion yields) and says so (flag ARM);
# the writers store their words at device scope and go on, waiting on no store
# counter; the reader loads its words until none holds the sentinel. A store
# is one word or more, whole, so a word without it is the writer's.
SENTINEL = 0x7FFF7FFF
ARM_BASE = dt.FLAG_WORDS  # flags [ARM_BASE, + 32): token t's rows are armed
Q_BASE = ARM_BASE + 32  # flags [Q_BASE, + 32): token t's core row is quantized
FLAG_WORDS = Q_BASE + 32
POLL_LIMIT = 1 << 20


def _armed_any(parts):
    """Whether any BF16 of ``parts`` (i32 vectors and their lengths) is the
    sentinel's."""
    hit = None
    for vector, length in parts:
        for i in range_constexpr(length):
            word = fx.Int32(vector[i])
            low = (word & 0xFFFF) == 0x7FFF
            high = ((word >> 16) & 0xFFFF) == 0x7FFF
            hit = (low | high) if hit is None else (hit | low | high)
    return hit


@traced
def _poll_words(resource, first, poll):
    """A thread's 14 words (28 BF16) from word ``first`` at device scope.
    ``poll``: loaded again, an ``s_sleep`` apart, until none is the sentinel
    (``POLL_LIMIT`` loads at most: a NaN the writers stored themselves)."""

    def load(at, width):
        return fx.Vector(
            bo.buffer_load(
                resource,
                first + at,
                vec_width=width,
                dtype=T.i32,
                cache_modifier=CM_DEV,
            )
        )

    a = load(0, 4)
    b = load(4, 4)
    c = load(8, 4)
    d = load(12, 2)
    tries = fx.Int32(0)
    if const_expr(poll):
        while _armed_any(((a, 4), (b, 4), (c, 4), (d, 2))) & (tries < POLL_LIMIT):
            rocdl.s_sleep(1)
            a = load(0, 4)
            b = load(4, 4)
            c = load(8, 4)
            d = load(12, 2)
            tries = tries + 1
    return (
        [fx.Int32(a[i]) for i in range(4)]
        + [fx.Int32(b[i]) for i in range(4)]
        + [fx.Int32(c[i]) for i in range(4)]
        + [fx.Int32(d[i]) for i in range(2)]
    )


@traced
def _wait_armed(flags, rows, epoch, tid):
    """Until every row's ARM flag carries ``epoch`` (thread ``t`` polls row
    ``t``'s); no barrier: the caller's next one follows."""
    if tid < rows:
        flag = fx.Int32(ld_dev(flags, ARM_BASE + tid))
        while flag != epoch:
            rocdl.s_sleep(1)
            flag = fx.Int32(ld_dev(flags, ARM_BASE + tid))


@traced
def _arm_rows(attn, router_logits, token, tid, arm_attn, arm_logits):
    """Token ``token``'s CTA: its ``attn`` row and its router logits set to
    the sentinel (the stores issued, not waited out)."""
    four = fx.Vector.filled(4, SENTINEL, fx.Int32)
    if const_expr(arm_attn):
        first = (token * HIDDEN + tid * dt.COLS) // 2
        for part in range_constexpr(3):
            bo.buffer_store(four, rsrc(attn), first + 4 * part, cache_modifier=CM_DEV)
        bo.buffer_store(
            fx.Vector.filled(2, SENTINEL, fx.Int32),
            rsrc(attn),
            first + 12,
            cache_modifier=CM_DEV,
        )
    if const_expr(arm_logits):  # noqa: SIM102
        if tid < EXPERTS // 8:
            bo.buffer_store(
                four,
                rsrc(router_logits),
                token * (EXPERTS // 2) + tid * 4,
                cache_modifier=CM_DEV,
            )


@traced
def _arm(attn, router_logits, token, flags, epoch, tid, arm_attn, arm_logits):
    """``_arm_rows``, the stores waited out, then the token's ARM flag."""
    _arm_rows(attn, router_logits, token, tid, arm_attn, arm_logits)
    dt.gpu.barrier()
    if tid == 0:
        st_dev(epoch, flags, ARM_BASE + token)


ROUTE_SLOTS = 4 * WAVE  # survivors the eight-wave routing ranks
TIE_BITS = 11  # ``legacy_topk_tie_rank`` < 2 ** 11


@traced
def _route_row8(
    router_logits,
    bias,
    topk_ids,
    topk_weights,
    valid_rows,
    token,
    tid,
    lane,
    lds,
    poll,
    stamp,
):
    """Token ``token``'s routing on its own CTA, once its 896 logits are the
    router CTAs': ``k2_dp_route``'s picks and weights bit for bit (AITER's
    ``biased_grouped_topk``), on all the CTA's waves where one wave walks 28
    experts a lane.

    Thread ``u < 224`` holds experts ``[4 u, + 4)`` (``k2_dp_route``'s quad
    ``u``): their sigmoids and order keys. The bound is the least of the
    seven waves' third-largest lane maxima -- 21 lanes hold a key at or
    above it -- so the survivors (16 to ``ROUTE_SLOTS``, else below) contain
    the picks; they are compacted into LDS, and a survivor's rank is the
    count of survivors past it by (key, tie rank), a 64-bit compare each.
    The picks' sigmoids are summed in rank order and scaled by the IEEE
    reciprocal, as ``dp_route_row`` does.

    Any other row -- survivors past ``ROUTE_SLOTS`` (ties at the bound), a wave without three keyed lanes (NaN scores), a pad row -- is wave 0's by
    ``k2_dp_route.emit_dp_route`` itself."""
    wave = fx.Int32(rocdl.wave_id())
    quads = EXPERTS // 4
    quad = fx.min(tid, quads - 1)
    words = _poll_pair(rsrc(router_logits), (token * EXPERTS + 4 * quad) // 2, poll)
    stamp(16)
    gains = fx.Vector(bo.buffer_load(rsrc(bias), 4 * quad, vec_width=4, dtype=T.f32))
    keys, sigmoids = [], []
    for i in range_constexpr(4):
        word = words[i // 2]
        sigmoid = dp_route._sigmoid(bf_lo(word) if i % 2 == 0 else bf_hi(word))
        key = dp_route._order_key(sigmoid + fx.Float32(gains[i]))
        # a thread past the experts keys below every score
        keys.append((tid < quads).select(key, fx.Uint32(0)))
        sigmoids.append(sigmoid)

    # the bound: the least of the seven waves' third-largest lane maxima
    # (distinct values: three lanes a wave, 21 of the row, hold a key at or
    # above it). The 16th largest of those 21 leaves fewer survivors (20-24
    # against 30-72) but costs more to find than they cost to rank.
    left = dp_route._umax(
        dp_route._umax(keys[0], keys[1]), dp_route._umax(keys[2], keys[3])
    )
    top = left
    for _ in range_constexpr(3):
        top = dp_route._wave_umax(left)
        left = (left == top).select(fx.Uint32(0), left)
    if lane == 0:
        fx.ptr_store(
            fx.Int32((wave < quads // WAVE).select(top, fx.Uint32(0xFFFFFFFF))),
            lds.third.ptr + wave,
        )
    _lds_barrier()
    bound = fx.Uint32(fx.ptr_load(lds.third.ptr))
    for w in range_constexpr(1, quads // WAVE):
        other = fx.Uint32(fx.ptr_load(lds.third.ptr + w))
        bound = (other < bound).select(other, bound)

    # the survivors' places: lanes in order within a wave, waves in order
    kept = fx.Int32(0)
    for i in range_constexpr(4):
        kept = kept + (keys[i] >= bound).select(fx.Int32(1), fx.Int32(0))
    slot = kept
    for step in range_constexpr(5):
        shift = 1 << step
        below = lane_gather(slot, fx.max(lane - shift, 0))
        slot = slot + (lane >= shift).select(below, fx.Int32(0))
    slot = slot - kept
    # (the reduction outside the lane-0 ``if``: under its mask the other
    # lanes' partial sums stand still)
    wave_kept = readlane(
        butterfly(kept, GFX1250.reduction_offsets, architecture=GFX1250), 0
    )
    if lane == 0:
        fx.ptr_store(wave_kept, lds.counts.ptr + wave)
    _lds_barrier()
    survivors = fx.Int32(0)
    for w in range_constexpr(quads // WAVE):
        count = fx.Int32(fx.ptr_load(lds.counts.ptr + w))
        survivors = survivors + count
        slot = slot + (wave > w).select(count, fx.Int32(0))
    survivors = uniform(survivors)
    valid = uniform(ld_i32(valid_rows, 0))
    fast = uniform(
        (
            (bound > fx.Uint32(dp_route.NEG_INF_KEY))
            & (survivors >= TOPK)
            & (survivors <= ROUTE_SLOTS)
            & (token < valid)
        ).select(fx.Int32(1), fx.Int32(0))
    )
    rank = fx.Int32(0)
    stamp(21)
    if fast != 0:
        entries = lds.entries.ptr
        for i in range_constexpr(4):
            if keys[i] >= bound:
                expert = 4 * quad + i
                tie = (dp_route._lane_rank(lane) << 5) | ((wave << 2) | i)
                # (low word: the tie rank's complement, so a larger entry is
                # the earlier pick)
                fx.ptr_store(
                    fx.Vector.from_elements(
                        [fx.Int32((1 << TIE_BITS) - 1) - tie, fx.Int32(keys[i])],
                        fx.Int32,
                    ),
                    entries + 2 * slot,
                )
                fx.ptr_store(expert, lds.experts.ptr + slot)
                fx.ptr_store(sigmoids[i], lds.sigmoids.ptr + slot)
                slot = slot + 1
        _lds_barrier()
        mine = _entry64(entries + 2 * fx.min(tid, ROUTE_SLOTS - 1))
        if wave < ROUTE_SLOTS // WAVE:
            for j in range(fx.Int32(0), survivors):
                rank = rank + (_entry64(entries + 2 * j) > mine).select(
                    fx.Int32(1), fx.Int32(0)
                )
        pick = (tid < survivors) & (rank < TOPK)
        sigmoid = fx.Float32(
            fx.ptr_load(lds.sigmoids.ptr + fx.min(tid, ROUTE_SLOTS - 1))
        )
        if pick:
            bo.buffer_store(
                fx.Int32(fx.ptr_load(lds.experts.ptr + tid)),
                rsrc(topk_ids),
                token * TOPK + rank,
            )
            fx.ptr_store(sigmoid, lds.picks.ptr + rank)
        _lds_barrier()
        total = fx.Float32(fx.ptr_load(lds.picks.ptr))
        for item in range_constexpr(1, TOPK):
            total = total + fx.Float32(fx.ptr_load(lds.picks.ptr + item))
        scaled = sigmoid * (fx.Float32(1.0) / total)
        if pick:
            bo.buffer_store(
                (total > fx.Float32(0.0)).select(scaled, fx.Float32(0.0)),
                rsrc(topk_weights),
                token * TOPK + rank,
            )
    else:
        todo = (wave == 0).select(fx.Int32(1), fx.Int32(0))
        for _ in range(fx.Int32(0), todo):
            dp_route.emit_dp_route(
                router_logits,
                bias,
                topk_ids,
                topk_weights,
                token,
                valid,
                lane,
                lds.route.ptr,
            )
    stamp(17)


def _entry64(pointer):
    """A survivor's (key, tie rank's complement) as one unsigned 64-bit."""
    pair = fx.Vector(fx.ptr_load(pointer, result_type=fx.Vector.make_type(2, fx.Int32)))
    return (fx.Uint64(fx.Uint32(pair[1])) << fx.Uint64(32)) | fx.Uint64(
        fx.Uint32(pair[0])
    )


@traced
def _poll_pair(resource, first, poll):
    """A thread's two words (four BF16) from word ``first`` at device scope,
    ``poll``: loaded again until none is the sentinel (``_poll_words``)."""

    def load():
        return fx.Vector(
            bo.buffer_load(
                resource, first, vec_width=2, dtype=T.i32, cache_modifier=CM_DEV
            )
        )

    pair = load()
    tries = fx.Int32(0)
    if const_expr(poll):
        while _armed_any(((pair, 2),)) & (tries < POLL_LIMIT):
            rocdl.s_sleep(1)
            pair = load()
            tries = tries + 1
    return [fx.Int32(pair[0]), fx.Int32(pair[1])]


@traced
def _stamp(stamps, bid, tid, i):
    """Lane 0 of each wave: the clock into ``stamps[bid][wave][i]``."""
    if tid % WAVE == 0:
        bo.buffer_store(
            fx.Int32(_realtime()),
            rsrc(stamps),
            (bid * WAVES + tid // WAVE) * STAMPS + i,
        )


@traced
def _reduce2(values, lds, lane, wave, tid):
    """``d_tail_gfx1250._reduce`` on LDS-only barriers: nothing here waits on
    the CTA's device-scope stores."""
    count = len(values)
    sums = dt._wave_sums(values)
    if lane == 0:
        for k in range_constexpr(count):
            fx.ptr_store(sums[k], lds.mix.partial.ptr + wave * count + k)
    _lds_barrier()
    if tid < count:
        total = fx.ptr_load(lds.mix.partial.ptr + tid)
        for w in range_constexpr(1, WAVES):
            total = total + fx.ptr_load(lds.mix.partial.ptr + w * count + tid)
        fx.ptr_store(total, lds.mix.total.ptr + tid)
    _lds_barrier()
    return [fx.ptr_load(lds.mix.total.ptr + k) for k in range(count)]


def _store_runs_dev(pointer, element, runs):
    """A thread's 28 BF16 (four runs of seven, from the even ``element``) at
    device scope: three 16-byte stores and an 8-byte one, the bytes
    ``d_tail_gfx1250._store_seven_dev`` writes run by run."""
    flat = [value for run in runs for value in run]
    words = [dt._pack(flat[2 * i], flat[2 * i + 1]) for i in range(14)]
    for part in range_constexpr(3):
        bo.buffer_store(
            fx.Vector.from_elements(words[4 * part : 4 * part + 4], fx.Int32),
            pointer,
            element // 2 + 4 * part,
            cache_modifier=CM_DEV,
        )
    bo.buffer_store(
        fx.Vector.from_elements(words[12:14], fx.Int32),
        pointer,
        element // 2 + 12,
        cache_modifier=CM_DEV,
    )


def _abs_max(values):
    """The largest magnitude of ``values`` (a pairwise tree)."""
    level = [abs(v) for v in values]
    while len(level) > 1:
        level = [
            fx.maxnumf(level[i], level[i + 1]) if i + 1 < len(level) else level[i]
            for i in range(0, len(level), 2)
        ]
    return level[0]


@traced
def _quant_row(lds, runs, xq, xs, rows, token, tid):
    """A token's row (a thread's 28 f32, as ``_store_runs_dev`` stores them
    BF16) as ATOM's per_1x128 E8M0 FP8 activation quant leaves it: ``xq[token,
    :]`` (E4M3) and its blocks' codes ``xs[q * rows + token]``. The BF16 row is
    re-cut through LDS 32 columns a thread for ``_quant_cols``."""
    flat = [value for run in runs for value in run]
    words = [dt._pack(flat[2 * i], flat[2 * i + 1]) for i in range(14)]
    yrow = lds.mix.yrow.ptr
    for part in range_constexpr(3):
        fx.ptr_store(
            fx.Vector.from_elements(words[4 * part : 4 * part + 4], fx.Int32),
            yrow + tid * 14 + 4 * part,
        )
    fx.ptr_store(fx.Vector.from_elements(words[12:14], fx.Int32), yrow + tid * 14 + 12)
    _lds_barrier()
    values = []
    for part in range_constexpr(4):
        loaded = fx.Vector(
            fx.ptr_load(
                yrow + tid * 16 + 4 * part,
                result_type=fx.Vector.make_type(4, fx.Int32),
            )
        )
        for e in range_constexpr(4):
            values.extend(bf2_f32(fx.Int32(loaded[e])))
    _quant_cols(lds, values, xq, xs, rows, token, tid, HIDDEN // 32, HIDDEN)


@traced
def _quant_core(lds, core, xq, xs, rows, token, tid):
    """Token ``token``'s core row (12288 BF16, the KDA kernel's output) as
    ATOM's per_1x128 E8M0 FP8 activation quant leaves it for the o_proj
    (``_quant_cols``): 192 threads' 64 columns each, two threads a block (the
    threads past them load thread 191's, and store nothing)."""
    threads = PROJ // 64
    first = (token * PROJ + fx.min(tid, threads - 1) * 64) // 2
    values = []
    for part in range_constexpr(8):
        loaded = fx.Vector(
            bo.buffer_load(rsrc(core), first + 4 * part, vec_width=4, dtype=T.i32)
        )
        for e in range_constexpr(4):
            values.extend(bf2_f32(fx.Int32(loaded[e])))
    _quant_cols(lds, values, xq, xs, rows, token, tid, threads, PROJ)


@traced
def _quant_cols(lds, values, xq, xs, rows, token, tid, threads, width):
    """Thread ``tid``'s columns ``[c tid, + c)`` of a ``width``-column row
    (``values``: the ``c`` = 32 or 64 f32 of its BF16), ``128 / c`` threads a
    128-column block: the block's amax (floored at 1e-10), its RoundUp E8M0
    capped at 0xFE, and the native scaled conversion -- AITER's
    ``emit_mxfp8_quant_bf16_words`` arithmetic at a 128-column group.
    ``threads``: those that hold columns."""
    cols = len(values)
    mates = 128 // cols
    amax = lds.mix.amax.ptr
    fx.ptr_store(_abs_max(values), amax + tid)
    _lds_barrier()
    first = tid - tid % mates
    block_amax = fx.ptr_load(amax + first)
    for j in range_constexpr(1, mates):
        block_amax = fx.maxnumf(block_amax, fx.ptr_load(amax + first + j))
    block_amax = fx.maxnumf(block_amax, fx.Float32(1e-10))
    e8 = fx.min(
        fx.Int32(emit_mx_e8m0_scale(block_amax, dtype=MxDtypeInt.FP8_E4M3)),
        fx.Int32(254),
    )
    scale = (e8 << 23).bitcast(fx.Float32)
    codes = []
    for part in range_constexpr(cols // 8):
        packed = fx.Vector(
            rocdl.cvt_scalef32_pk8_fp8_f32(
                T.vec(2, T.i32),
                fx.Vector.from_elements(
                    values[8 * part : 8 * part + 8], fx.Float32
                ).ir_value(),
                scale.ir_value(),
            )
        )
        codes.extend([fx.Int32(packed[0]), fx.Int32(packed[1])])
    if tid < threads:
        for part in range_constexpr(cols // 16):
            bo.buffer_store(
                fx.Vector.from_elements(codes[4 * part : 4 * part + 4], fx.Int32),
                rsrc(xq),
                (token * width + tid * cols) // 4 + 4 * part,
                cache_modifier=CM_DEV,
            )
        if tid % mates == 0:
            bo.buffer_store(
                fx.Int8(fx.Uint8(e8)),
                rsrc(xs),
                (tid // mates) * rows + token,
                cache_modifier=CM_DEV,
            )


@traced
def _attn_res2(
    lds,
    attn,
    prefix,
    blocks,
    token_stride,
    score_weight,
    out_weight,
    prefix_out,
    y,
    token,
    count,
    eps,
    out_eps,
    flags,
    epoch,
    wait_o,
    tid,
    lane,
    wave,
    stamp,
    quant=None,
):
    """``d_tail_gfx1250._attn_res`` (the same arithmetic in the same order):
    ``attn`` read by the sentinel hand-off (``_poll_words``: a TDM copy of
    the row instead reads lines its cache already holds, so it never sees the
    writers' words land), its reductions
    on LDS-only barriers, a thread's 28 columns stored as four wide stores,
    and a profile build's stamps. ``quant`` (``xq``, ``xs``, the step's
    rows): the row's per_1x128 E8M0 FP8 quant too (``_quant_row``)."""
    row = token * HIDDEN
    starts = [tid * dt.COLS + dt.SEVEN * r for r in range(dt.RUNS)]
    block_runs = [
        [dt._seven(rsrc(blocks), token * token_stride + b * HIDDEN + s) for s in starts]
        for b in range(count)
    ]
    prefix_runs = [dt._seven(rsrc(prefix), row + s) for s in starts]
    weights = [dt._seven_f32(rsrc(score_weight), s) for s in starts]
    gains = [dt._seven(rsrc(out_weight), s) for s in starts]

    def partials(runs):
        square = fx.Float32(0.0)
        dot = fx.Float32(0.0)
        for r in range_constexpr(dt.RUNS):
            for j in range_constexpr(dt.SEVEN):
                square = square + runs[r][j] * runs[r][j]
                dot = dot + runs[r][j] * weights[r][j]
        return [square, dot]

    def score(square, dot):
        return dot * dt.hw_rsq(square * fx.Float32(1.0 / HIDDEN) + fx.Float32(eps))

    scores = []
    if const_expr(count > 0):
        sums = []
        for runs in block_runs:
            sums += partials(runs)
        totals = _reduce2(sums, lds, lane, wave, tid)
        scores = [score(totals[2 * b], totals[2 * b + 1]) for b in range(count)]
    stamp(5)
    # the thread's 28 columns of ``attn``, once the o_proj's CTAs wrote them
    flat = []
    for word in _poll_words(rsrc(attn), (row + starts[0]) // 2, wait_o):
        flat.extend(bf2_f32(word))
    stamp(6)
    last = [
        [
            u + v
            for u, v in zip(
                prefix_runs[r], flat[dt.SEVEN * r : dt.SEVEN * r + dt.SEVEN]
            )
        ]
        for r in range(dt.RUNS)
    ]
    _store_runs_dev(rsrc(prefix_out), row + starts[0], last)
    totals = _reduce2(partials(last), lds, lane, wave, tid)
    stamp(7)
    scores.append(score(totals[0], totals[1]))
    top = scores[0]
    for value in scores[1:]:
        top = fx.max(top, value)
    odds = [dt.exp(value - top) for value in scores]
    denominator = odds[0]
    for p in odds[1:]:
        denominator = denominator + p
    candidates = block_runs + [last]
    mixed = []
    for r in range_constexpr(dt.RUNS):
        run = []
        for j in range_constexpr(dt.SEVEN):
            total = odds[0] * candidates[0][r][j]
            for c in range_constexpr(1, count + 1):
                total = total + odds[c] * candidates[c][r][j]
            run.append(total / denominator)
        mixed.append(run)
    square = fx.Float32(0.0)
    for run in mixed:
        for m in run:
            square = square + m * m
    square = dt.butterfly(square, GFX1250.reduction_offsets, architecture=GFX1250)
    stamp(18)
    if lane == 0:
        fx.ptr_store(square, lds.mix.squares.ptr + wave)
    _lds_barrier()
    norm = fx.ptr_load(lds.mix.squares.ptr)
    for w in range_constexpr(1, WAVES):
        norm = norm + fx.ptr_load(lds.mix.squares.ptr + w)
    inverse = dt.hw_rsq(norm * fx.Float32(1.0 / HIDDEN) + fx.Float32(out_eps))
    normed = [
        [m * inverse * g for m, g in zip(mixed[r], gains[r])] for r in range(dt.RUNS)
    ]
    _store_runs_dev(rsrc(y), row + starts[0], normed)
    if const_expr(quant is not None):
        _quant_row(lds, normed, quant[0], quant[1], quant[2], token, tid)
    stamp(8)


TAIL2_ABI = KernelAbi(
    (
        "core",
        "xq",
        "xs",
        "w_o",
        "w_o_scale",
        "attn",
        "prefix",
        "blocks",
        "token_stride",
        "score_weight",
        "out_weight",
        "prefix_out",
        "y",
        "router_weight",
        "latent_weight",
        "router_logits",
        "latent",
        "bias",
        "topk_ids",
        "topk_weights",
        "valid_rows",
        "flags",
        "epochs",
        "stamps",
        "rows",
    )
)


def build_tail2(
    count: int,
    eps: float,
    out_eps: float,
    phases: str = "qoafr",
    o_shape: tuple[int, int, int] = (16, 8, 6),
    f_ring: int = 3,
    profile: bool = False,
    r_ring: int = 4,
    f_item_k: int = F_ITEM_K,
    r_item_k: int = F_ITEM_K,
    f_tok_ring: int | None = None,
    r_tok_ring: int | None = None,
) -> ChainKernel:
    """The D tail in one resident launch of 256 CTAs, every weight on this
    module's ring:

        CTA b < 224        the o_proj's rows ``[32 b, + 32)`` (``_oproj_parts``);
                           flag O
        CTA 224 + t        token ``t``: arms its ``attn`` row and its router
                           logits (``SENTINEL``; flag ARM) and quantizes its
                           core row for the o_proj (``_quant_core``, ATOM's
                           activation quant byte for byte; flag Q), then its
                           MLP AttnRes (``d_tail_gfx1250``'s) -- its bank, prefix
                           and weights read and scored under the o_proj's
                           stream, ``attn`` as it arrives -- flag X, then its
                           routing as its logits arrive
        CTA p < 168        past its o_proj, the front: a router group for
                           ``p < 56`` (rings of ``r_ring`` / ``r_tok_ring``),
                           else two latent groups (``f_ring`` /
                           ``f_tok_ring``), its first items' weights in LDS
                           before it waits on every X flag (``_front_parts``)

    ``core``: the step's core rows (BF16, the KDA kernel's output); ``xq`` /
    ``xs``: their FP8 bytes and E8M0 codes, the launch's own (``xs``
    readable to ``o_shape[0] * 96`` bytes). The o_proj's ring is full before
    the rows' Q flags are in, so the quant costs the launch what the ring
    cannot hide. Without ``q`` in ``phases`` the caller gives ``xq`` / ``xs``.
    A step of at most ``o_shape[0]`` rows (16, or 32: two
    token tiles an engine, a row a CTA of [224, 256) still); ``f_item_k`` /
    ``r_item_k``: the K columns an item of the latent groups / of the router.
    ``profile``: thread 0 of each CTA stamps the 100 MHz clock into
    ``stamps[bid][STAMPS]``: 0 o_proj entry, 1 its first item in, 2 its loop
    done, 3 its rows stored, 4 flag Q out; 5 AttnRes pre-work done, 6 every O
    flag seen, 7 ``attn`` read and scored, 8 ``y`` stored, 9 flag X out; 10
    front weights issued, 11 every X flag seen, 12 its first item in, 13 its
    loop done, 14 its rows stored, 15 flag R out, 16 every R flag seen, 17
    routed."""
    if not 0 <= count <= dt.MAX_BLOCKS:
        raise ValueError(f"the D tail's AttnRes reads 0 to {dt.MAX_BLOCKS} blocks")
    if not set(phases) <= set("qoafr"):
        raise ValueError(f"D tail phases: some of q, o, a, f, r, not {phases!r}")
    if "r" in phases and "a" not in phases:
        raise ValueError("the routing runs on the AttnRes's CTAs")
    rows_max = o_shape[0]
    if rows_max > THREADS - TOKEN_CTA0:
        raise ValueError("a row a CTA of [224, 256): 32 rows at most")
    OLds, o_body, o_suffix = _oproj_parts(
        *o_shape[:3], CM_DEV, o_shape[3] if len(o_shape) > 3 else None
    )
    FLds, f_body = _front_parts(rows_max, f_ring, item_k=f_item_k, tok_ring=f_tok_ring)
    RLds, r_body = _front_parts(
        rows_max, r_ring, 1, item_k=r_item_k, tok_ring=r_tok_ring
    )

    @fx.struct
    class RouteLds:
        # ``_route_row8``: wave 0's ``k2_dp_route`` words, then its own
        route: fx.Array[fx.Float32, dp_route.ROUTE_WORDS, 16]
        third: fx.Array[fx.Int32, WAVES, 16]
        counts: fx.Array[fx.Int32, WAVES, 16]
        entries: fx.Array[fx.Int32, 2 * ROUTE_SLOTS, 16]
        experts: fx.Array[fx.Int32, ROUTE_SLOTS, 16]
        sigmoids: fx.Array[fx.Float32, ROUTE_SLOTS, 16]
        picks: fx.Array[fx.Float32, TOPK, 16]

    @fx.struct
    class MixLds:
        partial: fx.Array[fx.Float32, WAVES * 2 * (dt.MAX_BLOCKS + 1), 16]
        total: fx.Array[fx.Float32, 2 * (dt.MAX_BLOCKS + 1), 16]
        squares: fx.Array[fx.Float32, WAVES, 16]
        amax: fx.Array[fx.Float32, THREADS, 16]

    @fx.union
    class ChainLds:
        oproj: OLds
        front: FLds
        router: RLds
        route: RouteLds
        mix: MixLds

    name = (
        f"k3_gfx1250_d_chain_tail2_b{count}_o{o_suffix}_f{f_ring}_r{r_ring}"
        + ("" if f_tok_ring is None else f"_ft{f_tok_ring}")
        + ("" if r_tok_ring is None else f"_rt{r_tok_ring}")
        + ("" if f_item_k == F_ITEM_K else f"_fk{f_item_k}")
        + ("" if r_item_k == F_ITEM_K else f"_rk{r_item_k}")
        + ("" if phases == "qoafr" else f"_{phases}")
        + ("_profile" if profile else "")
    )
    sources = SOURCES
    quantizes = "q" in phases

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        core: Int64,
        xq: Int64,
        xs: Int64,
        w_o: Int64,
        w_o_scale: Int64,
        attn: Int64,
        prefix: Int64,
        blocks: Int64,
        token_stride: Int32,
        score_weight: Int64,
        out_weight: Int64,
        prefix_out: Int64,
        y: Int64,
        router_weight: Int64,
        latent_weight: Int64,
        router_logits: Int64,
        latent: Int64,
        bias: Int64,
        topk_ids: Int64,
        topk_weights: Int64,
        valid_rows: Int64,
        flags: Int64,
        epochs: Int64,
        stamps: Int64,
        rows: Int32,
    ):
        _ = sources
        tid = fx.Int32(fx.thread_idx.x)
        lane = tid % WAVE
        wave = tid // WAVE
        bid = fx.Int32(fx.block_idx.x)
        union = fx.SharedAllocator().allocate(ChainLds)
        lds = SimpleNamespace(mix=union.mix.peek())
        epoch = ld_i32(epochs, bid) + 1

        def stamp(i):
            if profile:
                _stamp(stamps, bid, tid, i)

        def every_row_mixed():
            if const_expr("a" in phases):
                dt._wait(flags, dt.X_BASE, rows, epoch, tid)

        def rows_armed():
            _wait_armed(flags, rows, epoch, tid)

        def every_core_row_quantized():
            dt._wait(flags, Q_BASE, rows, epoch, tid)

        armed = rows_armed if "a" in phases else None

        if const_expr("o" in phases) and bid < O_CTAS:
            o_body(
                union.oproj.peek(),
                xq,
                xs,
                w_o,
                w_o_scale,
                attn,
                rows,
                stamp,
                armed,
                every_core_row_quantized if quantizes else None,
                CM_DEV if quantizes else 0,
            )
        if const_expr("a" in phases or quantizes) and (bid >= TOKEN_CTA0) & (
            bid - TOKEN_CTA0 < rows
        ):
            # the quant first, its flag as soon as its own stores are in: the
            # o_proj waits on it; the sentinel's stores (16 KB a row) after
            if const_expr(quantizes):
                _quant_core(lds, core, xq, xs, rows, bid - TOKEN_CTA0, tid)
                dt._publish(flags, Q_BASE + bid - TOKEN_CTA0, epoch, tid)
            stamp(4)
            if const_expr("a" in phases):
                _arm(
                    attn,
                    router_logits,
                    bid - TOKEN_CTA0,
                    flags,
                    epoch,
                    tid,
                    "o" in phases,
                    "f" in phases and "r" in phases,
                )
        if const_expr("a" in phases) and (bid >= TOKEN_CTA0) & (
            bid - TOKEN_CTA0 < rows
        ):
            _attn_res2(
                lds,
                attn,
                prefix,
                blocks,
                token_stride,
                score_weight,
                out_weight,
                prefix_out,
                y,
                bid - TOKEN_CTA0,
                count,
                eps,
                out_eps,
                flags,
                epoch,
                "o" in phases,
                tid,
                lane,
                wave,
                stamp,
            )
            dt._publish(flags, dt.X_BASE + bid - TOKEN_CTA0, epoch, tid)
            stamp(9)
            if const_expr("r" in phases):
                _route_row8(
                    router_logits,
                    bias,
                    topk_ids,
                    topk_weights,
                    valid_rows,
                    bid - TOKEN_CTA0,
                    tid,
                    lane,
                    union.route.peek(),
                    "f" in phases,
                    stamp,
                )
        if const_expr("f" in phases) and bid < F_CTAS:
            if const_expr("o" in phases):
                # the front's LDS lies over the o_proj's, and the waves leave
                # the o_proj one by one: every wave past its reads of the
                # sums before the front's first weights land on them. (Found
                # by a stress on fresh rows -- a wrong block of ``attn`` in up
                # to a launch in 5 at 7 or 28 rows -- and by each wave's
                # stamps: the weights were issued 0.4 us before the other
                # waves' rows were stored.)
                _lds_barrier()
            if bid < ROUTER_CTAS:
                r_body(
                    union.router.peek(),
                    y,
                    router_weight,
                    EXPERTS,
                    bid,
                    router_logits,
                    EXPERTS,
                    rows,
                    every_row_mixed,
                    stamp,
                    armed if "r" in phases else None,
                )
            else:
                f_body(
                    union.front.peek(),
                    y,
                    latent_weight,
                    LATENT,
                    (bid - ROUTER_CTAS) * CTA_GROUPS,
                    latent,
                    LATENT,
                    rows,
                    every_row_mixed,
                    stamp,
                )
        if tid == 0:
            bo.buffer_store(epoch, rsrc(epochs), bid)

    @flyc.jit
    def launch(
        core: Int64,
        xq: Int64,
        xs: Int64,
        w_o: Int64,
        w_o_scale: Int64,
        attn: Int64,
        prefix: Int64,
        blocks: Int64,
        token_stride: Int32,
        score_weight: Int64,
        out_weight: Int64,
        prefix_out: Int64,
        y: Int64,
        router_weight: Int64,
        latent_weight: Int64,
        router_logits: Int64,
        latent: Int64,
        bias: Int64,
        topk_ids: Int64,
        topk_weights: Int64,
        valid_rows: Int64,
        flags: Int64,
        epochs: Int64,
        stamps: Int64,
        rows: Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _ = sources
        kernel(
            core,
            xq,
            xs,
            w_o,
            w_o_scale,
            attn,
            prefix,
            blocks,
            token_stride,
            score_weight,
            out_weight,
            prefix_out,
            y,
            router_weight,
            latent_weight,
            router_logits,
            latent,
            bias,
            topk_ids,
            topk_weights,
            valid_rows,
            flags,
            epochs,
            stamps,
            rows,
        ).launch(grid=(THREADS,), block=(THREADS,), stream=stream)

    TAIL2_ABI.check(kernel, launch)
    return ChainKernel(name, launch, (THREADS,), TAIL2_ABI)


# --- the head: the attention AttnRes + its quant, then the KDA in_proj --------

IN_ROWS = 49408  # the merged in_proj: q / k / v / g, then two 128-row linears
N_BASE = 0  # flags [0, 32): token t's combine row is normed (``build_head2``)
ARM_CTA0 = 240  # CTA 240 + t arms token t's ``routed`` row: idle otherwise
U_CTAS = HIDDEN // (CTA_GROUPS * GROUP)  # 224: two latent-up groups a CTA
# ``build_head2``'s in_proj on all 256 CTAs: three 64-row passes each (q / k
# / v / g's 49152 rows), and the 16 groups past them riders of CTAs [0, 16)
# (``_fp8_parts``). The stream wants every CU -- 19.5 TB/s on 193 CTAs (four
# even passes), 21.3 on 256 -- and a pass of their own for those groups, on
# any CTAs, is seven items walked alone past the others' end (2.4 us with
# one-group items, 3.6 with whole ones).
IN2_GROUPS, IN2_PASSES, IN2_RIDERS = 4, 3, (IN_ROWS - IN_PROJ) // GROUP
assert THREADS * IN2_PASSES * IN2_GROUPS * GROUP == IN_PROJ and IN2_RIDERS <= THREADS

HEAD2_ABI = KernelAbi(
    (
        "x",
        "norm_weight",
        "up_weight",
        "normed",
        "routed",
        "prefix",
        "blocks",
        "token_stride",
        "score_weight",
        "out_weight",
        "prefix_out",
        "y",
        "xq",
        "xs",
        "w",
        "w_scale",
        "out",
        "flags",
        "epochs",
        "stamps",
        "rows",
    )
)


def build_head2(
    count: int,
    norm_eps: float,
    eps: float,
    out_eps: float,
    phases: str = "nuai",
    rows_max: int = 16,
    ring: int = 3,
    u_ring: int = 5,
    profile: bool = False,
    tok_ring: int | None = None,
    u_tok_ring: int | None = None,
) -> ChainKernel:
    """From the MoE's combined latent rows to a KDA layer's in_proj, one
    resident launch:

        CTA 224 + t        token ``t``: its combine row's routed norm
                           (``k2_dp_gfx1250._norm_row``, AITER's
                           ``rmsnorm2d_fwd`` bit for bit; flag N), then the
                           attention AttnRes on its ``routed`` row as it
                           arrives (armed by CTA 240 + t at once; by
                           itself first in a build of more than 16 rows, whose
                           CTAs [240, 256) are rows'), the quant, flag X
                           (``build_head``'s)
        CTA b < 224        the latent up-projection's rows ``[32 b, + 32)``
                           (7168 x 3584 BF16, ``_front_parts`` with 512-column
                           items): its ring is full before it waits on every
                           N flag; ``routed`` by the sentinel hand-off
        every CTA          then the merged in_proj (``IN2_*``): a row's CTA
                           past its flag X, the others as their latent up ends

    ``phases`` (timing builds): some of ``n`` (norm), ``u`` (latent up), ``a``
    (AttnRes + quant), ``i`` (in_proj); a dropped phase's readers read its
    buffers as they are."""
    if not 1 <= count <= dt.MAX_BLOCKS:
        raise ValueError(f"the AttnRes reads 1 to {dt.MAX_BLOCKS} blocks")
    if not set(phases) <= set("nuai"):
        raise ValueError(f"head phases: some of n, u, a, i, not {phases!r}")
    if rows_max > THREADS - TOKEN_CTA0:
        raise ValueError("a row a CTA of [224, 256): 32 rows at most")
    arm_own = rows_max > ARM_CTA0 - TOKEN_CTA0
    ILds, i_body, i_suffix = _fp8_parts(
        IN_PROJ,
        HIDDEN,
        THREADS,
        rows_max,
        8,
        ring,
        0,
        IN2_GROUPS,
        tok_ring,
        rider=True,
    )
    ULds, u_body = _front_parts(
        rows_max, u_ring, CTA_GROUPS, LATENT, 512, CM_DEV, u_tok_ring
    )

    @fx.struct
    class MixLds:
        partial: fx.Array[fx.Float32, WAVES * 2 * (dt.MAX_BLOCKS + 1), 16]
        total: fx.Array[fx.Float32, 2 * (dt.MAX_BLOCKS + 1), 16]
        squares: fx.Array[fx.Float32, WAVES, 16]
        yrow: fx.Array[fx.Int32, THREADS * 16, 16]
        amax: fx.Array[fx.Float32, THREADS, 16]

    @fx.union
    class HeadLds:
        inproj: ILds
        up: ULds
        mix: MixLds

    name = (
        f"k3_gfx1250_d_chain_head2_b{count}_u{u_ring}"
        + ("" if u_tok_ring is None else f"t{u_tok_ring}")
        + f"_{i_suffix}"
        + ("" if phases == "nuai" else f"_{phases}")
        + ("_profile" if profile else "")
    )
    sources = SOURCES

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        x: Int64,
        norm_weight: Int64,
        up_weight: Int64,
        normed: Int64,
        routed: Int64,
        prefix: Int64,
        blocks: Int64,
        token_stride: Int32,
        score_weight: Int64,
        out_weight: Int64,
        prefix_out: Int64,
        y: Int64,
        xq: Int64,
        xs: Int64,
        w: Int64,
        w_scale: Int64,
        out: Int64,
        flags: Int64,
        epochs: Int64,
        stamps: Int64,
        rows: Int32,
    ):
        _ = sources
        tid = fx.Int32(fx.thread_idx.x)
        lane = tid % WAVE
        wave = tid // WAVE
        bid = fx.Int32(fx.block_idx.x)
        union = fx.SharedAllocator().allocate(HeadLds)
        lds = SimpleNamespace(mix=union.mix.peek())
        epoch = ld_i32(epochs, bid) + 1

        def stamp(i):
            if profile:
                _stamp(stamps, bid, tid, i)

        def every_row_normed():
            if const_expr("n" in phases):
                dt._wait(flags, N_BASE, rows, epoch, tid)

        def every_row_quantized():
            dt._wait(flags, dt.X_BASE, rows, epoch, tid)

        def rows_armed():
            _wait_armed(flags, rows, epoch, tid)

        if (bid >= TOKEN_CTA0) & (bid - TOKEN_CTA0 < rows):
            if const_expr("n" in phases):
                dt.dp._norm_row(
                    x,
                    norm_weight,
                    normed,
                    bid - TOKEN_CTA0,
                    tid,
                    lane,
                    wave,
                    lds.mix.squares.ptr,
                    norm_eps,
                )
                dt._publish(flags, N_BASE + bid - TOKEN_CTA0, epoch, tid)
                stamp(4)
            if const_expr(arm_own and "u" in phases and "a" in phases):
                # past the flag the latent up waits on: its CTAs ask for the
                # ARM flag an item into their stream
                _arm(routed, routed, bid - TOKEN_CTA0, flags, epoch, tid, True, False)
            if const_expr("a" in phases):
                _attn_res2(
                    lds,
                    routed,
                    prefix,
                    blocks,
                    token_stride,
                    score_weight,
                    out_weight,
                    prefix_out,
                    y,
                    bid - TOKEN_CTA0,
                    count,
                    eps,
                    out_eps,
                    flags,
                    epoch,
                    "u" in phases,
                    tid,
                    lane,
                    wave,
                    stamp,
                    (xq, xs, rows),
                )
                dt._publish(flags, dt.X_BASE + bid - TOKEN_CTA0, epoch, tid)
                stamp(9)
        if const_expr(not arm_own and "u" in phases and "a" in phases) and (
            (bid >= ARM_CTA0) & (bid - ARM_CTA0 < rows)
        ):
            # at once, off every other CTA's path: the latent up's CTAs ask
            # for the flag an item into their stream
            _arm(routed, routed, bid - ARM_CTA0, flags, epoch, tid, True, False)
        if const_expr("u" in phases) and bid < U_CTAS:
            u_body(
                union.up.peek(),
                normed,
                up_weight,
                HIDDEN,
                bid * CTA_GROUPS,
                routed,
                HIDDEN,
                rows,
                every_row_normed,
                stamp,
                rows_armed if "a" in phases else None,
            )
            # its rows out of the store queue before the in_proj's first
            # weights load the HBM: under that stream they reach their reader
            # a microsecond or two later
            rocdl.s_wait_storecnt(0)
            if const_expr("i" in phases):
                # and every wave past its reads of the latent up's sums: the
                # in_proj's first copies and scale words land on the LDS
                # they share (``build_tail2``)
                _lds_barrier()
        if const_expr("i" in phases):
            i_body(
                union.inproj.peek(),
                xq,
                xs,
                w,
                w_scale,
                out,
                rows,
                stamp,
                None,
                every_row_quantized if "a" in phases else None,
                CM_DEV if "a" in phases else 0,
                IN_ROWS,
                (bid < IN2_RIDERS).select(IN_PROJ // GROUP + bid, fx.Int32(-1)),
            )
        if tid == 0:
            bo.buffer_store(epoch, rsrc(epochs), bid)

    @flyc.jit
    def launch(
        x: Int64,
        norm_weight: Int64,
        up_weight: Int64,
        normed: Int64,
        routed: Int64,
        prefix: Int64,
        blocks: Int64,
        token_stride: Int32,
        score_weight: Int64,
        out_weight: Int64,
        prefix_out: Int64,
        y: Int64,
        xq: Int64,
        xs: Int64,
        w: Int64,
        w_scale: Int64,
        out: Int64,
        flags: Int64,
        epochs: Int64,
        stamps: Int64,
        rows: Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _ = sources
        kernel(
            x,
            norm_weight,
            up_weight,
            normed,
            routed,
            prefix,
            blocks,
            token_stride,
            score_weight,
            out_weight,
            prefix_out,
            y,
            xq,
            xs,
            w,
            w_scale,
            out,
            flags,
            epochs,
            stamps,
            rows,
        ).launch(grid=(THREADS,), block=(THREADS,), stream=stream)

    HEAD2_ABI.check(kernel, launch)
    return ChainKernel(name, launch, (THREADS,), HEAD2_ABI)
