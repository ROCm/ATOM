# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A DSA indexer at decode, its keys split over the TP ranks, one launch a
DSA layer: ``wq_b``, the index cache writer (``_indexer_nope_quant_and_cache``
without RoPE, ``indexer_qk_rope_quant_and_cache`` with) and the selection of
the original path -- under DCP ``dcp_decode_candidate_exchange_fused``'s,
to the same owned KV slots; without it (``IxBuild.replicated``, every rank's
cache whole) ``score_topk`` and the slot conversion's, every rank the whole
selection at the MLA's indptr (``plan``; its ``IndexerShape`` is the layer's
numbers, and ``plan.unsupported`` the shapes this kernel is not written for).

    qgemv   (a CTA a 16-row task: rows 16 g .. of wq_b [heads x head_dim,
            q_lora] bf16 against the token rows' q latent, 16 rows in LDS at
            a time) -> bf16 q to IQB, QRDY[g]
    k       (a token, on its owner rank only: slot >= 0) the original's
            LayerNorm -> bf16 (-> RoPE -> bf16) -> per-token power-of-two FP8
            -> the index cache row (preshuffled, ``plan.cache_byte``) and its
            scale, KDONE
    iquant  (a (token, head), wave 0): the head's row groups (QRDY) (-> RoPE
            -> bf16) -> per-(token, head) FP8 q and its head weight (w q_scale
            weights_scale) -> IQ8 / IW (the scorer's operands), QQ
    score   (a long row's unit of 128 local keys, every CTA): ``select``
    select  (a long row's segments): its distributed selection (``select``)
    row     (a row, CTA 255 - r): a short row's every key; replicated, a long
            row's every rank's winners; its slots at its CSR offset
            (``select.stage_row``)

Rounding points and formulas are the original writer's: the K scale's
``exp2(ceil(log2(amax / 448)))`` on the hardware log / exp the original
compiles to; the NoPE writer's LayerNorm mul and add unfused (``nope.py``),
the RoPE writer's one fma and its q scale a power of two too.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr import math as fmath
from flydsl.expr.typing import Int32, Int64, T

from atom.mono.device import gemv
from atom.mono.device.lane_max import lane_amax
from atom.mono.device.mx import FP8_MAX, clamp_fp8
from atom.mono.device.ops import (
    CM_DEV,
    bf2_f32,
    bf16_round,
    fp8_pack4,
    hw_exp2,
    hw_log2,
    hw_rsq,
    kernel_symbol,
    launcher,
    ld_f32,
    ld_i32,
    load_ptr64,
    read_lane_i32,
    row_sum,
    rsrc,
    traced,
    uniform,
    wave_incl_scan,
    wave_sum,
    xshfl,
)
from atom.mono.device.ranks import peer_bases
from atom.mono.device.stamps import stamp, stamp_begin, stamp_flush
from atom.mono.device.sync import Mailbox, preg, publish, sreg
from atom.mono.dsa_indexer import build as build_plan
from atom.mono.dsa_indexer import fp4
from atom.mono.dsa_indexer import plan as ip
from atom.mono.dsa_indexer import select as isel
from atom.mono.dsa_indexer import selection_plan as isp
from atom.mono.dsa_indexer import tp_plan as tp
from atom.mono.dsa_indexer.build import ABI as INDEXER_ABI
from atom.mono.dsa_indexer.build import (
    MAX_LEGACY_TOKENS,
    MAX_ROWS,
    TL_PASS0,
    IndexerBuild,
    IxBuild,
    _select_segment,
    _split_weights,
    dual_score_resources_fit,
    selection_keys,
    unfit,
)
from atom.mono.dsa_indexer.build import scratch_layout as indexer_scratch_layout
from atom.mono.dsa_indexer.lanes import peer_addrs, wave_max
from atom.mono.dsa_indexer.lanes import preg as lanes_preg
from atom.mono.dsa_indexer.plan import (
    cache_byte,
    scale_byte,
    unsupported,
)
from atom.mono.dsa_indexer.projection import (
    head_weight,
    lds_row,
    proj_weight_ops,
    project_group,
    tile_rows,
    token_tiles,
)
from atom.mono.dsa_indexer.rowstream import (
    stage_prod_multi,
    stage_row_multi,
    stage_row_parts,
    stage_row_stream,
    stage_sel_in_blocks,
)
from atom.mono.dsa_indexer.score import PAIR_MAX, stage_ilist, stage_ilist_pair
from atom.mono.dsa_indexer.score_fp4 import run_scores4
from atom.mono.dsa_indexer.topk import lds_words
from atom.mono.dsa_indexer.tp_radix import run_splits
from atom.mono.dsa_indexer.tp_select import finish_row
from atom.mono.dsa_indexer.tp_work import initialize as initialize_tp
from atom.mono.dsa_indexer.tp_work import initialize_scores, row_work
from atom.mono.plan.arith import pick
from atom.mono.plan.build_key import key_tuple, source_digest
from atom.mono.plan.execution import BLOCKS, THREADS, WAVES, first_task
from atom.mono.plan.layout import PeerLayout, Writers, byte_layout, pair_layout
from atom.mono.runtime.abi import KernelAbi
from atom.mono.runtime.code_objects import launcher_resources
from atom.mono.runtime.compile import compile_kernels
from atom.mono.runtime.consensus import MonoUnsupported
from atom.mono.runtime.debug import region_ids
from atom.mono.runtime.kernels import builds
from atom.mono.runtime.step_begin import EPOCH, FENCE_BYTES, _fence, _keep_epoch, _ld64

# Expose the shared CPU planner's row limits and grid admission to callers.
MAX_TOKENS = build_plan.MAX_TOKENS
MAX_VERIFY_TOKENS = build_plan.MAX_VERIFY_TOKENS
dual_score_shape = build_plan.dual_score_shape
DC1_ALL = build_plan.DC1_ALL
DC1_DEFAULT = build_plan.DC1_DEFAULT
dc1_default = build_plan.dc1_default
DC1_SHAPE = build_plan.DC1_SHAPE
DC1_PACKED_HIST = build_plan.DC1_PACKED_HIST
dc1_names = build_plan.dc1_names
PACKED_HIST_MIN_ROWS = build_plan.PACKED_HIST_MIN_ROWS

SOURCES = source_digest("mono")
Q_AMAX_SEED = 1e-10
K_AMAX_SEED = 1e-4
LN_EPS = 1e-6
# The original planner handles one row per lane. Plain decode also serves
# up to four 64-row tiles; the q GEMV stages gemv.ROWS rows at a time.
# One resident CTA per row is required for key writes and row emission.

_STREAM = fx.Stream(None)


ABI = KernelAbi(
    (
        "qr",
        "qr_ld",
        "w_qb",
        "kp",
        "wp",
        "kw_ld",
        "kn_w",
        "kn_b",
        "slots",
        # the RoPE operands (an indexer without RoPE passes zeros): positions
        # (int64), the bf16 cos / sin tables, their row stride and rows
        "pos",
        "cos",
        "sin",
        "cs_ld",
        "maxpos",
        "cache",
        "cache_scale",
        "ctx",
        # a query token's request (``batch_id_per_q_token``; a verify's only:
        # a plain decode's token r is request r), its block table row and ctx
        "bids",
        "bt",
        "bt_ld",
        "out_idx",
        "out_ptr",
        "out_cnt",
        "scratch",
        "plain",
        # replicated: the rows' ILOG, the production indexer's logits plane
        # (``LogitsWorkspace``; under DCP a region of ``plain``, this 0)
        "ilog",
        "peers",
        "peer_off",
        "rank",
        "layer",
    )
)


def scratch_layout(key: IxBuild) -> dict:
    """name -> (byte offset, bytes): the mailbox flags, and the rows'
    histograms."""
    s = key.tokens
    return pair_layout(
        [
            # Reserve both Q halves for every wide build: size stays monotonic
            # even when the scheduler's largest width is not a dual-CTA bucket.
            ("qrdy", key.qtasks * (2 if s > 128 or key.split_q else 1)),
            ("qq", s * key.shape.heads),  # a (token, head)'s FP8 q and weight out
            ("kdone", s),  # a token's key in the cache (its owner only)
            ("sflag", s * key.sflag_row),  # a (row, score unit) scored
            ("cnt", s),  # a long row's slot count (its last segment's)
            ("sge", 2 * BLOCKS),  # a step segment's (above, equal) counts
            # replicated: a step segment's winners in this rank's slab
            ("emitted", BLOCKS if key.replicated else 0),
        ]
    )


def plain_layout(key: IxBuild) -> dict:
    """name -> (byte offset, bytes) of the plain rows, in the caller's
    ``plain`` buffer (``byte_layout``: never under another launch's flags)."""
    s, sh = key.tokens, key.shape
    return byte_layout(
        (
            ("iqb", s * sh.qrows * 2),  # bf16 q
            ("iq8", s * sh.qrows),  # fp8 q
            ("iw", s * sh.heads * 4),  # f32 head weights
            # the long rows' local scores (replicated: the ``ilog`` argument)
            ("ilog", 0 if key.replicated else key.ilog_words * 4),
            ("tl", BLOCKS * key.timeline_points * 8 if key.timeline else 0),
            # replicated: (row, rank)'s winners' KV slots, written by that rank
            # (the plain part of a peer buffer: every rank's at one offset)
            ("slab", s * key.world * sh.topk * 4 if key.replicated else 0),
        )
    )


def plain_bytes(key: IxBuild) -> int:
    return max(o + n for o, n in plain_layout(key).values())


def scratch_bytes(key: IxBuild) -> int:
    return max(o + n for o, n in scratch_layout(key).values())


def peer_layout(key: IxBuild) -> PeerLayout:
    """The indexer's regions from its own start: a launch's ``peer_off`` into
    a peer buffer it may share with other kernels (past their regions, so a
    rank already in the next kernel cannot land pushes on pairs this one's
    peers are still polling). ROWHIST is this rank's own, every other put
    into by the ``world`` ranks."""
    pairs = isel.peer_pairs(
        key.tokens, key.world, key.replicated, key.radix, key.packed_hist
    )
    return PeerLayout(
        (
            (name, n, Writers.SELF if name == "rowhist" else Writers.GROUP)
            for name, n in pairs.items()
        ),
        {Writers.SELF: 1, Writers.GROUP: key.world},
    )


def peer_bytes(key: IxBuild) -> int:
    """The indexer's peer bytes from its own start (``peer_layout``)."""
    return max(o + n for o, n in peer_layout(key).values())


# ---------------------------------------------------------------- qgemv
@traced
def stage_qgemv(c, g, ops, t0: int, sg: int):
    """wq_b rows 16 g .. of token rows t0 .. t0 + sg (in LDS): fp32 dots ->
    bf16 q -> IQB (device scope). Ends at a barrier past every read of ``xl``
    and ``red``: the next group's rows may land."""
    tid, lane, wave, red = c["tid"], c["lane"], c["wave"], c["red"]
    sh = c["shape"]
    acc = gemv.mfmas(lane, wave, c["xl"], c["xrow"], sh.q_lora, sg, ops)
    fx.ptr_store(acc, red + (wave * 64 + lane) * 4)
    gpu.barrier()
    if tid < (gemv.ROWS // 2) * sg:
        rp = tid % (gemv.ROWS // 2)
        t = tid // (gemv.ROWS // 2)
        v0 = bf16_round(row_sum(red, 2 * rp, t))
        v1 = bf16_round(row_sum(red, 2 * rp + 1, t))
        w = fx.Vector.from_elements([v0, v1], fx.Float32).to(fx.BFloat16)
        bo.buffer_store(
            w.bitcast(fx.Int32)[0],
            rsrc(c["iqb"]),
            ((t0 + t) * sh.qrows + g * gemv.ROWS + 2 * rp) // 2,
            cache_modifier=CM_DEV,
        )
    gpu.barrier()


# ---------------------------------------------------------------- rope
def _rope_cs(c, t, pair):
    """Token t's (cos, sin) of rotary pair ``pair``: the bf16 tables at its
    position, clamped into them (a padded row's, as the original clamps)."""
    a = c["args"]
    pos = fx.Int32(bo.buffer_load(rsrc(a["pos"]), 2 * t, vec_width=1, dtype=T.i32))
    pos = fx.min(fx.max(pos, fx.Int32(0)), a["maxpos"] - 1)
    at = pos * a["cs_ld"] + pair
    return ld_f32(a["cos"], at, T.bf16), ld_f32(a["sin"], at, T.bf16)


def _rotate(v, partner, cs, lead):
    """One dim of a RoPE pair, the original's ``lead ? v c - p s : v c + p s``,
    rounded to bf16 as the original materializes it."""
    cos_v, sin_v = cs
    lo, hi = v * cos_v - partner * sin_v, v * cos_v + partner * sin_v
    if isinstance(lead, bool):
        return bf16_round(lo if lead else hi)
    return bf16_round(fx.Float32(lead.select(lo, hi)))


def _rope_k(c, t, lane, v):
    """Key dim ``lane`` (all of 0 .. 63 RoPE dims, one a lane) rotated with its
    pair's partner lane."""
    half = c["shape"].rope_dim // 2
    if const_expr(c["shape"].rope_neox):
        return _rotate(v, xshfl(v, half), _rope_cs(c, t, lane % half), lane < half)
    return _rotate(v, xshfl(v, 1), _rope_cs(c, t, lane // 2), lane % 2 == 0)


def _rope_q(c, t, lane, x0, x1):
    """A q lane's dims 2 lane, 2 lane + 1, rotated where they are RoPE dims
    (lanes 0 .. rope_dim / 2 - 1): interleaved pairs sit in the lane, NeoX
    pairs in lane ^ (half / 2)."""
    half = c["shape"].rope_dim // 2
    rope = lane < half
    if const_expr(c["shape"].rope_neox):
        lead = lane < half // 2
        y0 = _rotate(x0, xshfl(x0, half // 2), _rope_cs(c, t, (2 * lane) % half), lead)
        y1 = _rotate(
            x1, xshfl(x1, half // 2), _rope_cs(c, t, (2 * lane + 1) % half), lead
        )
    else:
        cs = _rope_cs(c, t, fx.min(lane, fx.Int32(half - 1)))
        y0 = _rotate(x0, x1, cs, True)
        y1 = _rotate(x1, x0, cs, False)
    return fx.Float32(rope.select(y0, x0)), fx.Float32(rope.select(y1, x1))


# ---------------------------------------------------------------- k
@traced
def stage_k(c, t):
    """Token t's index key, on the rank that holds it (wave 0, lane l dims l
    and 64 + l): LayerNorm (two passes) -> bf16 -> amax (floor 1e-4) -> scale
    2^ceil(log2(amax / 448)) -> FP8 -> the cache row and its scale. The NoPE
    writer's LayerNorm (``nope.py``): mul / add unfused, the affine params
    through bf16; the fused RoPE writer's: fp32 params, scale and shift one
    fma (its default contraction), then the rotation (dims 0 .. 63)."""
    lane, wave, sh = c["lane"], c["wave"], c["shape"]
    a = c["args"]
    slot = fx.Int32(bo.buffer_load(rsrc(a["slots"]), 2 * t, vec_width=1, dtype=T.i32))
    if (wave == 0) & (slot >= 0):
        dims = [lane, lane + 64]
        x = [ld_f32(a["kp"], t * a["kw_ld"] + d, T.bf16) for d in dims]
        g = [ld_f32(a["kn_w"], d) for d in dims]
        b = [ld_f32(a["kn_b"], d) for d in dims]
        inv_n = fx.Float32(1.0 / sh.head_dim)
        mean = wave_sum(x[0] + x[1]) * inv_n
        cs = [v - mean for v in x]
        var = wave_sum(cs[0] * cs[0] + cs[1] * cs[1]) * inv_n
        r = hw_rsq(var + fx.Float32(LN_EPS))
        if const_expr(sh.rope_dim):
            y = [
                bf16_round(fx.Float32(fmath.fma(cs[i] * r, g[i], b[i])))
                for i in range(2)
            ]
            y[0] = _rope_k(c, t, lane, y[0])
        else:
            y = [
                bf16_round((cs[i] * r) * bf16_round(g[i]) + bf16_round(b[i]))
                for i in range(2)
            ]
        if const_expr(sh.kv_dtype == "fp4"):
            fp4.store_key(c, slot, y)
        else:
            amax = lane_amax(fx.max(abs(y[0]), abs(y[1])))
            amax = fx.max(amax, fx.Float32(K_AMAX_SEED))
            ks = hw_exp2(fmath.ceil(hw_log2(amax / fx.Float32(FP8_MAX))))
            inv = fx.Float32(1.0) / ks
            q = fp8_pack4(
                clamp_fp8(y[0] * inv),
                clamp_fp8(y[1] * inv),
                fx.Float32(0.0),
                fx.Float32(0.0),
            )
            blk = slot // sh.block_rows
            row = slot % sh.block_rows
            base = rsrc(a["cache"] + fx.Int64(blk) * fx.Int64(sh.block_bytes))
            # device scope: this launch's scorer of the row reads them (KDONE),
            # from a CTA on any XCD
            for i in range_constexpr(2):
                bo.buffer_store(
                    fx.Int8((q >> (8 * i)) & 0xFF),
                    base,
                    cache_byte(sh, row, dims[i]),
                    cache_modifier=CM_DEV,
                )
            if lane == 0:
                bo.buffer_store(
                    ks, base, scale_byte(sh, row) // 4, cache_modifier=CM_DEV
                )
    # this rank's scorer of the token's row reads the key it just wrote
    publish(c["put"], c["kdone"], t, fx.Int32(1), (c["tid"] == 0) & (slot >= 0))


# ---------------------------------------------------------------- iquant
@traced
def stage_iquant(c, bid, tokens):
    """This CTA's (token, head) tasks bid, bid + BLOCKS, .., a wave each
    (``WAVES`` a round): every one is head bid % heads (BLOCKS a multiple of
    heads), so that head's row-group flags are polled once. A task is the
    original's per-(token, head) FP8 quant and the head weight folded with its
    scale; each round's flags go out together. Wide dual-CTA builds divide
    token rows into two halves, with separate QRDY groups for each half."""
    tid, lane, wave, sh = c["tid"], c["lane"], c["wave"], c["shape"]
    assert BLOCKS % sh.heads == 0
    offset = fx.Int32(0)
    ready_offset = fx.Int32(0)
    if const_expr(c["split_q"]):
        offset = bid // BLOCKS * (tokens // 2) * sh.heads
        ready_offset = bid // BLOCKS * BLOCKS
        bid = bid % BLOCKS
        tokens = tokens // 2
    n = fx.Int32(tokens * sh.heads)
    rounds = -(-(tokens * sh.heads) // (BLOCKS * WAVES))
    groups = sh.head_dim // gemv.ROWS
    ws = [None] * rounds
    if const_expr(c["early_w"]):
        # a task's head weight is the step's input, not this launch's: ahead of
        # the poll (a past-the-end task loads the last one's)
        a = c["args"]
        for r in range_constexpr(rounds):
            tk = fx.min(bid + BLOCKS * (r * WAVES + wave), n - 1) + offset
            ws[r] = ld_f32(a["wp"], tk // sh.heads * a["kw_ld"] + tk % sh.heads, T.bf16)
    if tid < groups:
        c["poll"]([(c["qrdy"], ready_offset + (bid % sh.heads) * groups + tid, 1)])
    gpu.barrier()
    for r in range_constexpr(rounds):
        task = bid + BLOCKS * (r * WAVES + wave)
        if task < n:
            iquant_task(c, task + offset, lane, ws[r])
        publish(c["put"], c["qq"], task + offset, fx.Int32(1), (lane == 0) & (task < n))


@traced
def iquant_task(c, task, lane, w=None):
    """Token task // heads, head task % heads on one wave, 2 dims a lane
    (``w``: its head weight, loaded ahead)."""
    sh = c["shape"]
    t = task // sh.heads
    h = task % sh.heads
    at = t * sh.qrows + h * sh.head_dim + 2 * lane
    qw = fx.Int32(
        bo.buffer_load(
            rsrc(c["iqb"]), at // 2, vec_width=1, dtype=T.i32, cache_modifier=CM_DEV
        )
    )
    x0, x1 = bf2_f32(qw)
    iquant_values(c, task, lane, x0, x1, w)


@traced
def iquant_values(c, task, lane, x0, x1, w=None):
    a, sh = c["args"], c["shape"]
    t, h = task // sh.heads, task % sh.heads
    at = t * sh.qrows + h * sh.head_dim + 2 * lane
    if const_expr(sh.rope_dim):
        x0, x1 = _rope_q(c, t, lane, x0, x1)
    scale = fx.Float32(1.0)
    if const_expr(sh.kv_dtype == "fp4"):
        fp4.store_query(c, task, lane, x0, x1)
    else:
        amax = lane_amax(fx.max(fx.max(abs(x0), abs(x1)), fx.Float32(Q_AMAX_SEED)))
        scale = amax * fx.Float32(1.0 / FP8_MAX)
        if const_expr(sh.rope_dim):
            # the fused RoPE writer's scale is ue8m0 (``Indexer.scale_fmt``): a
            # power of two; the NoPE writer's is amax / 448 itself
            scale = hw_exp2(fmath.ceil(hw_log2(scale)))
        inv = fx.Float32(1.0) / scale
        q = fp8_pack4(
            clamp_fp8(x0 * inv), clamp_fp8(x1 * inv), fx.Float32(0.0), fx.Float32(0.0)
        )
        bo.buffer_store(
            fx.Int16(q & 0xFFFF), rsrc(c["iq8"]), at // 2, cache_modifier=CM_DEV
        )
    if lane == 0:
        hw = ld_f32(a["wp"], t * a["kw_ld"] + h, T.bf16) if const_expr(w is None) else w
        bo.buffer_store(
            (hw * scale) * fx.Float32(sh.weights_scale),
            rsrc(c["iw"]),
            t * sh.heads + h,
            cache_modifier=CM_DEV,
        )


# ---------------------------------------------------------------- kernel
def shuffled_q_loads(lane, wave, weight, group, k):
    """AITER BF16 (16, 16) shuffle, in the shared GEMV's K-chunk order."""
    per, n = gemv.chunks(k)
    descriptor = rsrc(weight)
    return [
        [
            fx.Vector(
                bo.buffer_load(
                    descriptor,
                    (
                        (group * (k // 32) + fx.min(wave + WAVES * i, n - 1) * 4 + q)
                        * 64
                        + lane
                    )
                    * 4,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=gemv.CM_NT,
                )
            )
            for q in range(4)
        ]
        for i in range(per)
    ]


@traced
def stage_q_head(c, qr, qr_ld, w_qb):
    """A CTA projects complete heads, then quantizes them without a global rendezvous."""
    sh, tid, lane, wave = c["shape"], c["tid"], c["lane"], c["wave"]
    rows = 32 if c["S"] > 128 else 16
    head = c["bid"] % sh.heads
    base = c["bid"] // sh.heads * rows
    if base < c["S"]:
        count = fx.min(fx.Int32(rows), c["S"] - base)
        src = qr + fx.Int64(base) * fx.Int64(qr_ld) * fx.Int64(2)
        # The last tile repeats its final live row on padded lanes.
        for chunk in range_constexpr(rows * sh.q_lora // (8 * THREADS)):
            at = tid + chunk * THREADS
            token, col = at // (sh.q_lora // 8), at % (sh.q_lora // 8) * 8
            value = fx.Vector(
                bo.buffer_load(
                    rsrc(src),
                    (fx.min(token, count - 1) * qr_ld + col) // 2,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=0,
                )
            )
            fx.ptr_store(value, c["xl"] + (token * c["xrow"] + col) // 2)
        gpu.barrier()
        accumulators = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(rows // 16)]

        def loads(k0):
            packed = rsrc(w_qb)
            return [
                [
                    fx.Vector(
                        bo.buffer_load(
                            packed,
                            (
                                (
                                    (head * 8 + wave) * (sh.q_lora // 32)
                                    + k0 // 32
                                    + ch * 4
                                    + step
                                )
                                * 64
                                + lane
                            )
                            * 4,
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=0,
                        )
                    )
                    for step in range(4)
                ]
                for ch in range(4)
            ]

        pending = loads(0)
        for slab in range_constexpr(sh.q_lora // 512):
            operands = pending
            if const_expr(slab + 1 < sh.q_lora // 512):
                pending = loads((slab + 1) * 512)
            for tile in range_constexpr(rows // 16):
                acc = accumulators[tile]
                for ch in range_constexpr(4):
                    for step in range_constexpr(4):
                        kk = slab * 512 + ch * 128 + step * 32 + lane // 16 * 8
                        xb = fx.Vector(
                            fx.ptr_load(
                                c["xl"]
                                + ((tile * 16 + lane % 16) * c["xrow"] + kk) // 2,
                                result_type=fx.Vector.make_type(4, fx.Int32),
                            )
                        )
                        acc = gemv.mfma_bf16(
                            operands[ch][step].bitcast(fx.BFloat16),
                            xb.bitcast(fx.BFloat16),
                            acc,
                        )
                accumulators[tile] = acc
        local = fx.recast_iter(fx.Int32, c["red"])
        for tile in range_constexpr(rows // 16):
            token = tile * 16 + lane % 16
            for pair in range_constexpr(2):
                value = (
                    fx.Vector.from_elements(
                        [
                            accumulators[tile][2 * pair],
                            accumulators[tile][2 * pair + 1],
                        ],
                        fx.Float32,
                    )
                    .to(fx.BFloat16)
                    .bitcast(fx.Int32)[0]
                )
                dim = wave * 16 + lane // 16 * 4 + 2 * pair
                fx.ptr_store(value, local + (token * 128 + dim) // 2)
                if token < count:
                    bo.buffer_store(
                        value,
                        rsrc(c["iqb"]),
                        ((base + token) * sh.qrows + head * 128 + dim) // 2,
                        cache_modifier=CM_DEV,
                    )
        gpu.barrier()
        for turn in range_constexpr(rows // WAVES):
            token = wave + turn * WAVES
            task = (base + token) * sh.heads + head
            if token < count:
                packed = fx.ptr_load(local + (token * 128 + 2 * lane) // 2)
                x0, x1 = bf2_f32(packed)
                iquant_values(c, task, lane, x0, x1)
        flag_task = (base + tid) * sh.heads + head
        publish(c["put"], c["qq"], flag_task, fx.Int32(1), tid < count)


@builds(IxBuild, ABI)
def build(key: IxBuild):
    s, sh = key.tokens, key.shape
    score_blocks = key.score_blocks
    split_q, radix = key.split_q, key.radix
    reuse_q_scratch = key.reuse_q_scratch
    tl_points = key.timeline_points
    why = unsupported(sh) or unfit(key)
    assert not why, why
    if score_blocks > BLOCKS and not dual_score_device():
        raise MonoUnsupported(
            "512 indexer CTAs require an unmasked 256-CU gfx950 device"
        )
    assert key.qtasks == BLOCKS
    lay = scratch_layout(key)
    plain_lay = plain_layout(key)
    play = peer_layout(key)
    xrow = sh.q_lora + gemv.LDS_PAD
    short_select = (
        key.replicated
        and (s <= MAX_LEGACY_TOKENS or key.qlen == 6)
        and key.qlen in (1, 6, 8)
        and sh.topk == 2048
        and (key.own_rows or key.world == 1)
    )

    tuned_score = (
        key.short_gemm and key.short_owned_verify and key.qlen == 6 and s >= 48
    )
    tiled_q = tuned_score and s >= 96

    @fx.struct
    class Smem:
        red: fx.Array[fx.Float32, WAVES * 64 * 4, 16]
        # Tiled short Q uses up to 32 rows, then reuses this storage for MQA.
        xl: fx.Array[
            fx.Int32, min(s, 32 if tiled_q and s > 128 else gemv.ROWS) * xrow // 2, 16
        ]
        hist: fx.Array[fx.Int32, radix.bins, 16]
        # a row's earlier segments' (above, equal) counts (``stage_segment``)
        if not reuse_q_scratch:
            before: fx.Array[fx.Int32, 2 * BLOCKS, 16]
        # ``select.SEL_*``: a pass's decisions, then a word a row (or, a
        # replicated row's gather, a rank)
        sel: fx.Array[
            fx.Int32, isel.SEL_ROWS + max(s, key.world) + 2 * int(key.early_cnt), 16
        ]
        # a block scan's wave totals; ``select._sum_before``'s two halves
        scan: fx.Array[fx.Int32, 2 * WAVES, 16]
        # every row's kind (``select.step_table``, including all wide tiles)
        rows: fx.Array[fx.Int32, isel.ROW_WORDS * s, 16]
        # the step's score and segment tasks (``select.step_table``)
        plan: fx.Array[fx.Int32, isel.PLAN_FIRSTS + 2 * s, 16]
        # a score task's rows 1 .. rg - 1's queries and head weights
        # (``select._rows_loads``)
        if isel.piece_rows(key.qlen) > 1 and not tiled_q:
            qrows: fx.Array[
                fx.Int32, (isel.piece_rows(key.qlen) - 1) * isel.qrow_words(sh), 16
            ]
        if key.timeline:
            tls: fx.Array[fx.Int64, tl_points, 16]

    keyed = key_tuple(key, SOURCES)
    on = key.timeline

    @flyc.kernel(name=key.name, known_block_size=[THREADS, 1, 1])
    def indexer(
        qr: Int64,
        qr_ld: Int32,
        w_qb: Int64,
        kp: Int64,
        wp: Int64,
        kw_ld: Int32,
        kn_w: Int64,
        kn_b: Int64,
        slots: Int64,
        pos: Int64,
        cos: Int64,
        sin: Int64,
        cs_ld: Int32,
        maxpos: Int32,
        cache: Int64,
        cache_scale: Int64,
        ctx: Int64,
        bids: Int64,
        bt: Int64,
        bt_ld: Int32,
        out_idx: Int64,
        out_ptr: Int64,
        out_cnt: Int64,
        scratch: Int64,
        plain: Int64,
        ilog: Int64,
        peers: Int64,
        peer_off: Int64,
        rank: Int32,
        layer: Int32,
    ):
        _ = keyed
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        lds = fx.SharedAllocator().allocate(Smem).peek()
        mb = Mailbox(layer)
        bases = peer_bases(peers, key.world)
        own = load_ptr64(peers, rank)
        slab = plain + fx.Int64(plain_lay["slab"][0])
        c = {
            "S": s,
            "score_blocks": score_blocks,
            "split_q": split_q,
            "short_owned_verify": key.short_owned_verify,
            "local_short": key.short_owned_verify,
            "fast_short": tuned_score
            or (key.short_gemm and key.qlen == 6 and s == key.qlen),
            "short_score": key.short_owned_verify and s == key.qlen,
            "max_ctx": key.max_ctx,
            "radix": radix,
            "shape": sh,
            "tid": tid,
            "bid": bid,
            "lane": tid % 64,
            "wave": tid // 64,
            "rank": rank,
            "world": key.world,
            "replicated": key.replicated,
            "own_rows": key.own_rows,
            "row_keys": key.row_keys,
            "sflag_row": key.sflag_row,
            # a segment's chunk loads past the last row read 0 (``_chunk_keys``)
            "ilog_bytes": key.ilog_words * 4,
            "inter": key.interleave,
            "qlen": key.qlen,
            "rg": isel.piece_rows(key.qlen),
            "ppr": isel.pieces_a_request(key.qlen),
            "delay_rank": key.delay_rank,
            "delay_ticks": key.delay_ticks,
            "put": mb.put,
            "put_words": mb.put_words,
            "put_raw": mb.put_raw,
            "poll": mb.poll,
            "poll_raw": mb.poll_raw,
            "spin": mb.spin,
            "tag": mb.tag,
            "active_poll": key.active_poll,
            "packed_hist": key.packed_hist,
            "flat_store": key.flat_store,
            "xpose_sum": key.xpose_sum,
            "early_cnt": key.early_cnt,
            "bucket_exit": key.bucket_exit,
            "early_w": key.early_w,
            "joint_poll": key.joint_poll,
            "sel_rank": isel.SEL_ROWS + max(s, key.world),
            "red": lds.red.ptr,
            "xl": lds.xl.ptr,
            "xrow": xrow,
            "hist": lds.hist.ptr,
            # Q's final reduction barrier retires red before selection starts.
            "before": (
                fx.recast_iter(fx.Int32, lds.red.ptr)
                if reuse_q_scratch
                else lds.before.ptr
            ),
            "sel": lds.sel.ptr,
            "scan": lds.scan.ptr,
            "rows": lds.rows.ptr,
            "plan": lds.plan.ptr,
            "qrows": (
                lds.xl.ptr
                if tiled_q
                else (lds.qrows.ptr if isel.piece_rows(key.qlen) > 1 else None)
            ),
            # the indexer's regions start ``peer_off`` into every rank's buffer
            "phist": [preg(b + peer_off, play, "hist") for b in bases],
            "phist_own": preg(own + peer_off, play, "hist"),
            # replicated: every rank's slab (``plain`` is a peer buffer's plain
            # part, at one offset from every rank's base) and count pairs
            "prcnt": [preg(b + peer_off, play, "rcnt") for b in bases],
            "prcnt_own": preg(own + peer_off, play, "rcnt"),
            "prdone": [preg(b + peer_off, play, "rdone") for b in bases],
            "prdone_own": preg(own + peer_off, play, "rdone"),
            "pslab": [b + (slab - own) for b in bases],
            "slab": slab,
            "iqb": plain + fx.Int64(plain_lay["iqb"][0]),
            "iq8": plain + fx.Int64(plain_lay["iq8"][0]),
            "iw": plain + fx.Int64(plain_lay["iw"][0]),
            "ilog": ilog if key.replicated else plain + fx.Int64(plain_lay["ilog"][0]),
            "rowhist": preg(own + peer_off, play, "rowhist"),
            "args": {
                "kp": kp,
                "wp": wp,
                "kw_ld": kw_ld,
                "kn_w": kn_w,
                "kn_b": kn_b,
                "slots": slots,
                "pos": pos,
                "cos": cos,
                "sin": sin,
                "cs_ld": cs_ld,
                "maxpos": maxpos,
                "cache": cache,
                "cache_scale": cache_scale,
                "ctx": ctx,
                "bids": bids,
                "bt": bt,
                "bt_ld": bt_ld,
                "out_idx": out_idx,
                "out_ptr": out_ptr,
                "out_cnt": out_cnt,
            },
        }
        for region in (
            "qrdy", "qq", "kdone", "sflag", "cnt", "sge", "emitted"
        ):  # fmt: skip
            c[region] = sreg(scratch, lay[region][0], region)
        tls = lds.tls.ptr if on else None
        c["stamp"] = lambda k: stamp(on, tls, tid, k)
        c["tl_pass"] = TL_PASS0
        c["tl_score"] = key.score_tl0
        stamp_begin(on, tls, tid, tl_points)
        isel.step_table(c)
        total, lg = isel.score_plan(c)
        # the query feeds only the scorer: a step of short rows alone (every
        # key selected) writes its keys and slots without wq_b. Every CTA
        # reads the same rows, so every CTA takes the same branch.
        projects = total > 0
        if const_expr(score_blocks > BLOCKS and not split_q):
            projects = projects & (bid < BLOCKS)
        if projects:
            # wq_b's rows in flight first; the per-token stage runs under them
            qgroup = bid % BLOCKS if const_expr(split_q) else bid
            qbase = bid // BLOCKS * (s // 2) if const_expr(split_q) else fx.Int32(0)

            # the token rows 16 at a time against the same wq_b rows; a group's
            # chunks all issued before any is stored, the next group's issued
            # before this one's MFMAs
            def project(base, count, ops):
                groups = [
                    (t0, min(gemv.ROWS, count - t0))
                    for t0 in range(0, count, gemv.ROWS)
                ]

                def group_loads(t0, sg):
                    rows = qr + fx.Int64(base + t0) * fx.Int64(qr_ld) * fx.Int64(2)
                    return gemv.rows_loads(tid, rows, sg, sh.q_lora, qr_ld, cm=0)

                xs = group_loads(*groups[0])
                for i, (t0, sg) in enumerate(groups):
                    gemv.rows_store(tid, xs, sg, sh.q_lora, c["xl"], xrow)
                    gpu.barrier()
                    if i + 1 < len(groups):
                        xs = group_loads(*groups[i + 1])
                    stage_qgemv(c, qgroup, ops, base + t0, sg)

            if const_expr(tiled_q):
                if isel.short_verify_step(c):
                    if bid < s:
                        stage_k(c, bid)
                    stage_q_head(c, qr, qr_ld, w_qb)
                    stamp(on, tls, tid, 1)
                else:
                    ops = shuffled_q_loads(
                        c["lane"], c["wave"], w_qb, qgroup, sh.q_lora
                    )
                    if bid < s:
                        stage_k(c, bid)
                    project(qbase, s, ops)
                    publish(c["put"], c["qrdy"], bid, fx.Int32(1), tid == 0)
                    stamp(on, tls, tid, 1)
                    stage_iquant(c, bid, s)
            else:
                ops = shuffled_q_loads(c["lane"], c["wave"], w_qb, qgroup, sh.q_lora)
                if bid < s:
                    stage_k(c, bid)
                project(qbase, s // 2 if split_q else s, ops)
                publish(c["put"], c["qrdy"], bid, fx.Int32(1), tid == 0)
                stamp(on, tls, tid, 1)
                stage_iquant(c, bid, s)
        else:
            if bid < s:
                stage_k(c, bid)
        stamp(on, tls, tid, 2)
        if const_expr(key.stream_scores):
            isel.score_row_stream(c)
        else:
            if const_expr(key.short_owned_verify and s == key.qlen):
                if isel.short_verify_step(c):
                    narrow = {
                        **c,
                        "rg": 2,
                        "ppr": key.qlen // 2,
                        "wide_fp8": key.short_gemm and key.qlen == 6,
                    }
                    for task in range(bid, total, BLOCKS):
                        q, t = isel.locate_score(narrow, task)
                        isel.stage_score(narrow, q, t, fx.Int32(1), 1)
                else:
                    for task in range(bid, total, BLOCKS):
                        q, t = isel.locate_score(c, task)
                        isel.score_task(c, q, t, lg)
            elif const_expr(tuned_score):
                if isel.short_verify_step(c):
                    requests = s // key.qlen
                    per = BLOCKS // requests
                    width = -(-isel.SHORT_VERIFY_CTX // (isel.SCORE_KEYS * per))
                    p, part = bid % requests, bid // requests
                    units = isel.score_units(c, p)
                    u0 = part * width
                    if (part < per) & (u0 < units):
                        isel.stage_score(
                            {**c, "wide_fp8": True},
                            p,
                            u0,
                            fx.min(units - u0, fx.Int32(width)),
                            width,
                        )
                else:
                    for task in range(bid, total, BLOCKS):
                        q, t = isel.locate_score(c, task)
                        isel.score_task(c, q, t, lg)
            else:
                for task in range(bid, total, BLOCKS):
                    q, t = isel.locate_score(c, task)
                    isel.score_task(c, q, t, lg)
        stamp(on, tls, tid, 3)
        # a long row's segments next, one a CTA, all resident: each waits on
        # its own units' scores, then on its row's other segments every pass
        stotal, cps_lg = isel.segment_plan(c)
        if bid < stotal:
            r, g = isel.locate_segment(c, bid)
            if const_expr(short_select):
                _, n, _, split = isel.row_kind(c, r)
                if (n <= isel.LOCAL_SELECT_MAX) & (~split | (key.world == 1)):
                    if g == 0:
                        if const_expr(key.short_owned_verify):
                            if isel.short_verify_step(c):
                                isel.stage_short_selection(
                                    {**c, "direct": True}, r, bid, n
                                )
                            else:
                                isel.stage_short_selection(c, r, bid, n)
                        else:
                            isel.stage_short_selection(c, r, bid, n)
                else:
                    isel.stage_segment(c, r, g, bid, cps_lg)
            else:
                isel.stage_segment(c, r, g, bid, cps_lg)
            stamp(on, tls, tid, 6)
        # a row's other slots last: a short row waits on the earlier long rows'
        # counts only, a replicated long row on every rank's winners
        emits = bid >= BLOCKS - s
        if const_expr(score_blocks > BLOCKS):
            emits = emits & (bid < BLOCKS)
        if emits:
            isel.stage_row(c, BLOCKS - 1 - bid)
        if bid < BLOCKS:
            stamp_flush(
                on, tls, plain + fx.Int64(plain_lay["tl"][0]), tid, bid, tl_points
            )

    @launcher(key.name)
    def launch(
        qr: Int64,
        qr_ld: Int32,
        w_qb: Int64,
        kp: Int64,
        wp: Int64,
        kw_ld: Int32,
        kn_w: Int64,
        kn_b: Int64,
        slots: Int64,
        pos: Int64,
        cos: Int64,
        sin: Int64,
        cs_ld: Int32,
        maxpos: Int32,
        cache: Int64,
        cache_scale: Int64,
        ctx: Int64,
        bids: Int64,
        bt: Int64,
        bt_ld: Int32,
        out_idx: Int64,
        out_ptr: Int64,
        out_cnt: Int64,
        scratch: Int64,
        plain: Int64,
        ilog: Int64,
        peers: Int64,
        peer_off: Int64,
        rank: Int32,
        layer: Int32,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        indexer(
            qr,
            qr_ld,
            w_qb,
            kp,
            wp,
            kw_ld,
            kn_w,
            kn_b,
            slots,
            pos,
            cos,
            sin,
            cs_ld,
            maxpos,
            cache,
            cache_scale,
            ctx,
            bids,
            bt,
            bt_ld,
            out_idx,
            out_ptr,
            out_cnt,
            scratch,
            plain,
            ilog,
            peers,
            peer_off,
            rank,
            layer,
        ).launch(grid=(score_blocks,), block=(THREADS,), stream=stream)

    ABI.check(indexer, launch)
    if score_blocks > BLOCKS:
        compile_kernels([(launch, ABI)])
        resources = launcher_resources(launch)
        if not dual_score_resources_fit(resources):
            raise MonoUnsupported(f"512 indexer CTAs cannot all reside: {resources}")
    return launch


def dual_score_device(device=None) -> bool:
    import os

    import torch

    if not torch.cuda.is_available() or any(
        os.environ.get(name)
        for name in ("ROC_GLOBAL_CU_MASK", "HSA_CU_MASK", "HIP_CU_MASK")
    ):
        return False
    props = torch.cuda.get_device_properties(device)
    return (
        getattr(props, "gcnArchName", "").split(":", 1)[0] == "gfx950"
        and props.multi_processor_count == BLOCKS
    )


# ==== the DeepSeek V4 indexer (``dsa_indexer`` V4 modules)
# Paged index query, head weights, scoring and both selections in one launch.
#
# Reads the same MXFP8 latent and BF16 attention norm as the native indexer.
# The stages are shared with the layer monokernels, including FP4 query
# rounding, the candidate-block tree and lifting REINDEX columns to real rows.
# Each TP rank holds the replicated indexer and writes its own selection.

_CURRENT_STREAM = fx.Stream(None)
# a wide step (> 64 rows) streams each row's selection through one CTA
# (``rowstream``) once its longest row passes this many columns; below it the
# segment tree spreads the lists over the CTAs
ROW_STREAM_MIN = 32768
# the fewest rows a step's long rows stream (one CTA a row) rather than go
# through the segment trees (many CTAs a row): a FULL build's, a producer's
FULL_STREAM_ROWS, PRODUCER_STREAM_ROWS = 65, 24
# a FULL build of FULL_SPLIT_ROWS..64 rows splits its long rows over two CTAs
# (``stage_row_split``) past these columns (the trees win on shorter rows)
FULL_SPLIT_ROWS = 48


def full_split_min(s):
    return 90112 if s < 54 else 81920


def _tree(c, s, bid, kind, bound_max, base=0):
    if c.get("world", 1) > 1:
        return _tree_tp(c, s, bid, kind, bound_max, base)
    return _tree_local(c, s, bid, kind, bound_max, base)


@traced
def _tree_local(c, s, bid, kind, bound_max, base=0, first=0, rows=None):
    """Rows first .. first + rows (every row by default) with the original
    full-width mailbox strides; the bound read a 64-row tile at a time."""
    rows = s if rows is None else rows
    segment = isp.segment_for(c["select_seg"], kind)
    raw_max = None
    for tile in range_constexpr(-(-rows // 64)):
        r = c["lane"] if tile == 0 else c["lane"] + 64 * tile
        v = uniform(wave_max(ld_i32(c["args"]["ibound"], first + fx.min(r, rows - 1))))
        raw_max = v if raw_max is None else fx.max(raw_max, v)
    for level in range_constexpr(ip.top_level(kind, bound_max, seg=segment) + 1):
        slots = ip.list_count(
            ip.kind_bound(kind, raw_max), level, ip.KINDS[kind], seg=segment
        )
        if const_expr(level == 0 and _pairs(c, kind, rows)):
            # past BLOCKS rows of one final list each: a CTA's two lists (tasks
            # f and f + BLOCKS) through one paired select
            task0 = first_task(bid, base)
            t1 = first + fx.min(task0, rows - 1)
            t2 = first + fx.min(task0 + BLOCKS, rows - 1)
            raw1 = ld_i32(c["args"]["ibound"], t1)
            raw2 = ld_i32(c["args"]["ibound"], t2)
            pair = (
                (slots == 1)
                & (task0 + BLOCKS < rows)
                & (fx.max(raw1, raw2) <= PAIR_MAX)
            )
            if pair:
                stage_ilist_pair(c, t1, raw1, t2, raw2, ip.chunks(bound_max))
            if ~pair:
                _tree_level(c, rows, slots, bid, base, first, kind, level, bound_max)
        else:
            _tree_level(c, rows, slots, bid, base, first, kind, level, bound_max)
        base = base + rows * slots
    return base


def _pairs(c, kind, rows):
    """Whether a rank-local tree pairs its level-0 lists (``stage_ilist_pair``):
    the FULL and REINDEX binaries (the candidate producer's is at its register
    limit: a paired select spills it)."""
    return (
        kind == "sel"
        and (c.get("full_only", False) or c.get("reindex_share", False))
        and rows > BLOCKS
        and c.get("world", 1) == 1
        and c.get("build_world", 1) == 1
        and c.get("compact_selected_rows", False)
        and c.get("fast_select", False)
    )


@traced
def _tree_level(c, rows, slots, bid, base, first, kind, level, bound_max):
    for task in range(first_task(bid, base), rows * slots, BLOCKS):
        # Distribute each segment across the rows before its successor;
        # any second task on a CTA then comes from the final short segment.
        t, j = first + task % rows, task // rows
        raw = ld_i32(c["args"]["ibound"], t)
        stage_ilist(c, t, j, raw, kind, level, bound_max, ip.chunks(bound_max))


def _tree_tp(c, s, bid, kind, bound_max, base=0):
    if s > 64:
        return _tree_tp_wide(c, s, bid, kind, bound_max, base)
    return _tree_tp_one(c, s, bid, kind, bound_max, base)


@traced
def _tree_tp_wide(c, s, bid, kind, bound_max, base=0):
    """`_tree_tp` past one wave: lane l holds rows l, l + 64, ...; each level's
    lists scanned tile by tile, a tile's scan carrying the earlier tiles'
    total; a task's row and first list found in the one tile that holds it."""
    segment = c["block_select_seg"] if kind == "blk" else c["select_seg"]
    lane = c["lane"]
    tiles = -(-s // 64)
    rs, bounds, elig = [], [], []
    for tile in range_constexpr(tiles):
        r = lane + 64 * tile
        mode, owner, _first, raw = row_work(c, fx.min(r, s - 1))
        e = (r < s) & ((mode != tp.OWNED) | (owner == c["rank"]))
        if const_expr("select_split" in c):
            e = e & ((mode == tp.SPLIT) if c["select_split"] else (mode != tp.SPLIT))
        rs.append(r)
        bounds.append(ip.kind_bound(kind, raw))
        elig.append(e)
    for level in range_constexpr(ip.top_level(kind, bound_max, seg=segment) + 1):
        carry = fx.Int32(0)
        starts, ends = [], []
        for tile in range_constexpr(tiles):
            count = elig[tile].select(
                ip.list_count(bounds[tile], level, ip.KINDS[kind], seg=segment),
                fx.Int32(0),
            )
            end = wave_incl_scan(count, lane) + carry
            starts.append(end - count)
            ends.append(end)
            carry = uniform(read_lane_i32(end, 63))
        total = carry
        for task in range(first_task(bid, base), total, BLOCKS):
            row = fx.Int32(-1)
            at = fx.Int32(-1)
            for tile in range_constexpr(tiles):
                hit = (task >= starts[tile]) & (task < ends[tile]) & elig[tile]
                row = fx.max(row, uniform(wave_max(hit.select(rs[tile], fx.Int32(-1)))))
                at = fx.max(
                    at, uniform(wave_max(hit.select(starts[tile], fx.Int32(-1))))
                )
            stage_ilist(
                c,
                row,
                task - at,
                ld_i32(c["args"]["ibound"], row),
                kind,
                level,
                bound_max,
                ip.chunks(bound_max),
            )
        base = base + total
    return base


@traced
def _tree_tp_one(c, s, bid, kind, bound_max, base=0):
    segment = c["block_select_seg"] if kind == "blk" else c["select_seg"]
    lane = c["lane"]
    mode, owner, _first, raw = row_work(c, fx.min(lane, s - 1))
    bound = ip.kind_bound(kind, raw)
    eligible = (lane < s) & ((mode != tp.OWNED) | (owner == c["rank"]))
    if const_expr("select_split" in c):
        eligible = eligible & (
            (mode == tp.SPLIT) if c["select_split"] else (mode != tp.SPLIT)
        )
    for level in range_constexpr(ip.top_level(kind, bound_max, seg=segment) + 1):
        count = eligible.select(
            ip.list_count(bound, level, ip.KINDS[kind], seg=segment), fx.Int32(0)
        )
        end = wave_incl_scan(count, lane)
        start = end - count
        total = uniform(read_lane_i32(end, s - 1))
        for task in range(first_task(bid, base), total, BLOCKS):
            hit = (task >= start) & (task < end) & eligible
            row = uniform(wave_max(hit.select(lane, fx.Int32(-1))))
            index = task - uniform(read_lane_i32(start, row))
            stage_ilist(
                c,
                row,
                index,
                ld_i32(c["args"]["ibound"], row),
                kind,
                level,
                bound_max,
                ip.chunks(bound_max),
            )
        base = base + total
    return base


@traced
def _raw_max(c, s):
    """The step's longest row bound (every 64-row tile's)."""
    raw_max = None
    for tile in range_constexpr(-(-s // 64)):
        r = c["lane"] if tile == 0 else c["lane"] + 64 * tile
        v = uniform(wave_max(ld_i32(c["args"]["ibound"], fx.min(r, s - 1))))
        raw_max = v if raw_max is None else fx.max(raw_max, v)
    return raw_max


@traced
def _run_fp4_local(c, s, bid, bound_max):
    run_scores4(c, 0, s, bid, ip.chunks(bound_max))
    stream_rows = (
        FULL_STREAM_ROWS if c.get("full_only", False) else PRODUCER_STREAM_ROWS
    )
    narrow_full = c.get("full_only", False) and FULL_SPLIT_ROWS <= s < FULL_STREAM_ROWS
    if const_expr(narrow_full):
        stream_rows = FULL_SPLIT_ROWS
    stream = (
        s >= stream_rows
        and bound_max > 18432
        and c["select_seg"] >= 2 * 8192 + ip.TOPK_BLOCKS
    )
    if const_expr(stream):
        # decided out here: a traced call inside a dynamic branch would carry
        # the stage dict's methods as branch state -- flat dynamic ifs below
        long_rows = _raw_max(c, s) > (
            full_split_min(s) if narrow_full else ROW_STREAM_MIN
        )
        if const_expr(c.get("full_only", False)):
            if const_expr(2 * s <= BLOCKS):
                if long_rows:
                    stage_row_multi(c, s, bid, ip.chunks(bound_max))
            elif const_expr(s > BLOCKS):
                if long_rows:
                    # one CTA a row, then the rest several CTAs a row
                    stage_row_stream(
                        c, bid, ld_i32(c["args"]["ibound"], bid), ip.chunks(bound_max)
                    )
                    stage_row_parts(c, s, bid, ip.chunks(bound_max))
            else:
                if long_rows:
                    for t in range(bid, s, BLOCKS):
                        stage_row_stream(
                            c, t, ld_i32(c["args"]["ibound"], t), ip.chunks(bound_max)
                        )
            if ~long_rows:
                _tree(c, s, bid, "sel", bound_max)
        else:
            producing = c["args"]["iprod"] != 0
            if long_rows & producing:
                if const_expr(s <= BLOCKS):
                    stage_prod_multi(c, s, bid, ip.chunks(bound_max))
                else:
                    for t in range(bid, s, BLOCKS):
                        raw = ld_i32(c["args"]["ibound"], t)
                        stage_row_stream(c, t, raw, ip.chunks(bound_max), "blk")
                        stage_sel_in_blocks(c, t, raw)
            if long_rows & ~producing:
                for t in range(bid, s, BLOCKS):
                    stage_row_stream(
                        c, t, ld_i32(c["args"]["ibound"], t), ip.chunks(bound_max)
                    )
            if ~long_rows:
                _tree(c, s, bid, "sel", bound_max)
            if ~long_rows & producing:
                # (any first CTA covers the tasks: placed past the sel tree's)
                _tree(c, s, bid, "blk", bound_max, s)
    else:
        next_base = _tree(c, s, bid, "sel", bound_max)
        if const_expr(not c.get("full_only", False)):  # noqa: SIM102
            if c["args"]["iprod"] != 0:
                _tree(c, s, bid, "blk", bound_max, next_base)


@traced
def _run_fp4_q6_owned(c, s, bid, bound_max):
    first, rows = c["row_first"], c["row_count"]
    run_scores4(c, first, rows, bid, ip.chunks(bound_max))
    _tree_local(c, s, bid, "sel", bound_max, first=first, rows=rows)


def _run_fp4_local_dispatch(c, s, bid, bound_max):
    # The build's output_world is a Python int. Keep this host-time selection
    # outside traced dynamic branches, whose state cannot carry Mailbox methods.
    if c.get("output_world", 1) > 1:
        _run_fp4_q6_owned(c, s, bid, bound_max)
    else:
        _run_fp4_local(c, s, bid, bound_max)


@traced
def _run_fp4_tp(c, key, peers, rank, ix_meta, step_fence):
    s = key.tokens
    if step_fence != 0:
        c["poll"]([(c["ix_fenced"], 0, 1)])
    _run_tp_scores(c, key.world, rank, ix_meta)
    bases = peer_addrs(peers, key.world)
    co = {
        **c,
        "world": key.world,
        "rank": rank,
        "tp_direct": False,
        "select_seg": 8192 if key.full_only else 4096,
        "block_select_seg": 8192,
        "list_storage_segment": 4096,
        "block_list_storage_segment": 8192,
        "peer_addr": lambda p: pick(bases, p),
        "peer_plain": key.peer_plain,
        "ix_peer_layout": {
            n: (off + key.peer_offset, size)
            for n, (off, size) in tp.peer_layout(s, key.world).items()
        },
        "ix_plain_layout": tp.plain_layout(s),
        "ix_pairs": {
            kind: pick(bases, rank)
            + key.peer_plain
            + tp.plain_layout(s)[f"ix_{kind}_pairs"][0]
            for kind in tp.KINDS
        },
        "args": {**c["args"], "ix_meta": ix_meta},
        "load_bound": lambda row: ld_i32(c["args"]["ibound"], row),
    }
    initialize_tp(co)
    # A split row has fewer leaves. An 8K leaf keeps its Top512 root in
    # two levels at the common TP2/TP4 160K sizes; owners keep 4K leaves
    # to distribute many independent rows across the whole CTA grid.
    next_base = _tree(
        {**co, "select_seg": 8192, "select_split": True},
        s,
        co["bid"],
        "sel",
        key.bound_max,
    )
    next_base = _tree(
        {**co, "select_split": False}, s, co["bid"], "sel", key.bound_max, next_base
    )
    if const_expr(not key.full_only):  # noqa: SIM102
        if co["args"]["iprod"] != 0:
            next_base = run_splits(co, "blk", next_base)
            _tree(
                {**co, "select_split": False},
                s,
                co["bid"],
                "blk",
                key.bound_max,
                next_base,
            )
    for t in range(co["bid"], s, BLOCKS):
        mode, owner, _first, _count = row_work(co, t)
        finish_row(co, t, "sel", mode, owner)
        if const_expr(not key.full_only):  # noqa: SIM102
            if co["args"]["iprod"] != 0:
                finish_row({**co, "tp_direct": True}, t, "blk", mode, owner)


@traced
def _run_tp_scores(c, world, rank, meta):
    if c["args"]["ilift"] != 0:
        _run_tp_reindex_scores(c, world, rank, meta)
    else:
        run_scores4(c, 0, c["S"], c["bid"], ip.chunks(c["bound_max"]))


@traced
def _run_tp_reindex_scores(c, world, rank, meta):
    co = {**c, "world": world, "rank": rank, "args": {**c["args"], "ix_meta": meta}}
    initialize_scores(co)
    run_scores4(co, 0, co["S"], co["bid"], ip.chunks(co["bound_max"]))


@traced
def _tail_wait(c, key, flags):
    """CTA 0 waits for every row's flag in ``flags`` (every rank's outputs
    here) before the launch ends."""
    if c["bid"] == 0:
        if c["tid"] < key.tokens:
            c["poll"]([(f, c["tid"], 1) for f in flags])
        gpu.barrier()


@traced
def _load_latent(tid, qr, qr_scale, qxl, qxsl, t0, n, query_rank, live):
    """The latent rows' MXFP8 codes and E8M0 scales into LDS by 16-byte loads
    (a row is query_rank / 16 of them, its LDS row 16-byte aligned), every load
    of a thread out before its stores; the scale codes a word (4 of a row's) a
    load."""
    qx8_words = query_rank // 4
    quads = qx8_words // 4
    total = n * quads
    per = -(-total // THREADS)
    us = [tid + r * THREADS for r in range(per)]
    vs = [
        bo.buffer_load(
            rsrc(qr),
            fx.min(t0 + fx.min(u, total - 1) // quads, live - 1) * qx8_words
            + (fx.min(u, total - 1) % quads) * 4,
            vec_width=4,
            dtype=T.i32,
            cache_modifier=CM_DEV,
        )
        for u in us
    ]
    sw = query_rank // 32 // 4  # a row's scale words
    stot = n * sw
    sper = -(-stot // THREADS)
    sus = [tid + r * THREADS for r in range(sper)]
    ws = [
        fx.Int32(
            bo.buffer_load(
                rsrc(qr_scale),
                fx.min(t0 + fx.min(u, stot - 1) // sw, live - 1) * sw
                + fx.min(u, stot - 1) % sw,
                vec_width=1,
                dtype=T.i32,
                cache_modifier=CM_DEV,
            )
        )
        for u in sus
    ]
    for r in range_constexpr(per):
        u = us[r]
        if u < total:
            fx.ptr_store(
                fx.Vector(vs[r]),
                qxl + (u // quads) * lds_row(qx8_words) + (u % quads) * 4,
            )
    for r in range_constexpr(sper):
        u = sus[r]
        if u < stot:
            for b in range_constexpr(4):
                fx.ptr_store(
                    (ws[r] >> (b * 8)) & 255,
                    qxsl + (u // sw) * lds_row(query_rank // 32) + (u % sw) * 4 + b,
                )
    gpu.barrier()


@builds(IndexerBuild, INDEXER_ABI)
def build_indexer(key: IndexerBuild):
    s = key.tokens
    if not 1 <= s <= MAX_ROWS or key.bound_max <= 0:
        raise ValueError(f"unsupported V4.1 indexer build: {key}")
    if not key.fp4:
        raise ValueError("standalone V4.1 indexer requires FP4")
    if key.world not in (1, 2, 4, 8):
        raise ValueError("cross-TP V4.1 indexer requires FP4 and TP1/2/4/8")
    query_rank, qx8_words = key.query_rank, key.query_rank // 4
    layout = indexer_scratch_layout(key)
    keyed = key_tuple(key, SOURCES)
    projection_rows = s // key.q6_row_world
    rows = tile_rows(projection_rows)
    tiles = token_tiles(projection_rows)
    parts = 2 if s > 32 else 4
    split_weights = _split_weights(key) and key.q6_row_world == 1
    select_segment = _select_segment(key)
    sel = lds_words(select_segment // THREADS, fast_hist=True)
    sel_hist, sel_buf = sel["hist"], sel["buf"]
    peer_topk = ip.TOPK if key.full_only else ip.TOPK_BLOCKS
    sel_keys = selection_keys(key)

    @fx.struct
    class ProjectionLds:
        red: fx.Array[fx.Float32, WAVES * 2 * 64 * 4, 16]
        qxl: fx.Array[fx.Int32, rows * lds_row(qx8_words), 16]
        qxsl: fx.Array[fx.Int32, rows * lds_row(query_rank // 32), 16]
        nbl: fx.Array[fx.Int32, 1, 16]

    @fx.struct
    class SelectionLds:
        sk: fx.Array[fx.Int32, sel_keys, 16]
        sh: fx.Array[fx.Int32, sel_hist, 16]
        sb: fx.Array[fx.Int32, sel_buf, 16]
        si: fx.Array[fx.Int32, key.world * peer_topk if key.world > 1 else 1, 16]
        rs: fx.Array[fx.Int32, 4, 16]
        rc: fx.Array[fx.Int32, WAVES * 2, 16]
        rb: fx.Array[
            fx.Int32,
            (BLOCKS * 2 if key.world > 1 and not key.full_only else 1),
            16,
        ]

    @fx.union
    class StageLds:
        project: ProjectionLds
        select: SelectionLds

    name = kernel_symbol(
        "mono_paged_indexer",
        s=s,
        c=key.bound_max,
        fp4=int(key.fp4),
        mfma=int(key.mfma),
        diag=key.diag_off,
        tp=key.world,
        po=key.peer_offset,
        pp=key.peer_plain,
        full=int(key.full_only),
        hidden=key.hidden_size,
        qr=query_rank,
        q6rw=key.q6_row_world,
        q6ready=key.q6_output_ready,
    )

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def indexer(
        hidden: Int64, qr: Int64, qr_scale: Int64, iq_w: Int64, iq_ws: Int64,
        iw_w: Int64, pos: Int64, cos: Int64, sin: Int64, iq: Int64, iqs: Int64,
        iw: Int64, plane: Int64, pscale: Int64, iplan: Int64, itab: Int64,
        itab_stride: Int32, itab_len: Int32, ibatch: Int64, ishift: Int32,
        ibound: Int64, ilog: Int64, lstride: Int32, isel: Int64, icand: Int64,
        ilift: Int32, iprod: Int32, ibmax: Int64, bstride: Int32, icout: Int64,
        irow: Int64, kmeta: Int64, table: Int64, rows_per_page: Int32,
        page_rows: Int32, main_off: Int32, scratch: Int64, layer: Int32,
        peers: Int64, rank: Int32, ix_meta: Int64,
        step_state: Int64, step_fence: Int32, irows: Int32,
    ):  # fmt: skip
        tid, bid = fx.thread_idx.x, fx.block_idx.x
        alloc = fx.SharedAllocator()
        storage = alloc.allocate(StageLds)
        pr, se = storage.project.peek(), storage.select.peek()
        mb = (
            Mailbox(layer)
            if key.diag_off < 0
            else Mailbox(layer, scratch + fx.Int64(key.diag_off), region_ids(layout))
        )
        if const_expr(key.full_only):
            ilift = fx.Int32(0)
            iprod = fx.Int32(0)
        if const_expr(key.q6_row_world > 1):
            # This binary is admitted only for a non-producing REINDEX layer.
            ilift = fx.Int32(1)
            iprod = fx.Int32(0)
        row_first = rank * projection_rows if key.q6_row_world > 1 else 0
        c = {
            "S": s, "tid": tid, "bid": bid, "lane": tid % 64, "wave": tid // 64,
            "bound_max": key.bound_max,
            # the step's live rows: a wider build's rows past them are pads
            # (the host's batch id -1, bound 0), their hidden and latent
            # reads clamped to the last live row
            "live_rows": fx.max(irows, 1),
            "hidden_size": key.hidden_size, "query_rank": query_rank,
            "red": pr.red.ptr, "qxl": pr.qxl.ptr, "qxsl": pr.qxsl.ptr,
            "put": mb.put, "put_bf": mb.put_bf, "put_words": mb.put_words,
            "poll": mb.poll, "tok_par": False,
            "row_first": row_first, "row_count": projection_rows,
            "output_world": key.q6_row_world,
            "spin": mb.spin,
            "radix_sel": se.rs.ptr, "radix_scan": se.rc.ptr, "radix_before": se.rb.ptr,
            "defer_selected_rows": True,
            "score_depth": 1,
            "mfma32": True,
            "single_row_depth": 2,
            "wide_single_row_score": True,
            "fast_select": True,
            "compact_selected_rows": True,
            "list_ready": True,
            "full_only": key.full_only,
            "tight_select_width": key.full_only,
            "select_seg": select_segment,
            "query_ready": True,
            "query_parts": parts,
            "split_weights": split_weights,
            "single_row_full": True,
            "index_fp4": True, "index_mfma": key.mfma,
            # the build's own TP world (a TP build's short steps run the local
            # paths too): the row stream's small LDS select spills a TP build
            "build_world": key.world,
            # a REINDEX binary's all-blocks steps share a request's key loads
            # (``score_fp4._scores_local_shared``)
            "reindex_share": key.bound_max <= 18432 and not key.full_only,
            "args": {
                "iact": 1, "iq_w": iq_w, "iq_ws": iq_ws, "iw_w": iw_w,
                "pos": pos, "cos": cos, "sin": sin,
                "iq_out": iq, "iqs_out": iqs, "iw_out": iw,
                "iq": iq, "iqs": iqs, "iw": iw, "plane": plane, "pscale": pscale,
                "iplan": iplan, "itab": itab, "itab_stride": itab_stride,
                "itab_len": itab_len, "ibatch": ibatch, "ishift": ishift,
                "ibound": ibound, "ilog": ilog, "lstride": lstride, "isel": isel,
                "icand": icand, "ilift": ilift, "iprod": iprod,
                "ibmax": ibmax, "bstride": bstride, "icout": icout, "irow": irow,
                "kmeta": kmeta, "table": table, "rows_per_page": rows_per_page,
                "page_rows": page_rows, "main_off": main_off,
            },
        }  # fmt: skip
        for region, (off, _) in layout.items():
            c[region] = sreg(scratch, off, region)
        if const_expr(key.q6_row_world > 1):
            bases = peer_addrs(peers, key.q6_row_world)
            c["sym"] = pick(bases, rank)
            c["peer_addr"] = lambda p: pick(bases, p)
            c["peer"] = {"irdy": key.q6_output_ready}
            c["irdy"] = lanes_preg(c["sym"], key.q6_output_ready, "irdy")
        short_step = fx.Boolean(True)
        if const_expr(key.world > 1):
            short_step = (ld_i32(ix_meta, 3) & 65536) != 0
            if (step_fence != 0) & ~short_step & (ilift == 0) & (bid == BLOCKS - 1):
                if tid < 64:
                    epoch = _ld64(rsrc(step_state), EPOCH) + 1
                    _fence(
                        peer_bases(peers, key.world),
                        fx.Int64(key.peer_plain - FENCE_BYTES),
                        rank,
                        step_state,
                        epoch,
                        key.world,
                        False,
                    )
                    _keep_epoch(step_state, epoch)
                publish(c["put"], c["ix_fenced"], 0, 1, tid == 0)
        for rep in range_constexpr(-(-(len(tiles) * ip.HEADS * parts) // BLOCKS)):
            task = bid + rep * BLOCKS
            for i, (t0, n) in enumerate(tiles):
                if (task >= i * ip.HEADS * parts) & (task < (i + 1) * ip.HEADS * parts):
                    first = row_first + t0
                    # the head part's wq_b operands out ahead of the x tile's
                    ops = proj_weight_ops(
                        c, (task % (ip.HEADS * parts)) // parts, task % parts, parts
                    )
                    _load_latent(
                        tid,
                        qr,
                        qr_scale,
                        pr.qxl.ptr,
                        pr.qxsl.ptr,
                        first,
                        n,
                        query_rank,
                        c["live_rows"],
                    )
                    project_group(
                        c,
                        hidden,
                        first,
                        n,
                        (task % (ip.HEADS * parts)) // parts,
                        task % parts,
                        parts,
                        with_weight=not split_weights,
                        ops=ops,
                    )
        if const_expr(split_weights):
            first = (s + 1) // 2
            for i, (t0, n) in enumerate(((0, first), (first, s - first))):
                start = len(tiles) * ip.HEADS * parts + i * ip.HEADS
                if (bid >= start) & (bid < start + ip.HEADS):
                    head = bid - start
                    head_weight(c, hidden, t0, n, head)
                    publish(
                        c["put"],
                        c["iwready"],
                        (t0 + tid) * ip.HEADS + head,
                        1,
                        tid < n,
                    )
        c["sel_lds"] = {
            "keys": se.sk.ptr,
            "hist": se.sh.ptr,
            "buf": se.sb.ptr,
            "identities": se.si.ptr,
        }
        if const_expr(key.world > 1):
            # REINDEX has at most 2048 eight-row candidate blocks.
            # Its compressed key set is cheaper to select locally than
            # to split, merge and publish over the peer interconnect.
            if short_step | (ilift != 0):
                _run_fp4_local_dispatch(c, s, bid, key.bound_max)
            else:
                _run_fp4_tp(c, key, peers, rank, ix_meta, step_fence)
        else:
            _run_fp4_local_dispatch(c, s, bid, key.bound_max)
        if const_expr(key.q6_row_world > 1):
            # All query rows' lifted pool selections are replicated before K2.
            # The existing step begin clears this peer IRDY region, and every
            # selecting layer uses its original Mailbox layer tag.
            _tail_wait(c, key, [c["irdy"]])
        _ = keyed

    @launcher(name)
    def launch(
        hidden: Int64, qr: Int64, qr_scale: Int64, iq_w: Int64, iq_ws: Int64,
        iw_w: Int64, pos: Int64, cos: Int64, sin: Int64, iq: Int64, iqs: Int64,
        iw: Int64, plane: Int64, pscale: Int64, iplan: Int64, itab: Int64,
        itab_stride: Int32, itab_len: Int32, ibatch: Int64, ishift: Int32,
        ibound: Int64, ilog: Int64, lstride: Int32, isel: Int64, icand: Int64,
        ilift: Int32, iprod: Int32, ibmax: Int64, bstride: Int32, icout: Int64,
        irow: Int64, kmeta: Int64, table: Int64, rows_per_page: Int32,
        page_rows: Int32, main_off: Int32, scratch: Int64, layer: Int32,
        peers: Int64, rank: Int32, ix_meta: Int64,
        step_state: Int64, step_fence: Int32, irows: Int32,
        stream: fx.Stream = _CURRENT_STREAM,
    ):  # fmt: skip
        _ = keyed
        indexer(
            hidden,
            qr,
            qr_scale,
            iq_w,
            iq_ws,
            iw_w,
            pos,
            cos,
            sin,
            iq,
            iqs,
            iw,
            plane,
            pscale,
            iplan,
            itab,
            itab_stride,
            itab_len,
            ibatch,
            ishift,
            ibound,
            ilog,
            lstride,
            isel,
            icand,
            ilift,
            iprod,
            ibmax,
            bstride,
            icout,
            irow,
            kmeta,
            table,
            rows_per_page,
            page_rows,
            main_off,
            scratch,
            layer,
            peers,
            rank,
            ix_meta,
            step_state,
            step_fence,
            irows,
        ).launch(grid=(BLOCKS, 1, 1), block=(THREADS, 1, 1), stream=stream)

    INDEXER_ABI.check(indexer, launch)
    # the score epilogue as compiled scalar ops: the SLP vectorizer pairs them
    # into packed ops, which do not co-issue in an MFMA's shadow
    launch.compile_hints["llvm_options"] = {
        **launch.compile_hints.get("llvm_options", {}),
        "slp-threshold": 1000000,
    }
    return launch
