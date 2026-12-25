# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""K2 ``layer_post``: K2a (``attn_post``) and K2b (``moe``) of one layer in one
launch -- the attention output to the MoE's reduced output.

K2b's stages follow K2a's on every CTA. A K2a launch ended at its norm and K2b
started over from x (``ffn_normed``); here the norm's CTAs publish each token's
row instead (device-scope stores, the load counter drained, then the token's
flag in XRDY), and xq waits for it and reads it at device scope: the buffer
is every layer's, so a plain load could hit this XCD's L2 copy of the
previous layer's. Where its tasks fit past the seam's CTAs
(``RouteShape.router_reads_seam``) the router does not wait for the norm: it
normalizes its own K part from the seam's LIN (``seam_dot_norm``).

A token-parallel launch (``tok_par``) has each rank's norm publish its own
tokens' rows here and push them to every other rank's XG (peer buffer); a
K2b ``gather`` stage brings the other ranks' rows into ``normed`` before xq,
and the FFN sums are reduce-scattered (``out``: this rank's rows).

Under DP attention with expert parallel (``ep`` > 1) each rank's K2a is its own
step's whole attention (TP 1: its rows, every head, no all-reduce): its norm
publishes the rank's rows as rows ``rank tokens ..`` of the MoE's ``ep tokens``
and pushes them to the other ranks as token parallel does; K2b runs on every
rank's rows and reduce-scatters into the rank's own step (``out`` from row 0).

The DSpark draft's last stage (``collapse_out``, a sharded residual) finishes
the step's state in the reduce: K2a's seam F slices and FFN gates flag their
outputs (FSDONE / FGDONE), and each reduced pair, its residual streams and
its token's gates loaded past those flags, is settled and collapsed and pushed
to every rank's CG, where the draft head lands the rows
(``DraftHeadBuild.layer_pushes``).

Each half keeps its own mailbox tag and its scratch regions, K2b's past K2a's
(K2a's gate may still poll its partials while another CTA is past the norm).
Their LDS is one union: a CTA runs K2a's stages, then K2b's, with a barrier
between every two.
"""

from dataclasses import dataclass, field, replace

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import Int32, Int64, T

from atom.models.deepseek_v41.mono.config import MAX_MOE_BUILD_ROWS
from atom.models.deepseek_v41.mono.kernels import attn_post as k2a
from atom.models.deepseek_v41.mono.kernels import attn_pre as k1
from atom.models.deepseek_v41.mono.kernels import moe as k2b
from atom.models.deepseek_v41.mono.kernels.attn_post import (
    attn_post_args,
    attn_post_context,
    attn_post_smem,
    run_attn_post,
    run_gates,
)
from atom.models.deepseek_v41.mono.kernels.attn_pre import shard_seam
from atom.models.deepseek_v41.mono.kernels.col_gather import cg_pair
from atom.models.deepseek_v41.mono.kernels.debug import mailbox
from atom.models.deepseek_v41.mono.kernels.dims import HC, SORT_NETS, Dims
from atom.models.deepseek_v41.mono.kernels.index_score import await_candidates
from atom.models.deepseek_v41.mono.kernels.mhc_cols import (
    collapsed,
    seam_mixes,
    settled_words,
)
from atom.models.deepseek_v41.mono.kernels.moe import (
    moe_args,
    moe_context,
    moe_smem,
    run_moe,
)
from atom.models.deepseek_v41.mono.kernels.moe_shape import (
    EXPERTS,
    TOPK,
    MoeBuild,
    route_shape,
)
from atom.models.deepseek_v41.mono.kernels.peer_layout import (
    HEAD_TAG,
    MOE_TAG0,
    POST_TAG0,
    PeerKey,
    WriterGroup,
    peer_layout,
    step_epoch,
)
from atom.models.deepseek_v41.mono.sources import SOURCES
from atom.mono.device.kernargs import arg_fields
from atom.mono.device.ops import (
    CM_DEV,
    bf16_words,
    kernel_symbol,
    launcher,
    lds_union,
    rsrc,
    traced,
    words4,
    xshfl,
)
from atom.mono.device.ranks import group_view
from atom.mono.device.stamps import stamp, stamp_begin, stamp_flush
from atom.mono.device.sync import Mailbox, preg, publish
from atom.mono.plan.build_key import key_tuple, parallel_tag
from atom.mono.plan.execution import BLOCKS, THREADS
from atom.mono.plan.layout import pair_layout
from atom.mono.plan.shard import own_count
from atom.mono.runtime.abi import KernelAbi, kernarg_fields, python_signature
from atom.mono.runtime.kernels import builds

_CURRENT_STREAM = fx.Stream(None)
HIDDEN = k2a.HIDDEN

# ``timeline`` stamps in the order the stages run: K2a's but its gate, K2b's to
# shared, the FFN gate, the rest of K2b's
assert k2a.TL_STAGES[-1] == "gate" and k2b.TL_STAGES[4] == "ug"
TL_STAGES = k2a.TL_STAGES[:-1] + k2b.TL_STAGES[:4] + ("gate",) + k2b.TL_STAGES[4:]
TL_POINTS = 1 + len(TL_STAGES)


@dataclass(frozen=True)
class LayerPostBuild:
    tokens: int
    index_bound_max: int = 0
    # the index plane is FP4 (``AttnPostBuild.index_fp4``)
    index_fp4: bool = False
    index_mfma: bool = False
    experts: int = EXPERTS
    topk: int = TOPK
    # the TP size: every width a rank holds (``Dims``)
    tp: int = 4
    timeline: bool = field(default=False, metadata={"sym": "tl"})
    # ``ATOM_MONO_DEBUG``: bounded mailbox waits recording at this scratch
    # offset (``debug``); -1 is the normal build
    diag_off: int = -1
    # FP4 groups an ug task (``moe_shape.RouteShape.ug_groups``)
    ug_groups: int = 2
    # token parallel (``AttnPostBuild.tok_par``): each rank's normed rows
    # gathered through XG before the MoE
    tok_par: bool = False
    # expert-parallel ranks under DP attention (``Dims``): ``tokens`` is this
    # rank's step, the MoE runs on every rank's (``moe_tokens``)
    ep: int = 1
    # or DP attention's ranks with the MoE TP over them: its widths those of
    # TP ``tp`` x ``moe_tp`` (each rank every expert's share), the rows as above
    moe_tp: int = 1
    # the pool's rows are MXFP8 (``AttnPostBuild.kv_fp8``)
    kv_fp8: bool = False
    # the regions kept in two copies (``AttnPostBuild.numa``), K2a's and K2b's
    numa: str = ""
    # the residual column-sharded (``attn_pre.shard_seam``): seam F folds this
    # rank's columns, the MoE output reduce-scattered to its column owners
    shard: bool = False
    # the attention's keys include a selection (``AttnPostBuild.attn_sel``)
    attn_sel: bool = True
    # a request's rows one block each row sees whole (``AttnPostBuild.block_rows``)
    block_rows: int = 0
    # ``AttnPostBuild.attn_mla_rowgroup``: the attention core ``sparse_mla_rowgroup``'s unit,
    # a stage of this launch
    attn_mla_rowgroup: bool = False
    # the whole MoE the original path's (``block.ffn`` on aiter MegaMoE, after
    # this launch): this launch K2a and the FFN gates alone, its norm's rows
    # the FFN's input (``ffn_normed``); no K2b region written (``scratch_bytes``)
    experts_mega: bool = False
    # the step's last state collapsed past the reduce: each reduced column
    # pair of this rank's settled into the residual streams and collapsed by
    # the next pre, pushed to every rank's CG plane 0 at the draft head's tag
    # (``DraftHeadBuild.layer_pushes``)
    collapse_out: bool = False
    # a layer's window ring slots (``AttnPostBuild.ring_slots``)
    ring_slots: int = 128
    # the deployment's ``index_bound_max`` where this build has no indexer
    # (``index_bound_max`` 0): K2b is placed past the regions that indexer
    # build's K2a has (``moe_base``)
    layout_index_bound: int = 0

    def __post_init__(self):
        assert not (
            self.shard and (self.tok_par or self.dp_ranks > 1)
        ), "a seam is sharded by columns or rows"
        assert (
            not self.collapse_out or self.shard and not self.experts_mega
        ), "collapse_out pushes a sharded residual's own columns past its reduce"
        assert not self.experts_mega or self.ep > 1, "experts_mega is expert parallel"
        assert self.attn_sel or not self.index_bound_max, "window-only keys select none"
        assert 1 <= self.moe_tokens <= MAX_MOE_BUILD_ROWS, self.moe_tokens

    @property
    def dp_ranks(self) -> int:
        """DP attention's ranks (1: none; expert parallel at attention TP > 1
        is over the TP ranks, every rank's rows the same)."""
        return self.ep * self.moe_tp if self.tp == 1 else 1

    @property
    def peer_ranks(self) -> int:
        """The ranks whose peer buffers the launch reads: the TP ranks, or
        DP attention's (``PeerBuffer.check_ranks``)."""
        return self.tp * self.dp_ranks

    @property
    def moe_tokens(self) -> int:
        return self.tokens * self.dp_ranks

    @property
    def peer(self) -> PeerKey:
        """The step's peer layout (``peer_layout``), both halves'."""
        return PeerKey.of(self.tokens, self.tp, self.ep, self.moe_tp)

    @property
    def index_split(self) -> bool:
        """Its K2a's (``AttnPostBuild.index_split``)."""
        return self.halves()[0].index_split

    def key_a(self) -> k2a.AttnPostBuild:
        """K2a's build key."""
        return k2a.AttnPostBuild(
            tokens=self.tokens,
            index_bound_max=self.index_bound_max,
            index_fp4=self.index_fp4,
            index_mfma=self.index_mfma,
            tp=self.tp,
            timeline=self.timeline,
            diag_off=self.diag_off,
            tok_par=self.tok_par,
            kv_fp8=self.kv_fp8,
            numa=self.numa,
            attn_sel=self.attn_sel,
            block_rows=self.block_rows,
            attn_mla_rowgroup=self.attn_mla_rowgroup,
            ring_slots=self.ring_slots,
        )

    def halves(self):
        """(K2a's build key, K2b's). K2b's scratch starts at ``moe_base``, where
        this launch's layout puts it (its diag offset from there)."""
        key_a = self.key_a()
        moe_diag = self.diag_off - moe_base(self) if self.diag_off >= 0 else -1
        key_b = MoeBuild(
            tokens=self.moe_tokens,
            experts=self.experts,
            topk=self.topk,
            tp=self.tp * self.moe_tp,
            timeline=self.timeline,
            diag_off=moe_diag,
            ug_groups=self.ug_groups,
            ep=self.ep,
            dp_attention=self.moe_tp > 1,
            numa=self.numa,
            after_seam=not self.tok_par and self.moe_tp == 1,
            own_routes=self.tok_par,
        )
        return key_a, key_b


# XRDY (a MoE row's normed row written, ``publish_x``) between K2a's regions
# and K2b's, sized for the widest MoE build: an ``experts_mega`` step, which
# writes no K2b region, zeroes none of K2b's (``scratch_bytes``)
XRDY_BYTES = MAX_MOE_BUILD_ROWS * 8


def moe_base(key: LayerPostBuild) -> int:
    """K2b's scratch offset: past K2a's regions and XRDY, in a launch of its
    own as in this one. Its regions are not all tagged pairs (the ug queue
    counts from the step's clear), so none may lie under K1's or K2a's, nor
    under the plain (score, index) lists an indexer build of the same width
    leaves in scratch (``layout_index_bound``): a stale list word equal to a
    polled pair's tag is taken as the pair. So every build's K2b lies past
    the regions the indexer build's K2a has."""
    key_a = key.key_a()
    end = k2a.scratch_bytes(key_a)
    if key.attn_sel and key.layout_index_bound > key_a.index_bound_max:
        end = max(
            end,
            k2a.scratch_bytes(replace(key_a, index_bound_max=key.layout_index_bound)),
        )
    return end + XRDY_BYTES


# K2a's arguments, K2b's but its input (x: K2a's ``normed``), the shared tail
_K2A = k2a.ABI.names[: k2a.ABI.names.index("scratch")]
_K2B = [n for n in k2b.ABI.names[: k2b.ABI.names.index("scratch")] if n != "x"]
ABI = KernelAbi(
    (*_K2A, *_K2B, "scratch", "numa_word", "sym", "peers", "rank", "layer", "tl")
)  # fmt: skip


# ``collapse_out``'s flags, K2a's writes K2b's reduce reads: FSDONE a seam F
# slice task's R_new columns (``res_out``), FGDONE a token's FFN gates
# (``post_out`` / ``comb_out`` / ``pre_out``)
COLLAPSE_FLAGS = ("fsdone", "fgdone")


def collapse_flag_pairs(key: LayerPostBuild) -> tuple:
    """(flag, pairs) of ``COLLAPSE_FLAGS``: a slice task's, a token's."""
    return tuple(zip(COLLAPSE_FLAGS, (k1.SLICES, key.tokens), strict=True))


def scratch_layout(key: LayerPostBuild) -> dict[str, tuple[int, int]]:
    """K2a's regions, XRDY (a token's normed row written), K2b's, then
    (``collapse_out``) its flags."""
    key_a, key_b = key.halves()
    out = dict(k2a.scratch_layout(key_a))
    out["xrdy"] = (k2a.scratch_bytes(key_a), XRDY_BYTES)
    base = moe_base(key)
    for name, (off, n) in k2b.scratch_layout(key_b).items():
        out[name] = (base + off, n)
    if key.collapse_out:
        end = max(o + n for o, n in out.values())
        out |= pair_layout(collapse_flag_pairs(key), start=end)
    return out


def half_layouts(key: LayerPostBuild, layout: dict) -> tuple[dict, dict]:
    """(K2a's regions, K2b's) of the launch's ``layout``: K2a's own and
    ``collapse_out``'s flags it writes; K2b's own and XRDY."""
    key_a, key_b = key.halves()
    flags = COLLAPSE_FLAGS if key.collapse_out else ()
    layout_a = {n: layout[n] for n in (*k2a.scratch_layout(key_a), *flags)}
    layout_b = {n: layout[n] for n in (*k2b.scratch_layout(key_b), "xrdy")}
    return layout_a, layout_b


def scratch_bytes(key: LayerPostBuild) -> int:
    """The scratch the launch writes: an ``experts_mega`` build's ends at
    K2b's (laid out, never written)."""
    if key.experts_mega:
        return moe_base(key)
    return max(o + n for o, n in scratch_layout(key).values())


def bind_pad_row(cb, kmeta):
    """The MoE's pad test (``attn_post.pad_row`` of the step's ``kmeta``),
    bound into its context: ``moe.stage_route`` routes a pad row to no expert.
    The rank that routes a row decides: under TP every rank, each reading the
    same window counts; where the routes are pushed (DP attention, token
    parallel) the row's router, its id then every rank's."""
    cb["pad_row"] = lambda t: k2a.pad_row(kmeta, t)


@traced
def publish_x(ca, cb, t):
    """Token t's ``normed`` row, written at device scope by this CTA's norm, is
    readable by every CTA: the stores drained, then its flag."""
    publish(cb["put"], cb["xrdy"], t, 1, ca["tid"] == 0)


def seam_dot_norm(ca) -> dict:
    """What K2b's router normalizes its own K part from (``router_x_normed``):
    K2a's seam LIN and LSSQ, polled at K2a's tag, and the FFN norm weight."""
    return {
        "poll": ca["poll"],
        "lin": ca["lin"],
        "lssq": ca["lssq"],
        "w": ca["args"]["attn_w"],
    }


# a row's bf16 pairs two at a time: a 16-byte store of (word, tag) x 2
_XG_QUADS = HIDDEN // 4


@traced
def publish_x_tok_par(ca, cb, t):
    """Token t of this rank's (its row ``rank n + t``): ``push_x``."""
    tg = cb["rank"] * own_count(ca["S"], ca["d"].tp) + t
    push_x(ca, cb, tg, tg)


@traced
def publish_x_dpa(ca, cb, t):
    """Token t of this rank's step (DP attention): row ``rank S + t`` of the
    MoE's, its flag here (its xq puts its MXFP8 row on every rank:
    ``moe.x8_dispatch``)."""
    publish(cb["put"], cb["xrdy"], cb["rank"] * ca["S"] + t, 1, ca["tid"] == 0)


@traced
def push_x(ca, cb, tg, row):
    """MoE row ``tg``, K2a's ``normed`` row ``row``: the flag here, as
    ``publish_x``, then the row pushed to every other rank's XG."""
    tid, rank = ca["tid"], cb["rank"]
    publish(cb["put"], cb["xrdy"], tg, 1, tid == 0)
    for k in range_constexpr(-(-_XG_QUADS // THREADS)):
        q = tid + THREADS * k
        if q < _XG_QUADS:
            w = fx.Vector(
                bo.buffer_load(
                    rsrc(ca["args"]["normed"]),
                    row * (HIDDEN // 2) + 2 * q,
                    vec_width=2,
                    dtype=T.i32,
                    cache_modifier=CM_DEV,
                )
            )
            for p, base in enumerate(cb["bases"]):
                if rank != p:
                    dst = preg(base, cb["peer"], "xg")
                    cb["put_words"](dst, tg * (HIDDEN // 2) + 2 * q, [w[0], w[1]])


@traced
def gather_x(cb, t):
    """Token t, another rank's: its row from XG -> ``normed`` here (device
    scope), then its flag (the router's wait)."""
    tid = cb["tid"]
    own = preg(cb["sym"], cb["peer"], "xg")
    for k in range_constexpr(-(-_XG_QUADS // THREADS)):
        q = tid + THREADS * k
        if q < _XG_QUADS:
            (w,) = cb["poll"]([(own, t * (HIDDEN // 2) + 2 * q, 2)])
            bo.buffer_store(
                fx.Vector.from_elements([w[0], w[1]], fx.Int32),
                rsrc(cb["args"]["x"]),
                t * (HIDDEN // 2) + 2 * q,
                cache_modifier=CM_DEV,
            )
    publish(cb["put"], cb["xrdy"], t, 1, tid == 0)


def group_views(key: LayerPostBuild, peers, sym, rank):
    """(K2a's, K2b's) ``group_view``: the attention's ranks and the MoE's in
    the launch (``LayerPostBuild.peer``), one bases table where they are one
    group. Under DP attention K2a's is this rank alone (TP 1): its all-reduce
    over this rank's buffer, as rank 0 of one."""
    pk = key.peer
    moe = group_view(peers, sym, rank, pk.ranks(WriterGroup.MOE))
    attn_ranks = pk.ranks(WriterGroup.ATTN)
    if attn_ranks == moe[2]:
        return moe, moe
    return group_view(peers, sym, rank, attn_ranks), moe


def attention_normed(key: LayerPostBuild, rank, normed):
    """K2a's ``normed`` rows: under DP attention (``dp_ranks`` > 1) the
    MoE's from row ``rank S``, else the launch's."""
    if key.dp_ranks > 1:
        return normed + fx.Int64(rank) * (key.tokens * HIDDEN * 2)
    return normed


def moe_handoff(key: LayerPostBuild, ca, cb):
    """How K2a's ``normed`` rows reach K2b in the launch (``ca`` / ``cb`` its
    contexts) -> ``after_norm(t)`` for ``run_attn_post``. DP attention:
    every rank's rows gathered, this rank's row flagged (none where the MoE
    runs after the launch, ``experts_mega``: it reads ``normed`` past it);
    token parallel: this rank's rows pushed, the others' gathered; else the
    rows flagged here. The pad rows' routes are the caller's
    (``bind_pad_row``)."""
    if key.dp_ranks > 1:
        cb["tok_par"], cb["out_local"] = True, True
        cb["gather_x"] = lambda t: gather_x(cb, t)
        return None if key.experts_mega else (lambda t: publish_x_dpa(ca, cb, t))
    if key.tok_par:
        cb["tok_par"] = True
        cb["gather_x"] = lambda t: gather_x(cb, t)
        return lambda t: publish_x_tok_par(ca, cb, t)
    return lambda t: publish_x(ca, cb, t)


def bind_collapse_out(key: LayerPostBuild, ca, cb, peer, bases):
    """``collapse_out``: K2a's seam F slices and FFN gates flag their
    outputs (``COLLAPSE_FLAGS``, at K2a's tag) and K2b's reduce settles and
    collapses the pairs it reduced from them (``collapse_loads`` /
    ``collapse_push``), pushing them to every rank's CG at the draft head's
    tag."""
    if not key.collapse_out:
        return
    a = ca["args"]
    ca["collapse_out"] = True
    co = {
        "res": a["res_out"], "post": a["post_out"], "comb": a["comb_out"],
        "pre": a["pre_out"], "poll": ca["poll"], "fsdone": ca["fsdone"],
        "fgdone": ca["fgdone"],
        "mb": Mailbox(HEAD_TAG, epoch=ca["epoch"]),
        "cg_fan": [preg(base, peer, "cg") for base in bases],
    }  # fmt: skip
    cb["collapse"] = {
        "loads": lambda task, t, col: collapse_loads(co, task, t, col),
        "push": lambda idx, t, col, word, got: collapse_push(
            co, idx, t, col, word, got
        ),
    }


def collapse_loads(co, task, t, col):
    """Reduce task ``task``'s pair of token t at ``col``: its seam F slice's
    and its token's FFN gates' flags awaited, then its quad's residual
    streams and the token's mixes loaded (before the partials' wait: they
    do not depend on it) at device scope: this launch's CTAs wrote them,
    and a CU that read their lines earlier in the launch may hold them
    stale (the default policy returns a CU's resident line)."""
    co["poll"]([(co["fsdone"], task, 1), (co["fgdone"], t, 1)])
    quad = col - col % 8
    rw = [
        words4(co["res"], ((t * HC + h) * HIDDEN + quad) // 2, CM_DEV)
        for h in range(HC)
    ]
    return rw, seam_mixes(co["post"], co["comb"], co["pre"], t, CM_DEV)


@traced
def collapse_push(co, idx, t, col, word, got):
    """Thread ``idx``'s reduced pair ``word`` (token t, columns col, col + 1;
    its quad's four pairs on lanes idx .. idx + 3): on the quad's first lane
    settled into the streams and collapsed (``mhc_cols``, as the draft head's
    ``collapsed_row``) and put to every rank's CG plane 0 (``cg_pair``)."""
    w1 = xshfl(word, 1)
    w2 = xshfl(word, 2)
    w3 = xshfl(w1, 2)
    if idx % 4 == 0:
        rw, mix = got
        out = bf16_words(collapsed(settled_words(rw, [word, w1, w2, w3], mix, 8), mix))
        at = cg_pair(t, 0, col)
        for dst in co["cg_fan"]:
            co["mb"].put_words(dst, at, [out[0], out[1]])
            co["mb"].put_words(dst, at + 2, [out[2], out[3]])


@builds(LayerPostBuild, ABI)
def build_layer_post(key: LayerPostBuild):
    s, sm = key.tokens, key.moe_tokens
    timeline = key.timeline
    dpa = key.dp_ranks > 1
    assert not (dpa and key.tok_par), "DP attention owns its rows already"
    key_a, key_b = key.halves()
    rs = route_shape(key_b)
    assert rs.experts // 64 in SORT_NETS
    layout = scratch_layout(key)
    layout_a, layout_b = half_layouts(key, layout)
    peer = peer_layout(key.peer)
    keyed = key_tuple(key, SOURCES)
    # K2a's stages, then K2b: one union (``attn_post_smem``)
    members = attn_post_smem(
        s, key.index_bound_max, Dims(key.tp), key.kv_fp8, key.attn_mla_rowgroup,
    )  # fmt: skip
    Halves = lds_union("K2Lds", members | {"moe": moe_smem(sm, rs)})
    # the symbol's marks of the options a build may leave off
    marks = {}
    if key.experts_mega:
        marks["mg"] = 1
    if key.attn_mla_rowgroup:
        marks["mr"] = 1
    if key.collapse_out:
        marks["co"] = 1

    @fx.struct
    class Stamps:
        tls: fx.Array[fx.Int64, TL_POINTS if timeline else 1, 16]

    name = kernel_symbol(
        "v41_layer_post", s=s, e=rs.experts, k=rs.topk, tl=int(timeline),
        ix=int(key.index_bound_max > 0), i4=int(key.index_fp4),
        im=int(key.index_mfma), tpar=int(key.tok_par), sh=int(key.shard),
        **marks, **parallel_tag(key.tp, key.ep, key.moe_tp),
    )  # fmt: skip

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def layer_post(
        iact: Int32, iq: Int64, iw: Int64, plane: Int64, iqs: Int64,
        pscale: Int64, iplan: Int64, itab: Int64,
        itab_stride: Int32, itab_len: Int32, ibatch: Int64, ishift: Int32,
        ibound: Int64, ilog: Int64, isel: Int64, icand: Int64, ilift: Int32,
        iprod: Int32, ibmax: Int64, irow: Int64, ixsel: Int64,
        sbound: Int64,
        q: Int64, pool: Int64, pool_scale: Int64, window: Int64, window_scale: Int64, sel: Int64, kmeta: Int64, table: Int64,
        rows_per_page: Int32, page_rows: Int32, main_off: Int32, ring_off: Int32,
        sink: Int64, pos: Int64, cos: Int64, sin: Int64, woa: Int64, woa_s: Int64,
        wob: Int64, wob_s: Int64, res_in: Int64, post_in: Int64, comb_in: Int64,
        pre_in: Int64, hc_fn: Int64, hc_scale: Int64, hc_base: Int64, ffn_w: Int64,
        res_out: Int64, post_out: Int64, comb_out: Int64, pre_out: Int64,
        normed: Int64,
        gate_w: Int64, bias: Int64, w13: Int64, w13_s: Int64, w2: Int64,
        w2_s: Int64, sgu: Int64, sgu_s: Int64, sw2: Int64, sw2_s: Int64, out: Int64,
        queue_words: Int64,
        scratch: Int64, numa_word: Int64, sym: Int64, peers: Int64, rank: Int32,
        layer: Int32, tl: Int64,
    ):  # fmt: skip
        # the arguments by name (``arg_fields``), before any other local
        got = locals()
        params = {n: got[n] for n in ABI.names}
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        alloc = fx.SharedAllocator()
        stamps = alloc.allocate(Stamps).peek()
        halves = alloc.allocate(Halves)
        lds_a = {name: getattr(halves, name).peek() for name in members}
        lds_b = halves.moe.peek()
        (bases_a, rank_a, _), (bases, rank, _) = group_views(key, peers, sym, rank)
        normed_a = attention_normed(key, rank, normed)
        args_a = attn_post_args(
            key_a,
            iact, iq, iw, plane, iqs, pscale, iplan, itab, itab_stride, itab_len,
            ibatch, ishift, ibound, ilog,
            isel, icand, ilift, iprod, ibmax, irow, ixsel, sbound,
            q, pool, pool_scale, window, window_scale, sel, kmeta, table, rows_per_page, page_rows, main_off,
            ring_off, sink, pos, cos, sin, woa, woa_s, wob,
            wob_s, res_in, post_in, comb_in, pre_in, hc_fn, hc_scale, hc_base, ffn_w,
            res_out, post_out, comb_out, pre_out, normed_a,
        )  # fmt: skip
        args_b = moe_args(
            normed, gate_w, bias, w13, w13_s, w2, w2_s, sgu, sgu_s, sw2, sw2_s, out,
            queue_words,
        )  # fmt: skip
        args_a["numa_word"] = args_b["numa_word"] = numa_word
        epoch = step_epoch(sym)
        ca = attn_post_context(
            key_a, s, lds_a, mailbox(layer, scratch, key.diag_off, layout, epoch),
            bases_a, peer, layout_a, scratch,
            args_a, rank_a, sym,
        )  # fmt: skip
        ca["normed_cm"] = CM_DEV
        # K2a's stages read their arguments at their start (``stage_args``),
        # as in the layer kernel
        ca["arg_fields"] = arg_fields(
            kernarg_fields(python_signature(layer_post)), params, args_a
        )
        cb = moe_context(
            sm, rs, lds_b,
            mailbox(
                layer + (MOE_TAG0 - POST_TAG0), scratch, key.diag_off, layout, epoch
            ),
            bases, peer, layout_b, scratch,
            args_b, rank, sym, key_b.numa,
        )  # fmt: skip
        cb["x_cm"], cb["x_ready"] = CM_DEV, True
        bind_pad_row(cb, args_a["kmeta"])
        if const_expr(key.shard):
            shard_seam(ca, peer, bases_a, sym, "pmixgf")
            cb["shard_f"] = True
        bind_collapse_out(key, ca, cb, peer, bases_a)
        after_norm = moe_handoff(key, ca, cb)
        if const_expr(rs.router_reads_seam):
            cb["dot_norm"] = seam_dot_norm(ca)
        tls = stamps.tls.ptr
        stamp_begin(timeline, tls, tid, TL_POINTS)
        # the FFN gate, the next layer's, after the stages the MoE waits on
        # that its CTAs may also hold (router, route, shared)
        run_attn_post(ca, key_a, bid, tls, 0, after_norm, gates=False)
        if const_expr(key.experts_mega):
            # the MoE the original path's, after this launch; the gates at
            # their point past K2b's first four (``TL_STAGES``)
            run_gates(ca, key_a, bid)
            stamp(timeline, tls, tid, len(k2a.TL_STAGES) - 1 + 5)
        else:
            run_moe(
                cb, key_b, bid, tls, len(k2a.TL_STAGES) - 1,
                before_ug=lambda: run_gates(ca, key_a, bid),
            )  # fmt: skip
        if const_expr(key.tok_par and key.index_bound_max > 0):
            await_candidates(ca, s, bid)
        stamp_flush(timeline, tls, tl, tid, bid, TL_POINTS)
        _ = keyed

    @launcher(name)
    def launch(
        iact: Int32, iq: Int64, iw: Int64, plane: Int64, iqs: Int64,
        pscale: Int64, iplan: Int64, itab: Int64,
        itab_stride: Int32, itab_len: Int32, ibatch: Int64, ishift: Int32,
        ibound: Int64, ilog: Int64, isel: Int64, icand: Int64, ilift: Int32,
        iprod: Int32, ibmax: Int64, irow: Int64, ixsel: Int64,
        sbound: Int64,
        q: Int64, pool: Int64, pool_scale: Int64, window: Int64, window_scale: Int64, sel: Int64, kmeta: Int64, table: Int64,
        rows_per_page: Int32, page_rows: Int32, main_off: Int32, ring_off: Int32,
        sink: Int64, pos: Int64, cos: Int64, sin: Int64, woa: Int64, woa_s: Int64,
        wob: Int64, wob_s: Int64, res_in: Int64, post_in: Int64, comb_in: Int64,
        pre_in: Int64, hc_fn: Int64, hc_scale: Int64, hc_base: Int64, ffn_w: Int64,
        res_out: Int64, post_out: Int64, comb_out: Int64, pre_out: Int64,
        normed: Int64,
        gate_w: Int64, bias: Int64, w13: Int64, w13_s: Int64, w2: Int64,
        w2_s: Int64, sgu: Int64, sgu_s: Int64, sw2: Int64, sw2_s: Int64, out: Int64,
        queue_words: Int64,
        scratch: Int64, numa_word: Int64, sym: Int64, peers: Int64, rank: Int32,
        layer: Int32, tl: Int64, stream: fx.Stream = _CURRENT_STREAM,
    ):  # fmt: skip
        _ = keyed
        layer_post(
            iact, iq, iw, plane, iqs, pscale, iplan, itab, itab_stride, itab_len,
            ibatch, ishift, ibound, ilog,
            isel, icand, ilift, iprod, ibmax, irow, ixsel, sbound,
            q, pool, pool_scale, window, window_scale, sel, kmeta, table, rows_per_page, page_rows, main_off,
            ring_off, sink, pos, cos, sin, woa, woa_s, wob,
            wob_s, res_in, post_in, comb_in, pre_in, hc_fn, hc_scale, hc_base, ffn_w,
            res_out, post_out, comb_out, pre_out, normed,
            gate_w, bias, w13, w13_s, w2, w2_s, sgu, sgu_s, sw2, sw2_s, out, queue_words,
            scratch, numa_word, sym, peers, rank, layer, tl,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)  # fmt: skip

    ABI.check(layer_post, launch)
    return launch
