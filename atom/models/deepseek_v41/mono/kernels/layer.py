# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The layer kernel: K1 (``attn_pre``) and K2 (``layer_post``) of one layer in
one launch -- the attention seam to the MoE's reduced output.

K2's stages follow K1's on every CTA, so the attention's loads and the output
projections' weights can go out while K1's stages still run elsewhere. What a
K1 launch handed K2 by its end is handed over by flag here, polled at K1's
tag, each written to memory no XCD caches (the scratch, and the runner's
``uncached`` hand-off buffers):

    SDONE  a slice task's R_new columns (``res_out`` -> K2a's slice)
    GDONE  a token's gates (``post_out`` / ``comb_out`` / ``pre_out`` -> K2a's slice)
    KRDY   a token's window row, also into ``kvrow`` laid out as the pool's
           planes (``dims.kvrow_bytes``: BF16 rows, or an FP8 pool's E4M3 rows
           and their scale rows): the attention reads this step's rows there,
           not from the pool, whose lines another XCD's L2 may hold from an
           earlier step
    QP     ``q`` itself as tagged pairs (wq_b -> the scores: one hop, no load after)
    IQDONE an index layer's (token, head) query, scale and head weight written
           (``index_query``'s quantization -> K2a's scorer: ``iq`` / ``iq_scale``
           / ``iw``, the runner's uncached buffers)

Each part keeps its mailbox tag; K2a's regions lie past K1's (the seam regions
lin / pmix / x8 shared as in a K2 launch: their K1 readers are done before K2a
writes them), the flags past both. The LDS is one union of the parts' members
(a barrier hands it over).

Every layer with nothing between its K1 and its K2 in the original path (no
compressor, no candidate table), its seam folding the owed post or taking a
settled residual (layer 0, an Engram layer): the consumer layers, and the
index-only layers (K1's index query, K2a's scorer). Token parallel (``tok_par``) as K1's and K2's: the seams on a
rank's own tokens, the other ranks' window rows into ``kvrow`` and their KRDY
from KG (``attn_pre.ring_row_from``), the normed rows gathered for the MoE
(``layer_post.gather_x``); the residual is then not column-sharded. DP
attention as its K2 launch's (``layer_post.group_views`` /
``attention_normed`` / ``moe_handoff``): K1 and K2a this rank's alone, the
MoE every rank's rows, or the original path's after the launch
(``experts_mega``).
"""

import functools
from dataclasses import dataclass, replace

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu
from flydsl.expr.typing import Int32, Int64

from atom.models.deepseek_v41.mono import index_plan as ip
from atom.models.deepseek_v41.mono.kernels import attn_post as k2a
from atom.models.deepseek_v41.mono.kernels import attn_pre as k1
from atom.models.deepseek_v41.mono.kernels import compress as cp
from atom.models.deepseek_v41.mono.kernels import engram as eg
from atom.models.deepseek_v41.mono.kernels import index_score as isc
from atom.models.deepseek_v41.mono.kernels import layer_post as k2
from atom.models.deepseek_v41.mono.kernels import mla_rowgroup_stage
from atom.models.deepseek_v41.mono.kernels import moe as k2b
from atom.models.deepseek_v41.mono.kernels.attn_post import (
    attn_post_args,
    attn_post_context,
    attn_post_smem,
    run_attn_post,
    run_gates,
)
from atom.models.deepseek_v41.mono.kernels.attn_pre import (
    attn_pre_args,
    attn_pre_context,
    attn_pre_smem,
    lds_struct,
    lds_union,
    run_attn_pre,
    shard_seam,
)
from atom.models.deepseek_v41.mono.kernels.debug import mailbox
from atom.models.deepseek_v41.mono.kernels.dims import HIDDEN, Dims
from atom.models.deepseek_v41.mono.kernels.index_query import IQ_GROUPS, iq_in_place
from atom.models.deepseek_v41.mono.kernels.layer_post import (
    LayerPostBuild,
    attention_normed,
    bind_collapse_out,
    bind_pad_row,
    group_views,
    half_layouts,
    moe_handoff,
    seam_dot_norm,
)
from atom.models.deepseek_v41.mono.kernels.moe import (
    moe_args,
    moe_context,
    moe_smem,
    run_moe,
    stage_lds,
)
from atom.models.deepseek_v41.mono.kernels.moe_shape import route_shape
from atom.models.deepseek_v41.mono.kernels.peer_layout import (
    MOE_TAG0,
    POST_TAG0,
    peer_layout,
    step_epoch,
)
from atom.models.deepseek_v41.mono.sources import SOURCES
from atom.mono.device.code_warm import warm_code
from atom.mono.device.kernargs import arg_fields, stage_args
from atom.mono.device.ops import (
    CM_DEV,
    kernel_symbol,
    launcher,
    own_kernarg_s32,
    own_kernarg_s64,
    rsrc,
    traced,
    uniform,
)
from atom.mono.device.stamps import stamp, stamp_begin, stamp_flush
from atom.mono.plan.build_key import key_tuple, parallel_tag
from atom.mono.plan.execution import BLOCKS, THREADS, WAVES
from atom.mono.plan.layout import pair_layout
from atom.mono.runtime.abi import KernelAbi, kernarg_fields, python_signature
from atom.mono.runtime.kernels import builds

_CURRENT_STREAM = fx.Stream(None)

# ``timeline`` stamps in the order the stages run: K1's, then K2's
TL_STAGES = k1.TL_STAGES + k2.TL_STAGES
TL_POINTS = 1 + len(TL_STAGES)
# K1's hand-over flags (module docstring), in its scratch past K2's regions
FLAGS = ("sdone", "gdone", "krdy", "qp", "iqdone")

# A layer's code meets its I-cache misses in an L2 a whole layer of weights has
# streamed through since its last launch: an index layer's (296 .. 308 KB at
# s6, once a step) and, as measured, an ordinary layer's (~100 KB, launched
# every layer) too. At entry one wave of each of the last 8 CTAs (one an XCD)
# reads it into its XCD's L2 (``warm_code``, from its pc up to CODE_WARM_SPAN
# bytes, clamped at the code's end) and waits for it there: those CTAs hold no
# slice, gate (block) or seam norm task, their first wait the normed rows'
# (wqkv_a, a compressor's projection). Every layer build
CODE_WARM_SPAN = 320 * 1024
CODE_WARM_CTA0 = BLOCKS - 8
CODE_WARM_WAVE = WAVES - 1


@traced
def warm_layer_code(tid, bid):
    if (bid >= CODE_WARM_CTA0) & (uniform(tid // 64) == CODE_WARM_WAVE):
        warm_code(tid % 64, CODE_WARM_SPAN)


@dataclass(frozen=True)
class LayerBuild:
    pre: k1.AttnPreBuild
    post: LayerPostBuild
    # a compressing layer's compressor (``kernels.compress``) in the launch,
    # its ratio (0: none), norms' eps, the rows a PAGE holds at its ratio and
    # its ring slots (``CompressBuild.page_rows`` / ``ring``) -- scalars, for
    # the JIT key; its new main pool rows and index keys handed to K2a by CRDY
    compress_ratio: int = 0
    compress_eps: float = 0.0
    compress_k_eps: float = 0.0
    compress_page_rows: int = 0
    compress_ring: int = 0
    # an Engram projection's host (``engram_host_build``): the projection's
    # weight, scales, embedding rows and partials in the compressor's ``c_w``
    # / ``c_wk`` / ``c_ape`` / ``c_parts`` (a layer that compresses nothing),
    # 0 in ``c_w`` where a step hosts none
    engram_host: bool = False
    # a selecting layer's indexer (``INDEX_KINDS``; "" without one), the rows
    # a PAGE holds at the layer's ratio and a step's PAGE tables' columns
    # (``build_plan.table_columns``): the indexer's arguments a K2 launch takes
    # (``LAYER_FIXED``, ``index_constants``) and its compressor's table stride
    # are this build's constants
    index_kind: str = ""
    index_page_rows: int = 0
    table_cols: int = 0

    @property
    def q_apart(self) -> bool:
        """K1's q path on CTAs of its own, apart from the compressor's
        projection (``k1.APART_PROJ0``): a
        compressing layer past one token tile."""
        return bool(self.compress_ratio) and len(k1.token_tiles(self.pre.tokens)) > 1

    @property
    def compress(self) -> cp.CompressBuild | None:
        if not self.compress_ratio:
            return None
        pre = self.pre
        comp = cp.CompressBuild(
            rows=pre.tokens, ratio=self.compress_ratio, eps=self.compress_eps,
            k_eps=self.compress_k_eps, kv_fp8=pre.kv_fp8, timeline=pre.timeline,
            page_rows=self.compress_page_rows, ring=self.compress_ring,
            table_cols=self.table_cols,
        )  # fmt: skip
        if not self.q_apart:
            return comp
        # the projection on ``k1.APART_PROJ_CTAS`` CTAs whatever the ratio
        groups = comp.proj_ctas // cp.QUARTERS
        return replace(comp, quarters=k1.APART_PROJ_CTAS // groups)

    def __post_init__(self):
        pre, post = self.pre, self.post
        if self.compress_ratio:
            assert pre.feeds_index, "a compressing layer feeds its indexer"
            assert not pre.tok_par, "the compressor reads every row's normed"
        if self.index_kind not in ("", INDEX_REINDEX) and post.index_fp4:
            assert (
                self.table_cols > 0
            ), "a FULL FP4 layer walks PAGE tables of table_cols"
        assert pre.tokens == post.tokens and pre.tp == post.tp
        assert pre.timeline == post.timeline and pre.diag_off == post.diag_off
        assert pre.feeds_index == (
            post.index_bound_max > 0
        ), "K1's index query for K2a's"
        assert pre.tok_par == post.tok_par
        assert pre.kv_fp8 == post.kv_fp8, "one pool's rows"
        assert pre.shard == post.shard, "both seams sharded or neither"
        if self.engram_host:
            assert not self.compress_ratio, "the projection takes the compressor's"
        assert (self.index_kind in INDEX_KINDS) == pre.feeds_index, self.index_kind
        assert not self.index_kind or self.index_page_rows > 0


# a selecting layer's indexer (``LayerBuild.index_kind``): a FULL layer's over
# its visible columns, the candidate producer's (a FULL layer that also writes
# its rows' candidate blocks), a REINDEX layer's within its candidates
INDEX_FULL, INDEX_PRODUCER, INDEX_REINDEX = "full", "prod", "re"
INDEX_KINDS = (INDEX_FULL, INDEX_PRODUCER, INDEX_REINDEX)
# K2's indexer arguments a layer kernel build fixes (``index_constants``) and
# takes none of: a K2 launch of its own runs every selecting layer of its step
LAYER_FIXED = ("iact", "ilift", "iprod", "ishift", "rows_per_page")


def index_constants(key: LayerBuild) -> dict:
    """The indexer's arguments build ``key`` fixes (none read without an
    indexer): ``LAYER_FIXED``'s -- its kind's (the runner's
    ``_selection_args``), the PAGE's rows at the layer's ratio, a FULL
    layer's FP4 table entry naming 2 ** ``ishift`` pages (a request's PAGE
    table: its index blocks a PAGE) -- and on the FP4 plane its table's row
    stride and length (``itab_stride`` / ``itab_len``: a REINDEX layer's
    candidate table, ``TOPK_BLOCKS`` a row; a FULL layer's PAGE table, the
    build's ``table_cols``), its FP8 plane's tile table the launch's; a
    REINDEX layer's unread walk plan, piece rows and block maxima a 0."""
    kind = key.index_kind
    out = {
        "iact": int(bool(kind)),
        "ilift": int(kind == INDEX_REINDEX),
        "iprod": int(kind == INDEX_PRODUCER),
        "ishift": 0,
        "rows_per_page": key.index_page_rows,
    }
    if not (kind and key.post.index_fp4):
        return out
    if kind == INDEX_REINDEX:
        out["itab_stride"] = out["itab_len"] = ip.TOPK_BLOCKS
        return out | unread_index_args(key)
    per_page = key.index_page_rows // ip.BLOCK_ROWS
    assert per_page >= 1 and per_page & (per_page - 1) == 0, per_page
    out["ishift"] = per_page.bit_length() - 1
    out["itab_stride"] = out["itab_len"] = key.table_cols
    return out


def unread_index_args(key: LayerBuild) -> dict:
    """The indexer's arguments build ``key`` never reads, a 0 (its stages'
    read tables skip it; ``index_constants``'): what a launch passes for them
    (the runner's ``_layer_args``). A REINDEX layer on the FP4 plane: the
    step's walk plan (``iplan``: a FULL layer's pieces and shares), a piece's
    table rows (``ibatch``: pieces of one row alone), the block maxima
    (``ibmax``: a candidate producer's)."""
    if key.index_kind == INDEX_REINDEX and key.post.index_fp4:
        return {"iplan": 0, "ibatch": 0, "ibmax": 0}
    return {}


# K1's arguments (prefixed: K2 has its own residual, gates, tables) less its
# ``ibound`` (the layer's selection bounds: K2a's), K2's less what the build
# fixes (``LAYER_FIXED``), the step rows' window rows, the shared tail with a
# tag a part
_K1 = tuple(
    f"k1_{n}" for n in k1.ABI.names[: k1.ABI.names.index("scratch")] if n != "ibound"
)
_K2 = tuple(
    n for n in k2.ABI.names[: k2.ABI.names.index("scratch")] if n not in LAYER_FIXED
)
# the compressor's (prefixed; its input is K1's ``normed``, its scratch, tag
# and timeline the launch's): 0 where a build has none
COMPRESS_ARGS = tuple(
    f"c_{n}" for n in cp.ABI.names if n not in ("x", "scratch", "layer", "tl")
)
ABI = KernelAbi(
    (*_K1, *_K2, "kvrow", *COMPRESS_ARGS, "scratch", "numa_word", "sym", "peers",
     "rank", "layer", "tl")
)  # fmt: skip


def plain_lists(key: LayerBuild) -> bool:
    """Does the launch's indexer hand its trees' lists off as plain words and a
    flag a list (``index_score.plain_lists``)? A compressing launch's (c1 /
    c2: its K2a's lists past its compressor's), but a prefiltering build's,
    whose blocks' tree lists in the candidate blocks' regions
    (``index_score.scratch_aliases``)."""
    return (
        key.compress is not None
        and key.post.index_bound_max > 0
        and not key.post.halves()[0].index_prefilter
    )


def scratch_layouts(key: LayerBuild) -> tuple[dict, dict]:
    """(K1's regions and the hand-over flags, K2's). K2's K2a seam regions lie
    at K1's offsets, its other regions past K1's; the flags past both. Two
    tables, not one: K1's ``x8`` / ``x8s`` and K2b's are different regions of
    one name. A plain-list launch's (``plain_lists``) list flags K2's, past
    both programs' regions."""
    s = key.pre.tokens
    post = k2.scratch_layout(key.post)
    pre = dict(k1.scratch_layout(s))
    end = max(o + n for o, n in (*pre.values(), *post.values()))
    if plain_lists(key):
        flags = isc.list_flag_pairs(s, key.post.index_bound_max)
        post = {**post, **pair_layout(flags.items(), start=end)}
        end = max(o + n for o, n in post.values())
    heads = Dims(key.pre.tp).heads
    # IQDONE: a flag a (token, head), or a (token, head, group) where the
    # query is quantized in place (``iq_in_place``)
    iq_flags = IQ_GROUPS if iq_in_place(s, key.post.index_fp4) else 1
    sizes = (k1.SLICES, s, s, s * heads * k1.HEAD_DIM // 2, s * ip.HEADS * iq_flags)
    pairs = dict(zip(FLAGS, sizes, strict=True))
    if key.compress is not None:
        # CRDY a step row (the one completing a compressed entry), then the
        # compressor's own hand-offs (``compress.scratch_layout``'s regions)
        pairs["crdy"] = s
        for name, n in cp.scratch_pairs(s):
            assert name not in pre and name not in post
            pairs[name] = n
    pre.update(pair_layout(pairs.items(), start=end))
    return pre, post


def compress_smem(comp: cp.CompressBuild):
    """The compressor's LDS, a member of the layer's union (its stages run
    between barriers after K1's)."""
    return lds_struct("CompressLds", {"cpw": fx.Array[fx.Int32, comp.lds_words, 16]})


def split_projection(key) -> bool:
    """Does the layer kernel host its compressor's projection off K1's qkv /
    wq_b CTAs (``cp.project``'s ``hosts``, ``attn_pre.run_attn_pre``'s
    ``proj_split``)? A TP8 one-tile build of a ratio-1 compressor (128 units):
    one unit a host, the wqkv_a CTAs' past their wqkv_a task, the others' right
    after the norm -- the qkv / wq_b stages then start as in a layer without a
    compressor. A ratio-2 compressor (256 units) keeps its unit a CTA: two a
    host were slower (its outputs, so the new index keys, later)."""
    comp = key.compress
    return (
        comp is not None
        and comp.ratio == 1
        and not key.q_apart
        and key.pre.tp == 8
        and comp.proj_ctas == 2 * cp.HOST_SPAN
    )


def compress_context(
    comp, c1, cargs, lds, mb, normed, kvrow, tid, bid, s, proj0=0, hosts=None
):
    """The compressor's context (``build_compress``'s) inside the layer kernel:
    its input K1's ``normed`` (awaited by the rows' x8f, read at device scope),
    its regions K1's layout's; its hand-off to K2a this step's new entries in
    ``kvrow`` past the window rows (``dims.kvrow_bytes``) and CRDY. Its tasks
    from CTA ``proj0`` (the projection's first; the plan rows' past it);
    ``hosts``: the split projection's second span (``cp.project``)."""
    lane, wave = tid % 64, tid // 64

    def x_wait():
        # every lane a row's flag (no traced branch in a closure)
        mb.poll([(c1["x8f"], fx.min(lane, fx.Int32(s - 1)), 1)])
        gpu.barrier()

    return {
        "key": comp, "tid": tid, "lane": lane, "wave": wave,
        "t": (bid + BLOCKS - proj0) % BLOCKS if proj0 else bid,
        "lds": lds, "ldsf": fx.recast_iter(fx.Float32, lds), "args": cargs,
        "r_w": rsrc(cargs["w"], comp.cols * HIDDEN * 2),
        "r_x": rsrc(normed, comp.rows * HIDDEN * 2),
        "r_parts": rsrc(cargs["parts"], cp.parts_bytes(comp.rows)),
        "mb": mb, "cpf": c1["cpf"], "css": c1["css"], "ckp": c1["ckp"],
        "crdy": c1["crdy"], "kvrow": kvrow,
        "x_wait": x_wait, "x_cm": CM_DEV, "stamp": lambda k: None, "hosts": hosts,
    }  # fmt: skip


def compress_stage(stage, cc):
    """A compressor stage inside the layer kernel, between barriers (its LDS
    is a member of the layer's union)."""
    gpu.barrier()
    stage(cc)
    gpu.barrier()


def scratch_bytes(key: LayerBuild) -> int:
    return max(o + n for layout in scratch_layouts(key) for o, n in layout.values())


def engram_busy(s: int, rs) -> list:
    """K2b's (turned) CTAs with a task before ug -- xq, router, route, shared,
    the FFN gates (``gates0`` turned back: ``route0`` + s) -- as sorted
    [lo, hi) intervals: the others wait in ug for the routes, the hosted
    projection's window."""
    busy = set()
    for b0, n in ((k2b.XQ0, s), (rs.router0, rs.router_tasks), (rs.route0, s),
                  (rs.shared0, rs.shared_units), (rs.route0 + s, s)):  # fmt: skip
        busy.update((b0 + k) % BLOCKS for k in range(n))
    out, lo = [], None
    for b in range(BLOCKS + 1):
        if b < BLOCKS and b in busy:
            lo = b if lo is None else lo
        elif lo is not None:
            out.append((lo, b))
            lo = None
    return out


# fewer idle CTAs than this: no hosted projection
ENGRAM_HOST_MIN_CTAS = 64


@functools.cache
def engram_host_build(key: LayerBuild) -> eg.EngramBuild | None:
    """The Engram projection build ``key`` hosts (mode 1, on the CTAs idle
    before ug: ``engram_busy``), None where it hosts none (not a host, or too
    few idle CTAs at its width). The projection's LDS is K2b's -- its
    reduction, table, pair and stage buffers, free in that window."""
    if not key.engram_host:
        return None
    m = key.post.moe_tokens
    rs = route_shape(key.post.halves()[1])
    idle = BLOCKS - sum(hi - lo for lo, hi in engram_busy(m, rs))
    if idle < ENGRAM_HOST_MIN_CTAS:
        return None
    eng = eg.EngramBuild(
        rows=key.pre.tokens, tp=key.pre.tp, eps=0.0, split=True, mode=1, ctas=idle
    )
    # ``moe_smem``'s words
    moe_words = (
        2 * WAVES * 64 * 4 + rs.tab_words + k2b.ROWS * k1.tile_rows(m)
        + sum(stage_lds(m, rs)["words"].values())
    )  # fmt: skip
    assert eng.lds_words <= moe_words, (eng.lds_words, moe_words)
    return eng


def _engram_hosted(eng, s, rs, mbid, tid, moe_lds, rank, emb, w, ws, parts):
    """This CTA's share of the hosted projection: an idle CTA (none of
    ``engram_busy``'s) in its dense order, where ``w`` is set."""
    on = w != fx.Int64(0)
    q = fx.Int32(mbid)
    for lo, hi in engram_busy(s, rs):
        on = on & ((mbid < lo) | (mbid >= hi))
        q = q - (mbid >= hi).select(fx.Int32(hi - lo), fx.Int32(0))
    lds = fx.recast_iter(fx.Int32, moe_lds.red.ptr)
    _engram_hosted_run(eng, on, q, tid, lds, rank, emb, w, ws, parts)


@traced
def _engram_hosted_run(eng, on, q, tid, lds, rank, emb, w, ws, parts):
    if on:
        eg.host_project(eng, q, tid, lds, rank, emb, w, ws, parts)


def body_layouts(key: LayerBuild, layout_1: dict, layout: dict) -> tuple:
    """``layer_body``'s scratch layouts from a build's K1 and K2 ones
    (``scratch_layouts``; the run kernel's add PND): K1's, K2's, K2a's and
    K2b's."""
    layout_a, layout_b = half_layouts(key.post, layout)
    if plain_lists(key):
        # K2a's indexer's list flags (``scratch_layouts``)
        flags = isc.list_flag_pairs(key.pre.tokens, key.post.index_bound_max)
        layout_a |= {name: layout[name] for name in flags}
    return layout_1, layout, layout_a, layout_b


def lds_members(key: LayerBuild) -> dict:
    """The layer kernel's LDS union members (``lds_union``) by name: K1's, K2a's,
    the MoE's and a compressing build's compressor's. ``layer_body`` reads its
    LDS by these names, so the run kernel's union is this one too
    (``layer_run``)."""
    pre, post = key.pre, key.post
    members = dict(attn_pre_smem(pre, fused=True))
    dims = Dims(post.tp)
    members.update(
        attn_post_smem(
            pre.tokens, post.index_bound_max, dims, post.kv_fp8, post.attn_mla_rowgroup
        )
    )
    members["moe"] = moe_smem(post.moe_tokens, route_shape(post.halves()[1]))
    if key.compress is not None:
        members["cp"] = compress_smem(key.compress)
    return members


def layer_body(
    key: LayerBuild, v, tail, lds, tls, tid, bid, layouts, run=None, fields=None
):
    """The layer kernel's body (``build_layer``), also each iteration of the run
    kernel (``layer_run``): ``v`` every ``ABI`` argument up to ``scratch`` (and
    ``layer``, ``tl``) by name, ``tail`` (scratch, numa_word, sym, peers,
    rank), ``layouts`` ``body_layouts``'s. ``run`` (the run kernel's
    iteration, None in the layer kernel) adds its hand-offs: the hand-off rows
    reread at device scope (``hand_cm``), seam A's pend from the previous
    iteration's reduce (``run.pend``), each reduce's columns put to PND
    (``run.pnd``) and the reduce CTAs' idle-wave prefetch
    (``run.reduce_side``). Trace time only: a build traces one or the other.
    ``fields`` (``abi.kernarg_fields`` of the kernel): each stage reads its
    arguments at its start (``kernargs.stage_args``), none held from the
    kernel's entry for it; None keeps the arguments the parameters."""
    pre, post = key.pre, key.post
    s, timeline = pre.tokens, pre.timeline
    key_a, key_b = post.halves()
    rs = route_shape(key_b)
    peer = peer_layout(post.peer)
    layout_1, layout, layout_a, layout_b = layouts
    comp = key.compress
    eng = engram_host_build(key)
    scratch, numa_word, sym, peers, rank = tail
    layer = v["layer"]
    (bases_a, rank_a, _), (bases, rank_b, _) = group_views(post, peers, sym, rank)
    normed_a = attention_normed(post, rank, v["normed"])
    upto = lambda abi: abi.names[: abi.names.index("scratch")]
    args_1 = attn_pre_args(
        pre, *(v[n] if n == "ibound" else v[f"k1_{n}"] for n in upto(k1.ABI))
    )
    args_1["kvrow"] = v["kvrow"]
    if const_expr(run is not None):
        # hand-off rows a run's iteration rereads (the run's residual and
        # gates, the window rows in ``kvrow``) at device scope: a CU's
        # resident line of an earlier iteration is never returned (the
        # default policy can return it stale)
        args_1["hand_cm"] = CM_DEV
    fixed = index_constants(key)
    args_a = attn_post_args(
        key_a,
        *(
            fixed[n] if n in fixed else normed_a if n == "normed" else v[n]
            for n in upto(k2a.ABI)
        ),
    )
    args_a["kvrow"] = v["kvrow"]
    if const_expr(run is not None):
        args_a["hand_cm"] = CM_DEV
    args_b = moe_args(*(v["normed"] if n == "x" else v[n] for n in upto(k2b.ABI)))
    args_1["numa_word"] = args_a["numa_word"] = args_b["numa_word"] = numa_word
    epoch = step_epoch(sym)
    mb_1 = mailbox(layer, scratch, pre.diag_off, layout_1, epoch)
    c1, co1 = attn_pre_context(
        pre, lds, mb_1, layout_1, scratch, args_1, rank, sym, peers, fused=True
    )
    if const_expr(run is not None):
        # the previous iteration's reduce -> this seam A (``layer_run``)
        run.pend(pre, c1, co1, scratch, layout_1, epoch, rank)
    if const_expr(comp is not None):
        # the compressor reads K1's normed rows in this launch
        c1["normed_cm"] = co1["normed_cm"] = CM_DEV
    ca = attn_post_context(
        key_a, s, lds,
        mailbox(layer + POST_TAG0, scratch, post.diag_off, layout, epoch),
        bases_a, peer, layout_a, scratch, args_a, rank_a, sym,
    )  # fmt: skip
    ca["normed_cm"] = CM_DEV
    ca["fused"] = True
    # seam F sharded as seam A (``attn_pre_context`` from ``pre.shard``)
    if const_expr(pre.shard):
        shard_seam(ca, peer, bases_a, sym, "pmixgf")
    ca["k1_poll"] = mb_1.poll
    for flag in FLAGS:
        ca[flag] = c1[flag]
    if const_expr(comp is not None):
        # the attention reads this launch's new entries from ``kvrow``
        # past their CRDY (``attention._selected_row`` / ``await_selection``)
        ca["cp_ratio"], ca["cp_ncap"], ca["crdy"] = comp.ratio, v["c_ncap"], c1["crdy"]
        ca["plain_lists"] = plain_lists(key)
    cb = moe_context(
        post.moe_tokens, rs, lds["moe"],
        mailbox(layer + MOE_TAG0, scratch, post.diag_off, layout, epoch),
        bases, peer, layout_b, scratch, args_b, rank_b, sym, key_b.numa,
    )  # fmt: skip
    cb["x_cm"], cb["x_ready"] = CM_DEV, True
    bind_pad_row(cb, args_a["kmeta"])
    if const_expr(run is not None):
        # every iteration's reduce puts its columns to PND too
        cb["pnd"] = run.pnd
    # the MoE output reduce-scattered too: the next seam A folds this
    # rank's columns only
    cb["shard_f"] = pre.shard
    assert key_b.after_seam != pre.tok_par
    bind_collapse_out(post, ca, cb, peer, bases_a)
    after_norm = moe_handoff(post, ca, cb)
    if const_expr(rs.router_reads_seam):
        cb["dot_norm"] = seam_dot_norm(ca)
    stamp_begin(timeline, tls, tid, TL_POINTS)
    # seam A's gates after the attention, off the wo_a CTAs
    # (``seam_a_gates0``): only seam F reads them, and in K1 they would
    # hold up the wq_b tasks on their CTAs
    to_owner = k2a.wob_to_owner(ca)
    rot = k2a.seam_rot(s, ca["d"], to_owner, key_a.score0)
    own_n = s // pre.tp if pre.tok_par else s
    # with the rowgroup units, past them where they fit, run before the
    # units (``run_attn_post``'s ``before_units``)
    units_end, wqb0 = (
        mla_rowgroup_stage.units_place(key_a, ca["d"], True)
        if key_a.attn_mla_rowgroup
        else (0, k1.WQB_LAYER0)
    )
    gates_first = k2a.gates_past_units(units_end, own_n)
    gates_at = k2a.seam_a_gates0(s, ca["d"], to_owner, key_a.score0, units_end, own_n)
    cc = None
    proj_split = split_projection(key)
    if const_expr(comp is not None):
        cargs = {n[2:]: v[n] for n in ABI.names if n.startswith("c_")}
        cargs.update(cp.build_constants(comp))
        cc = compress_context(
            comp, c1, cargs, lds["cp"].cpw.ptr, mb_1, v["k1_normed"], v["kvrow"],
            tid, bid, s, k1.APART_PROJ0 if key.q_apart else 0,
            # the split's second span: the wqkv_a CTAs (``run_attn_pre``'s)
            (k1.GATE0 if c1.get("slice_x8", False) else k1.WQKV0)
            if proj_split
            else None,
        )  # fmt: skip
    if const_expr(fields is not None):
        # every stage reads its arguments at its start (``stage_args``); a
        # token-parallel K1's own-rows view (``co1``) moves what it reads as
        # its own
        c1["arg_fields"] = co1["arg_fields"] = arg_fields(fields, v, args_1)
        ca["arg_fields"] = arg_fields(fields, v, args_a)
        cb["arg_fields"] = arg_fields(fields, v, args_b)
        if const_expr(comp is not None):
            cc["arg_fields"] = arg_fields(fields, v, cargs)
    # the compressor: its projection right after K1's norm (its rows the
    # earliest, the pool's partials with them), its pool / key / ring
    # tasks after K1's stages; its LDS between barriers
    # (``split_projection``: its units hosted off the qkv / wq_b CTAs,
    # the wqkv_a CTAs' past their wqkv_a task)
    run_attn_pre(
        c1, co1, pre, tls, 0, lds["k1_iw"].nbl.ptr, gates=False,
        after_norm=None if comp is None else (
            lambda when=None: compress_stage(lambda x: cp.project(x, when), cc)
        ),
        q_apart=key.q_apart, wqb0=wqb0, proj_split=proj_split,
    )  # fmt: skip
    if const_expr(comp is not None):
        stage_args(cc, cp.PLAN_ROWS_ARGS)
        compress_stage(cp.plan_rows, cc)
    # the LDS union is handed over by K2a's first barrier (``run_attn_post``)
    tl1 = len(k1.TL_STAGES)
    seam_a_gates = lambda: k1.run_seam_a_gates(c1, co1, bid, own_n, gates_at)
    run_attn_post(
        ca, key_a, bid, tls, tl1, after_norm, gates=False,
        before_woa=None if gates_first else seam_a_gates,
        before_units=seam_a_gates if gates_first else None,
        after_index=(
            (lambda: k1.run_wqb_late(c1, pre, bid)) if pre.feeds_index else None
        ),
    )  # fmt: skip
    # K2b's placements turned with seam F's (``seam_rot``)
    mbid = (bid - rot + BLOCKS) % BLOCKS
    cb["bid"] = mbid
    if const_expr(run is not None):
        # (RQW) the next iteration's q weights from the reduce CTAs' idle wave
        cb["reduce_side"] = run.reduce_side(pre, tid, bid, mbid)
    # the FFN gates on the CTAs past the route's (K2b's placement, turned):
    # the ug tasks' first round reaches them only with many experts
    gates0 = (rs.route0 + s + rot) % BLOCKS
    if const_expr(post.experts_mega):
        # the MoE the original path's, after this launch (``layer_post``'s)
        stage_args(ca, k1.GATE_ARGS)
        run_gates(ca, key_a, bid, gates0)
        stamp(timeline, tls, tid, tl1 + len(k2a.TL_STAGES) - 1 + 5)
    else:

        def before_ug():
            # the hosted Engram projection on the CTAs waiting for the routes
            if const_expr(eng is not None):
                _engram_hosted(
                    eng, post.moe_tokens, rs, mbid, tid, lds["moe"], rank_a,
                    v["c_ape"], v["c_w"], v["c_wk"], v["c_parts"],
                )  # fmt: skip
            run_gates(ca, key_a, bid, gates0)

        # the gates' arguments read with the tail's, at the shared stage's
        # start (``run_moe``'s ``before_ug_args``)
        run_moe(
            cb, key_b, mbid, tls, tl1 + len(k2a.TL_STAGES) - 1,
            before_ug=before_ug,
            before_ug_args=lambda: stage_args(ca, k1.GATE_ARGS),
        )  # fmt: skip
    # (a run's iteration has no ``tl``: no timeline build is runnable)
    stamp_flush(timeline, tls, v.get("tl"), tid, bid, TL_POINTS)


@builds(LayerBuild, ABI)
def build_layer(key: LayerBuild):
    pre, post = key.pre, key.post
    s, timeline = pre.tokens, pre.timeline
    layouts = body_layouts(key, *scratch_layouts(key))
    keyed = key_tuple(key, SOURCES)
    members = lds_members(key)
    Parts = lds_union("LayerLds", members)
    # the seam norm's CTAs end before WQKV0 or at NORM0 + its rows
    norm_rows = s // pre.tp if pre.tok_par else s
    assert max(k1.NORM0 + norm_rows, k1.WQKV0) <= CODE_WARM_CTA0

    @fx.struct
    class Stamps:
        tls: fx.Array[fx.Int64, TL_POINTS if timeline else 1, 16]

    # the symbol's marks of the options a build may leave off
    marks = {}
    if post.attn_mla_rowgroup:
        marks["mr"] = 1
    if post.experts_mega:
        marks["mg"] = 1
    if not pre.fold:
        # a settled residual's seam (layer 0, an Engram layer) is other code
        marks["f"] = 0
    if post.collapse_out:
        marks["co"] = 1
    if pre.tap_plane >= 0:
        # a tap layer's TAPG plane is code (``AttnPreBuild.tap_plane``)
        marks["tg"] = pre.tap_plane
    if key.index_kind:
        # its indexer's kind is code (``index_constants``)
        marks["ik"] = key.index_kind
    name = kernel_symbol(
        "v41_layer", s=s, a=int(pre.aux), tl=int(timeline),
        ix=int(post.index_bound_max > 0), i4=int(post.index_fp4),
        im=int(post.index_mfma), kv8=int(post.kv_fp8), tpar=int(pre.tok_par),
        sh=int(pre.shard), e=int(pre.embed_in), c=key.compress_ratio, **marks,
        **parallel_tag(pre.tp, post.ep, post.moe_tp),
    )  # fmt: skip

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def layer_kernel(
        k1_res_in: Int64, k1_pend: Int64, k1_post_in: Int64, k1_comb_in: Int64,
        k1_pre_in: Int64, k1_hc_fn: Int64, k1_hc_scale: Int64, k1_hc_base: Int64,
        k1_attn_w: Int64, k1_wqkv: Int64, k1_wqkv_s: Int64, k1_qn_w: Int64,
        k1_kvn_w: Int64, k1_wqb: Int64, k1_wqb_s: Int64, k1_cos: Int64, k1_sin: Int64,
        k1_pos: Int64, k1_ring: Int64, k1_ring_scale: Int64, k1_ring_rows: Int64,
        k1_ring_off: Int32,
        k1_res_out: Int64, k1_post_out: Int64, k1_comb_out: Int64, k1_pre_out: Int64,
        k1_q_out: Int64, k1_normed: Int64, k1_qr_out: Int64, k1_qrs_out: Int64,
        k1_aux: Int64, k1_iq_w: Int64, k1_iq_ws: Int64, k1_iw_w: Int64,
        k1_iq_out: Int64, k1_iqs_out: Int64, k1_iw_out: Int64,
        iq: Int64, iw: Int64, plane: Int64, iqs: Int64,
        pscale: Int64, iplan: Int64, itab: Int64,
        itab_stride: Int32, itab_len: Int32, ibatch: Int64,
        ibound: Int64, ilog: Int64, isel: Int64, icand: Int64,
        ibmax: Int64, irow: Int64, ixsel: Int64,
        sbound: Int64,
        q: Int64, pool: Int64, pool_scale: Int64, window: Int64, window_scale: Int64,
        sel: Int64, kmeta: Int64, table: Int64,
        page_rows: Int32, main_off: Int32, ring_off: Int32, sink: Int64,
        pos: Int64, cos: Int64, sin: Int64, woa: Int64, woa_s: Int64,
        wob: Int64, wob_s: Int64, res_in: Int64, post_in: Int64, comb_in: Int64,
        pre_in: Int64, hc_fn: Int64, hc_scale: Int64, hc_base: Int64, ffn_w: Int64,
        res_out: Int64, post_out: Int64, comb_out: Int64, pre_out: Int64,
        normed: Int64,
        gate_w: Int64, bias: Int64, w13: Int64, w13_s: Int64, w2: Int64,
        w2_s: Int64, sgu: Int64, sgu_s: Int64, sw2: Int64, sw2_s: Int64, out: Int64,
        queue_words: Int64, kvrow: Int64,
        c_w: Int64, c_parts: Int64, c_cplan: Int64, c_ncap: Int32, c_wplan: Int64,
        c_nwcap: Int32, c_slots: Int64, c_kv_state: Int64, c_score_state: Int64,
        c_state_stride: Int64, c_ape: Int64, c_norm_w: Int64,
        c_cos: Int64, c_sin: Int64, c_pages: Int64, c_page_stride: Int64,
        c_page_scale: Int64, c_scale_stride: Int64, c_tables: Int64,
        c_wk: Int64, c_k_norm_w: Int64,
        c_ivals: Int64, c_iscales: Int64, c_latent: Int64, c_keys: Int64,
        scratch: Int64, numa_word: Int64, sym: Int64, peers: Int64, rank: Int32,
        layer: Int32, tl: Int64,
    ):  # fmt: skip
        # the arguments by name (``layer_body``), before any other local
        got = locals()
        v = {n: got[n] for n in ABI.names}
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        warm_layer_code(tid, bid)
        alloc = fx.SharedAllocator()
        tls = alloc.allocate(Stamps).peek().tls.ptr
        smem = alloc.allocate(Parts)
        lds = {n: getattr(smem, n).peek() for n in members}
        # the kernarg tail's late-read scalars each a value of its own
        # (``ops.own_kernarg_s64``): no merged kernarg tuple held across the kernel
        scratch = own_kernarg_s64(scratch)
        sym, peers, numa_word = (
            own_kernarg_s64(sym),
            own_kernarg_s64(peers),
            own_kernarg_s64(numa_word),
        )
        rank, v["layer"] = own_kernarg_s32(rank), own_kernarg_s32(layer)
        layer_body(
            key, v, (scratch, numa_word, sym, peers, rank), lds, tls, tid, bid,
            layouts, fields=kernarg_fields(python_signature(layer_kernel)),
        )  # fmt: skip
        _ = keyed

    @launcher(name)
    def launch(
        k1_res_in: Int64, k1_pend: Int64, k1_post_in: Int64, k1_comb_in: Int64,
        k1_pre_in: Int64, k1_hc_fn: Int64, k1_hc_scale: Int64, k1_hc_base: Int64,
        k1_attn_w: Int64, k1_wqkv: Int64, k1_wqkv_s: Int64, k1_qn_w: Int64,
        k1_kvn_w: Int64, k1_wqb: Int64, k1_wqb_s: Int64, k1_cos: Int64, k1_sin: Int64,
        k1_pos: Int64, k1_ring: Int64, k1_ring_scale: Int64, k1_ring_rows: Int64,
        k1_ring_off: Int32,
        k1_res_out: Int64, k1_post_out: Int64, k1_comb_out: Int64, k1_pre_out: Int64,
        k1_q_out: Int64, k1_normed: Int64, k1_qr_out: Int64, k1_qrs_out: Int64,
        k1_aux: Int64, k1_iq_w: Int64, k1_iq_ws: Int64, k1_iw_w: Int64,
        k1_iq_out: Int64, k1_iqs_out: Int64, k1_iw_out: Int64,
        iq: Int64, iw: Int64, plane: Int64, iqs: Int64,
        pscale: Int64, iplan: Int64, itab: Int64,
        itab_stride: Int32, itab_len: Int32, ibatch: Int64,
        ibound: Int64, ilog: Int64, isel: Int64, icand: Int64,
        ibmax: Int64, irow: Int64, ixsel: Int64,
        sbound: Int64,
        q: Int64, pool: Int64, pool_scale: Int64, window: Int64, window_scale: Int64,
        sel: Int64, kmeta: Int64, table: Int64,
        page_rows: Int32, main_off: Int32, ring_off: Int32, sink: Int64,
        pos: Int64, cos: Int64, sin: Int64, woa: Int64, woa_s: Int64,
        wob: Int64, wob_s: Int64, res_in: Int64, post_in: Int64, comb_in: Int64,
        pre_in: Int64, hc_fn: Int64, hc_scale: Int64, hc_base: Int64, ffn_w: Int64,
        res_out: Int64, post_out: Int64, comb_out: Int64, pre_out: Int64,
        normed: Int64,
        gate_w: Int64, bias: Int64, w13: Int64, w13_s: Int64, w2: Int64,
        w2_s: Int64, sgu: Int64, sgu_s: Int64, sw2: Int64, sw2_s: Int64, out: Int64,
        queue_words: Int64, kvrow: Int64,
        c_w: Int64, c_parts: Int64, c_cplan: Int64, c_ncap: Int32, c_wplan: Int64,
        c_nwcap: Int32, c_slots: Int64, c_kv_state: Int64, c_score_state: Int64,
        c_state_stride: Int64, c_ape: Int64, c_norm_w: Int64,
        c_cos: Int64, c_sin: Int64, c_pages: Int64, c_page_stride: Int64,
        c_page_scale: Int64, c_scale_stride: Int64, c_tables: Int64,
        c_wk: Int64, c_k_norm_w: Int64,
        c_ivals: Int64, c_iscales: Int64, c_latent: Int64, c_keys: Int64,
        scratch: Int64, numa_word: Int64, sym: Int64, peers: Int64, rank: Int32,
        layer: Int32, tl: Int64,
        stream: fx.Stream = _CURRENT_STREAM,
    ):  # fmt: skip
        _ = keyed
        layer_kernel(
            k1_res_in, k1_pend, k1_post_in, k1_comb_in, k1_pre_in, k1_hc_fn,
            k1_hc_scale, k1_hc_base, k1_attn_w, k1_wqkv, k1_wqkv_s, k1_qn_w, k1_kvn_w,
            k1_wqb, k1_wqb_s, k1_cos, k1_sin, k1_pos, k1_ring, k1_ring_scale,
            k1_ring_rows, k1_ring_off, k1_res_out, k1_post_out, k1_comb_out, k1_pre_out, k1_q_out,
            k1_normed, k1_qr_out, k1_qrs_out, k1_aux, k1_iq_w, k1_iq_ws, k1_iw_w,
            k1_iq_out, k1_iqs_out, k1_iw_out,
            iq, iw, plane, iqs, pscale, iplan, itab, itab_stride, itab_len,
            ibatch, ibound, ilog, isel, icand, ibmax, irow, ixsel, sbound,
            q, pool, pool_scale, window, window_scale, sel, kmeta, table,
            page_rows, main_off, ring_off, sink,
            pos, cos, sin, woa, woa_s, wob, wob_s, res_in, post_in, comb_in, pre_in,
            hc_fn, hc_scale, hc_base, ffn_w, res_out, post_out, comb_out, pre_out,
            normed, gate_w, bias, w13, w13_s, w2, w2_s, sgu, sgu_s, sw2,
            sw2_s, out, queue_words, kvrow,
            c_w, c_parts, c_cplan, c_ncap, c_wplan, c_nwcap, c_slots, c_kv_state,
            c_score_state, c_state_stride, c_ape, c_norm_w, c_cos, c_sin,
            c_pages, c_page_stride, c_page_scale, c_scale_stride, c_tables,
            c_wk, c_k_norm_w, c_ivals, c_iscales,
            c_latent, c_keys,
            scratch, numa_word, sym, peers, rank, layer, tl,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)  # fmt: skip

    ABI.check(layer_kernel, launch)
    return launch
