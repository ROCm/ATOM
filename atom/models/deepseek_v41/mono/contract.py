# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The V4.1 mono kernels' hand-off contracts, checked on a build.

Each kernel's mailbox regions (``scratch_layout`` of its module, the peer
regions) with the stages that put them; tracing a build (compile-only, no
launch, no GPU needed with ``ARCH`` set) records its accesses
(``atom.mono.plan.trace``) and ``atom.mono.plan.check`` holds them to the table.
FlyDSL traces a build before it looks it up, so a build in its disk cache is
traced too.

K1, K2a and K2b of a layer share the scratch: their regions of one name are
told apart by the tag ranges their launches take (``peer_layout.POST_TAG0`` /
``MOE_TAG0``), not by address. Their every mailbox access carries the step's
epoch (``check``'s ``require_epoch``): the runner's step begin zeroes their
buffers only where the epoch wraps. So do the launches beside the layers
(the Engram gate, the column gathers, the draft context write, the draft
head); one that reads a hand-off of an earlier launch of the step is checked
with that launch as one program (``check_after``). The standalone
compressor's scratch is zeroed every step, its mailboxes without the epoch.

The builds checked are a few forms at each width (``variant_jobs``) and every
build each deployment runs (``deployed_jobs``: its plans, made from the HF
config of ``MODEL``, default /mnt/DeepSeek-V4.1-Flash), one process a build.

Usage: [MODEL=...] python -m atom.models.deepseek_v41.mono.contract [S ...]
"""

import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

from atom.config import get_hf_config
from atom.model_ops.deepseek_v41.index_plane import FP4_MFMA
from atom.models.deepseek_v41.mono import build_plan as bp
from atom.models.deepseek_v41.mono.config import (
    SUPPORTED_DPA,
    SUPPORTED_TP,
    max_moe_rows,
)
from atom.models.deepseek_v41.mono.kernels import attn_post as k2a
from atom.models.deepseek_v41.mono.kernels import attn_pre as k1
from atom.models.deepseek_v41.mono.kernels import col_gather as cg
from atom.models.deepseek_v41.mono.kernels import compress as cp
from atom.models.deepseek_v41.mono.kernels import draft_ctx as dc
from atom.models.deepseek_v41.mono.kernels import draft_head as dh
from atom.models.deepseek_v41.mono.kernels import engram as eg
from atom.models.deepseek_v41.mono.kernels import layer as kl
from atom.models.deepseek_v41.mono.kernels import layer_post as k2
from atom.models.deepseek_v41.mono.kernels import layer_run as lr
from atom.models.deepseek_v41.mono.kernels import mla_rowgroup_stage
from atom.models.deepseek_v41.mono.kernels.dims import Dims
from atom.models.deepseek_v41.mono.kernels.index_query import iq_in_place
from atom.models.deepseek_v41.mono.kernels.moe import down_by_unit
from atom.models.deepseek_v41.mono.kernels.moe_shape import MoeBuild, route_shape
from atom.mono.dsa_indexer import plan as ip
from atom.mono.plan.check import RegionDecl, check
from atom.mono.plan.trace import Record, Space
from atom.mono.runtime.compile import check_traced, trace

S, P = Space.SCRATCH, Space.PEER
# the checkpoint whose HF config the deployed plans come from (``deployed_jobs``)
MODEL = os.environ.get("MODEL", "/mnt/DeepSeek-V4.1-Flash")


def seam_regions(
    part: str, shard: bool, gate: str, norm_rstd: bool = True
) -> list[RegionDecl]:
    """Part ``part``'s seam: the slice's LIN, its squares (where its norm
    takes the rstd, ``AttnPreBuild.norm_rstd``) and the mixes' partials;
    column-sharded (``attn_pre.shard_seam``), LIN and its squares into every
    rank's gathered copy, and the gate blocks' sums of the partials into
    every rank's ``gate`` region (seam A's PMIXG, seam F's PMIXGF)."""
    slice_ = f"{part}.slice"
    regions = [RegionDecl("pmix", S, slice_)]
    if shard:
        regions += [
            RegionDecl("ling", P, slice_),
            RegionDecl(gate, P, f"{part}.gate_block"),
        ]
        return regions + ([RegionDecl("lssqg", P, slice_)] if norm_rstd else [])
    regions += [RegionDecl("lin", S, slice_)]
    return regions + ([RegionDecl("lssq", S, slice_)] if norm_rstd else [])


def k1_regions(key: k1.AttnPreBuild) -> list[RegionDecl]:
    """K1's: stages slice, gate, norm, wqkv_a, qkv, wq_b, then (a selecting
    layer's plain norm) index_w, index_quant."""
    regions = [
        *seam_regions("k1", key.shard, "pmixg", key.norm_rstd),
        RegionDecl("x8", S, "k1.norm"),
        RegionDecl("x8s", S, "k1.norm"),
        RegionDecl("qkv", S, "k1.wqkv_a"),
        # X8 goes to wqkv_a by a flag a token (``attn_pre.put_x8``)
        RegionDecl("x8f", S, "k1.norm"),
    ]
    if key.slice_x8:
        # an ordinary sharded layer's slices put wqkv_a's x8 into every rank's
        # X8G (``attn_pre.slice_direct_pair``); the norm stage does not run
        regions += [RegionDecl("x8g", P, "k1.slice")]
    if key.tap_plane >= 0:
        # a sharded tap layer's slices put the tap's columns into every rank's
        # TAPG (``attn_pre.slice_input`` / ``slice_direct_pair``)
        regions += [RegionDecl("tapg", P, "k1.slice")]
    if key.tok_par:
        # every rank's q latent and window rows, gathered in the peer buffer
        regions += [
            RegionDecl("qg", P, "k1.qkv"),
            RegionDecl("qgs", P, "k1.qkv"),
            RegionDecl("kg", P, "k1.qkv"),
        ]
    else:
        regions += [RegionDecl("qx8", S, "k1.qkv"), RegionDecl("qx8s", S, "k1.qkv")]
    if key.feeds_index:
        regions += [RegionDecl("nb", S, "k1.norm"), RegionDecl("iq", S, "k1.wq_b")]
        if key.tok_par:
            regions += [RegionDecl("iwg", P, "k1.index_w")]
            if key.normed_out:
                regions += [RegionDecl("nbg", P, "k1.norm")]
        else:
            regions += [RegionDecl("iw", S, "k1.index_w")]
    return regions


def index_tree_tops(
    kind: str, bound_max: int, rows: int, prefilter: bool
) -> dict[str, list[int]]:
    """Each list kind's trees' top levels (``plan.top_level``) an
    indexer of ``kind`` runs (``layer.INDEX_KINDS``; "" a K2 launch's own,
    every kind of its step's layers): a FULL row's selection the columns'
    tree, a prefiltering one's blocks' tree (bsel) and its selection within
    them (the REINDEX tree) too; a REINDEX row's the REINDEX tree; a
    candidate producer's its blocks' tree (blk) and its selection within
    them, a narrow build's every column too
    (``plan.producer_ranks_every_column``)."""
    (full, seg), (reindex, rseg) = ip.trees("sel", bound_max)
    tops = {
        "sel": {"full": ip.top_level("sel", full, seg),
                "re": ip.top_level("sel", reindex, rseg)},
        "blk": ip.top_level("blk", bound_max),
        "bsel": ip.top_level("bsel", bound_max),
    }  # fmt: skip
    sel = {
        "": ("full", "re"),
        kl.INDEX_FULL: ("full", "re") if prefilter else ("full",),
        kl.INDEX_REINDEX: ("re",),
        kl.INDEX_PRODUCER: (
            ("full", "re") if ip.producer_ranks_every_column(rows) else ("re",)
        ),
    }[kind]
    out = {"sel": [tops["sel"][tree] for tree in sel]}
    if kind in ("", kl.INDEX_PRODUCER):
        out["blk"] = [tops["blk"]]
    if prefilter and kind in ("", kl.INDEX_FULL):
        out["bsel"] = [tops["bsel"]]
    return out


def indexer_regions(
    bound_max: int,
    tok_par: bool,
    split: bool = False,
    prefilter: bool = False,
    plain: bool = False,
    kind: str = "",
    rows: int = 0,
) -> list[RegionDecl]:
    """The indexer's: the scores, then per kind (sel, blk; ``prefilter``: bsel)
    a stage a tree level, each level but the last putting its lists for the
    next. A token's selection is final at the level its bound reaches
    (``plan.final_level``), so any sel level may put its ready flag --
    and, a prefiltering FULL row's, any bsel level (its blocks' final list
    ranks its selection, ``plan.prefilters``). A candidate producer's
    blocks put ICRDY, awaited by a row's selection within them
    (``plan.selects_within_candidates``), so its blk stages run before
    its sel ones. In a
    token-parallel launch a row's owner puts its flags on every rank, ICRDY too
    (also awaited by ``k2a.icwait``). ``split``: a split row's final list puts
    its answer's flag on every rank (IXRDY, awaited by ``k2a.imerge``), which
    then puts IRDY. ``plain``: a level's lists plain words, a flag a list its
    hand-off (``index_score.plain_lists``). ``kind`` (a layer kernel's,
    ``layer.INDEX_KINDS``; "" every kind, a K2 launch's own) and its
    ``rows``: the trees it runs alone (``index_tree_tops``) -- a candidate
    producer's blocks put ICRDY, a FULL row's alone split."""
    tops = index_tree_tops(kind, bound_max, rows, prefilter)

    def finals(tree):
        return tuple(f"k2a.i{tree}{lv}" for lv in range(max(tops[tree]) + 1))

    space = P if tok_par else S
    regions = [RegionDecl("isf", S, "k2a.iscore")]
    if split and kind in ("", kl.INDEX_FULL) and not tok_par:
        regions += [
            RegionDecl("irdy", S, (*finals("sel"), "k2a.imerge")),
            RegionDecl("ixrdy", P, finals("sel")),
        ]
    else:
        ready = finals("sel") + (finals("bsel") if "bsel" in tops else ())
        regions += [RegionDecl("irdy", space, ready)]
    if "blk" in tops:
        regions += [RegionDecl("icrdy", space, finals("blk"))]
    # (a prefilter's regions: the candidate blocks' storage under names of
    # their own, ``index_score.scratch_aliases``; its step's selection is the
    # REINDEX tree's or, on a step that does not prefilter, the whole-row
    # tree's: the sel levels and regions of both, as without it)
    for tree, top in tops.items():
        regions += [
            RegionDecl(
                f"i{tree}{lv}f" if plain else f"i{tree}{lv}", S, f"k2a.i{tree}{lv}"
            )
            for lv in range(max(top))
        ]
    return regions


def k2a_regions(
    key: k2a.AttnPostBuild, shard: bool = False, plain: bool = False, kind: str = ""
) -> list[RegionDecl]:
    """K2a's: (a selecting layer) the indexer, then attn_score and irq (or
    ``attn_mla_rowgroup``'s units), wo_a, wo_b (pushing the all-reduce's partials),
    slice, gate, norm; ``shard``: its seam column-sharded (``seam_regions``);
    ``plain``, ``kind``: ``indexer_regions``'."""
    regions = (
        indexer_regions(
            key.index_bound_max,
            key.tok_par,
            key.index_split,
            key.index_prefilter,
            plain,
            kind,
            key.tokens,
        )
        if key.index_bound_max
        else []
    )
    if key.attn_mla_rowgroup:
        # the attention core's units: an item's flag after its rows (wo_a
        # polls it), and a unit's halves' meeting (an exchange)
        regions += [RegionDecl("mrf", S, "k2a.mla_rowgroup")]
        if mla_rowgroup_stage.parallel(key.tokens, Dims(key.tp).heads):
            regions += [RegionDecl("mrt", S, "k2a.mla_rowgroup", exchange=True)]
    else:
        regions += [
            RegionDecl("as", S, "k2a.attn_score"),
            RegionDecl("xo", S, "k2a.irq"),
            RegionDecl("xos", S, "k2a.irq"),
        ]
    return regions + [
        # wo_a's output: plain words a (task, tile)'s flag announces
        # (``attn_post.x8b_plain``; then wo_b's first K halves' C a CTA pair's
        # flag announces to the pair's other CTA, ``stage_wob_ring``), else
        # tagged pairs
        *(
            [
                RegionDecl("woaf", S, "k2a.wo_a"),
                RegionDecl("wobhf", S, "k2a.wo_b", exchange=True),
            ]
            if k2a.x8b_plain(key.tokens, Dims(key.tp))
            else [RegionDecl("x8b", S, "k2a.wo_a"), RegionDecl("x8bs", S, "k2a.wo_a")]
        ),
        RegionDecl("attn", P, "k2a.wo_b"),
        *seam_regions("k2a", shard, "pmixgf"),
    ]


def k2b_regions(key: MoeBuild) -> list[RegionDecl]:
    """K2b's: stages xq (its MXFP8 rows plain words, a token's X8RDY announcing
    them), router, route, shared (an odd task polls the even task's
    intermediate: an exchange), ug, down (pushing the all-reduce's partials),
    reduce. Down by queue units (``RouteShape.down_y``): ug's MID as tagged pairs in
    place of its flags, and down's units putting DY / SDO that its combine
    polls (an exchange). Down by unit (``moe.down_by_unit``): ug flags a (pick
    tile, part) done (UGF), a down unit waiting on its tiles' alone, and every
    down unit a CTA's (DNF), the combine waiting on all."""
    if route_shape(key).down_y:
        handoff = [
            RegionDecl("mid", S, "k2b.ug"),
            RegionDecl("mids", S, "k2b.ug"),
            RegionDecl("dy", S, "k2b.down", exchange=True),
            RegionDecl("sdo", S, "k2b.down", exchange=True),
        ]
    elif down_by_unit(route_shape(key)):
        handoff = [
            RegionDecl("ugf", S, "k2b.ug"),
            RegionDecl("dnf", S, "k2b.down", exchange=True),
        ]
    else:
        handoff = [RegionDecl("ugf", S, "k2b.ug")]
    # a rank's routes of its own rows to every rank's RT (``routes_pushed``)
    if route_shape(key).routes_pushed:
        routes = RegionDecl("rt", P, "k2b.route")
    else:
        routes = RegionDecl("route", S, "k2b.route")
    # DP attention: a row's MXFP8 flagged on every rank by its owner's xq
    # (``moe.x8_dispatch``)
    if route_shape(key).dpa:
        x8 = RegionDecl("x8r", P, "k2b.xq")
    else:
        x8 = RegionDecl("x8rdy", S, "k2b.xq")
    front = [
        x8,
        RegionDecl("logit", S, "k2b.router"),
        routes,
        RegionDecl("smid", S, "k2b.shared", exchange=True),
        RegionDecl("smq", S, "k2b.shared"),
        RegionDecl("smc", S, "k2b.shared"),
    ]
    # the FFN partials as tagged pairs
    return [*front, *handoff, RegionDecl("ffn", P, "k2b.down")]


def k2_regions(
    key: k2.LayerPostBuild, plain: bool = False, kind: str = ""
) -> list[RegionDecl]:
    """K2a's and K2b's in one launch, and K2b's wait for a token's normed row.
    ``experts_mega``: K2a and the gates alone, the MoE after the launch reading
    ``normed`` past it (no row flag). ``plain``, ``kind``: ``indexer_regions``'."""
    key_a, key_b = key.halves()
    if key.experts_mega:
        return k2a_regions(key_a, key.shard, plain, kind)
    if key.tok_par:
        # a token's flag here from its owner's norm or the row's gather;
        # the owner pushes its row to every other rank's XG
        gathered = [
            RegionDecl("xrdy", S, ("k2a.norm", "k2b.gather")),
            RegionDecl("xg", P, "k2a.norm"),
        ]
    else:
        gathered = [RegionDecl("xrdy", S, "k2a.norm")]
    if key.collapse_out:
        # K2a's seam F slices and FFN gates flag their outputs, K2b's reduce
        # reads them past the flags and pushes the collapsed pairs into every
        # rank's CG (the draft head polls them)
        gathered += [
            RegionDecl("fsdone", S, "k2a.slice"),
            RegionDecl("fgdone", S, "k2a.gate"),
            RegionDecl("cg", P, "k2b.reduce"),
        ]
    return [
        *k2a_regions(key_a, key.shard, plain, kind),
        *k2b_regions(key_b),
        *gathered,
    ]


def compress_regions() -> list[RegionDecl]:
    """The compressor's (``kernels.compress``): the projection CTAs' flags,
    the slices' sums of squares (every slice of a row polls its row's) and
    their key shares (the row's first slice adds them)."""
    return [
        RegionDecl("cpf", S, "cp.project"),
        RegionDecl("css", S, "cp.pool", exchange=True),
        RegionDecl("ckp", S, "cp.pool"),
    ]


def check_compress(key: cp.CompressBuild) -> None:
    check_traced(cp.build_compress(key), cp.ABI, compress_regions())


def check_k1(key: k1.AttnPreBuild) -> None:
    """Trace K1 for ``key`` and check its hand-offs (``ContractError``)."""
    check_traced(k1.build_attn_pre(key), k1.ABI, k1_regions(key), require_epoch=True)


def check_k2(key: k2.LayerPostBuild) -> None:
    check_traced(k2.build_layer_post(key), k2.ABI, k2_regions(key), require_epoch=True)


def _program_of(stage: str) -> str:
    """The program whose region table a layer kernel stage reads: K1's (its
    stages and the compressor's, ``layer.compress_context``) or K2's."""
    return "k1" if stage.startswith(("k1.", "cp.")) else "k2"


def layer_regions(key: kl.LayerBuild, both: set[str]) -> list[RegionDecl]:
    """The layer kernel's (``kernels.layer``): K1's and K2's, a name in
    ``both`` programs' tables (the seam's, at one offset; K1's ``x8`` and
    K2b's) each program's own region, ``k1:`` / ``k2:`` the name
    (``layer_record``); K1's hand-over flags (SDONE slice, GDONE gate, KRDY a
    window row -- token parallel, the other ranks' rows past K1's gather --,
    QP q, IQDONE an index query) and a compressing layer's
    compressor (its own hand-offs, CRDY a new entry, past its key: the
    key stage's)."""

    def own(decls, program):
        return [
            replace(d, name=f"{program}:{d.name}") if d.name in both else d
            for d in decls
        ]

    # the index query quantized by wq_b's group tasks: no IQ hand-off to a
    # quantization stage, IQDONE wq_b's (``index_query.iq_in_place``)
    in_place = iq_in_place(key.pre.tokens, key.post.index_fp4)
    pre = [d for d in k1_regions(key.pre) if not (in_place and d.name == "iq")]
    regions = [
        *own(pre, "k1"),
        *own(k2_regions(key.post, kl.plain_lists(key), key.index_kind), "k2"),
        RegionDecl("sdone", S, "k1.slice"),
        RegionDecl("gdone", S, "k1.gate"),
        # a token-parallel launch's other ranks' rows past K1's gather
        RegionDecl("krdy", S, ("k1.qkv", "k1.gather") if key.pre.tok_par else "k1.qkv"),
        RegionDecl("qp", S, "k1.wq_b"),
    ]
    if key.pre.feeds_index:
        iq_writer = "k1.wq_b" if in_place else "k1.index_quant"
        regions.append(RegionDecl("iqdone", S, iq_writer))
    if key.compress_ratio:
        regions += [*compress_regions(), RegionDecl("crdy", S, "cp.key")]
    return regions


def layer_record(record: Record, both: set[str]) -> Record:
    """The layer kernel's trace with each access of a name in ``both``
    programs' tables named for the program its stage reads (``_program_of``):
    the two regions of one name are two hand-offs, each its own writer."""
    accesses = [
        (
            replace(a, region=f"{_program_of(a.stage)}:{a.region}")
            if a.region in both
            else a
        )
        for a in record.accesses
    ]
    return replace(
        record,
        stages=list(record.stages),
        accesses=accesses,
        unnamed=list(record.unnamed),
    )


def check_layer(key: kl.LayerBuild) -> None:
    """Trace the layer kernel for ``key`` and check its hand-offs."""
    names1 = {d.name for d in k1_regions(key.pre)}
    both = names1 & {d.name for d in k2_regions(key.post)}
    record = layer_record(trace(kl.build_layer(key), kl.ABI), both)
    check(record, layer_regions(key, both), require_epoch=True)


def check_run(rkey: lr.RunBuild) -> None:
    """Trace the run kernel for ``rkey`` (one iteration's body) and check its
    hand-offs: its layer's, and PND (the reduce's columns, polled by the next
    iteration's slices: a writer past its poller in the body, ``concurrent``)."""
    key = rkey.layer
    names1 = {d.name for d in k1_regions(key.pre)}
    both = names1 & {d.name for d in k2_regions(key.post)}
    record = layer_record(trace(lr.build_layer_run(rkey), lr.ABI), both)
    regions = [
        *layer_regions(key, both),
        RegionDecl("pnd", S, "k2b.reduce", concurrent=True),
    ]
    check(record, regions, require_epoch=True)


def engram_regions(key: eg.EngramBuild) -> list[RegionDecl]:
    """The Engram gate's (``kernels.engram``): the projection CTAs' flags the
    gate stage polls (EPF; none where the gate runs alone, mode 2, on a host
    layer's partials), and (``split``: a rank's columns of every row) the
    gate's every-rank exchange of its row sums (ENG)."""
    regions = [] if key.mode == 2 else [RegionDecl("epf", P, "eng.project")]
    if key.split:
        regions.append(RegionDecl("eng", P, "eng.gate", exchange=True))
    return regions


def col_gather_regions(key: cg.ColGatherBuild) -> list[RegionDecl]:
    """A column gather's (``kernels.col_gather``): each rank's columns pushed
    into every rank's CG and landed; ``State.NONE`` the DSpark taps alone,
    landed from TAPG (its tap layers' K1 the writer, ``tapg`` in
    ``k1_regions``)."""
    if key.state == cg.State.NONE:
        return []
    return [RegionDecl("cg", P, "cg.push")]


def draft_ctx_regions() -> list[RegionDecl]:
    """The draft context write's (``kernels.draft_ctx``): the projection's
    flags (PF), its reduce's rows into every group rank's CX, the normed
    rows' flags (HF), the wkv tasks' flags (WF); ``taps_from_peers``: the
    taps read from TAPG (its tap layers' K1 the writer)."""
    return [
        RegionDecl("pf", S, "dc.proj"),
        RegionDecl("cx", P, "dc.reduce"),
        RegionDecl("hf", S, "dc.mnorm"),
        RegionDecl("wf", S, "dc.wkv"),
    ]


def draft_head_regions(key: dh.DraftHeadBuild) -> list[RegionDecl]:
    """The DSpark draft head's (``kernels.draft_head``): each row's normed x
    flagged by the tail (HXR), each task's bests into this rank's MTOP and
    each rank's best into every rank's MRANK; ``gather_cols``: each rank's
    collapsed columns into every rank's CG by the tail, an exchange, or
    (``layer_pushes``) by the last stage's K2 (``cg`` in ``k2_regions``);
    ``race``: the rest of each record beside them, in MTOPR / MRANKR."""
    regions = [
        RegionDecl("mtop", P, "dh.task_push"),
        RegionDecl("mrank", P, "dh.rank_reduce"),
    ]
    if key.race:
        regions.append(RegionDecl("mtopr", P, "dh.task_push"))
        regions.append(RegionDecl("mrankr", P, "dh.rank_reduce"))
    if key.from_state:
        regions.append(RegionDecl("hxr", P, "dh.tail"))
    if key.gather_cols and not key.layer_pushes:
        regions.append(RegionDecl("cg", P, "dh.tail", exchange=True))
    return regions


def check_engram(key: eg.EngramBuild) -> None:
    check_traced(eg.build_engram(key), eg.ABI, engram_regions(key), require_epoch=True)


def check_after(
    writer: tuple, reader: tuple, handoff: str, decls: list[RegionDecl]
) -> None:
    """A launch's hand-off ``handoff`` from an earlier launch of the step
    checked as one program: each (launcher, ABI) of ``writer`` and
    ``reader`` traced, the writer's record before the reader's, against
    ``decls`` (both launches' regions, ``handoff`` declared once, the
    writer's); every mailbox access carrying the step's epoch. Their stage
    names are the two programs' own, so no stage of one stands for the
    other's."""
    first, then = trace(*writer), trace(*reader)
    shared = set(first.stages) & set(then.stages)
    if shared:
        raise RuntimeError(f"stages {sorted(shared)} in both launches")
    names = [d.name for d in decls]
    if len(names) != len(set(names)) or handoff not in names:
        raise RuntimeError(f"regions {names}: {handoff} not declared once")
    record = replace(
        first,
        stages=[*first.stages, *then.stages],
        accesses=[*first.accesses, *then.accesses],
        unnamed=[*first.unnamed, *then.unnamed],
    )
    check(record, decls, require_epoch=True)


def check_col_gather(keys: tuple) -> None:
    """``keys``: the gather's build and (``State.NONE``) the K1 build of a
    tap layer of its step, whose TAPG pushes it lands."""
    key, tap_k1 = keys
    reader = (cg.build_col_gather(key), cg.ABI)
    if tap_k1 is None:
        check_traced(*reader, col_gather_regions(key), require_epoch=True)
        return
    decls = k1_regions(tap_k1) + col_gather_regions(key)
    check_after((k1.build_attn_pre(tap_k1), k1.ABI), reader, "tapg", decls)


def check_draft_ctx(keys: tuple) -> None:
    """``keys``: the draft context write's build and (``taps_from_peers``)
    the K1 build of a tap layer of its step, whose TAPG pushes it reads."""
    key, tap_k1 = keys
    reader = (dc.build_draft_ctx(key), dc.ABI)
    if tap_k1 is None:
        check_traced(*reader, draft_ctx_regions(), require_epoch=True)
        return
    decls = k1_regions(tap_k1) + draft_ctx_regions()
    check_after((k1.build_attn_pre(tap_k1), k1.ABI), reader, "tapg", decls)


def check_draft_head(keys: tuple) -> None:
    """``keys``: the draft head's build and (``layer_pushes``) its step's
    last stage's K2 build (``collapse_out``), whose CG pushes it lands."""
    key, last_post = keys
    reader = (dh.build_draft_head(key), dh.abi_for(key))
    if last_post is None:
        check_traced(*reader, draft_head_regions(key), require_epoch=True)
        return
    decls = k2_regions(last_post) + draft_head_regions(key)
    check_after((k2.build_layer_post(last_post), k2.ABI), reader, "cg", decls)


def deployments(config) -> list[bp.Deploy]:
    """The deployments whose builds the contract checks (``deployed_jobs``):
    TP 2, 4 and 8 (the DSpark draft's embedding the peer gather), and DP
    attention over each of its rank counts, the MoE expert parallel (over 8
    ranks MegaMoE past the mono MoE's widest step) or TP; each with
    ``config``'s DSpark drafter (its taps, a block of drafted tokens a
    request), on an FP8 pool, the FP4 MFMA index plane and a 1M context."""
    base = bp.Deploy(
        tp=1, kv_fp8=True, index_fp4=True, index_layout=FP4_MFMA,
        max_model_len=1 << 20, aux_ids=tuple(config.dspark_target_layer_ids),
        num_speculative_tokens=config.dspark_block_size,
    )  # fmt: skip
    return [
        *(replace(base, tp=tp, embed_peer=True) for tp in SUPPORTED_TP),
        *(replace(base, dp=dp, ep_on=True, mega=dp == 8) for dp in SUPPORTED_DPA),
        *(replace(base, dp=dp) for dp in SUPPORTED_DPA),
    ]


def plan_widths(plan: bp.StepPlan, sizes) -> list[int]:
    """The widths of ``sizes`` ``plan`` runs: each within its widest step, the
    DSpark draft's down to whole blocks."""
    block = plan.block_rows
    if not block:
        return [s for s in sizes if s <= plan.max_rows]
    return sorted({min(s, plan.max_rows) // block * block for s in sizes} - {0})


def width_jobs(plan: bp.StepPlan, s: int) -> list[tuple]:
    """Every K1, K2, layer kernel and Engram gate build an s-row step of
    ``plan`` runs (``StepPlan.kernels``), each with its check; its column
    gathers, draft context write and draft head with the earlier launch of
    the step whose hand-off they read (``check_after``): a tap layer's K1
    (TAPG), the last stage's K2 (CG)."""
    checks = {
        k1.AttnPreBuild: check_k1,
        k2.LayerPostBuild: check_k2,
        kl.LayerBuild: check_layer,
        lr.RunBuild: check_run,
        eg.EngramBuild: check_engram,
    }
    jobs = [
        (checks[type(key)], key)
        for key in sorted(plan.kernels(s), key=repr)
        if type(key) in checks
    ]
    tap = next((key for key in plan.layer_keys(s) if key.tap_plane >= 0), None)

    def tap_writer(reads_taps: bool):
        if reads_taps and tap is None:
            raise RuntimeError(f"S={s}: TAPG read, no tap layer's K1 pushes it")
        return tap if reads_taps else None

    for key in plan.col_gathers(s).values():
        writer = tap_writer(key.state == cg.State.NONE)
        jobs.append((check_col_gather, (key, writer)))
    ctx = plan.draft_ctx_key(s)
    if ctx is not None:
        jobs.append((check_draft_ctx, (ctx, tap_writer(ctx.taps_from_peers))))
    for head in (plan.draft_head_key(s), plan.draft_head_key(s, race=True)):
        if head is not None:
            last = plan.stage_post_keys(s)[-1] if head.layer_pushes else None
            jobs.append((check_draft_head, (head, last)))
    return jobs


def deployed_jobs(config, sizes) -> list[tuple]:
    """``width_jobs`` of every deployment's target and DSpark draft plan
    (``deployments``, ``build_plan.of_target_config`` / ``of_draft_config``,
    the draft's with its head's race builds, ``build_plan.race_head_keys``)
    at each width of ``sizes`` it runs, each build once; raises where a plan
    runs none of them, or a width it runs no build."""
    jobs = []
    for deploy in deployments(config):
        for of in (bp.of_target_config, bp.of_draft_config):
            plan = of(config, deploy)
            if of is bp.of_draft_config:
                # the head's race builds, which the plan holds only where this
                # process arms the race (``bp._draft_race_keys``): checked
                # whatever the environment
                races = bp.race_head_keys(
                    plan.draft_head_keys,
                    deploy.confidence_schedule,
                    deploy.num_speculative_tokens,
                )
                plan = replace(plan, draft_race_keys=races)
            plan = plan.with_scratch_placed()
            widths = plan_widths(plan, sizes)
            if not widths:
                raise RuntimeError(f"{of.__name__} {deploy}: runs no width of {sizes}")
            for s in widths:
                built = width_jobs(plan, s)
                if not built:
                    raise RuntimeError(f"{of.__name__} {deploy}: no build at S={s}")
                jobs += built
    return list(dict.fromkeys(jobs))


def variant_jobs(s: int, config) -> list[tuple]:
    """The s-row builds of forms the deployments above do not take, each with
    its check: the BF16 pool, the FP8 index plane, a shorter context, the
    default build keys, and the compressor launch (on the pool ``config``'s
    ``deployments`` lay out)."""
    jobs = []
    for feeds_index, fp4 in ((False, False), (True, False), (True, True)):
        jobs.append(
            (
                check_k1,
                k1.AttnPreBuild(tokens=s, feeds_index=feeds_index, index_fp4=fp4),
            )
        )
    for bound, fp4, mfma in (
        (0, False, False),
        (65536, False, False),
        (65536, True, False),
        (65536, True, True),
    ):
        jobs.append((check_k2, k2.LayerPostBuild(
            tokens=s, index_bound_max=bound, index_fp4=fp4, index_mfma=mfma
        )))  # fmt: skip
    # an FP8 pool: the window row's bytes, the attention's dequant
    jobs.append((check_k1, k1.AttnPreBuild(tokens=s, kv_fp8=True)))
    # the residual column-sharded: an indexer layer's K1 and K2
    jobs.append((check_k1, k1.AttnPreBuild(
        tokens=s, feeds_index=True, index_fp4=True, shard=True
    )))  # fmt: skip
    jobs.append((check_k2, k2.LayerPostBuild(
        tokens=s, index_bound_max=65536, index_fp4=True, shard=True
    )))  # fmt: skip
    jobs.append((check_k2, k2.LayerPostBuild(
        tokens=s, index_bound_max=65536, index_fp4=True, kv_fp8=True
    )))  # fmt: skip
    if s % 4 == 0 and s >= 12:
        for feeds_index, normed in ((False, False), (True, False), (True, True)):
            jobs.append((check_k1, k1.AttnPreBuild(
                tokens=s, feeds_index=feeds_index, index_fp4=feeds_index,
                tok_par=True, normed_out=normed,
            )))  # fmt: skip
        jobs.append((check_k1, k1.AttnPreBuild(tokens=s, tok_par=True, kv_fp8=True)))
        jobs.append((check_k2, k2.LayerPostBuild(
            tokens=s, index_bound_max=65536, index_fp4=True, tok_par=True
        )))  # fmt: skip
    # DP attention: each rank's attention whole (TP 1), the MoE over the DP
    # ranks' rows, expert parallel or TP
    for dp in SUPPORTED_DPA:
        if s * dp <= max_moe_rows(True):
            jobs.append((check_k1, k1.AttnPreBuild(tokens=s, tp=1, kv_fp8=True)))
            # an indexer layer's: its index query and head weights about the
            # ring wq_b (``attn_pre.run_wqb_ring``)
            jobs.append((check_k1, k1.AttnPreBuild(
                tokens=s, tp=1, kv_fp8=True, feeds_index=True, index_fp4=True
            )))  # fmt: skip
        for ep, moe_tp in ((dp, 1), (1, dp)):
            if s * dp <= max_moe_rows(ep > 1):
                jobs.append((check_k2, k2.LayerPostBuild(
                    tokens=s, tp=1, ep=ep, moe_tp=moe_tp, index_bound_max=65536,
                    index_fp4=True, kv_fp8=True,
                )))  # fmt: skip
        # the whole MoE the original path's aiter MegaMoE (``experts_mega``):
        # K2a and the gates
        if dp > 2:
            jobs.append((check_k2, k2.LayerPostBuild(
                tokens=s, tp=1, ep=dp, index_bound_max=65536, index_fp4=True,
                kv_fp8=True, experts_mega=True,
            )))  # fmt: skip
    # the PAGE, compressor ring and PAGE tables ``deployments`` lay out
    deploy = deployments(config)[0]
    page, _, ring = bp.deploy_pool(config, deploy)
    for ratio in (1, 2):
        for kv_fp8 in (False, True):
            jobs.append((check_compress, cp.CompressBuild(
                rows=s, ratio=ratio, eps=1e-6, k_eps=1e-6, kv_fp8=kv_fp8,
                page_rows=page // ratio, ring=ring,
                table_cols=bp.table_columns(deploy),
            )))  # fmt: skip
    return jobs


def _check(job) -> str | None:
    """One job's check: None where it holds, else its build and the error (a
    worker's error crosses to the parent as this message)."""
    check_build, key = job
    try:
        check_build(key)
    except Exception as error:  # noqa: BLE001 - every build's failure is reported
        return f"{check_build.__name__}({key}): {error!r}"
    return None


if __name__ == "__main__":
    sizes = [int(a) for a in sys.argv[1:]] or [6, 12, 24, 48]
    config = get_hf_config(MODEL)
    jobs = [job for s in sizes for job in variant_jobs(s, config)]
    jobs += deployed_jobs(config, sizes)
    # a build a process at a time, every core busy (compile-only: no device)
    with ProcessPoolExecutor(
        min(len(jobs), os.cpu_count()), mp_context=mp.get_context("spawn")
    ) as pool:
        failed = [why for why in pool.map(_check, jobs) if why is not None]
    if failed:
        raise SystemExit(
            f"{len(failed)} of {len(jobs)} builds break the contract:\n"
            + "\n".join(failed)
        )
    print(f"S={sizes}: contract holds ({len(jobs)} builds)")
