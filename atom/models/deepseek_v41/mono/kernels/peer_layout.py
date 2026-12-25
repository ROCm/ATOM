# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The peer buffer: every region one rank's kernels store into another's, laid
out once for the kernels, the runner's allocation and the debug report."""

import itertools
from dataclasses import dataclass
from enum import Enum

from atom.models.deepseek_v41.mono.kernels.dims import (
    HC,
    HIDDEN,
    KV_DIM,
    Q_RANK,
    ROUTE_COPIES,
    TOPK,
    Dims,
)
from atom.mono.device.ops import ld_i32, uniform
from atom.mono.dsa_indexer import plan as ip
from atom.mono.plan.execution import BLOCKS
from atom.mono.plan.layout import STATIC_TAG_BITS, PeerLayout
from atom.mono.runtime.step_begin import ZERO_ALIGN

SLICE_COLS = 32  # ``attn_pre.COLS``
# ``col_gather``'s planes a row: the residual's HC streams at most
CG_PLANES = HC
# TAPG's planes: the DSpark taps a sharded step pushes where they are made
# (``AttnPreBuild.tap_plane``), at most this many
TAP_PLANES = 3
SLICE_PART = 4 * (4 + 2) + 1  # ``attn_pre.PART``: the mixes, then the squares
# pairs a race build's record takes past its (key, id) pair in MTOP / MRANK
# (a race draft head's: the max l, l at the id, the sum exp, a pad), in
# MTOPR / MRANKR, which only a race plan's layout holds
# (``PeerKey.has_race_head``)
RACE_REST_PAIRS_PER_RECORD = 4


def tapg_pair(plane, tokens: int, t, col):
    """TAPG's pair of tap ``plane``, row t of ``tokens``, columns col, col +
    1 (ints or traced values alike)."""
    return ((plane * tokens + t) * HIDDEN + col) // 2


def x8_copy_bytes(tokens: int) -> int:
    """One parity's copy of X8D: ``tokens`` MXFP8 rows, their words then
    their codes (a word a group)."""
    return tokens * (HIDDEN // 4 + HIDDEN // 32) * 4


class PeerGroup(Enum):
    """The peer regions by the builds that land pairs in them, in layout
    order: a step without the epoch (``begin_step``'s ``epoch`` None) zeroes
    the regions up to its last group's (``peer_extent``); the runner's step
    zeroes them whole only where the epoch wraps.
    STEP: every step's, the epoch word first (``EPOCH_AT``); MOE: the mono MoE's (none under ``experts_mega``);
    SHARD: a column-sharded seam's and residual's; TOK_PAR: token-parallel
    K1's; RACE: the draft head's race records' rest
    (``PeerKey.has_race_head``); PLAIN: plain words, never zeroed (past every
    tagged region, so no step's zeroed range reaches them, and no tagged
    pair lies in them)."""

    STEP = 0
    MOE = 1
    SHARD = 2
    TOK_PAR = 3
    RACE = 4
    PLAIN = 5


class WriterGroup(Enum):
    """The ranks that put pairs into a peer region (``PeerKey.ranks``): this
    rank alone (SELF), the attention's TP ranks (ATTN), or the MoE's ranks
    (MOE: the TP ranks, or DP attention's). A group of one hands off on this
    GPU (device scope), any other between GPUs (system scope)."""

    SELF = 0
    ATTN = 1
    MOE = 2


@dataclass(frozen=True)
class PeerKey:
    """The deployment a step's peer buffer is laid out for (``peer_layout``):
    the step's rows (a rank's own under DP attention), the attention's widths
    and the MoE's."""

    rows: int
    attn: Dims
    moe: Dims
    # the draft head's race records' rest (MTOPR / MRANKR): only in the layout
    # of a plan holding the draft head's race builds, past every
    # other tagged region, so every other launch's layout is this one's prefix
    has_race_head: bool = False

    @classmethod
    def of(
        cls,
        rows: int,
        tp: int,
        ep: int = 1,
        moe_tp: int = 1,
        has_race_head: bool = False,
    ) -> "PeerKey":
        """At attention TP ``tp``, expert parallel ``ep`` and DP attention's
        MoE TP ``moe_tp`` (``StepPlan.moe_dims``); ``has_race_head``: with the
        race records' rest."""
        return cls(rows, Dims(tp), Dims(tp * moe_tp, ep, moe_tp > 1), has_race_head)

    @property
    def dp_attention(self) -> bool:
        return self.moe.dp_attention

    @property
    def tokens(self) -> int:
        """The MoE's rows, the layout's: every DP attention rank's."""
        if self.dp_attention:
            return self.rows * self.moe.ranks // self.attn.tp
        return self.rows

    def ranks(self, group: WriterGroup) -> int:
        """How many ranks ``group`` is in this deployment."""
        return {
            WriterGroup.SELF: 1,
            WriterGroup.ATTN: self.attn.tp,
            WriterGroup.MOE: self.moe.ranks,
        }[group]


def _regions(pk: PeerKey) -> list[tuple[PeerGroup, str, int, WriterGroup]]:
    """(group, region, pairs, writers) in layout order (``peer_layout``). A
    region a deployment has no writer for takes no pairs: DP attention's
    alone under TP, the TP-only ones (an index split's, an Engram layer's,
    a sharded or token-parallel step's) under DP attention."""
    tokens, a, m = pk.tokens, pk.attn, pk.moe
    dpa = pk.dp_attention
    row = tokens * HIDDEN // 2
    slices = HIDDEN // SLICE_COLS
    split = ip.split_tp(a.tp)
    race = pk.has_race_head and not dpa
    G, W = PeerGroup, WriterGroup

    def only(served: bool, pairs: int) -> int:
        return pairs if served else 0

    return [
        # the step's epoch word, written by the step begin into this rank's
        # buffer (``step_epoch``), first: at offset 0 at every width
        (G.STEP, "epoch", 1, W.SELF),
        # the attention partials, [source] of ``attn_sources`` (a TP rank's
        # parts each); put by the TP ranks, a rank's parts all from this GPU
        (G.STEP, "attn", a.attn_sources * row, W.ATTN),
        (G.STEP, "irdy", tokens, W.ATTN),
        (G.STEP, "icrdy", tokens, W.ATTN),
        # a split row's answers in its ``plain_layout`` IXSEL, [token]
        # [source rank] (``index_score.stage_imerge``)
        (G.STEP, "ixrdy", only(split, tokens * a.tp), W.ATTN),
        # the draft head's (key, id) bests (``draft_head``): its tasks' on
        # this rank [row][task], every rank's [source rank][row]
        (G.STEP, "mtop", tokens * BLOCKS * 2, W.SELF),
        (G.STEP, "mrank", a.tp * tokens * 2, W.ATTN),
        # the draft head's rows of x landed (``draft_head.tail_row``), a flag
        # a row
        (G.STEP, "hxr", tokens, W.SELF),
        # an Engram layer's (``engram``): its projection CTAs done, a flag a
        # CTA; every rank's gate sums, [row][stream][source rank][3]
        (G.STEP, "epf", only(not dpa, BLOCKS), W.SELF),
        (G.STEP, "eng", only(not dpa, tokens * HC * a.tp * 3), W.ATTN),
        # the draft's context projection (``draft_ctx``): every group rank's
        # columns of a row, bf16 pairs [row][hidden / 2]
        (G.STEP, "cx", row, W.ATTN),
        (G.MOE, "ffn", m.ranks * row, W.MOE),
        (G.MOE, "xg", row, W.MOE),
        (G.MOE, "x8r", only(dpa, tokens), W.MOE),
        (G.MOE, "rt", ROUTE_COPIES * tokens * 2 * TOPK, W.MOE),
        # a sharded seam (``attn_pre.shard_seam``): every rank's slices' LIN
        # and its sums of squares, gathered; the mixes' gate block sums, seam
        # A's and seam F's apart
        (G.SHARD, "ling", only(not dpa, row), W.ATTN),
        (G.SHARD, "lssqg", only(not dpa, tokens * slices), W.ATTN),
        (G.SHARD, "pmixg", only(not dpa, slices * tokens * SLICE_PART), W.ATTN),
        (G.SHARD, "pmixgf", only(not dpa, slices * tokens * SLICE_PART), W.ATTN),
        # an ordinary layer's seam A (``AttnPreBuild.slice_x8``): every rank's
        # slices' MXFP8 words of x (bf16(x w), no rstd), each word's tag
        # carrying its 32 columns' E8M0 code (``Mailbox.put_coded``)
        (G.SHARD, "x8g", only(not dpa, tokens * HIDDEN // 4), W.ATTN),
        # a sharded residual's columns gathered (``col_gather``; the draft
        # head's collapsed rows in plane 0, ``draft_head.gathered_row``, put
        # by the head or the last stage's K2, ``LayerPostBuild.collapse_out``):
        # [row][plane][hidden / 2]
        (G.SHARD, "cg", only(not dpa, tokens * CG_PLANES * HIDDEN // 2), W.ATTN),
        # the DSpark taps of a sharded step, each rank's columns pushed by its
        # tap layer's seam (``attn_pre.slice_input`` / ``slice_direct_pair``):
        # [plane][row][hidden / 2] (``tapg_pair``)
        (G.SHARD, "tapg", only(not dpa, TAP_PLANES * row), W.ATTN),
        (G.TOK_PAR, "qg", only(not dpa, tokens * Q_RANK // 4), W.ATTN),
        (G.TOK_PAR, "qgs", only(not dpa, tokens * Q_RANK // 32), W.ATTN),
        (G.TOK_PAR, "kg", only(not dpa, tokens * KV_DIM // 2), W.ATTN),
        (G.TOK_PAR, "nbg", only(not dpa, row), W.ATTN),
        (G.TOK_PAR, "iwg", only(not dpa, tokens * ip.HEADS), W.ATTN),
        # a race build's records past their (key, id) pair in MTOP / MRANK
        # (``RACE_REST_PAIRS_PER_RECORD`` pairs a slot, the same [row][task] /
        # [source rank][row]): only a race plan's (``PeerKey.has_race_head``),
        # never under DP attention (X8D, plain words, lies past them), past
        # every other tagged region, so no other launch's offsets move
        (
            G.RACE,
            "mtopr",
            only(race, tokens * BLOCKS * RACE_REST_PAIRS_PER_RECORD),
            W.SELF,
        ),
        (
            G.RACE,
            "mrankr",
            only(race, a.tp * tokens * RACE_REST_PAIRS_PER_RECORD),
            W.ATTN,
        ),
        # DP attention (``moe.x8_dispatch``): every rank's MoE rows as MXFP8,
        # put by their owner as plain words (X8_WORDS, then the codes), two
        # copies by the layer's parity, each read past its row's X8R flag
        (G.PLAIN, "x8d", only(dpa, 2 * x8_copy_bytes(tokens) // 8), W.MOE),
    ]


def peer_layout(pk: PeerKey) -> PeerLayout:
    """Region -> (byte offset, bytes) for a step of ``pk``, 8 B a (word, tag)
    pair, by ``PeerGroup``; each region's scope by its writers'
    (``WriterGroup``). ATTN and FFN: the attention and FFN partials,
    [source][token][hidden / 2] (``Dims.attn_sources``, ``Dims.ranks``).
    IRDY / ICRDY: a row's selection / candidate blocks are in
    every rank's ``plain_layout`` (put by its owner's K2a); IXRDY: a split
    row's answers from each source rank are in its IXSEL. MTOP / MRANK: the
    draft head's task and rank bests of a block position (a race build's
    records' rest in MTOPR / MRANKR), HXR its rows of x landed
    (``draft_head``). EPF / ENG: an Engram layer's projection flags and
    gate sums (``engram``). CX: the draft's context projection's columns
    gathered (``draft_ctx``). XG: the normed rows (K2's MoE input). X8D /
    X8R: under DP attention every rank's MoE rows as MXFP8 plain words, two
    copies by the layer's parity, and a row's flag (``moe.x8_dispatch``). RT:
    under DP attention or token parallel every rank's routes
    (``moe.stage_route``'s copies, each rank its own rows'). LING / LSSQG /
    PMIXG / PMIXGF: a sharded
    seam's gathered LIN and sums of squares and its mixes' gate block sums,
    seam A's and seam F's (``attn_pre.shard_seam``); X8G: an ordinary layer's
    seam A's x for wqkv_a as MXFP8 words, each tagged with its code
    (``AttnPreBuild.slice_x8``). CG: a sharded residual's
    columns gathered (``col_gather``). TAPG: a sharded step's DSpark taps,
    every rank's columns, put by the tap layers' seams (``tapg_pair``). Then
    a token-parallel step's gathers, [token][..] each: QG / QGS the q latent's MXFP8 words / codes and KG the
    window row (K1); NBG the normed rows (the compressor's) and IWG the head
    weights (an indexer layer's K1)."""
    groups = {group: pk.ranks(group) for group in WriterGroup}
    return PeerLayout(
        ((name, pairs, writers) for _, name, pairs, writers in _regions(pk)),
        groups,
    )


def peer_extent(pk: PeerKey, groups: set[PeerGroup]) -> int:
    """The bytes from the buffer's start through the last region of
    ``groups`` (``PeerGroup``: STEP always; PLAIN never), in whole
    ``ZERO_ALIGN`` units: what a step that lands pairs in those groups alone
    zeroes."""
    assert PeerGroup.PLAIN not in groups, "plain words are never zeroed"
    last = max(g.value for g in (PeerGroup.STEP, *groups))
    return peer_layout(pk).extent(
        (name for group, name, _, _ in _regions(pk) if group.value <= last),
        ZERO_ALIGN,
    )


PEER_REGIONS = tuple(peer_layout(PeerKey.of(1, 1)))
# the epoch word's byte offset in a rank's buffer (``StepMailboxes``'
# ``begin_step``'s ``epoch``), at every deployment's layout
EPOCH_AT = peer_layout(PeerKey.of(1, 1)).offset("epoch")
assert EPOCH_AT == 0


def step_epoch(sym):
    """The step's epoch (traced Int32, wave-uniform: its tags in SGPRs), as
    the step begin wrote it into this rank's buffer ``sym``: every V4.1
    mailbox's tag carries it (``Mailbox``'s ``epoch``). Read once a launch,
    every mailbox of the launch handed the one value."""
    return uniform(ld_i32(sym + EPOCH_AT, 0))


# the launches' mailbox tags (a ``Mailbox``'s tag argument, its static tag one
# past it): a layer's K1 (and its Engram gate) its layer id, its K2a and K2b
# past every layer's K1 and K2a; the draft head's past every layer's K1 / K2a
# / K2b, also its rows' columns a ``collapse_out`` K2 pushes into CG; the
# column gathers' (``col_gather``) its step's call past the head's; the draft
# context write's (``draft_ctx``); TAPG's pairs, every tap layer's (each its
# own plane). A tag tells apart the hand-offs of one region only
# (``region_tags``)
POST_TAG0 = 64
MOE_TAG0 = 128
HEAD_TAG = 192
GATHER_TAG = 200
CTX_TAG = 240
TAP_TAG = 250


def region_tags(layers: int, gather_calls: int) -> dict:
    """Each region's tags (the launches handing off through it -> their tag
    arguments) in a step of ``layers`` layer ids and ``gather_calls`` column
    gather calls: the layers' launches' regions (scratch and step regions),
    CG (the gathers and the draft head's columns), CX, TAPG."""
    return {
        "layers": {
            "k1": range(layers),
            "k2a": range(POST_TAG0, POST_TAG0 + layers),
            "k2b": range(MOE_TAG0, MOE_TAG0 + layers),
            "head": range(HEAD_TAG, HEAD_TAG + 1),
        },
        "cg": {
            "head": range(HEAD_TAG, HEAD_TAG + 1),
            "gather": range(GATHER_TAG, GATHER_TAG + gather_calls),
        },
        "cx": {"ctx": range(CTX_TAG - 1, CTX_TAG)},
        "tapg": {"taps": range(TAP_TAG - 1, TAP_TAG)},
    }


def tag_space_refusal(layers: int, gather_calls: int) -> str | None:
    """Why a step of ``layers`` layer ids and ``gather_calls`` column gathers
    does not fit the static tags, None where it does: every region's tags
    (``region_tags``) within ``STATIC_TAG_BITS`` (past them the step's
    epoch), apart within the region. The epoch-tagged launches' tags are
    traced, past the ``Mailbox``'s own check."""
    top = (1 << STATIC_TAG_BITS) - 1
    for region, launches in region_tags(layers, gather_calls).items():
        spans = sorted(launches.items(), key=lambda kv: kv[1].start)
        for name, tags in spans:
            if tags.start < 0 or tags.stop > top:
                return f"{region}: {name}'s tags {tags} past {STATIC_TAG_BITS} bits"
        for (a, ta), (b, tb) in itertools.pairwise(spans):
            if ta.stop > tb.start:
                return f"{region}: {a}'s tags meet {b}'s"
    return None


def peer_bytes(pk: PeerKey) -> int:
    """The buffer's bytes: past its last region, in whole ``ZERO_ALIGN``
    units (the step begin zeroes it in those)."""
    end = max(off + n for off, n in peer_layout(pk).values())
    return -(-end // ZERO_ALIGN) * ZERO_ALIGN


def plain_layout(tokens: int, selecting: int, tp: int) -> dict[str, tuple[int, int]]:
    """Region -> (byte offset, bytes) in the peer buffer's never-zeroed part
    (``PeerBuffer.plain``), int32 words: IROW the ``selecting`` layers' pool
    rows, [layer][token][TOPK], and ICAND the candidate blocks, [token]
    [TOPK_BLOCKS]. Each row's are written whole by the K2a that selects it
    (``index_score._st_out``), before the step reads them. IXSEL: a split
    row's (value bits, column) answers, [token][source rank][TOPK][2]
    (``index_score._put_place``), read past their IXRDY flags."""
    out, off = {}, 0
    for name, words in (
        ("irow", selecting * tokens * ip.TOPK),
        ("icand", tokens * ip.TOPK_BLOCKS),
        ("ixsel", tokens * tp * ip.TOPK * 2),
    ):
        out[name] = (off, words * 4)
        off += words * 4
    return out
