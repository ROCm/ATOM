# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A ratio build's hand-offs (``ratio``): where each lies in a launch's
buffers (``ratio_plan``'s module doc), this rank's or a peer's, the
launch's copy of one kept in two; how a stage announces its plain stores to
every rank and awaits a flag a lane; and a token's logits read off the rank
whose vocab shard holds them (``PeerTokenLogits``).

Every rank's peer buffer base is a scalar load of the ``peers`` table made
where a stage reads it (``rank_bases``): a rank's base is then a select over
them (``rank_base``), in SGPRs for a uniform rank, in VGPRs for a lane's. A
pending token's count (``ratio_pending_floor``), which holds them across its
counts, takes them in one lane table instead (``ranks.scalar_peer_bases``),
resolving destinations before narrowing exec for a store or flag.
"""

from typing import NamedTuple

import flydsl.expr as fx
from flydsl.expr import const_expr
from flydsl.expr.typing import Float32, Int32, Int64

from atom.model_ops.spec_sampling.verify.logits import (
    TileRead,
    logit_type,
    shard_resource,
    tile_vocab_shard_and_offset,
)
from atom.model_ops.spec_sampling.verify.renorm.top_k_top_p_renorm_from_tile_stats import (
    RenormAccess,
)
from atom.mono.device.hand_off import (
    ACROSS_RANKS,
    WITHIN_LAUNCH,
    load_hand_off,
)
from atom.mono.device.ops import rsrc, traced
from atom.mono.device.sync import preg, publish_all, shift
from atom.mono.lm_head.ratio_plan import PUSHED_FLAGS
from atom.mono.plan.layout import PeerLayout

#: How a ratio launch's renorm and a pending token's finish reach their
#: hand-offs (`renorm.RenormAccess`): the tile statistics and window counts
#: every rank pushes; the outputs and a pending token's record, its own
#: CTAs'; a pending token's floor counts, every rank's fine counts beside its
#: own floor bin.
HEAD_LAUNCH = RenormAccess(ACROSS_RANKS, WITHIN_LAUNCH, WITHIN_LAUNCH, ACROSS_RANKS)


class Buffers(NamedTuple):
    """A ratio launch's hand-off buffers (``ratio_launch.build``'s)."""

    #: This rank's peer buffer (the kernel's parameter).
    sym: object
    #: Its flags' layout (``common.peer_layout``).
    layout: PeerLayout
    #: Its plain part's first byte (``PeerBuffer.plain``).
    plain_start: int
    #: The plain regions from it (``ratio_plan.plain_layout``).
    plain: dict
    #: The launch's copy of a region kept in two: its tag's parity.
    parity: object


def plain_offset(buffers: Buffers, region: str):
    """Bytes from a rank's peer buffer to the launch's copy of plain region
    ``region``."""
    offset, nbytes = buffers.plain[region]
    copy = Int64(buffers.parity * Int32(nbytes // 2))
    return Int64(buffers.plain_start + offset) + copy


def plain_copy(buffers: Buffers, region: str, base):
    """The launch's copy of plain region ``region`` in the peer buffer at
    ``base`` (a rank's)."""
    return base + plain_offset(buffers, region)


class PlainCopy(NamedTuple):
    """A rank's copies of the plain regions stage B pushes into (a
    ``TileStats`` of `softmax_tile_stats_from_logits.TileStatsOut`): each
    region's address made where a store takes it, so a stage pushing into
    every rank holds their bases alone."""

    buffers: Buffers
    base: object

    @property
    def tile_max(self):
        return plain_copy(self.buffers, "tile_max", self.base)

    @property
    def tile_argmax(self):
        return plain_copy(self.buffers, "tile_argmax", self.base)

    @property
    def tile_exp_sum(self):
        return plain_copy(self.buffers, "tile_exp_sum", self.base)

    @property
    def counts(self):
        return plain_copy(self.buffers, "counts", self.base)


def flag(buffers: Buffers, region: str, base):
    """Flag region ``region`` of the peer buffer at ``base``: the launch's
    copy of one every rank pushes into (``ratio_plan.PUSHED_FLAGS``), else
    its one."""
    a = preg(base, buffers.layout, region)
    if region not in PUSHED_FLAGS:
        return a
    return shift(a, Int64(buffers.parity * Int32(buffers.layout.bytes(region) // 2)))


def rank_base(bases: tuple, rank):
    """Rank ``rank``'s peer buffer base (``rank_bases``): a select over them,
    a uniform rank's in SGPRs, a lane's in VGPRs."""
    if isinstance(rank, int):
        return bases[rank]
    base = bases[0]
    for r in range(1, len(bases)):
        base = (rank == r).select(bases[r], base)
    return base


def put_to_ranks(put, buffers: Buffers, bases, region: str, index):
    """Every rank's flag ``index`` of ``region`` := 1, ``put`` the launch's
    mailbox's (bound outside a traced branch), ``bases`` every rank's peer
    buffer base already resolved to a scalar before entering the branch."""
    for base in bases:
        put(flag(buffers, region, base), index, 1)


@traced
def publish_to_ranks(put, buffers: Buffers, bases, region: str, index, leader=None):
    """This CTA's stores made readable by every rank, then (the threads
    ``leader`` holds for, thread 0 where None) every rank's flag ``index``
    of ``region`` := 1: `sync.publish` to every rank."""
    if const_expr(leader is None):
        leader = fx.thread_idx.x == 0
    publish_all(put, [flag(buffers, region, base) for base in bases], index, 1, leader)


def await_flags(mailbox, a, index, live):
    """The wave's lanes' flags awaited as one: a lane's ``index`` of region
    ``a`` where ``live`` (``Mailbox.each_lane_poll``). A function, not a
    method: the stages call it inside a traced branch."""
    load_all, pending = mailbox.each_lane_poll(a, index, live)
    mailbox.spin(a, index, load_all, pending)


class PeerTokenLogits(NamedTuple):
    """Sharded target logits shared by the chain, hand-off and renorm."""

    #: Bytes from a rank's peer buffer to the token's row of the launch's
    #: LG copy (``token_logits_base`` of its offset, ``plain_offset``).
    row: object
    #: Every rank's peer buffer base (``rank_bases``).
    bases: tuple

    def tile_read(self, tile, geometry, vocab_size, fmt):
        """``TileRead`` of ``tile`` (uniform), off its shard's rank."""
        shard, local, first = tile_vocab_shard_and_offset(tile, geometry)
        base = rank_base(self.bases, shard) + self.row
        size = geometry.vocab_shard_size
        resource = shard_resource(base, size, fmt)
        return TileRead(resource, local, size, first, ACROSS_RANKS)

    def uniform_logit_where(self, token_id, is_read, geometry, fmt):
        """A uniform ``token_id``'s logit off its shard's rank where
        ``is_read`` (uniform), elsewhere 0 with no access: through a resource
        of no extent where not read."""
        size = geometry.vocab_shard_size
        shard = token_id // size
        local = token_id - shard * size
        base = rank_base(self.bases, shard) + self.row + Int64(local) * fmt.bytes
        logits = rsrc(base, is_read.select(Int64(fmt.bytes), Int64(0)))
        return Float32(
            load_hand_off(ACROSS_RANKS, logits, Int32(0), 1, dtype=logit_type(fmt))
        )


class SlotTokenLogits(NamedTuple):
    """Renorm reads the target tiles and the q candidates handed to this rank."""

    target: PeerTokenLogits
    q_logits: object
    q_places: object

    def tile_read(self, tile, geometry, vocab_size, fmt):
        return self.target.tile_read(tile, geometry, vocab_size, fmt)

    def uniform_logit_where(self, token_id, is_read, geometry, fmt):
        return self.target.uniform_logit_where(token_id, is_read, geometry, fmt)

    def q_candidate_logit_where(self, entry, token_id, in_count, geometry, fmt):
        """Inactive lanes read the first entry and contribute zero."""
        place = in_count.select(fx.ptr_load(self.q_places + entry), Int32(0))
        word = load_hand_off(ACROSS_RANKS, rsrc(self.q_logits), place, 1)
        return in_count.select(Int32(word).bitcast(Float32), Float32(0.0))
