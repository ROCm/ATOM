# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The verify of a race draft (`draft.race_sample`): its q dense.

`ratio_verify` runs as for any draft, on the race draft's one-entry store
rows: its statistics and renorm leave each slot's p_f parameters (row max,
1 / Z_f, floor key, argmax; pending floors finished by the chain launch) and
p_f(x), q(x) at the draft. Its chain's decisions read q at the stored entry
alone, so they are replaced here, every rank alike, for each sampled request:

1. `_race_pass` -- one program a (slot, block of this rank's vocab shard):
   slot i of request b (``i < S`` a draft position, ``i == S`` the bonus)
   with ``w_i`` the block rule's weight after i drafts (1 by the token rule),
   ``r(y) = relu(w_i p_f^i(y) - q_i(y))`` (q from the stored ``s`` and lse,
   0 at the bonus), its partial ``sum r`` and the race of ``log r(y) - log
   E_y`` (and of ``log p_f^i(y) - log E_y``, the fallback where r has no
   mass), each block's best folded by ``atomic_max``.
2. The slots' records cross the TP ranks: the last program of each slot
   pushes its record into every rank's peer buffer (`RaceVerifyWork.open_peers`;
   64-bit words, each carrying the verify's tag in its high half, so a word
   is its own flag; alternate verifies use alternate halves), and
   `_race_decide` pulls them (one rank: no exchange; without a peer buffer
   the caller's all-gather).
3. `_race_decide` -- one program a request: ``R_i`` summed over the ranks in
   rank order, the accept coins, the stop ``tau`` (token rule: the first
   rejection; block rule: ``max{j + 1 : u_j <= h_j}``, ``h_j = R_{j+1} /
   (R_{j+1} + 1 - w_{j+1})``, ``h = w`` at the last draft; forced acceptance:
   the first coin not under its position's rate), the token at ``tau`` the
   winning race id, and the request's output row and outcome rewritten.

Greedy requests, and requests the top-n draft drafted (a draft block past
`race_max_rows`: ``RaceStore.raced`` unset at their first q row), keep the
chain's verdict: exact match, and the ratio verify of a top-n q. The choice
is a request's, never the verify batch's: one verify can hold requests
drafted by blocks of either kind. Coins and races are
Philox words keyed by the step, the request's noise stream, the slot and
(races) the global id, so every rank decides alike.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from atom.model_ops.packed_argmax import EMPTY, EMPTY_K, pack_max_id
from atom.model_ops.spec_sampling.draft.race_sample import _exp1
from atom.model_ops.spec_sampling.verify.logits import PeerShardLogits
from atom.sampling_params import SAMPLER_EPS

BLOCK = 1024
_EPS = tl.constexpr(SAMPLER_EPS)
#: Philox purposes in the offset's top bits.
_ACCEPT = tl.constexpr(3 << 60)
_RESIDUAL = tl.constexpr(4 << 60)
#: a slot's record: R partial, best (lo, hi), fallback best (lo, hi), pad
REC = 6
_REC = tl.constexpr(REC)
_LOG2E = tl.constexpr(1.4426950408889634)
MAX_RANKS = 8
#: A request's slots (drafts + bonus) in its Philox counters: stream * SLOTS +
#: slot, so two requests' slots never share a counter.
SLOTS = 64
_SLOTS = tl.constexpr(SLOTS)


class _Address:
    """A device address as a Triton pointer argument."""

    def __init__(self, address: int):
        self.address = address
        self.dtype = torch.int64

    def data_ptr(self) -> int:
        return self.address


class RacePeers(NamedTuple):
    """The ranks' peer buffers: this rank's words (``local``), every rank's
    address (rank order, padded to `MAX_RANKS`), this rank's index, and the
    owner keeping the mappings."""

    local: torch.Tensor
    addresses: tuple
    rank: int
    owner: object


class RaceVerifyWork:
    """Per-rank buffers of the race verify, for ``max_slots`` slots."""

    def __init__(self, max_slots: int, num_spec_steps: int, device):
        self.records = torch.zeros((max_slots, REC), dtype=torch.float32, device=device)
        self.best = torch.full((max_slots, 2), EMPTY, dtype=torch.int64, device=device)
        self.mass = torch.zeros((max_slots,), dtype=torch.float32, device=device)
        self.counters = torch.zeros((max_slots,), dtype=torch.int32, device=device)
        self.rates = torch.ones(
            (max(num_spec_steps, 1),), dtype=torch.float32, device=device
        )
        self.rates_of = None  # the synthetic rates ``rates`` holds
        # every rank's records of a peer exchange, laid as a gather's
        self.gathered = None
        self.peers = None
        self.verifies = 0

    def open_peers(self, group, tp_rank: int, tp_size: int) -> None:
        """A peer buffer ``[2, max_slots, W, REC]`` int64 over ``group`` (its CPU
        group): the records cross ranks inside the kernels. Collective."""
        from atom.model_ops.spec_sampling.draft.sample_peer_buffer import (
            open_sample_peers,
        )

        assert 1 < tp_size <= MAX_RANKS and tp_size & (tp_size - 1) == 0
        max_slots = self.records.shape[0]
        owner = type("RaceVerifyPeerOwner", (), {})()
        peers = open_sample_peers(
            owner,
            2 * max_slots * tp_size * REC * 8,
            group,
            tp_rank,
            tp_size,
            self.records.device,
        )
        addresses = [int(a) for a in peers.peer_bases.tolist()]
        addresses += [addresses[0]] * (MAX_RANKS - tp_size)
        self.peers = RacePeers(
            peers.bytes.view(torch.int64),
            tuple(_Address(a) for a in addresses),
            tp_rank,
            owner,
        )
        self.gathered = torch.zeros(
            (tp_size * max_slots, REC), dtype=torch.float32, device=self.records.device
        )


@triton.jit
def _weight(px_ptr, qx_ptr, slot0, i, BLOCK_RULE: tl.constexpr):
    """The block rule's weight after ``i`` drafts (1 by the token rule)."""
    w = 1.0
    if BLOCK_RULE:
        for j in range(i):
            px = tl.load(px_ptr + slot0 + j)
            qx = tl.load(qx_ptr + slot0 + j)
            w = tl.where(qx > 0.0, tl.minimum(w * px / qx, 1.0), 0.0)
    return w


@triton.jit
def _raced(temps_ptr, q_row_base_ptr, raced_ptr, b):
    """Whether request ``b`` is re-decided here: sampled, its drafts raced."""
    temp = tl.load(temps_ptr + b)
    base = tl.load(q_row_base_ptr + b)
    flag = tl.load(raced_ptr + tl.maximum(base, 0))
    return (temp > _EPS) & (base >= 0) & (flag != 0)


@triton.jit
def _fold_best(kk, gid, dst):
    """The block's best (key, lowest id) of ``kk`` into ``dst``."""
    kmax = tl.max(kk, axis=0)
    hit = (kk == kmax) & (kk > float("-inf"))
    kid = tl.min(tl.where(hit, gid, 2147483647), axis=0)
    if kid != 2147483647:
        tl.atomic_max(dst, pack_max_id(kmax, kid), sem="relaxed")


# The step and the tag change every verify: specializing on them (a value of
# 1, a multiple of 16) would compile again mid-serving while the peers spin.
@triton.jit(do_not_specialize=["step", "tag"])
def _race_pass(
    logits_ptr,
    target_ptr,
    bonus_ptr,
    row_stride,
    s_ptr,
    lse_ptr,
    raced_ptr,
    q_row_base_ptr,
    temps_ptr,
    stream_ptr,
    row_max_ptr,
    inv_z_ptr,
    floor_ptr,
    px_ptr,
    qx_ptr,
    best_ptr,
    mass_ptr,
    counter_ptr,
    rec_ptr,
    p0,
    p1,
    p2,
    p3,
    p4,
    p5,
    p6,
    p7,
    step,
    vocab_shard,
    vocab_size,
    vocab_offset,
    num_steps,
    n_blocks,
    tag,
    me,
    max_slots,
    BLOCK_RULE: tl.constexpr,
    KEY32: tl.constexpr,
    BLOCK: tl.constexpr,
    W: tl.constexpr,
    PEER: tl.constexpr,
):
    slot = tl.program_id(0)
    blk = tl.program_id(1)
    spr = num_steps + 1
    b = slot // spr
    i = slot % spr
    temp = tl.load(temps_ptr + b)
    if _raced(temps_ptr, q_row_base_ptr, raced_ptr, b):
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        vmask = offs < vocab_shard
        # the slot's token row: a draft's target row, or the bonus row
        if i < num_steps:
            row = tl.load(target_ptr + b * num_steps + i)
        else:
            row = tl.load(bonus_ptr + b)
        tok = row.to(tl.int64) * row_stride
        raw = tl.load(logits_ptr + tok + offs, mask=vmask, other=0.0)
        lf = raw.to(tl.float32)
        if KEY32:
            bits = lf.to(tl.int32, bitcast=True)
            mag = bits & 0x7FFFFFFF
            key = tl.where(bits < 0, -mag, mag)
        else:
            bits = raw.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
            mag = bits & 0x7FFF
            key = tl.where((bits & 0x8000) != 0, 0x8000 - mag, 0x8000 + mag)
        scale = _LOG2E / temp
        m = tl.load(row_max_ptr + slot)
        inv_z = tl.load(inv_z_ptr + slot)
        floor = tl.load(floor_ptr + slot)
        p = tl.where(vmask & (key >= floor), tl.exp2((lf - m) * scale) * inv_z, 0.0)
        q = tl.zeros_like(p)
        base = tl.load(q_row_base_ptr + b)
        if (i < num_steps) & (base >= 0):
            q_row = (base + i).to(tl.int64)
            s = tl.load(
                s_ptr + q_row * vocab_shard + offs, mask=vmask, other=float("-inf")
            )
            q = tl.exp(s - tl.load(lse_ptr + q_row))
        w = _weight(px_ptr, qx_ptr, b * spr, i, BLOCK_RULE)
        r = tl.maximum(w * p - q, 0.0)
        r = tl.where(vmask, r, 0.0)
        tl.atomic_add(mass_ptr + slot, tl.sum(r, axis=0), sem="relaxed")
        stream = tl.load(stream_ptr + b)
        gid = vocab_offset + offs
        off = ((stream * _SLOTS + i) * vocab_size + gid.to(tl.int64)) | _RESIDUAL
        lg = -tl.log(_exp1(tl.randint(step, off)))
        k1 = tl.where(r > 0.0, tl.log(r) + lg, float("-inf"))
        k2 = tl.where(p > 0.0, tl.log(p) + lg, float("-inf"))
        _fold_best(k1, gid, best_ptr + slot * 2)
        _fold_best(k2, gid, best_ptr + slot * 2 + 1)
        # The slot's last block writes its record and resets its words. A
        # request not raced writes none: every rank skips it alike, and its
        # `_race_decide` pulls nothing.
        arrived = tl.atomic_add(counter_ptr + slot, 1, sem="acq_rel", scope="gpu")
        if arrived == n_blocks - 1:
            b1 = tl.atomic_xchg(
                best_ptr + slot * 2, EMPTY_K, sem="acquire", scope="gpu"
            )
            b2 = tl.atomic_xchg(
                best_ptr + slot * 2 + 1, EMPTY_K, sem="acquire", scope="gpu"
            )
            ms = tl.atomic_xchg(mass_ptr + slot, 0.0, sem="acquire", scope="gpu")
            if PEER:
                # alternate verifies (tags) write alternate halves of the buffer
                pslot = slot + (tag & 1) * max_slots
                r0 = ms.to(tl.int32, bitcast=True)
                r1 = (b1 & 0xFFFFFFFF).to(tl.int32)
                r2 = (b1 >> 32).to(tl.int32)
                r3 = (b2 & 0xFFFFFFFF).to(tl.int32)
                r4 = (b2 >> 32).to(tl.int32)
                _push_slot(p0, tag, pslot, me, r0, r1, r2, r3, r4, W)
                if W > 1:
                    _push_slot(p1, tag, pslot, me, r0, r1, r2, r3, r4, W)
                if W > 2:
                    _push_slot(p2, tag, pslot, me, r0, r1, r2, r3, r4, W)
                    _push_slot(p3, tag, pslot, me, r0, r1, r2, r3, r4, W)
                if W > 4:
                    _push_slot(p4, tag, pslot, me, r0, r1, r2, r3, r4, W)
                    _push_slot(p5, tag, pslot, me, r0, r1, r2, r3, r4, W)
                    _push_slot(p6, tag, pslot, me, r0, r1, r2, r3, r4, W)
                    _push_slot(p7, tag, pslot, me, r0, r1, r2, r3, r4, W)
            rec = rec_ptr + slot * _REC
            tl.store(rec, ms)
            tl.store(
                rec + 1, (b1 & 0xFFFFFFFF).to(tl.int32).to(tl.float32, bitcast=True)
            )
            tl.store(rec + 2, (b1 >> 32).to(tl.int32).to(tl.float32, bitcast=True))
            tl.store(
                rec + 3, (b2 & 0xFFFFFFFF).to(tl.int32).to(tl.float32, bitcast=True)
            )
            tl.store(rec + 4, (b2 >> 32).to(tl.int32).to(tl.float32, bitcast=True))
            tl.store(counter_ptr + slot, 0)


@triton.jit
def _push_slot(dst, tag, slot, me, w0, w1, w2, w3, w4, W: tl.constexpr):
    """A slot's record words into one rank's buffer ``[slots, W, REC]``,
    each word tagged in its high half."""
    p = dst + (slot * W + me) * _REC
    hi = tag.to(tl.int64) << 32
    tl.atomic_xchg(p, hi | (w0.to(tl.int64) & 0xFFFFFFFF), sem="relaxed", scope="sys")
    tl.atomic_xchg(
        p + 1, hi | (w1.to(tl.int64) & 0xFFFFFFFF), sem="relaxed", scope="sys"
    )
    tl.atomic_xchg(
        p + 2, hi | (w2.to(tl.int64) & 0xFFFFFFFF), sem="relaxed", scope="sys"
    )
    tl.atomic_xchg(
        p + 3, hi | (w3.to(tl.int64) & 0xFFFFFFFF), sem="relaxed", scope="sys"
    )
    tl.atomic_xchg(
        p + 4, hi | (w4.to(tl.int64) & 0xFFFFFFFF), sem="relaxed", scope="sys"
    )


@triton.jit
def _pull_request(
    buf_ptr,
    g_ptr,
    tag,
    slot0,
    pslot0,
    spr,
    num_slots,
    W: tl.constexpr,
    SPR: tl.constexpr,
):
    """The W ranks' records of a request's slots from this rank's buffer,
    spinning until each word carries ``tag``, laid into ``g_ptr`` as a
    gather would (``[W * num_slots, REC]`` fp32)."""
    offs_w = tl.arange(0, W)
    offs_s = tl.arange(0, SPR)
    m = (offs_s[None, :] < spr) & (offs_w[:, None] < W)
    src = buf_ptr + ((pslot0 + offs_s[None, :]) * W + offs_w[:, None]) * _REC
    dst = g_ptr + (offs_w[:, None] * num_slots + slot0 + offs_s[None, :]) * _REC
    zero = tl.zeros([W, SPR], tl.int64)
    want = tag.to(tl.int64)
    for word in tl.static_range(5):
        v = tl.atomic_add(src + word, zero, mask=m, sem="relaxed", scope="sys")
        pending = tl.sum((((v >> 32) != want) & m).to(tl.int32))
        while pending > 0:
            v = tl.atomic_add(src + word, zero, mask=m, sem="relaxed", scope="sys")
            pending = tl.sum((((v >> 32) != want) & m).to(tl.int32))
        tl.store(
            dst + word,
            (v & 0xFFFFFFFF).to(tl.int32).to(tl.float32, bitcast=True),
            mask=m,
        )
    tl.debug_barrier()


@triton.jit
def _best_over_ranks(g_ptr, slot, num_slots, word, W: tl.constexpr):
    best = EMPTY_K
    for j in tl.static_range(W):
        r = g_ptr + (j * num_slots + slot) * _REC
        lo = tl.load(r + word).to(tl.int32, bitcast=True)
        hi = tl.load(r + word + 1).to(tl.int32, bitcast=True)
        v = (hi.to(tl.int64) << 32) | (lo.to(tl.int64) & 0xFFFFFFFF)
        best = tl.maximum(best, v)
    idx = (0xFFFFFFFF - (best & 0xFFFFFFFF)).to(tl.int32)
    return tl.where(best == EMPTY_K, -1, idx)


@triton.jit
def _mass_over_ranks(g_ptr, slot, num_slots, W: tl.constexpr):
    total = 0.0
    for j in tl.static_range(W):
        total += tl.load(g_ptr + (j * num_slots + slot) * _REC)
    return total


@triton.jit(do_not_specialize=["step", "batch_size", "tag"])
def _race_decide(
    g_ptr,
    out_ptr,
    stride_out,
    outcome_ptr,
    temps_ptr,
    q_row_base_ptr,
    raced_ptr,
    stream_ptr,
    px_ptr,
    qx_ptr,
    inv_z_ptr,
    argmax_ptr,
    draft_ptr,
    rates_ptr,
    buf_ptr,
    step,
    batch_size,
    num_steps,
    tag,
    max_slots,
    W: tl.constexpr,
    BLOCK_RULE: tl.constexpr,
    FORCED: tl.constexpr,
    SP: tl.constexpr,
    PEER: tl.constexpr,
    SPR: tl.constexpr,
):
    b = tl.program_id(0)
    if _raced(temps_ptr, q_row_base_ptr, raced_ptr, b):
        spr = num_steps + 1
        num_slots = batch_size * spr
        slot0 = b * spr
        if PEER:
            pslot0 = slot0 + (tag & 1) * max_slots
            _pull_request(buf_ptr, g_ptr, tag, slot0, pslot0, spr, num_slots, W, SPR)
        stream = tl.load(stream_ptr + b)
        offs = tl.arange(0, SP)
        coins = tl.rand(step, ((stream * _SLOTS + offs.to(tl.int64)) | _ACCEPT))
        tau = 0
        w = 1.0
        stopped = 0
        for j in range(num_steps):
            u = tl.sum(tl.where(offs == j, coins, 0.0), axis=0)
            px = tl.load(px_ptr + slot0 + j)
            qx = tl.load(qx_ptr + slot0 + j)
            w_next = tl.where(qx > 0.0, tl.minimum(w * px / qx, 1.0), 0.0)
            if FORCED:
                keep = u < tl.load(rates_ptr + j)
                if (stopped == 0) & keep:
                    tau = j + 1
                stopped = stopped | (1 - keep.to(tl.int32))
            elif BLOCK_RULE:
                if j + 1 < num_steps:
                    mass = _mass_over_ranks(g_ptr, slot0 + j + 1, num_slots, W)
                    denom = mass + 1.0 - w_next
                    h = tl.where(denom > 0.0, mass / denom, 1.0)
                else:
                    h = w_next
                if u <= h:
                    tau = j + 1
            else:
                keep = (qx > 0.0) & (u * qx < px)
                if (stopped == 0) & keep:
                    tau = j + 1
                stopped = stopped | (1 - keep.to(tl.int32))
            w = w_next
        slot = slot0 + tau
        mass = _mass_over_ranks(g_ptr, slot, num_slots, W)
        y = tl.where(
            mass > 0.0,
            _best_over_ranks(g_ptr, slot, num_slots, 1, W),
            _best_over_ranks(g_ptr, slot, num_slots, 3, W),
        )
        unsound = tl.load(inv_z_ptr + slot) <= 0.0
        y = tl.where(unsound | (y < 0), tl.load(argmax_ptr + slot), y)
        anchor = tl.load(outcome_ptr + 2 * batch_size + b) - tl.load(outcome_ptr + b)
        for j in range(num_steps + 1):
            x = tl.load(draft_ptr + slot0 + tl.minimum(j, num_steps - 1))
            v = tl.where(j < tau, x, tl.where(j == tau, y, -1))
            tl.store(out_ptr + b * stride_out + j, v)
        tl.store(outcome_ptr + b, tau)
        tl.store(outcome_ptr + batch_size + b, num_steps - tau)
        tl.store(outcome_ptr + 2 * batch_size + b, anchor + tau)


def race_verify_fixup(
    out: torch.Tensor,  # [B, S + 1] int32, the chain's
    verify_outcome: torch.Tensor,  # [3, B] int32, the chain's
    logits: torch.Tensor,  # (num_tokens, num_vocab_shards, shard) as verified
    target_index: torch.Tensor,  # [B * S] int64: each draft's target logits row
    bonus_index: torch.Tensor,  # [B] int64: each request's bonus logits row
    renorm,  # RenormedProbs tensors of the verify's scratch
    race_store,  # draft.race_sample.RaceStore of this rank
    q_row_base: torch.Tensor,
    temperatures: torch.Tensor,
    noise_stream_ids: torch.Tensor,
    step: int,
    block: bool,
    synthetic_rates,
    work: RaceVerifyWork,
    tp_rank: int,
    gather,  # records [slots, REC] -> [W * slots, REC] (None: one rank)
    world: int,
) -> None:
    assert out.shape[1] <= SLOTS, f"{out.shape[1] - 1} drafts: at most {SLOTS - 1}"
    work.verifies += 1
    rec = race_verify_pass(
        out,
        logits,
        target_index,
        bonus_index,
        renorm,
        race_store,
        q_row_base,
        temperatures,
        noise_stream_ids,
        step,
        block,
        work,
        tp_rank,
        world,
    )
    if work.peers is not None and world > 1:
        gathered = None
    else:
        gathered = rec if gather is None else gather(rec)
    race_verify_decide(
        gathered,
        out,
        verify_outcome,
        renorm,
        temperatures,
        q_row_base,
        race_store.raced,
        noise_stream_ids,
        step,
        block,
        synthetic_rates,
        work,
        world,
    )


def race_verify_pass(
    out,
    logits,
    target_index,
    bonus_index,
    renorm,
    race_store,
    q_row_base,
    temperatures,
    noise_stream_ids,
    step,
    block,
    work,
    tp_rank,
    world,
):
    """This rank's slot records (`_race_pass`), to be gathered."""
    batch_size, spr = out.shape
    num_steps = spr - 1
    num_slots = batch_size * spr
    shard = logits.shape[2]
    vocab_size = (
        shard * logits.shape[1] if world == 1 else race_store.logits.shape[1] * world
    )
    vocab_offset = tp_rank * race_store.logits.shape[1]
    # this rank's shard of each token's logits: where its LM head wrote it
    # when the shards lie in the ranks' peer buffers (`PeerShardLogits`)
    if isinstance(logits, PeerShardLogits):
        local = logits.local
    else:
        local = logits[:, tp_rank if logits.shape[1] > 1 else 0]
        if logits.shape[1] == 1 and world > 1:
            local = local[:, vocab_offset:]
    shard = race_store.logits.shape[1]
    n_blocks = triton.cdiv(shard, BLOCK)
    peer = work.peers is not None and world > 1
    addresses = work.peers.addresses if peer else (work.records,) * 8
    _race_pass[(num_slots, n_blocks)](
        local,
        target_index,
        bonus_index,
        local.stride(0),
        race_store.logits,
        race_store.lse,
        race_store.raced,
        q_row_base,
        temperatures,
        noise_stream_ids,
        renorm.row_max,
        renorm.inv_z_f,
        renorm.floor_key,
        renorm.px,
        renorm.qx,
        work.best,
        work.mass,
        work.counters,
        work.records,
        *addresses,
        step,
        shard,
        vocab_size,
        vocab_offset,
        num_steps,
        n_blocks,
        _tag(work),
        tp_rank,
        work.records.shape[0],
        BLOCK_RULE=block,
        KEY32=logits.dtype == torch.float32,
        BLOCK=BLOCK,
        W=world,
        PEER=peer,
        num_warps=8,
    )
    return work.records[:num_slots]


def race_verify_decide(
    gathered,
    out,
    verify_outcome,
    renorm,
    temperatures,
    q_row_base,
    raced,
    noise_stream_ids,
    step,
    block,
    synthetic_rates,
    work,
    world,
):
    """Every rank alike: the requests' verdicts and tokens (`_race_decide`)."""
    batch_size, spr = out.shape
    num_steps = spr - 1
    forced = synthetic_rates is not None
    if forced and work.rates_of != tuple(synthetic_rates):
        work.rates_of = tuple(synthetic_rates)
        work.rates[: len(synthetic_rates)].copy_(
            torch.tensor(synthetic_rates, dtype=torch.float32), non_blocking=True
        )
    peer = gathered is None
    _race_decide[(batch_size,)](
        work.gathered if peer else gathered,
        out,
        out.stride(0),
        verify_outcome,
        temperatures,
        q_row_base,
        raced,
        noise_stream_ids,
        renorm.px,
        renorm.qx,
        renorm.inv_z_f,
        renorm.argmax,
        renorm.draft_token,
        work.rates,
        work.peers.local if peer else work.records,
        step,
        batch_size,
        num_steps,
        _tag(work),
        work.records.shape[0],
        W=world,
        BLOCK_RULE=block,
        FORCED=forced,
        SP=triton.next_power_of_2(max(num_steps, 1)),
        PEER=peer,
        SPR=triton.next_power_of_2(spr),
        num_warps=1,
    )


def race_verify_warmup(
    work: RaceVerifyWork,
    race_store,
    num_steps: int,
    tp_rank: int,
    world: int,
    block: bool,
    device,
    peer_logits=None,
) -> None:
    """Compile `_race_pass` and `_race_decide` before serving, every rank
    alike (with and without forced acceptance), so no rank's first verify
    compiles while its peers spin for its records; on the gathered logits'
    layout and, given the drafter's `peer_logits.PeerVerifyLogits`, on its
    buffer's (the rank's own shard, at its row stride). One request with no
    q row (``q_row_base`` -1): nothing is raced, so nothing is written or
    pulled."""
    spr = num_steps + 1
    vocab = race_store.logits.shape[1] * world
    out = torch.zeros((1, spr), dtype=torch.int32, device=device)
    outcome = torch.zeros((3, 1), dtype=torch.int32, device=device)
    logits = torch.zeros((spr, 1, vocab), dtype=torch.bfloat16, device=device)
    # each index its own allocation and int64, as served (the drafter's
    # target / bonus logits index buffers, spec_decode/drafter.py): the
    # same dtype and alignment, so the same specialization compiles
    target = torch.arange(num_steps, dtype=torch.int64, device=device)
    bonus = torch.full((1,), num_steps, dtype=torch.int64, device=device)
    renorm = RenormedRows(
        row_max=torch.zeros(spr, dtype=torch.float32, device=device),
        inv_z_f=torch.ones(spr, dtype=torch.float32, device=device),
        floor_key=torch.zeros(spr, dtype=torch.int32, device=device),
        px=torch.ones(spr, dtype=torch.float32, device=device),
        qx=torch.ones(spr, dtype=torch.float32, device=device),
        argmax=torch.zeros(spr, dtype=torch.int32, device=device),
        draft_token=torch.zeros(spr, dtype=torch.int32, device=device),
    )
    no_row = torch.full((1,), -1, dtype=torch.int32, device=device)
    temps = torch.ones(1, dtype=torch.float32, device=device)
    streams = torch.zeros(1, dtype=torch.int64, device=device)
    gather = None if world == 1 else (lambda rec: rec.repeat(world, 1))
    layouts = [logits]
    if peer_logits is not None:
        layouts.append(peer_logits.warmup_logits(spr))
    for step_logits in layouts:
        for rates in (None, (1.0,) * num_steps):
            race_verify_fixup(
                out,
                outcome,
                step_logits,
                target,
                bonus,
                renorm,
                race_store,
                no_row,
                temps,
                streams,
                0,
                block,
                rates,
                work,
                tp_rank,
                gather,
                world,
            )
    torch.cuda.synchronize(device)


class RenormedRows(NamedTuple):
    """The renorm fields the race verify reads (`ratio_verify`'s scratch
    holds them in serving; the warmup's own)."""

    row_max: torch.Tensor
    inv_z_f: torch.Tensor
    floor_key: torch.Tensor
    px: torch.Tensor
    qx: torch.Tensor
    argmax: torch.Tensor
    draft_token: torch.Tensor


def _tag(work) -> int:
    """This verify's tag: 2.. 2^31 - 1, never a zeroed word's 0 nor the 1
    Triton specializes; consecutive verifies alternate its parity (the
    buffer half their records cross by)."""
    return work.verifies % 2147483646 + 2
