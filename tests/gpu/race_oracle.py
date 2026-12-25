# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Independent Triton oracle for dense Race verification with bf16 targets.

`ratio_verify` runs as for any draft, on the race draft's one-entry store
rows: its statistics and renorm leave each slot's p_f parameters (row max,
1 / Z_f, floor key, argmax; pending floors finished by the chain launch) and
p_f(x), q(x) at the draft. Its chain's decisions read q at the stored entry
alone, so they are replaced here, every TP rank alike, for each sampled
request the race drafted (its input row base is nonnegative):

1. `_oracle_pass_kernel` -- one program a (slot, block of this rank's vocab shard):
   slot i of request b (``i < S`` a draft position, ``i == S`` the bonus)
   with ``w_i`` the block rule's weight after i drafts (1 by the token rule),
   ``r(y) = relu(w_i p_f^i(y) - q_i(y))`` (``q = exp((l - M) / T - log Z)``
   from the race store, 0 at the bonus), its partial ``sum r`` and the race
   of ``log r(y) - log E_y`` (and of ``log p_f^i(y) - log E_y``, the
   fallback where r has no mass), each block's best folded by
   ``atomic_max``. Each block stores its partial in its own word, and the
   slot's last program sums them in block order: the slot's ``R`` the same
   bits in any arrival order (the block rule's ``u <= h`` turns on its last
   bit). The slot's last program pushes the slot's record into
   every rank's peer buffer (`OracleRaceWork.open_peers`; 64-bit words, each
   carrying the verify's tag in its high half, so a word is its own flag;
   alternate verifies use alternate halves).
2. `_oracle_decide_kernel` -- one program a request: the ranks' records pulled from
   the peer buffer, ``R_i`` summed over the ranks in rank order, the accept
   coins, the stop ``tau`` (token rule: the first rejection; block rule:
   ``max{j + 1 : u_j <= h_j}``, ``h_j = R_{j+1} / (R_{j+1} + 1 - w_{j+1})``,
   ``h = w`` at the last draft; forced acceptance: the first coin not under
   its position's rate), the token at ``tau`` the winning race id, and the
   request's output row and outcome rewritten.

Greedy requests and requests the top-n draft drafted keep the chain's
verdict: exact match, and the ratio verify of a top-n q. The choice is a
request's, never the verify batch's: one verify can hold requests drafted by
blocks of either kind. The oracle leaves non-raced requests untouched.
The step and purpose (`ACCEPT_PURPOSE` or `RESIDUAL_PURPOSE`) key each
Philox draw. The counter includes the request's noise stream ID, the
position or slot, and for races the global token ID. All ranks agree.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from atom.model_ops.packed_argmax import EMPTY, EMPTY_K, pack_max_id, unpack_id
from atom.model_ops.spec_sampling.draft.race_sample import RaceStore
from atom.model_ops.spec_sampling.peer_buffer import open_sample_peers
from atom.model_ops.spec_sampling.verify.race_verify import HeadLogits, RenormedRows
from atom.sampling_params import SAMPLER_EPS


@triton.jit
def _exp1(r):
    """Exp(1) of a Philox word: U = (r + 1/2) / 2^32, E = -log U, the upper
    half taken as -log1p(-b), b = 1 - U, so E keeps its relative precision
    where it is small (the race's far tail)."""
    ru = r.to(tl.uint32, bitcast=True)
    hi = ru >= 0x80000000
    v = (
        tl.where(hi, 0xFFFFFFFF - ru, ru).to(tl.float32) + 0.5
    ) * 2.3283064365386963e-10
    e_lo = -tl.log(v)
    e_hi = tl.where(
        v < 0.00390625, v * (1.0 + v * (0.5 + v * 0.3333333333)), -tl.log(1.0 - v)
    )
    return tl.where(hi, e_hi, e_lo)


BLOCK = 1024
_EPS = tl.constexpr(SAMPLER_EPS)
#: Philox key words of the race verify's draws: (the step, the purpose), the
#: purposes beside the ratio verify's (`chain_speculative_sampling_from_renorm`
#: ``ACCEPT_TEST_PURPOSE`` 1, ``RESIDUAL_SAMPLE_PURPOSE`` 2) and the drafts'
#: noise (purpose 0), so no two consumers of a step share a key.
ACCEPT_PURPOSE = 3
RESIDUAL_PURPOSE = 4
_ACCEPT_KEY = tl.constexpr(ACCEPT_PURPOSE << 32)
_RESIDUAL_KEY = tl.constexpr(RESIDUAL_PURPOSE << 32)
#: a slot's record: R partial, best (lo, hi), fallback best (lo, hi), pad
REC = 6
_REC = tl.constexpr(REC)
_LOG2E = tl.constexpr(1.4426950408889634)
MAX_RANKS = 8
#: A request's slots (drafts + bonus), each its own value of the Philox
#: counter's second word.
SLOTS = 64


class _Address:
    """A device address as a Triton pointer argument."""

    def __init__(self, address: int):
        self.address = address
        self.dtype = torch.int64

    def data_ptr(self) -> int:
        return self.address


class RacePeers(NamedTuple):
    """The ranks' peer buffers: this rank's words (``local``), every rank's
    address (rank order, padded to `MAX_RANKS`), and the owner keeping the
    mappings."""

    local: torch.Tensor
    addresses: tuple
    owner: object


class OracleRaceWork:
    """Per-rank buffers of the race verify, for ``max_slots`` slots of
    ``num_spec_steps + 1`` a request over a ``vocab_shard_size``-id shard, and
    the launch sizes those fix."""

    def __init__(
        self, max_slots: int, num_spec_steps: int, vocab_shard_size: int, device
    ):
        assert (
            num_spec_steps + 1 <= SLOTS
        ), f"{num_spec_steps} drafts: at most {SLOTS - 1}"
        self.num_spec_steps = num_spec_steps
        self.vocab_shard_size = vocab_shard_size
        self.records = torch.zeros((max_slots, REC), dtype=torch.float32, device=device)
        self.best = torch.full((max_slots, 2), EMPTY, dtype=torch.int64, device=device)
        # the launch sizes, taken once
        self.num_blocks = triton.cdiv(vocab_shard_size, BLOCK)
        self.num_blocks_pow2 = triton.next_power_of_2(self.num_blocks)
        # each block's partial residual mass, summed by the slot's last block
        # in block order: the same bits in any arrival order
        self.block_mass = torch.zeros(
            (max_slots, self.num_blocks), dtype=torch.float32, device=device
        )
        self.counters = torch.zeros((max_slots,), dtype=torch.int32, device=device)
        self.rates = torch.ones(
            (max(num_spec_steps, 1),), dtype=torch.float32, device=device
        )
        self.rates_of = None  # the synthetic rates ``rates`` holds
        self.num_steps_pow2 = triton.next_power_of_2(max(num_spec_steps, 1))
        self.slots_per_req_pow2 = triton.next_power_of_2(num_spec_steps + 1)
        # every rank's records of a peer exchange, laid as a gather's
        self.gathered = None
        self.peers = None
        self.verifies = 0

    def open_peers(self, group, tp_rank: int, tp_size: int) -> None:
        """A peer buffer ``(2, max_slots, tp_size, REC)`` int64 over ``group``
        (its CPU group): the records cross ranks inside the kernels.
        Collective."""
        assert 1 < tp_size <= MAX_RANKS and tp_size & (tp_size - 1) == 0
        max_slots = self.records.shape[0]
        owner = type("OracleRacePeerOwner", (), {})()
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
def _philox_word(step, purpose_key, c0, c1, stream):
    """The first Philox4x32-10 word under the key (``step``'s low word, the
    purpose: ``purpose_key`` = purpose << 32) at the counter (``c0``,
    ``c1``, the noise stream id's low word, its high word): keyed as
    `chain_speculative_sampling_from_renorm.philox_uniform` keys, the id whole
    in the counter's last two words as it keeps it. Distinct (step, purpose,
    c0, c1, id) never share a key and counter. ``c0`` and ``c1``:
    non-negative int32 tensors of one shape."""
    zero = tl.zeros_like(c0).to(tl.uint32)
    stream = stream.to(tl.int64)
    id_low = zero + (stream & 0xFFFFFFFF).to(tl.uint32)
    id_high = zero + ((stream >> 32) & 0xFFFFFFFF).to(tl.uint32)
    key = (step.to(tl.int64) & 0xFFFFFFFF) | purpose_key
    word, _, _, _ = tl.philox(key, c0.to(tl.uint32), c1.to(tl.uint32), id_low, id_high)
    return word


@triton.jit
def _residual_noise(step, stream, slot, gid):
    """The residual race's Philox words of a request's ``slot`` at the global
    ids ``gid``: key (step, `RESIDUAL_PURPOSE`), counter (gid, slot, id low,
    id high)."""
    return _philox_word(step, _RESIDUAL_KEY, gid, tl.zeros_like(gid) + slot, stream)


@triton.jit
def _accept_coins(step, stream, offs):
    """The accept coins of a request's draft positions ``offs``, uniform in
    [0, 1): key (step, `ACCEPT_PURPOSE`), counter (0, position, id low, id
    high)."""
    return tl.uint_to_uniform_float(
        _philox_word(step, _ACCEPT_KEY, offs * 0, offs, stream)
    )


@triton.jit
def _raced(temps_ptr, race_row_base_ptr, b):
    """Whether request ``b`` is re-decided here: sampled, its drafts raced
    (``race_row_base >= 0``)."""
    temp = tl.load(temps_ptr + b)
    base = tl.load(race_row_base_ptr + b)
    return (temp > _EPS) & (base >= 0)


@triton.jit
def _fold_best(kk, gid, dst):
    """The block's best (key, lowest id) of ``kk`` into ``dst``."""
    kmax = tl.max(kk, axis=0)
    hit = (kk == kmax) & (kk > float("-inf"))
    kid = tl.min(tl.where(hit, gid, 2147483647), axis=0)
    if kid != 2147483647:
        tl.atomic_max(dst, pack_max_id(kmax, kid), sem="relaxed")


# Avoid recompiling on one rank while others poll for its records when
# a step or tag becomes 1 or a multiple of 16.
@triton.jit(do_not_specialize=["step", "tag"])
def _oracle_pass_kernel(
    logits_ptr,
    launches_ptr,
    copy_stride,
    target_ptr,
    bonus_ptr,
    row_stride,
    race_logits_ptr,
    row_stats_ptr,
    race_row_base_ptr,
    temps_ptr,
    stream_ptr,
    row_max_ptr,
    inv_z_ptr,
    floor_ptr,
    px_ptr,
    qx_ptr,
    best_ptr,
    block_mass_ptr,
    counter_ptr,
    rec_ptr,
    peer0,
    peer1,
    peer2,
    peer3,
    peer4,
    peer5,
    peer6,
    peer7,
    step,
    vocab_shard_size,
    vocab_size,
    vocab_offset,
    num_steps,
    num_blocks,
    tag,
    tp_rank,
    max_slots,
    BLOCK_RULE: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_BLOCKS_POW2: tl.constexpr,
    TP_SIZE: tl.constexpr,
    PEER: tl.constexpr,
):
    slot = tl.program_id(0)
    blk = tl.program_id(1)
    slots_per_req = num_steps + 1
    b = slot // slots_per_req
    i = slot % slots_per_req
    temp = tl.load(temps_ptr + b)
    if _raced(temps_ptr, race_row_base_ptr, b):
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        vmask = offs < vocab_shard_size
        # the slot's token row: a draft's target row, or the bonus row
        if i < num_steps:
            row = tl.load(target_ptr + b * num_steps + i)
        else:
            row = tl.load(bonus_ptr + b)
        tok = row.to(tl.int64) * row_stride
        if launches_ptr is not None:
            # The head's last CTA advanced the count to this copy's tag.
            # Read it on stream, including after picks or graph replay.
            tok += (tl.load(launches_ptr) & 1) * copy_stride
        raw = tl.load(logits_ptr + tok + offs, mask=vmask, other=0.0)
        lf = raw.to(tl.float32)
        bits = raw.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
        mag = bits & 0x7FFF
        key = tl.where((bits & 0x8000) != 0, 0x8000 - mag, 0x8000 + mag)
        scale = _LOG2E / temp
        m = tl.load(row_max_ptr + slot)
        inv_z = tl.load(inv_z_ptr + slot)
        floor = tl.load(floor_ptr + slot)
        p = tl.where(vmask & (key >= floor), tl.exp2((lf - m) * scale) * inv_z, 0.0)
        q = tl.zeros_like(p)
        if i < num_steps:
            race_row = (tl.load(race_row_base_ptr + b) + i).to(tl.int64)
            draft_logits = tl.load(
                race_logits_ptr + race_row * vocab_shard_size + offs,
                mask=vmask,
                other=float("-inf"),
            )
            draft_max = tl.load(row_stats_ptr + race_row * 2)
            draft_log_z = tl.load(row_stats_ptr + race_row * 2 + 1)
            # the draft's q as it drew from it (`race_sample._publish`)
            q = tl.exp((draft_logits - draft_max) / temp - draft_log_z)
        w = _weight(px_ptr, qx_ptr, b * slots_per_req, i, BLOCK_RULE)
        r = tl.maximum(w * p - q, 0.0)
        r = tl.where(vmask, r, 0.0)
        # the block's partial in its own word, summed in block order by the
        # slot's last block (no float atomic: its sum would hang on the
        # blocks' arrival order, and the block rule's h on its last bit)
        block_mass = block_mass_ptr + slot.to(tl.int64) * num_blocks
        tl.store(block_mass + blk, tl.sum(r, axis=0))
        stream = tl.load(stream_ptr + b)
        gid = vocab_offset + offs
        lg = -tl.log(_exp1(_residual_noise(step, stream, i, gid)))
        k1 = tl.where(r > 0.0, tl.log(r) + lg, float("-inf"))
        k2 = tl.where(p > 0.0, tl.log(p) + lg, float("-inf"))
        _fold_best(k1, gid, best_ptr + slot * 2)
        _fold_best(k2, gid, best_ptr + slot * 2 + 1)
        # The slot's last block writes its record and resets its words. A
        # request not raced writes none: every rank skips it alike, and its
        # `_oracle_decide_kernel` pulls nothing.
        arrived = tl.atomic_add(counter_ptr + slot, 1, sem="acq_rel", scope="gpu")
        if arrived == num_blocks - 1:
            b1 = tl.atomic_xchg(
                best_ptr + slot * 2, EMPTY_K, sem="acquire", scope="gpu"
            )
            b2 = tl.atomic_xchg(
                best_ptr + slot * 2 + 1, EMPTY_K, sem="acquire", scope="gpu"
            )
            offs_blk = tl.arange(0, NUM_BLOCKS_POW2)
            parts = tl.load(
                block_mass + offs_blk,
                mask=offs_blk < num_blocks,
                other=0.0,
                cache_modifier=".cg",
            )
            ms = tl.sum(parts, axis=0)
            if PEER:
                # alternate verifies (tags) write alternate halves of the buffer
                peer_slot = slot + (tag & 1) * max_slots
                r0 = ms.to(tl.int32, bitcast=True)
                r1 = (b1 & 0xFFFFFFFF).to(tl.int32)
                r2 = (b1 >> 32).to(tl.int32)
                r3 = (b2 & 0xFFFFFFFF).to(tl.int32)
                r4 = (b2 >> 32).to(tl.int32)
                _push_slot(peer0, tag, peer_slot, tp_rank, r0, r1, r2, r3, r4, TP_SIZE)
                if TP_SIZE > 1:
                    _push_slot(
                        peer1, tag, peer_slot, tp_rank, r0, r1, r2, r3, r4, TP_SIZE
                    )
                if TP_SIZE > 2:
                    _push_slot(
                        peer2, tag, peer_slot, tp_rank, r0, r1, r2, r3, r4, TP_SIZE
                    )
                    _push_slot(
                        peer3, tag, peer_slot, tp_rank, r0, r1, r2, r3, r4, TP_SIZE
                    )
                if TP_SIZE > 4:
                    _push_slot(
                        peer4, tag, peer_slot, tp_rank, r0, r1, r2, r3, r4, TP_SIZE
                    )
                    _push_slot(
                        peer5, tag, peer_slot, tp_rank, r0, r1, r2, r3, r4, TP_SIZE
                    )
                    _push_slot(
                        peer6, tag, peer_slot, tp_rank, r0, r1, r2, r3, r4, TP_SIZE
                    )
                    _push_slot(
                        peer7, tag, peer_slot, tp_rank, r0, r1, r2, r3, r4, TP_SIZE
                    )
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
def _push_slot(dst, tag, slot, tp_rank, w0, w1, w2, w3, w4, TP_SIZE: tl.constexpr):
    """A slot's record words into one rank's buffer ``(slots, TP_SIZE,
    REC)``, each word tagged in its high half."""
    p = dst + (slot * TP_SIZE + tp_rank) * _REC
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
    peer_slot0,
    slots_per_req,
    num_slots,
    TP_SIZE: tl.constexpr,
    SLOTS_PER_REQ_POW2: tl.constexpr,
):
    """The ranks' records of a request's slots from this rank's buffer,
    spinning until each word carries ``tag``, laid into ``g_ptr`` as a
    gather would (``(TP_SIZE * num_slots, REC)`` fp32)."""
    offs_rank = tl.arange(0, TP_SIZE)
    offs_s = tl.arange(0, SLOTS_PER_REQ_POW2)
    m = (offs_s[None, :] < slots_per_req) & (offs_rank[:, None] < TP_SIZE)
    src = buf_ptr + ((peer_slot0 + offs_s[None, :]) * TP_SIZE + offs_rank[:, None]) * (
        _REC
    )
    dst = g_ptr + (offs_rank[:, None] * num_slots + slot0 + offs_s[None, :]) * _REC
    zero = tl.zeros([TP_SIZE, SLOTS_PER_REQ_POW2], tl.int64)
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
def _best_over_ranks(g_ptr, slot, num_slots, word, TP_SIZE: tl.constexpr):
    """The slot's best race id over the ranks' records, -1 where no rank
    raced anything."""
    best = EMPTY_K
    for j in tl.static_range(TP_SIZE):
        r = g_ptr + (j * num_slots + slot) * _REC
        lo = tl.load(r + word).to(tl.int32, bitcast=True)
        hi = tl.load(r + word + 1).to(tl.int32, bitcast=True)
        v = (hi.to(tl.int64) << 32) | (lo.to(tl.int64) & 0xFFFFFFFF)
        best = tl.maximum(best, v)
    return tl.where(best == EMPTY_K, -1, unpack_id(best))


@triton.jit
def _mass_over_ranks(g_ptr, slot, num_slots, TP_SIZE: tl.constexpr):
    total = 0.0
    for j in tl.static_range(TP_SIZE):
        total += tl.load(g_ptr + (j * num_slots + slot) * _REC)
    return total


@triton.jit(do_not_specialize=["step", "batch_size", "tag"])
def _oracle_decide_kernel(
    g_ptr,
    out_ptr,
    stride_out,
    outcome_ptr,
    temps_ptr,
    race_row_base_ptr,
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
    TP_SIZE: tl.constexpr,
    BLOCK_RULE: tl.constexpr,
    FORCED: tl.constexpr,
    NUM_STEPS_POW2: tl.constexpr,
    PEER: tl.constexpr,
    SLOTS_PER_REQ_POW2: tl.constexpr,
):
    b = tl.program_id(0)
    if _raced(temps_ptr, race_row_base_ptr, b):
        slots_per_req = num_steps + 1
        num_slots = batch_size * slots_per_req
        slot0 = b * slots_per_req
        if PEER:
            peer_slot0 = slot0 + (tag & 1) * max_slots
            _pull_request(
                buf_ptr,
                g_ptr,
                tag,
                slot0,
                peer_slot0,
                slots_per_req,
                num_slots,
                TP_SIZE,
                SLOTS_PER_REQ_POW2,
            )
        stream = tl.load(stream_ptr + b)
        offs = tl.arange(0, NUM_STEPS_POW2)
        coins = _accept_coins(step, stream, offs)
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
                    mass = _mass_over_ranks(g_ptr, slot0 + j + 1, num_slots, TP_SIZE)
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
        mass = _mass_over_ranks(g_ptr, slot, num_slots, TP_SIZE)
        y = tl.where(
            mass > 0.0,
            _best_over_ranks(g_ptr, slot, num_slots, 1, TP_SIZE),
            _best_over_ranks(g_ptr, slot, num_slots, 3, TP_SIZE),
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


class OracleRace(NamedTuple):
    """Test inputs for comparing dense verdicts on raced rows."""

    store: RaceStore
    row_base: torch.Tensor
    work: OracleRaceWork
    tp_rank: int
    tp_size: int

    def fixup(self, logits, target, bonus, renorm, ratio, out, outcome):
        batch_size, slots = out.shape
        assert self.work.records.shape[0] >= batch_size * slots
        oracle_race_fixup(
            out,
            outcome,
            logits,
            target,
            bonus,
            renorm,
            self.store,
            self.row_base[:batch_size],
            ratio.temperatures,
            ratio.noise_stream_ids,
            ratio.step,
            ratio.block,
            ratio.synthetic_rates,
            self.work,
            self.tp_rank,
            self.tp_size,
        )


def oracle_race_fixup(
    out: torch.Tensor,  # (batch_size, num_steps + 1) int32, the chain's
    verify_outcome: torch.Tensor,  # (3, batch_size) int32, the chain's
    logits: torch.Tensor | HeadLogits,
    target_index: torch.Tensor,  # (batch_size * num_steps,) int64: target logits rows
    bonus_index: torch.Tensor,  # (batch_size,) int64: each request's bonus logits row
    renorm,  # RenormedProbs tensors of the verify's scratch
    race_store,  # draft.race_sample.RaceStore of this rank
    race_row_base: torch.Tensor,  # (batch_size,) int32, -1: not raced
    temperatures: torch.Tensor,
    noise_stream_ids: torch.Tensor,
    step: int,
    block: bool,
    synthetic_rates,
    work: OracleRaceWork,
    tp_rank: int,
    tp_size: int,
) -> None:
    """The raced requests' verdicts and tokens re-decided from their dense
    q, in place, every rank alike; the records cross the ranks through the
    work's peer buffer (`OracleRaceWork.open_peers`)."""
    assert work.peers is not None, "open the oracle peer mappings before verification"
    work.verifies += 1
    oracle_race_pass(
        out,
        logits,
        target_index,
        bonus_index,
        renorm,
        race_store,
        race_row_base,
        temperatures,
        noise_stream_ids,
        step,
        block,
        work,
        tp_rank,
        tp_size,
    )
    oracle_race_decide(
        None,
        out,
        verify_outcome,
        renorm,
        temperatures,
        race_row_base,
        noise_stream_ids,
        step,
        block,
        synthetic_rates,
        work,
        tp_size,
    )


def oracle_race_pass(
    out,
    logits,
    target_index,
    bonus_index,
    renorm,
    race_store,
    race_row_base,
    temperatures,
    noise_stream_ids,
    step,
    block,
    work,
    tp_rank,
    tp_size,
):
    """This rank's slot records (`_oracle_pass_kernel`): pushed to every rank's peer
    buffer where the work has one, else returned for the caller to gather
    (the tests' emulated ranks)."""
    batch_size, slots_per_req = out.shape
    num_steps = slots_per_req - 1
    assert num_steps == work.num_spec_steps
    num_slots = batch_size * slots_per_req
    vocab_shard_size = work.vocab_shard_size
    vocab_offset = tp_rank * vocab_shard_size
    if isinstance(logits, HeadLogits):
        copies, launches = logits
        assert copies.shape[0] == 2 and copies.shape[2] == vocab_shard_size
        assert copies.shape[1] >= num_slots and copies.stride(2) == 1
        local = copies[0]
        copy_stride = copies.stride(0)
    else:
        assert logits.shape[1:] == (1, vocab_shard_size * tp_size)
        local = logits[:, 0, vocab_offset:]
        launches, copy_stride = None, 0
    assert local.dtype == torch.bfloat16, "oracle order keys require bf16 target logits"
    peer = work.peers is not None
    addresses = work.peers.addresses if peer else (work.records,) * MAX_RANKS
    _oracle_pass_kernel[(num_slots, work.num_blocks)](
        local,
        launches,
        copy_stride,
        target_index,
        bonus_index,
        local.stride(0),
        race_store.logits,
        race_store.row_stats,
        race_row_base,
        temperatures,
        noise_stream_ids,
        renorm.row_max,
        renorm.inv_z_f,
        renorm.floor_key,
        renorm.px,
        renorm.qx,
        work.best,
        work.block_mass,
        work.counters,
        work.records,
        *addresses,
        step,
        vocab_shard_size,
        vocab_shard_size * tp_size,
        vocab_offset,
        num_steps,
        work.num_blocks,
        _tag(work),
        tp_rank,
        work.records.shape[0],
        BLOCK_RULE=block,
        BLOCK=BLOCK,
        NUM_BLOCKS_POW2=work.num_blocks_pow2,
        TP_SIZE=tp_size,
        PEER=peer,
        num_warps=8,
    )
    return work.records[:num_slots]


def oracle_race_decide(
    gathered,
    out,
    verify_outcome,
    renorm,
    temperatures,
    race_row_base,
    noise_stream_ids,
    step,
    block,
    synthetic_rates,
    work,
    tp_size,
):
    """Every rank alike: the requests' verdicts and tokens (`_oracle_decide_kernel`),
    the records pulled from the peer buffer (``gathered`` None) or, for the
    tests' emulated ranks, read from ``gathered``."""
    batch_size, slots_per_req = out.shape
    num_steps = slots_per_req - 1
    forced = synthetic_rates is not None
    if forced and work.rates_of != tuple(synthetic_rates):
        work.rates_of = tuple(synthetic_rates)
        work.rates[: len(synthetic_rates)].copy_(
            torch.tensor(synthetic_rates, dtype=torch.float32), non_blocking=True
        )
    peer = gathered is None
    _oracle_decide_kernel[(batch_size,)](
        work.gathered if peer else gathered,
        out,
        out.stride(0),
        verify_outcome,
        temperatures,
        race_row_base,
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
        TP_SIZE=tp_size,
        BLOCK_RULE=block,
        FORCED=forced,
        NUM_STEPS_POW2=work.num_steps_pow2,
        PEER=peer,
        SLOTS_PER_REQ_POW2=work.slots_per_req_pow2,
        num_warps=1,
    )


def oracle_race_warmup(
    work: OracleRaceWork,
    race_store,
    tp_rank: int,
    tp_size: int,
    block: bool,
    device,
) -> None:
    """Compile the Triton oracle with one inactive request and no peer reads."""
    num_steps = work.num_spec_steps
    slots_per_req = num_steps + 1
    vocab_size = work.vocab_shard_size * tp_size
    out = torch.zeros((1, slots_per_req), dtype=torch.int32, device=device)
    outcome = torch.zeros((3, 1), dtype=torch.int32, device=device)
    logits = torch.zeros(
        (slots_per_req, 1, vocab_size), dtype=torch.bfloat16, device=device
    )
    # Separate allocations keep target and bonus indices equally aligned.
    target = torch.arange(num_steps, dtype=torch.int64, device=device)
    bonus = torch.full((1,), num_steps, dtype=torch.int64, device=device)
    renorm = RenormedRows(
        row_max=torch.zeros(slots_per_req, dtype=torch.float32, device=device),
        inv_z_f=torch.ones(slots_per_req, dtype=torch.float32, device=device),
        floor_key=torch.zeros(slots_per_req, dtype=torch.int32, device=device),
        px=torch.ones(slots_per_req, dtype=torch.float32, device=device),
        qx=torch.ones(slots_per_req, dtype=torch.float32, device=device),
        argmax=torch.zeros(slots_per_req, dtype=torch.int32, device=device),
        draft_token=torch.zeros(slots_per_req, dtype=torch.int32, device=device),
    )
    no_row = torch.full((1,), -1, dtype=torch.int32, device=device)
    temps = torch.ones(1, dtype=torch.float32, device=device)
    streams = torch.zeros(1, dtype=torch.int64, device=device)
    # Both layouts have the same index and renorm dtypes and alignment.
    head = HeadLogits(
        torch.empty(
            (2, slots_per_req, work.vocab_shard_size), dtype=logits.dtype, device=device
        ),
        torch.zeros(2, dtype=torch.int64, device=device),
    )
    for source in (logits, head):
        for rates in (None, (1.0,) * num_steps):
            oracle_race_fixup(
                out,
                outcome,
                source,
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
                tp_size,
            )
    torch.cuda.synchronize(device)


def _tag(work) -> int:
    """This verify's tag: 2.. 2^31 - 1, never a zeroed word's 0 nor the 1
    Triton specializes; consecutive verifies alternate its parity (the
    buffer half their records cross by)."""
    return work.verifies % 2147483646 + 2
