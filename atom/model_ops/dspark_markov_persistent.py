# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The sharded greedy DSpark Markov block in ONE persistent launch per rank.

`dspark_markov_argmax._markov_block_atomic` samples a T-position block over a
TP-sharded vocab with T `_markov_step_atomic` launches, T all-gathers of a
packed ``(value, id)`` word per row and a closing `_markov_last_atomic`: 2T + 1
launches, each short, so the block is launch- and collective-latency bound at
decode batch sizes (MiniMax-M3.1 TP4, T = 7: ~120 us of a ~11 ms step at 8
requests). This kernel runs the same block in one launch:

* Every workgroup owns one ``BLOCK_V``-wide tile of this rank's vocab shard and
  loads its ``W2`` tile once, into registers.
* Per position it runs the same GEMV, tile argmax, ``(max, lowest id)`` packing
  and ``atomic_max`` fold as `_markov_step_atomic`. The fold is split over
  ``S`` counter groups (tile % S) to cut the contention on one address.
* The last workgroup of a group to arrive (a device-scope counter whose
  increment depends on every row's returned ``atomic_max``, so no cache fence
  is needed) reads the group's ``[B]`` packed words and pushes them into every
  rank's slot buffer with 64-bit system-scope atomic exchanges (HIP IPC peers).
* Consumers spin on the slots themselves (``EMPTY`` until pushed, the data is
  the flag). A row's winner is the max of the ``world x S`` words: the same
  max `ranks_best` takes after the all-gather (max is associative), so the same
  values and the same tie rule give the same ids.

A row no tile hit is pushed as ``NOHIT`` (low word all ones: id 0, the id an
``EMPTY`` word gives). ``NOHIT`` sorts below every real packed value, whose
high word is never ``0x80000000`` (a NaN max never hits).

The buffers are double-buffered on the launch epoch's parity: each launch
resets the other parity's slots, packed words and counters (the previous
launch's, finished on every rank, since TP collectives separate two blocks),
and the last workgroup to start position 0 advances the epoch. Every rank must
launch the block the same number of times, in the same order, as the
all-gathers it replaces already require.

Co-residency: every workgroup of the grid (``cdiv(V_local, BLOCK_V)``, 196 at
``V_local`` 50016) waits on the others, so the grid must fit the GPU at one
workgroup per CU; `MarkovPersistent.fits` refuses a block that does not and
the caller keeps the per-position launches.
"""

from __future__ import annotations

import logging
import os

import torch
import triton
import triton.language as tl

from atom.model_ops.packed_argmax import EMPTY, pack_max_id
from atom.model_ops.tile_argmax import argmax_lowest_id

logger = logging.getLogger("atom")

NOHIT = EMPTY + 0xFFFFFFFF
CNT_LINE = 32  # int32 words per counter (one 128 B line each)
MAXB = 64  # rows (requests) per block: one row tile
REPLICAS = 4  # copies of every pushed word (consumers spread over them)
BLOCK_V = 256
BLOCK_K = 64
RANK = 4 * BLOCK_K  # the Markov head's low rank the kernel holds in registers
MAX_T = 8
# CU masks the device properties do not see (atom/mono/dsa_indexer refuses the same)
_CU_MASK_ENVS = ("ROC_GLOBAL_CU_MASK", "HSA_CU_MASK", "HIP_CU_MASK")
GROUPS = 4  # counter groups (S): S = 4 is 6-8 us/block faster than one fold
_E = tl.constexpr(EMPTY)
_NH = tl.constexpr(NOHIT)
_CL = tl.constexpr(CNT_LINE)


@triton.jit
def _wait_prev(slot_ptr, par, kprev, rep, offs_row, row_mask,
               T: tl.constexpr, NS: tl.constexpr, R: tl.constexpr, MAXB: tl.constexpr,
               BLOCK_ROW: tl.constexpr):  # fmt: skip
    """Spin until every source's (rank x counter group) packed word of position
    ``kprev`` has landed in this workgroup's replica; the winner's id."""
    offs_s = tl.arange(0, NS)
    sp = slot_ptr + ((par * T + kprev) * R + rep) * (NS * MAXB)
    ptrs = sp + offs_s[:, None] * MAXB + offs_row[None, :]
    m = row_mask[None, :] & (offs_s[:, None] < NS)
    zero = tl.zeros([NS, BLOCK_ROW], tl.int64)
    v = tl.atomic_add(ptrs, zero, mask=m, sem="relaxed", scope="sys")
    v = tl.where(m, v, _NH)
    pending = tl.sum((v == _E).to(tl.int32))
    while pending > 0:
        v = tl.atomic_add(ptrs, zero, mask=m, sem="relaxed", scope="sys")
        v = tl.where(m, v, _NH)
        pending = tl.sum((v == _E).to(tl.int32))
    best = tl.max(v, axis=0)
    return (0xFFFFFFFF - (best & 0xFFFFFFFF)).to(tl.int32)


@triton.jit
def _push(dst_ptr, par, k, src, got, row_mask, T: tl.constexpr, NS: tl.constexpr,
          R: tl.constexpr, MAXB: tl.constexpr, BLOCK_ROW: tl.constexpr):  # fmt: skip
    """This group's ``[B]`` words of position ``k`` into every replica of one
    rank's slot buffer."""
    offs_row = tl.arange(0, BLOCK_ROW)
    offs_r = tl.arange(0, R)
    base = dst_ptr + (par * T + k) * (R * NS * MAXB) + src * MAXB
    ptrs = base + offs_r[:, None] * (NS * MAXB) + offs_row[None, :]
    vals = tl.broadcast_to(got[None, :], [R, BLOCK_ROW])
    tl.atomic_xchg(ptrs, vals, mask=row_mask[None, :] & (offs_r[:, None] < R),
                   sem="relaxed", scope="sys")  # fmt: skip


@triton.jit
def _markov_block_persistent_kernel(
    base_ptr, anchor_ptr, out_ptr, w1_ptr, w2_ptr,
    pub_ptr,  # local int64 [2, T, S, MAXB]: this rank's packed best per position and group
    cnt_ptr,  # local int32 [2 * T * S + 1, CNT_LINE]: arrivals; the last line counts position-0 starts
    ep_ptr,  # local int64 [16]: word 0 = launch epoch
    slot_ptr,  # this rank's int64 [2, T, R, W * S, MAXB]: every source's pushed words (EMPTY = not yet)
    s0_ptr, s1_ptr, s2_ptr, s3_ptr,  # every rank's slot buffer, rank order
    num_rows, vocab_size, rank,
    stride_base_pos, stride_base_row, stride_anchor, stride_out_row, stride_out_pos,
    stride_w1, stride_w2, vocab_offset, me,
    T: tl.constexpr, W: tl.constexpr, R: tl.constexpr, MAXB: tl.constexpr,
    BLOCK_ROW: tl.constexpr, BLOCK_V: tl.constexpr, BLOCK_K: tl.constexpr, S: tl.constexpr,
):  # fmt: skip
    tl.static_assert(BLOCK_K * 4 == 256)
    tile = tl.program_id(0)
    nt = tl.num_programs(0)
    offs_row = tl.arange(0, BLOCK_ROW)
    offs_v = tile * BLOCK_V + tl.arange(0, BLOCK_V)
    row_mask = offs_row < num_rows
    v_mask = offs_v < vocab_size

    ep = tl.atomic_add(ep_ptr, 0, sem="relaxed", scope="gpu")
    par = (ep & 1).to(tl.int32)
    opar = 1 - par

    # this workgroup's W2^T tile, four [BLOCK_K, BLOCK_V] chunks, loaded once
    # (`markov_logits_tile_of`'s masks)
    offs_k = tl.arange(0, BLOCK_K)
    wb = (
        w2_ptr
        + (vocab_offset + offs_v[None, :]).to(tl.int64) * stride_w2
        + offs_k[:, None]
    )
    wm = v_mask[None, :] & (offs_k[:, None] < rank)
    w2_0 = tl.load(wb, mask=wm, other=0.0)
    w2_1 = tl.load(wb + BLOCK_K, mask=wm, other=0.0)
    w2_2 = tl.load(wb + 2 * BLOCK_K, mask=wm, other=0.0)
    w2_3 = tl.load(wb + 3 * BLOCK_K, mask=wm, other=0.0)

    # reset the other parity (the previous launch's; finished on every rank)
    offs_m = tl.arange(0, MAXB)
    for j in range(tile, T * R * W * S, nt):
        tl.atomic_xchg(slot_ptr + opar * (T * R * W * S * MAXB) + j * MAXB + offs_m,
                       tl.full([MAXB], _E, tl.int64), sem="relaxed", scope="sys")  # fmt: skip
    if tile < T * S:
        tl.atomic_xchg(pub_ptr + (opar * T * S + tile) * MAXB + offs_m,
                       tl.full([MAXB], _E, tl.int64), sem="relaxed", scope="gpu")  # fmt: skip
    if tile == 0:
        offs_t = tl.arange(0, 64)
        tl.atomic_xchg(cnt_ptr + (opar * T * S + offs_t) * _CL, tl.zeros([64], tl.int32),
                       mask=offs_t < T * S, sem="relaxed", scope="gpu")  # fmt: skip

    rep = tile % R
    grp = tile % S  # counter group: workgroup ids go round-robin over the XCDs
    ngrp = (nt - grp + S - 1) // S
    for k in tl.static_range(T):
        if k == 0:
            prev = tl.load(
                anchor_ptr + offs_row * stride_anchor, mask=row_mask, other=0
            ).to(tl.int32)
        else:
            prev = _wait_prev(slot_ptr, par, k - 1, rep, offs_row, row_mask, T, W * S, R, MAXB,
                              BLOCK_ROW)  # fmt: skip
            if tile == 0:
                tl.store(out_ptr + offs_row * stride_out_row + (k - 1) * stride_out_pos, prev,
                         mask=row_mask)  # fmt: skip
        eb = w1_ptr + prev[:, None].to(tl.int64) * stride_w1 + offs_k[None, :]
        em = row_mask[:, None] & (offs_k[None, :] < rank)
        acc = tl.zeros((BLOCK_ROW, BLOCK_V), dtype=tl.float32)
        acc = tl.dot(tl.load(eb, mask=em, other=0.0), w2_0, acc)
        acc = tl.dot(tl.load(eb + BLOCK_K, mask=em, other=0.0), w2_1, acc)
        acc = tl.dot(tl.load(eb + 2 * BLOCK_K, mask=em, other=0.0), w2_2, acc)
        acc = tl.dot(tl.load(eb + 3 * BLOCK_K, mask=em, other=0.0), w2_3, acc)
        base = tl.load(
            base_ptr + k * stride_base_pos + offs_row[:, None].to(tl.int64) * stride_base_row
            + offs_v[None, :],
            mask=row_mask[:, None] & v_mask[None, :], other=0.0,
        )  # fmt: skip
        vals = tl.where(v_mask[None, :], base.to(tl.float32) + acc, float("-inf"))
        tile_max, tile_idx = argmax_lowest_id(
            vals, offs_v[None, :], v_mask[None, :], 2147483647
        )
        hit = tile_idx != 2147483647
        packed = pack_max_id(tile_max, tile_idx + vocab_offset)
        pubk = pub_ptr + ((par * T + k) * S + grp) * MAXB
        # Ordered by data dependency, no cache fence: the counter's increment
        # depends (through a workgroup reduction) on every row's returned
        # atomic_max, so it issues only after all of them completed at the
        # atomics' coherence point. It is 1: ``dep`` counts at most
        # ``num_rows`` rows, and comparing it with the runtime ``num_rows + 1``
        # (not a constant bound) keeps the compiler from folding it away.
        old = tl.atomic_max(
            pubk + offs_row, packed, mask=row_mask & hit, sem="relaxed", scope="gpu"
        )
        dep = tl.sum(tl.where((row_mask & hit) & (old == 7), 1, 0))
        c = tl.atomic_add(cnt_ptr + ((par * T + k) * S + grp) * _CL,
                          1 + (dep == num_rows + 1).to(tl.int32),
                          sem="relaxed", scope="gpu")  # fmt: skip
        if k == 0:
            if S == 1:
                started = c
            else:
                # the epoch may advance only once EVERY workgroup has read it
                started = tl.atomic_add(
                    cnt_ptr + (2 * T * S) * _CL, 1, sem="relaxed", scope="gpu"
                )
            if started == nt - 1:
                if S > 1:
                    tl.atomic_xchg(
                        cnt_ptr + (2 * T * S) * _CL, 0, sem="relaxed", scope="gpu"
                    )
                tl.atomic_add(ep_ptr, 1, sem="relaxed", scope="gpu")
        if c == ngrp - 1:
            got = tl.atomic_add(pubk + offs_row, tl.zeros([BLOCK_ROW], tl.int64), mask=row_mask,
                                sem="relaxed", scope="gpu")  # fmt: skip
            got = tl.where(got == _E, _NH, got)
            src = me * S + grp
            _push(s0_ptr, par, k, src, got, row_mask, T, W * S, R, MAXB, BLOCK_ROW)
            if W > 1:
                _push(s1_ptr, par, k, src, got, row_mask, T, W * S, R, MAXB, BLOCK_ROW)
            if W > 2:
                _push(s2_ptr, par, k, src, got, row_mask, T, W * S, R, MAXB, BLOCK_ROW)
                _push(s3_ptr, par, k, src, got, row_mask, T, W * S, R, MAXB, BLOCK_ROW)
    if tile == 0:
        last = _wait_prev(slot_ptr, par, T - 1, rep, offs_row, row_mask, T, W * S, R, MAXB,
                          BLOCK_ROW)  # fmt: skip
        tl.store(
            out_ptr + offs_row * stride_out_row + (T - 1) * stride_out_pos,
            last,
            mask=row_mask,
        )


class _Ptr:
    """A raw device address as a Triton pointer argument."""

    def __init__(self, addr: int, dtype: torch.dtype):
        self._a, self.dtype = int(addr), dtype

    def data_ptr(self) -> int:
        return self._a


class MarkovPersistent:
    """One rank's buffers for `_markov_block_persistent_kernel` at block length
    ``T``, its slot buffer exchanged with the TP group's other ranks.

    The constructor is collective over ``cpu_group`` (the HIP IPC exchange of
    the slot buffers): every rank must build it at the same point, eagerly
    (never under graph capture). A failure on any rank raises on all of them
    (`build` turns it into None on every rank)."""

    def __init__(self, T: int, world: int, rank: int, cpu_group, device):
        from atom.mono.runtime.peer_memory import SymmetricPeerBuffer

        if not (1 <= T <= MAX_T and world == 4):
            raise ValueError(f"persistent Markov block: T {T} world {world}")
        self.T, self.W, self.S, self.rank = T, world, GROUPS, rank
        n_slot = 2 * T * REPLICAS * world * GROUPS * MAXB
        # uncached: the peers push into it and every XCD polls it
        self._peer = SymmetricPeerBuffer(8 * n_slot, rank, world, cpu_group)
        self.slot = self._peer.storage[: 8 * n_slot].view(torch.int64)
        self.slot.fill_(EMPTY)
        self.pub = torch.full(
            (2 * T * GROUPS * MAXB,), EMPTY, dtype=torch.int64, device=device
        )
        self.ep = torch.zeros(16, dtype=torch.int64, device=device)
        self.cnt = torch.zeros(
            (2 * T * GROUPS + 1) * CNT_LINE, dtype=torch.int32, device=device
        )
        addrs = [int(a) for a in self._peer.addresses.tolist()]
        self.peer_slots = [
            _Ptr(a, torch.int64) for a in addrs + [addrs[rank]] * (4 - world)
        ]
        # the TP group's smallest CU count (`build`); this GPU's until agreed
        self.cus = torch.cuda.get_device_properties(device).multi_processor_count
        torch.cuda.synchronize(device)

    @staticmethod
    def build(T: int, tp_group, device) -> MarkovPersistent | None:
        """The state for ``tp_group``, or None (on every rank) where this GPU
        or group cannot run it; collective, eager only."""
        from atom.distributed.group_agreement import group_min

        world = tp_group.world_size
        if world != 4 or not 1 <= T <= MAX_T:
            return None
        state, failure = None, None
        try:
            state = MarkovPersistent(
                T, world, tp_group.rank_in_group, tp_group.cpu_group, device
            )
        except Exception as error:  # noqa: BLE001 - every rank learns of it below
            failure = error
        # The rank-local half (after the exchange) may fail on one rank alone:
        # every rank keeps the state only where every rank built it.
        # every rank decides `fits` alike: on the group's smallest CU count. A
        # CU mask hides CUs the device properties still count, so a masked rank
        # offers 0 (no rank builds): a grid that does not fit would spin forever.
        cus = torch.cuda.get_device_properties(device).multi_processor_count
        if any(os.environ.get(n) for n in _CU_MASK_ENVS):
            cus = 0
        agreed = group_min(cus if state is not None else 0, tp_group.cpu_group)
        if state is not None:
            state.cus = agreed
        if agreed == 0:
            logger.warning(
                "persistent DSpark Markov block disabled: %s",
                (
                    failure
                    if failure is not None
                    else "a rank failed to build it or has a CU mask set"
                ),
            )
            return None
        logger.info(
            "persistent DSpark Markov block: T=%d, TP%d, slot buffers exchanged",
            T,
            world,
        )
        return state

    def fits(self, base_logits: torch.Tensor, markov_w2: torch.Tensor) -> bool:
        """Whether this block runs here: its row count, length and rank, and
        the grid fitting the group's smallest GPU at one workgroup per CU
        (``cus``, agreed in `build`, so every rank decides alike; co-residency: the
        launch is the only one on its stream, and no other stream of the
        process runs a kernel beside it at decode)."""
        bs, T, v_local = base_logits.shape
        return (
            0 < bs <= MAXB
            and T == self.T
            and markov_w2.shape[1] == RANK
            and base_logits.stride(2) == 1
            # every counter group has tiles, and the tiles reset every packed
            # word (`pub`) of the other parity
            and self.T * self.S <= triton.cdiv(v_local, BLOCK_V) <= self.cus
        )

    def run(
        self, base_logits, anchor_ids, markov_w1, markov_w2, out, vocab_start: int
    ) -> None:
        """``out[:, k]`` for every position: `_markov_block_atomic`'s ids.
        base_logits [B, T, V_local] (rows / positions strided, vocab
        contiguous), anchor_ids [B], out [B, T] (int32 or int64)."""
        bs, T, v_local = base_logits.shape
        block_row = min(MAXB, max(16, triton.next_power_of_2(bs)))
        s = self.peer_slots
        _markov_block_persistent_kernel[(triton.cdiv(v_local, BLOCK_V),)](
            base_logits, anchor_ids, out, markov_w1, markov_w2,
            self.pub, self.cnt, self.ep, self.slot, s[0], s[1], s[2], s[3],
            bs, v_local, markov_w2.shape[1],
            base_logits.stride(1), base_logits.stride(0), anchor_ids.stride(0),
            out.stride(0), out.stride(1), markov_w1.stride(0), markov_w2.stride(0),
            vocab_start, self.rank,
            T=T, W=self.W, R=REPLICAS, MAXB=MAXB, BLOCK_ROW=block_row, BLOCK_V=BLOCK_V,
            BLOCK_K=BLOCK_K, S=self.S, num_warps=8, num_stages=1,
        )  # fmt: skip
