# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

"""OpenAI `presence_penalty` (vLLM semantics) on decode and speculative-verify rows.

A request's logits lose `presence_penalty` on every token it has generated so far
(its prompt does not count), before temperature and top-k / top-p. Each request
holds a slot: one byte a vocabulary entry, set once the token is emitted. A verify
row also counts the drafts before it -- row `i` of a request (query tokens
`[anchor, d_0 .. d_{n-1}]`) predicts the token after `d_{i-1}`, so `d_0 .. d_{i-1}`
are already output there -- which is what makes the rows' accept/reject draws the
penalized target distribution.

Slots belong to the runner (the scheduler does not tell it when a request ends):
least recently scheduled first out, twice `max_num_seqs` of them, so a running
request, scheduled every step, is never the one recycled.
"""

import os
from collections import OrderedDict

import numpy as np
import torch
import triton
import triton.language as tl

# ATOM_HOSTFAST_PRESENCE: stage a step's penalty rows in a reused pinned ring
# instead of pinning a fresh concatenation every step, and gather the anchors
# with the int32 row starts as they are (no int64 copy). Same bytes uploaded,
# same tokens gathered.
_HOSTFAST_PRESENCE = os.environ.get("ATOM_HOSTFAST_PRESENCE", "0") == "1"
# As `spec_rejection._PINNED_RING`: every decode step waits on the previous
# verify's host hand-off, so the GPU is never 8 penalized steps behind the host
# and a slot's previous upload has long completed when it comes round again.
_PINNED_RING = 8
# ATOM_HOSTNEXT_POST_GRAPH (with ATOM_HOSTFAST_PRESENCE): a decode step's rows
# go to one fixed device buffer instead of a fresh allocation, so the recorded
# post-verify graph (`post_verify_graph`) reads them at the addresses it was
# recorded with. The same bytes uploaded on the same stream.
_FIXED_ROWS = _HOSTFAST_PRESENCE and os.environ.get("ATOM_HOSTNEXT_POST_GRAPH", "0") == "1"


@triton.jit
def _apply_presence_penalty_kernel(
    logits_ptr,
    logits_stride,
    input_ids_ptr,
    row_seq_ptr,
    row_pos_ptr,
    seq_start_ptr,
    slot_ptr,
    penalty_ptr,
    mask_ptr,
    mask_stride,
    vocab_start,
    vocab_local,
    MAX_EXTRA: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    inb = cols < vocab_local
    s = tl.load(row_seq_ptr + row)
    p = tl.load(penalty_ptr + s)
    slot = tl.load(slot_ptr + s).to(tl.int64)
    pos = tl.load(row_pos_ptr + row)
    start = tl.load(seq_start_ptr + s)
    present = (
        tl.load(mask_ptr + slot * mask_stride + vocab_start + cols, mask=inb, other=0)
        != 0
    )
    # the drafts this row's context already holds: input ids start + 1 .. start + pos
    for k in tl.static_range(1, MAX_EXTRA + 1):
        tok = tl.load(input_ids_ptr + start + k, mask=k <= pos, other=-1)
        present = present | ((cols + vocab_start) == tok)
    ptrs = logits_ptr + row.to(tl.int64) * logits_stride + cols
    x = tl.load(ptrs, mask=inb).to(tl.float32)
    x = x - tl.where(present, p, 0.0)
    tl.store(ptrs, x.to(logits_ptr.dtype.element_ty), mask=inb)


# ATOM_PRESENCE_FUSED_ANCHORS=1 (default off): the anchors' marks (index_select of the
# anchors + _mark_tokens_kernel, two launches) folded into the penalty launch. A row's
# `present` also takes its request's anchor (input id `start`), which the unfused chain
# marked into the mask before this kernel read it; and the programs of rows r < num_seqs
# set request r's anchor byte in its slot's mask (their column block's share), as the mark
# kernel did. Same logits, same mask afterwards.
_FUSED_ANCHORS = os.environ.get("ATOM_PRESENCE_FUSED_ANCHORS", "0") == "1"


@triton.jit
def _apply_presence_penalty_anchors_kernel(
    logits_ptr,
    logits_stride,
    input_ids_ptr,
    row_seq_ptr,
    row_pos_ptr,
    seq_start_ptr,
    slot_ptr,
    penalty_ptr,
    mask_ptr,
    mask_stride,
    vocab_start,
    vocab_local,
    num_seqs,
    vocab,
    MAX_EXTRA: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    inb = cols < vocab_local
    s = tl.load(row_seq_ptr + row)
    p = tl.load(penalty_ptr + s)
    slot = tl.load(slot_ptr + s).to(tl.int64)
    pos = tl.load(row_pos_ptr + row)
    start = tl.load(seq_start_ptr + s)
    present = (
        tl.load(mask_ptr + slot * mask_stride + vocab_start + cols, mask=inb, other=0)
        != 0
    )
    # the request's anchor (marked before the penalty in the unfused chain)
    anchor = tl.load(input_ids_ptr + start)
    present = present | (((cols + vocab_start) == anchor) & (anchor >= 0) & (anchor < vocab))
    # the drafts this row's context already holds: input ids start + 1 .. start + pos
    for k in tl.static_range(1, MAX_EXTRA + 1):
        tok = tl.load(input_ids_ptr + start + k, mask=k <= pos, other=-1)
        present = present | ((cols + vocab_start) == tok)
    ptrs = logits_ptr + row.to(tl.int64) * logits_stride + cols
    x = tl.load(ptrs, mask=inb).to(tl.float32)
    x = x - tl.where(present, p, 0.0)
    tl.store(ptrs, x.to(logits_ptr.dtype.element_ty), mask=inb)
    # request `row`'s anchor byte, by the program whose global column block holds it
    if row < num_seqs:
        a = tl.load(input_ids_ptr + tl.load(seq_start_ptr + row))
        a_slot = tl.load(slot_ptr + row).to(tl.int64)
        lo = vocab_start + tl.program_id(1) * BLOCK
        mine = (a >= lo) & (a < lo + BLOCK) & (a >= 0) & (a < vocab)
        tl.store(mask_ptr + a_slot * mask_stride + a, tl.full([], 1, tl.uint8), mask=mine)


@triton.jit
def _mark_tokens_kernel(
    tokens_ptr,
    tokens_stride,
    num_tokens,
    slot_ptr,
    mask_ptr,
    mask_stride,
    vocab,
    BLOCK: tl.constexpr,
):
    s = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    tok = tl.load(
        tokens_ptr + s * tokens_stride + offs, mask=offs < num_tokens, other=-1
    )
    slot = tl.load(slot_ptr + s).to(tl.int64)
    tl.store(
        mask_ptr + slot * mask_stride + tok,
        tl.full([BLOCK], 1, tl.uint8),
        mask=(tok >= 0) & (tok < vocab),
    )


@triton.jit
def _record_draft_kernel(
    ids_ptr, ctx_ptr, pos_ptr, rows, CTX: tl.constexpr, BLOCK: tl.constexpr
):
    # Each row's new draft id into its context (slot 1 + pos), then pos + 1.
    r = tl.arange(0, BLOCK)
    m = r < rows
    pos = tl.load(pos_ptr + r, mask=m, other=0)
    tok = tl.load(ids_ptr + r, mask=m, other=-1)
    tl.store(ctx_ptr + r * CTX + 1 + pos, tok, mask=m & (pos < CTX - 1))
    tl.store(pos_ptr + r, pos + 1, mask=m)


class DraftPresencePenalty:
    """ATOM_MTP_DRAFT_PRESENCE_PENALTY: the verifier's presence penalty on the
    draft passes' argmax.

    Row `r` of a draft pass is the step's `r`-th request. Before the argmax it
    loses the request's penalty on every token in its slot's mask (all it has
    emitted, this step's tokens included: they are marked before the drafter
    runs) and on the drafts already made this step, the set its verify row will
    penalize. The buffers are fixed, since the draft passes are recorded: `begin`
    stages a step's slots and penalties before the passes, each pass then
    penalizes and records its ids (`apply`, `record`), so a replayed mid-step
    reads how many drafts precede it from `pos`."""

    def __init__(self, state, max_rows: int, max_drafts: int, device):
        assert (
            max_drafts <= state.max_extra
        ), "the penalty kernel counts max_extra drafts"
        self.state = state
        self.max_rows = int(max_rows)
        self.ctx_width = int(max_drafts) + 1
        self.slots = torch.zeros(self.max_rows, dtype=torch.int32, device=device)
        self.penalties = torch.zeros(self.max_rows, dtype=torch.float32, device=device)
        self.ctx = torch.full(
            (self.max_rows * self.ctx_width,), -1, dtype=torch.int32, device=device
        )
        self.pos = torch.zeros(self.max_rows, dtype=torch.int32, device=device)
        self.row_seq = torch.arange(self.max_rows, dtype=torch.int32, device=device)
        self.seq_start = self.row_seq * self.ctx_width
        # ATOM_MTP_DRAFT_VOCAB: the draft logits' columns are a subset of the
        # vocabulary (`set_vocab`); None: the whole vocabulary.
        self.vocab = None
        self._draft_mask = self._draft_slots = self.mask_vocab = None

    def set_vocab(self, vocab) -> None:
        """Penalize draft logits over `vocab`'s columns (`draft_vocab.DraftVocab`),
        recorded drafts kept as column ids. The mask is read through
        `vocab.presence_view` when it serves (no per-step work), else each step's
        rows are gathered onto the columns (`stage_vocab`)."""
        self.vocab = vocab
        view = vocab.presence_view(self.state.mask)
        if view is not None:
            self._draft_mask, self._draft_slots = view, self.slots
            return
        dev = self.slots.device
        self.mask_vocab = torch.zeros(
            self.max_rows, vocab.size, dtype=torch.uint8, device=dev
        )
        # the gathered mask is indexed by row, so a row's slot is itself
        self._draft_mask = self.mask_vocab
        self._draft_slots = torch.arange(self.max_rows, dtype=torch.int32, device=dev)

    def stage_vocab(self, scheduled_bs: int) -> None:
        """With a draft vocabulary the presence view does not serve: after a step's
        slots are staged and its tokens marked (by `begin` or the fused verify
        epilogue) and before its draft passes, the step's rows' masks gathered onto
        the draft vocabulary's columns. A no-op otherwise."""
        if self.mask_vocab is None:
            return
        n = min(int(scheduled_bs), self.max_rows)
        if n > 0:
            self.vocab.gather_columns(
                self.state.mask, self.slots[:n], self.mask_vocab[:n]
            )

    @property
    def draft_mask(self) -> torch.Tensor:
        """The mask the draft logits' columns index (with a draft vocabulary: the
        presence view, or the step's gathered rows)."""
        return self.state.mask if self.vocab is None else self._draft_mask

    @property
    def draft_slots(self) -> torch.Tensor:
        """Each draft row's row of `draft_mask`."""
        return self.slots if self.vocab is None else self._draft_slots

    def begin(self, step: "PresencePenaltyStep | None", scheduled_bs: int):
        """A step's requests (`step`'s slots and penalties, rows in batch order)
        before its draft passes; no penalty without a step (prefill, none set)."""
        self.penalties.zero_()
        self.pos.zero_()
        self.ctx.fill_(-1)
        if step is None:
            return
        n = min(int(scheduled_bs), step.slots.numel(), self.max_rows)
        self.slots[:n].copy_(step.slots[:n])
        self.penalties[:n].copy_(step.penalties[:n])

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        """Subtract the penalties in place from a draft pass's `[rows, V]` logits
        (`[rows, size]` over a draft vocabulary's columns)."""
        rows = logits.shape[0]
        assert rows <= self.max_rows and logits.stride(1) == 1
        mask = self.draft_mask
        block = 4096
        _apply_presence_penalty_kernel[(rows, triton.cdiv(logits.shape[1], block))](
            logits,
            logits.stride(0),
            self.ctx,
            self.row_seq,
            self.pos,
            self.seq_start,
            self.draft_slots,
            self.penalties,
            mask,
            mask.stride(0),
            0,
            logits.shape[1],
            MAX_EXTRA=self.state.max_extra,
            BLOCK=block,
        )
        return logits

    def record(self, ids: torch.Tensor):
        """A draft pass's `[rows]` ids: they count for the passes after it. With a
        draft vocabulary, its column ids (the draft logits' columns)."""
        rows = ids.numel()
        _record_draft_kernel[(1,)](
            ids.view(-1),
            self.ctx,
            self.pos,
            rows,
            CTX=self.ctx_width,
            BLOCK=triton.next_power_of_2(max(rows, 2)),
        )


class PresencePenaltyStep:
    """One decode forward's rows: which request each logits row belongs to, its
    position in the request's query, and the requests' slots and penalties."""

    def __init__(self, state, slots, penalties, seq_start, row_seq, row_pos, input_ids):
        self.state = state
        self.slots = slots
        self.penalties = penalties
        self.seq_start = seq_start
        self.row_seq = row_seq
        self.row_pos = row_pos
        self.num_rows = row_seq.numel()
        self.input_ids = input_ids
        self._anchors_marked = False

    def _mark_anchors(self):
        # A decode query starts at the request's last emitted token: the first
        # token after prefill reaches the mask here, the rest are already in it.
        if self._anchors_marked:
            return
        self._anchors_marked = True
        if _HOSTFAST_PRESENCE:
            # index_select takes int32 indices; `seq_start` is int32.
            anchors = torch.index_select(self.input_ids, 0, self.seq_start)
        else:
            anchors = torch.index_select(self.input_ids, 0, self.seq_start.long())
        self._mark(anchors.view(-1, 1))

    def apply(self, logits: torch.Tensor, vocab_start: int = 0) -> torch.Tensor:
        """Subtract the penalties in place from `logits` `[rows, V_local]`, the
        vocab slice starting at `vocab_start` (a TP shard's or the whole vocab)."""
        rows = min(self.num_rows, logits.shape[0])
        nseq = self.seq_start.numel()
        if (
            _FUSED_ANCHORS
            and not self._anchors_marked
            and rows >= nseq
            and rows > 0
            and vocab_start == 0
            and logits.shape[1] == self.state.mask.shape[1]
        ):
            # the anchors' marks in the penalty launch (rows r < nseq mark request r's)
            self._anchors_marked = True
            assert logits.stride(1) == 1
            block = 4096
            _apply_presence_penalty_anchors_kernel[
                (rows, triton.cdiv(logits.shape[1], block))
            ](
                logits,
                logits.stride(0),
                self.input_ids,
                self.row_seq,
                self.row_pos,
                self.seq_start,
                self.slots,
                self.penalties,
                self.state.mask,
                self.state.mask.stride(0),
                vocab_start,
                logits.shape[1],
                nseq,
                self.state.mask.shape[1],
                MAX_EXTRA=self.state.max_extra,
                BLOCK=block,
            )
            return logits
        self._mark_anchors()
        if rows == 0:
            return logits
        assert logits.stride(1) == 1
        block = 4096
        _apply_presence_penalty_kernel[(rows, triton.cdiv(logits.shape[1], block))](
            logits,
            logits.stride(0),
            self.input_ids,
            self.row_seq,
            self.row_pos,
            self.seq_start,
            self.slots,
            self.penalties,
            self.state.mask,
            self.state.mask.stride(0),
            vocab_start,
            logits.shape[1],
            MAX_EXTRA=self.state.max_extra,
            BLOCK=block,
        )
        return logits

    def sampler_presence(self, logits: torch.Tensor):
        """ATOM_PRESENCE_IN_SAMPLER: aiter topk_topp_sample's ``presence`` (with
        ``anchor``) standing in for `apply` on these verify logits -- the same
        penalized values, made in the sampler's kernels, and the anchors' marks set
        by its select -- or None where `apply`'s fused-anchors launch would not be
        the one taken (then call `apply`)."""
        rows = min(self.num_rows, logits.shape[0])
        nseq = self.seq_start.numel()
        if (
            self._anchors_marked
            or rows < nseq
            or rows == 0
            or logits.shape[1] != self.state.mask.shape[1]
            or logits.stride(1) != 1
        ):
            return None
        self._anchors_marked = True
        return {
            "input_ids": self.input_ids,
            "row_seq": self.row_seq,
            "row_pos": self.row_pos,
            "seq_start": self.seq_start,
            "slots": self.slots,
            "penalties": self.penalties,
            "mask": self.state.mask,
            "max_extra": self.state.max_extra,
            "anchor": True,
        }

    def mark(self, tokens: torch.Tensor):
        """Record emitted tokens: `tokens` `[seqs, T]`, -1 where nothing was emitted."""
        self._mark_anchors()
        self._mark(tokens)

    def _mark(self, tokens: torch.Tensor):
        tokens = tokens.reshape(tokens.shape[0], -1)
        if tokens.shape[0] == 0:
            return
        assert tokens.stride(1) == 1
        _mark_tokens_kernel[(tokens.shape[0],)](
            tokens,
            tokens.stride(0),
            tokens.shape[1],
            self.slots,
            self.state.mask,
            self.state.mask.stride(0),
            self.state.mask.shape[1],
            BLOCK=triton.next_power_of_2(max(tokens.shape[1], 2)),
        )


class PresencePenaltyState:
    def __init__(self, vocab_size: int, max_num_seqs: int, max_extra: int, device):
        self.num_slots = 2 * max_num_seqs
        self.mask = torch.zeros(
            self.num_slots, vocab_size, dtype=torch.uint8, device=device
        )
        self.max_extra = max(int(max_extra), 1)
        self.device = device
        self._slot_of: OrderedDict = OrderedDict()
        self._free = list(range(self.num_slots - 1, -1, -1))
        self._pin_ring: list | None = None
        self._pin_next = 0
        self._fixed_rows: torch.Tensor | None = None
        # _FIXED_ROWS: the last decode step's rows, reused while the batch and
        # the slots are unchanged (`begin_step`)
        self._slot_calls = 0
        self._last_rows = None

    def _pinned_staging(self, n: int):
        """The next pinned int32 host buffer of the ring (and its numpy view),
        at least ``n`` long."""
        ring = self._pin_ring
        if ring is None or ring[0][1].shape[0] < n:
            # Rows a step: 3 per request + 2 per query token (<= max_extra + 1).
            cap = max(n, 3 * self.num_slots + 2 * self.num_slots * (self.max_extra + 1))
            ring = []
            for _ in range(_PINNED_RING):
                t = torch.empty(cap, dtype=torch.int32, pin_memory=True)
                ring.append((t, t.numpy()))
            self._pin_ring = ring
            self._pin_next = 0
        slot = ring[self._pin_next]
        self._pin_next = (self._pin_next + 1) % _PINNED_RING
        return slot

    def _slots_for(self, req_ids) -> np.ndarray:
        """Each request's slot, allocating (and clearing) those not yet seen;
        recycles the least recently scheduled request outside this batch."""
        in_batch = set(req_ids)
        self._slot_calls += 1
        slots = np.empty(len(req_ids), dtype=np.int32)
        fresh = []
        for i, rid in enumerate(req_ids):
            slot = self._slot_of.get(rid)
            if slot is None:
                if not self._free:
                    for old in self._slot_of:
                        if old not in in_batch:
                            self._free.append(self._slot_of.pop(old))
                            break
                slot = self._free.pop()
                self._slot_of[rid] = slot
                fresh.append(slot)
            else:
                self._slot_of.move_to_end(rid)
            slots[i] = slot
        if fresh:
            idx = torch.tensor(fresh, dtype=torch.long).to(
                self.device, non_blocking=True
            )
            self.mask.index_fill_(0, idx, 0)
        return slots

    def begin_step(self, batch, input_ids: torch.Tensor):
        """The step's penalty rows, or None when no request in it has a penalty.
        Requests are given slots on every step that schedules them, prefill too,
        so their first decode finds a cleared mask; only decode steps penalize."""
        pens = getattr(batch, "presence_penalties", None)
        if pens is None or batch.is_dummy_run or not np.any(pens != 0):
            return None
        if _FIXED_ROWS and batch.total_tokens_num_prefill == 0:
            # The same requests, query lengths and penalties as the last decode
            # step, and no slot handed out since: the same rows, already in the
            # fixed buffer, and the slots' order already this batch's.
            last = self._last_rows
            key = (
                tuple(batch.req_ids),
                np.asarray(batch.num_scheduled_tokens).tobytes(),
                np.asarray(pens, dtype=np.float32).tobytes(),
            )
            if (
                last is not None
                and last[0] == key
                and last[1] == self._slot_calls
                and last[2] is self._fixed_rows
            ):
                return PresencePenaltyStep(self, *last[3], input_ids)
        slots = self._slots_for(batch.req_ids)
        if batch.total_tokens_num_prefill > 0:
            return None
        q = np.asarray(batch.num_scheduled_tokens, dtype=np.int32)
        if q.max() - 1 > self.max_extra:
            raise ValueError(
                f"presence_penalty: {q.max()} query tokens a request, the kernel "
                f"counts at most {self.max_extra} drafts"
            )
        seq_start = np.zeros(len(q), dtype=np.int32)
        np.cumsum(q[:-1], out=seq_start[1:])
        row_seq = np.repeat(np.arange(len(q), dtype=np.int32), q)
        row_pos = np.arange(int(q.sum()), dtype=np.int32) - np.repeat(seq_start, q)
        if _HOSTFAST_PRESENCE:
            parts = (
                slots,
                np.asarray(pens, dtype=np.float32).view(np.int32),
                seq_start,
                row_seq,
                row_pos,
            )
            total = sum(len(p) for p in parts)
            host, host_np = self._pinned_staging(total)
            o = 0
            for p in parts:
                host_np[o : o + len(p)] = p
                o += len(p)
            if _FIXED_ROWS:
                fixed = self._fixed_rows
                if fixed is None or fixed.numel() < host.numel():
                    fixed = self._fixed_rows = torch.empty(
                        host.numel(), dtype=torch.int32, device=self.device
                    )
                dev = fixed[:total]
                dev.copy_(host[:total], non_blocking=True)
            else:
                from atom.utils import late_pack

                if late_pack.opened_early():
                    # ATOM_PROLOGUE_EARLY_PACK: in the step's single upload
                    dev = torch.empty(total, dtype=torch.int32, device=self.device)
                    late_pack.add(dev, host[:total])
                else:
                    dev = host[:total].to(self.device, non_blocking=True)
        else:
            host = torch.from_numpy(
                np.concatenate(
                    [
                        slots,
                        np.asarray(pens, dtype=np.float32).view(np.int32),
                        seq_start,
                        row_seq,
                        row_pos,
                    ]
                )
            ).pin_memory()
            dev = host.to(self.device, non_blocking=True)
        bs, n = len(q), len(row_seq)
        views = (
            dev[:bs],
            dev[bs : 2 * bs].view(torch.float32),
            dev[2 * bs : 3 * bs],
            dev[3 * bs : 3 * bs + n],
            dev[3 * bs + n :],
        )
        if _FIXED_ROWS and _HOSTFAST_PRESENCE:
            self._last_rows = (key, self._slot_calls, self._fixed_rows, views)
        return PresencePenaltyStep(self, *views, input_ids)
