# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""One request's verify step, prepared before the host knows what the verify
before it accepted (``ATOM_KIMI_DEVICE_VERDICT``).

`batch.context_lens` still counts the drafts the last verify rejected, and the
host takes them off (`tokenIDProcessor.verify_ctx_lens`). Waiting for that count
puts a step's whole preparation behind the forward before it, with the device
idle meanwhile: 0.45 ms of a 9 ms Kimi-K3.1 step.

Here the host stages what depends on the count for every value it can have, one
table row each, beside the metadata it stages as if nothing had been rejected.
Behind the upload one launch stores over that metadata the row which the verdict,
still on the device, names. The device derives nothing: every row is the host's
own arithmetic (`stage_decode`, `WindowRingPlanner.stage`,
`prepare_num_accepted_tokens`) at that row's context.

Served: a step of one request with its full span of drafts, right behind a verify
or a prefill of the same request (a prefill rejects nothing, so the zero counts it
is staged with are right). Every other step waits for the status as before.
"""

from __future__ import annotations

import logging
from functools import cached_property
from typing import NamedTuple

import numpy as np
import torch
import triton
import triton.language as tl

from atom.distributed.dcp_layout import (
    dcp_local_index,
    dcp_owner_rank,
    get_dcp_local_seq_lens,
)
from atom.spec_decode.draft_window import DraftWindow
from atom.utils import CpuGpuBuffer, envs

logger = logging.getLogger("atom")

TABLE = "verdict_rows"  # the table's name among the forward's buffers


@triton.jit
def _take_row_kernel(
    table,
    anchor,
    members,
    DRAFTS: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Program m: member m (int64 address, first column, columns, bytes an entry) takes
    its columns of ``table``'s row for the drafts rejected; ``anchor`` is the row of the
    request's last accepted token in its verify, so the drafts accepted."""
    member = members + 4 * tl.program_id(0)
    address, first = tl.load(member), tl.load(member + 1)
    columns, itemsize = tl.load(member + 2), tl.load(member + 3)
    rejected = DRAFTS - tl.load(anchor).to(tl.int64)
    i = tl.arange(0, BLOCK)
    row = tl.load(table + rejected * WIDTH + first + i, mask=i < columns, other=0)
    if itemsize == 8:
        tl.store(address.to(tl.pointer_type(tl.int64)) + i, row, mask=i < columns)
    else:
        target = address.to(tl.pointer_type(tl.int32)) + i
        tl.store(target, row.to(tl.int32), mask=i < columns)


class Step(NamedTuple):
    request: int
    drafts: int  # 0: a prefill that yields the request's first token


class DeviceVerdict:
    """The builder's side of a step that takes its counts on the device."""

    def __init__(self, builder) -> None:
        self.builder = builder
        self.step: Step | None = None  # this forward, if the next one may follow it
        self.anchor = None  # its own verdict, once committed
        self.source = None  # the verdict this forward's metadata takes its row by
        self.moves_counts = False  # whether that row moves the sparse key counts
        self.members: dict = {}  # layout -> `_take_row_kernel`'s members
        self.layout = ()
        self.served = 0
        self.cursor = None  # _CHECK: (slot, record cursor) behind the last forward

    @classmethod
    def declare(cls, builder) -> DeviceVerdict | None:
        """The builder's, with the table among the runner's buffers; None when off."""
        if not envs.ATOM_KIMI_DEVICE_VERDICT or not builder.use_spec_decode:
            return None
        runner = builder.model_runner
        rows = builder.num_spec + 1
        runner.forward_vars[TABLE] = CpuGpuBuffer(
            rows,
            # Per token: position, slot, local length, sparse prefix, two index
            # bounds, the draft's slot. Per request: five values.
            7 * rows + 5,
            dtype=torch.int64,
            device=builder.device,
            publication_group=TABLE,
        )
        return cls(builder)

    @property
    def on(self) -> bool:
        return self.source is not None

    @cached_property
    def refusal(self) -> str | None:
        """Why this deployment's steps all wait for the status; asked at the first
        step, when the runner is complete."""
        runner, config = self.builder.model_runner, self.builder.model_runner.config
        if not runner.tokenID_processor.is_deferred_out:
            why = "output is not deferred"
        elif config.pipeline_parallel_size > 1:
            why = "pipeline parallelism"
        elif config.prefill_context_parallel_size > 1:
            why = "prefill context parallelism"
        elif config.parallel_config.data_parallel_size > 1:
            why = "data parallelism"
        elif getattr(self.builder, "kv_format", None) is not None:
            why = "a KV format with rows of its own"
        elif not runner.graphs_off and 1 not in runner.capture_sizes:
            why = "no recorded step of one request"
        else:
            why = None
        logger.info("Device verdict: %s", "on" if why is None else f"off ({why})")
        return why

    # ---- the forwards -------------------------------------------------------

    def consumes(self, batch, max_seqlen_q: int) -> bool:
        """`AttentionMetadataBuilder.consumes_device_verdict`."""
        now = self._step(batch, max_seqlen_q)
        yes, self.source = self._answer(now)
        self.step, self.anchor = now, None
        return yes

    def expects(self, batch) -> bool:
        """Whether this step will take its row on the device, asked ahead of
        `consumes` and without a trace: a step of the full span of drafts."""
        now = self._step(batch, int(batch.num_spec_step) + 1)
        return self._answer(now)[1] is not None

    def _answer(self, now: Step | None):
        """(`consumes`' answer, the verdict the step takes its row by) for step
        ``now`` behind the last one."""
        before, anchor = self.step, self.anchor
        if now is None or not now.drafts or before is None:
            return False, None
        if before.request != now.request or self.refusal is not None:
            return False, None
        if not before.drafts:
            return True, None
        if before.drafts != now.drafts or anchor is None:
            return False, None
        return True, anchor

    @staticmethod
    def _step(batch, max_seqlen_q: int) -> Step | None:
        if batch.is_dummy_run or batch.total_seqs_num != 1:
            return None
        request = batch.req_ids[0]
        if batch.total_seqs_num_prefill:
            return Step(request, 0) if batch.produces_output() else None
        drafts = int(batch.num_spec_step)
        if (
            not drafts
            or max_seqlen_q != drafts + 1
            or int(batch.num_scheduled_tokens[0]) != drafts + 1
            or any(batch.is_first_decode_without_local_prefill)
            or getattr(batch, "replaying", None)
        ):
            return None
        return Step(request, drafts)

    def stage(self, batch, running_bs: int, running_tokens: int, group) -> None:
        """Behind the builder's own staging: the table, into ``group``'s upload."""
        if not self.on:
            return
        rows = self.step.drafts + 1
        if (running_bs, running_tokens) != (1, rows):
            raise RuntimeError(
                f"device verdict: a step of one request and {rows} rows runs at "
                f"{running_bs} requests and {running_tokens} rows"
            )
        table = self.builder.model_runner.forward_vars[TABLE]
        layout, at = [], 0
        for name, first, values in self._columns(batch, rows):
            table.np[:, at : at + values.shape[1]] = values
            layout.append((name, first, at, values.shape[1]))
            at += values.shape[1]
            if name == "sparse_kv_indptr":
                self.moves_counts = bool((values != values[0]).any())
        self.layout = tuple(layout)
        group.set_count(table, rows)

    def settle(self) -> None:
        """Behind the upload and ahead of its first reader: the verdict's row."""
        if not self.on:
            return
        table = self.builder.model_runner.forward_vars[TABLE].gpu
        members = self._members()
        _take_row_kernel[(members.shape[0],)](
            table,
            self.source,
            members,
            DRAFTS=self.step.drafts,
            WIDTH=table.shape[1],
            BLOCK=triton.next_power_of_2(self.step.drafts + 1),
            num_warps=1,
        )
        self.served += 1

    def committed(self, anchors) -> None:
        """Behind this forward's verdict, whose anchor rows these are
        (`commit_speculative_state`): the next step's."""
        if envs.ATOM_KIMI_DEVICE_VERDICT_CHECK:
            if self.on:
                self.check()
            self.cursor = self._read_cursor()
        if self.step is not None and self.step.drafts and anchors is not None:
            self.anchor = anchors

    # ---- what the count moves -----------------------------------------------

    def _columns(self, batch, rows: int):
        """``(name, first entry, [rows, entries] values)`` of everything the count
        moves, row r at the context left when r drafts were rejected."""
        from atom.model_ops.attentions.aiter_mla import cdiv, decode_row_ends

        b, runner = self.builder, self.builder.model_runner
        var, page = runner.forward_vars, runner.block_size
        world, rank = b.dcp_world_size, b.dcp_rank
        chunk = b.cp_kv_cache_interleave_size
        blocks = var["block_tables"].np[0].astype(np.int64)
        ctx = int(batch.context_lens[0]) - np.arange(rows, dtype=np.int64)
        positions = ctx[:, None] - rows + np.arange(rows)
        yield "context_lens", 0, ctx[:, None]
        yield "positions", 0, positions
        if world > 1:
            entry = positions // (page * world)
            offset = dcp_local_index(positions, world, chunk) % page
            mine = dcp_owner_rank(positions, world, chunk) == rank
            slots = np.where(mine, blocks[entry] * page + offset, -1)
            local = get_dcp_local_seq_lens(ctx, world, rank, chunk)
            yield "g_kv_indptr", 1, ctx[:, None]
            if b.block_size != 1:
                last = local % b.block_size
                full = np.where(local > 0, b.block_size, 0)
                last = np.where(last == 0, full, last)
                yield "kv_last_page_lens", 0, last[:, None]
        else:
            slots, local = blocks[positions // page] * page + positions % page, ctx
        yield "slot_mapping", 0, slots
        yield "kv_indptr", 1, cdiv(local, b.block_size)[:, None]
        if b._publishes_dcp_local_lens:
            seen = np.maximum(positions + 1, 0)
            local = get_dcp_local_seq_lens(seen, world, rank, chunk)
            yield "dcp_local_context_lens", 0, local
        if b.is_sparse:
            counts = b._sparse_selected_counts(np.maximum(positions + 1, 0))
            yield "sparse_kv_indptr", 1, np.cumsum(counts, axis=1)
        longest = runner.config.max_model_len
        if b._decode_reads_row_ends():
            ends = decode_row_ends(positions, b.index_kpool, longest)
            yield "index_row_ends", 0, ends
        if b.index_kpool > 1:
            ends = decode_row_ends(positions - 1, b.index_kpool, longest)
            yield "index_mtp_row_ends", 0, ends
        if "draft_ctx_slots" in var:
            yield "draft_ctx_slots", 0, self._draft_slots(batch, positions, blocks)
        yield "num_accepted_tokens", 0, rows - np.arange(rows)[:, None]

    def _draft_slots(self, batch, positions, blocks):
        """`_stage_draft_ctx_slots` at ``positions``."""
        if self.builder.ring_planner is None:
            entry = self.builder.model_runner.draft_kv_builder.kv_pool.entry_tokens
            return blocks[positions // entry] * entry + positions % entry
        ring = self.builder.ring_planner.ring.ring_tokens
        slot = int(DraftWindow.request_slots(batch, 1)[0])
        return slot * ring + positions % ring if slot >= 0 else positions * 0 - 1

    def _target(self, name: str, first: int, entries: int) -> torch.Tensor:
        held = self.builder.model_runner.forward_vars[name]
        held = held.gpu if isinstance(held, CpuGpuBuffer) else held
        return held[first : first + entries]

    def _members(self) -> torch.Tensor:
        """`_take_row_kernel`'s members for this step's layout; the buffers' addresses
        are fixed for the runner's life."""
        if self.layout not in self.members:
            table = []
            for name, first, at, entries in self.layout:
                target = self._target(name, first, entries)
                if target.dtype not in (torch.int32, torch.int64):
                    raise TypeError(f"device verdict: {name} is {target.dtype}")
                table.append((target.data_ptr(), at, entries, target.element_size()))
            self.members[self.layout] = torch.tensor(
                table, dtype=torch.int64, device=self.builder.device
            )
        return self.members[self.layout]

    def check(self) -> None:
        """What this forward read against the host's own values, now that the status is
        here (``ATOM_KIMI_DEVICE_VERDICT_CHECK``: a wait for the device every step)."""
        runner = self.builder.model_runner
        rejected = int(runner.tokenID_processor.num_rejected[0])
        table = runner.forward_vars[TABLE].np
        for name, first, at, entries in self.layout:
            held = self._target(name, first, entries).cpu().numpy()
            want = table[rejected, at : at + entries]
            if not np.array_equal(held, want):
                raise RuntimeError(
                    f"device verdict, step {self.served}: {name} is {held.tolist()} on "
                    f"the device and {want.tolist()} on the host, {rejected} rejected"
                )
            staged = runner.forward_vars[name]
            if isinstance(staged, CpuGpuBuffer):
                staged = staged.np[first : first + entries]
                if not np.array_equal(staged, table[0, at : at + entries]):
                    raise RuntimeError(
                        f"device verdict, step {self.served}: {name} staged as "
                        f"{staged.tolist()}, row 0 {table[0, at : at + entries].tolist()}"
                    )
        self._check_cursor(rejected)
        side = getattr(runner, "side_staging", None)
        if side is not None:
            side.check()
        if self.served % 256 == 0:
            beside = ""
            if side is not None:
                beside = (
                    f", {side.steps} staged beside the draft, {side.unfilled} of them"
                    " with its ids in place"
                )
            logger.info("Device verdict: %d steps checked%s", self.served, beside)

    def _read_cursor(self):
        # None ahead of the caches (a warmup), and without ReplaySSM
        cursors = getattr(self.builder.model_runner, "replayssm_write_pos", None)
        if cursors is None:
            return None
        slot = int(self.builder.non_spec_state_indices_tensor.np[0])
        return slot, int(cursors[slot])

    def _check_cursor(self, rejected: int) -> None:
        """The record cursor moved once, from where the last forward left it, by the
        rows its verdict kept (`_gdn_spec_decode_tail_kernel`)."""
        before, now = self.cursor, self._read_cursor()
        if before is None or now is None or before[0] != now[0]:
            return
        b, at = self.builder, before[1]
        full = at + 2 * b.replayssm_max_query_len > b.replayssm_cache_len
        kept = self.step.drafts + 1 - rejected
        want = 0 if at < 0 else (0 if full else at) + kept
        if now[1] != want:
            raise RuntimeError(
                f"device verdict, step {self.served}: the record cursor went from {at} to "
                f"{now[1]}, not to {want}, {rejected} rejected"
            )
