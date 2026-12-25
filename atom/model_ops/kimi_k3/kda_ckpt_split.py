# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Kimi-K3.1's prefill checkpoints, written by cutting the recurrence at them.

FlashKDA keeps only final states, so the head path re-runs each interior
checkpoint's head, ``[cu[row], cu[row] + off)`` from the row's initial state,
as one more varlen sequence through the gathered state: a 1025-token prefill
whose prompt-end anchor sits at 1024 runs 2049 tokens of recurrence.

Here the step's tokens are cut into blocks at the interior checkpoints and
each block runs FlashKDA on the paged state, so a block starts from the state
the block before it left in the rows' runtime slots. Right after the block
that ends at a cut, the checkpoints there are copied out of those slots by the
shared writer's end-target path, conv window and all. The recurrence runs each
token once, and nothing is gathered or scattered.

Every block is a varlen call. FlashKDA would read each call's sequence bounds
back from ``cu_seqlens`` (a host sync per block), so the builder hands it the
bounds it planned as ``cu_seqlens_cpu``.

The blocks give the head path's bits when no call is segmented, every cut is on
FlashKDA's chunk grid and the pass-C route is the same for both; elsewhere the
segments a cut moves change the rounding (same order of error against fp32).

A block of at most `TAIL_RECURRENT_MAX_TOKENS` tokens per row whose rows all
resume a state -- typically the tail after a prompt-end anchor -- runs on the
fp32 token recurrence KDA decode uses instead of FlashKDA.
"""

from __future__ import annotations

from itertools import pairwise
from typing import NamedTuple

import torch

from atom.model_ops.fla_ops.fused_sigmoid_gating import (
    fused_sigmoid_gating_delta_rule_update,
)
from atom.model_ops.fla_ops.state_checkpoint import write_state_checkpoints

#: Longest block (per row) that runs on the token recurrence. Measured on
#: MI355X (Kimi-K3.1, TP8): a FlashKDA call costs 22-24 us whatever the block
#: length, the token recurrence 10.5 us at 1 token, 21.1 at 8, 33.2 at 16; so
#: the recurrence is the faster up to about 8 tokens, and 6 keeps a margin
#: below that. Its fp32 state is also closer to an fp32 reference (tail-block
#: error 4.40e-3 -> 3.36e-3 at 8193 tokens).
TAIL_RECURRENT_MAX_TOKENS = 6
#: Keys of the int32 lists `plan_checkpoint_split` adds to the step's transfer.
_LISTS = (
    "split_slots",
    "split_has_initial_state",
    "split_cu",
    "split_ck_rows",
    "split_ck_slots",
    "split_ck_offs",
    "split_ck_is_end",
    "split_ck_runtime",
)


class SplitBlock:
    """One recurrence call, FlashKDA or (``tail_state_indices``) the token
    recurrence: tokens ``[start, end)`` of the step."""

    def __init__(
        self,
        start,
        end,
        cu_seqlens,
        cu_seqlens_cpu,
        state_indices,
        has_initial_state,
        checkpoints,
        tail_state_indices=None,
    ):
        self.start, self.end = start, end
        #: ``(2, num_rows, TAIL_RECURRENT_MAX_TOKENS)`` read/write state slots
        #: when the block runs on the token recurrence, else None.
        self.tail_state_indices = tail_state_indices
        self.cu_seqlens = cu_seqlens
        #: ``cu_seqlens`` on the host, for FlashKDA to plan from.
        self.cu_seqlens_cpu = cu_seqlens_cpu
        self.state_indices = state_indices
        self.has_initial_state = has_initial_state
        #: `write_state_checkpoints`' rows, slots, offs, is_end, runtime_slots
        #: for the targets this block ends on, or None.
        self.checkpoints = checkpoints


class CheckpointSplit:
    def __init__(self, blocks):
        self.blocks = tuple(blocks)


class _HostBlock(NamedTuple):
    start: int
    end: int
    #: Each row's ``(start, end)`` within the block.
    bounds: tuple[tuple[int, int], ...]
    num_targets: int
    #: The tail table's width (`TAIL_RECURRENT_MAX_TOKENS`) when the block runs
    #: on the token recurrence, else 0.
    tail_width: int = 0


class CheckpointSplitPlan:
    """The host half: `values` go into the builder's one transfer, and `bind`
    turns their device slices into a `CheckpointSplit`."""

    def __init__(self, blocks, values):
        self.blocks, self.values = blocks, values

    def bind(self, tensors: dict[str, torch.Tensor]) -> CheckpointSplit:
        has_initial_state = tensors["split_has_initial_state"] != 0
        ck = [tensors[name] for name in _LISTS[3:]]
        blocks, row, target, tail_at = [], 0, 0, 0
        for b in self.blocks:
            tail_state_indices = None
            if b.tail_width:
                n = 2 * len(b.bounds) * b.tail_width
                tail_state_indices = tensors["split_tail"][tail_at : tail_at + n].view(
                    2, -1, b.tail_width
                )
                tail_at += n
            rows = slice(row, row + len(b.bounds))
            targets = slice(target, target + b.num_targets)
            cu_seqlens = tensors["split_cu"][row + len(blocks) :][: len(b.bounds) + 1]
            cu_seqlens_cpu = torch.tensor(
                [0, *(e for _, e in b.bounds)], dtype=torch.int32
            )
            blocks.append(
                SplitBlock(
                    start=b.start,
                    end=b.end,
                    cu_seqlens=cu_seqlens,
                    cu_seqlens_cpu=cu_seqlens_cpu,
                    state_indices=tensors["split_slots"][rows],
                    has_initial_state=has_initial_state[rows],
                    checkpoints=(
                        tuple(t[targets] for t in ck) if b.num_targets else None
                    ),
                    tail_state_indices=tail_state_indices,
                )
            )
            row += len(b.bounds)
            target += b.num_targets
        return CheckpointSplit(blocks)


def plan_checkpoint_split(targets, batch) -> CheckpointSplitPlan | None:
    """Blocks for this step's `midstep_checkpoint_targets`, or None where the
    head re-run stays.

    Interior targets cut the step; end targets are written after the last
    block, when every row's slot holds its final state. None when there is no
    interior target, or when a row has no state slot of its own or has no
    tokens (FlashKDA numbers only the sequences that have chunks). The builder
    plans no split for a step that forks a state.
    """
    scheduled = [int(n) for n in batch.num_scheduled_tokens]
    if list(batch.state_rows) != list(range(len(scheduled))) or 0 in scheduled:
        return None
    starts = [0]
    for n in scheduled:
        starts.append(starts[-1] + n)
    interior = [t for t in targets if not t[3]]
    cuts = sorted({starts[row] + off for row, _, off, _, _ in interior})
    if not cuts:
        return None
    slots = [int(s) for s in batch.state_slots_committed]
    cached = [int(n) for n in batch.num_cached_tokens]
    values = {name: [] for name in _LISTS}
    blocks = []
    for lo, hi in pairwise([0, *cuts, starts[-1]]):
        rows = [
            r for r in range(len(scheduled)) if starts[r] < hi and lo < starts[r + 1]
        ]
        bounds = tuple(
            (max(lo, starts[r]) - lo, min(hi, starts[r + 1]) - lo) for r in rows
        )
        values["split_cu"] += [0, *(e for _, e in bounds)]
        resumes = [int(cached[r] > 0 or lo > starts[r]) for r in rows]
        for r, resume in zip(rows, resumes):
            values["split_slots"].append(slots[r])
            values["split_has_initial_state"].append(resume)
        longest = max(e - s for s, e in bounds)
        # One width for every tail block: the recurrence's index stride is a
        # compile-time constant, so a width per tail length would compile a
        # kernel per length mid-serving. Each row's length comes from cu_seqlens.
        tail_width = (
            TAIL_RECURRENT_MAX_TOKENS
            if all(resumes) and longest <= TAIL_RECURRENT_MAX_TOKENS
            else 0
        )
        if tail_width:
            # The recurrence reads column 0's slot and writes column t's after
            # token t; -1 skips the write (and pads past the row's length).
            idx = values.setdefault("split_tail", [])
            for r in rows:
                idx += [slots[r]] * tail_width
            for r, (s, e) in zip(rows, bounds):
                idx += [-1] * (e - s - 1) + [slots[r]] + [-1] * (tail_width - (e - s))
        if hi == starts[-1]:
            here = [t for t in targets if t[3]]
        else:
            here = [t for t in interior if starts[t[0]] + t[2] == hi]
        for row, dst, off, _, runtime in here:
            values["split_ck_rows"].append(row)
            values["split_ck_slots"].append(dst)
            values["split_ck_offs"].append(off)
            values["split_ck_is_end"].append(1)
            values["split_ck_runtime"].append(runtime)
        blocks.append(_HostBlock(lo, hi, bounds, len(here), tail_width))
    return CheckpointSplitPlan(blocks, values)


def run_checkpoint_split(
    layer,
    q,
    k,
    v,
    gate,
    beta,
    kda_metadata,
    mixed_qkv,
    conv_state,
    ssm_state,
    split: CheckpointSplit,
) -> torch.Tensor:
    """A split step's recurrence, final states and checkpoints, in place of
    the eager prefill's head re-run; returns ``(1, num_tokens, num_heads,
    head_dim)``.

    A block's checkpoints are written before the next block runs: that block
    moves the same runtime slots past them.
    """
    out = torch.empty_like(v)
    beta = beta.float()  # once for every block
    query_start_loc = kda_metadata.non_spec_query_start_loc
    for block in split.blocks:
        tokens = slice(block.start, block.end)
        if block.tail_state_indices is not None:
            fused_sigmoid_gating_delta_rule_update(
                A_log=layer.A_log,
                a=gate[:, tokens],
                b=beta[:, tokens],
                dt_bias=layer.dt_bias,
                q=q[:, tokens],
                k=k[:, tokens],
                v=v[:, tokens],
                o=out[0, tokens],
                initial_state=ssm_state,
                inplace_final_state=True,
                cu_seqlens=block.cu_seqlens,
                ssm_state_indices=block.tail_state_indices[1],
                ssm_state_indices_in=block.tail_state_indices[0],
                use_qk_l2norm_in_kernel=True,
                is_kda=True,
                lower_bound=layer._kda_gate_lower_bound,
            )
        else:
            layer._chunk_kda(
                *(x[:, tokens] for x in (q, k, v, gate, beta)),
                output_final_state=False,
                cu_seqlens=block.cu_seqlens,
                cu_seqlens_cpu=block.cu_seqlens_cpu,
                out=out[:, tokens],
                state_cache=ssm_state,
                state_indices=block.state_indices,
                has_initial_state=block.has_initial_state,
            )
        if block.checkpoints is not None:
            write_state_checkpoints(
                ssm_state,
                ssm_state,
                mixed_qkv,
                conv_state,
                *block.checkpoints,
                query_start_loc,
                query_start_loc,
                chunk_size=1,
                conv_state_len=kda_metadata.ssm_conv_state_len,
            )
    return out
