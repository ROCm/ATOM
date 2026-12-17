# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The per-token integers of a decode step the mono kernels read, each in one
launch: each token's window ring row (K1 writes its KV row there) and its window key
metadata (K2a's attention, ``attention._keys``): a target verify step's
(``write_step_meta``; as a torch chain these were ~19 elementwise kernels a
step), with the FP4 score stage's FULL-layer task plan a ratio, and a DSpark
draft block's (``write_draft_step_meta``, with its rows' positions). Both
launch the standalone indexer's kernel (``metadata._step_meta_kernel``: its
``SHARES`` and ``DRAFT`` modes)."""

import triton

from atom.mono.dsa_indexer import plan as ip
from atom.mono.dsa_indexer.metadata import KMETA, _step_meta_kernel
from atom.mono.plan.execution import BLOCKS

# programs a ratio's walk plan is split over, each laying out BLOCKS / WALK_PARTS
# CTAs' tasks: one program's [BLOCKS, rows] task table grew with the rows on a
# single CU (the fastest of 1 / 4 / 8 / 16 parts measured at every width)
WALK_PARTS = 16


def write_step_meta(
    step, geometry, window, ring_rel, key_meta, walk_plans, walk_rows, tp=1, rank=0
) -> None:
    """``ring_rel`` [S] int32: each token's window row before the layer's ring
    start, -1 for a pad row. ``key_meta`` [S, KMETA] int32: its first window
    position, window count (0 for a pad), block table offset and slot row base.
    ``walk_plans``: ratio -> [BLOCKS + rows, 4] int32, the FP4 score stage's
    FULL-layer tasks over this step's rows (``plan.fill_walk_plan``), then
    each row's share on ``rank`` of ``tp`` (``plan.fill_shares``); none
    on the FP8 plane. ``walk_rows``: (first row, rows) the plans cover."""
    n = ring_rel.shape[0]
    walk_lo, walk_n = walk_rows
    # a step's decisions (a request's split, the prefilter word) are the
    # rows' the plan covers: ranks that split a row's columns all decide on
    # every row alike
    assert tp == 1 or (walk_lo, walk_n) == (0, n), (tp, walk_rows, n)
    assert key_meta.shape == (n, KMETA) and key_meta.is_contiguous()
    # a piece a row at most, and each needs a task of its own: else the width
    # search never ends
    assert n < BLOCKS or not walk_plans, n
    assert all(p.shape[0] >= BLOCKS + n for p in walk_plans.values())
    ratios = tuple(walk_plans)
    _step_meta_kernel[(1 + len(ratios) * WALK_PARTS,)](
        step.batch_ids,
        step.slots,
        step.positions,
        ring_rel,
        key_meta,
        window.slot_rows,
        window.ring_slots,
        geometry.window_size,
        n,
        walk_plans=tuple(walk_plans.values()),
        walk_lo=walk_lo,
        walk_hi=walk_lo + walk_n,
        table_stride=step.block_tables.stride(0),
        BLOCK=triton.next_power_of_2(n),
        RATIOS=ratios,
        PLAN_CTAS=WALK_PARTS,
        SHARES=True,
        SPLITS=tuple(ip.splits(tp, r) for r in ratios),
        WALK_ROWS=ip.NARROW_WALK_ROWS,
        WORLD=tp,
        RANK=rank,
    )


def write_draft_step_meta(
    anchors,
    slots,
    scheduled_tokens_gpu,
    num_slots,
    geometry,
    window,
    positions,
    ring_rel,
    key_meta,
) -> None:
    """The DSpark draft blocks of ``anchors``' requests, request after request,
    ``width`` = rows / requests rows each: a block's rows sit at anchor + 1 ..
    anchor + width (``positions`` int64), their keys go to its slot's ring at
    those positions (``ring_rel``: the ring has window + width slots, so they
    never overwrite the window), and every row sees its request's window up to
    the anchor and all of its block (``key_meta``). A token past the pass's
    ``scheduled_tokens_gpu`` (``Context.scheduled_tokens_gpu``), or of a request
    whose slot is not one of the pool's ``num_slots``, writes and reads no key
    (``ring_rel`` -1, count 0)."""
    n = ring_rel.shape[0]
    requests = anchors.numel()
    width = n // requests
    assert width * requests == n and slots.numel() >= requests
    assert key_meta.shape == (n, KMETA) and key_meta.is_contiguous()
    assert window.ring_slots >= geometry.window_size + width
    _step_meta_kernel[(1,)](
        None,
        slots,
        positions,
        ring_rel,
        key_meta,
        window.slot_rows,
        window.ring_slots,
        geometry.window_size,
        n,
        anchors=anchors,
        scheduled_tokens=scheduled_tokens_gpu,
        draft_width=width,
        num_slots=num_slots,
        BLOCK=triton.next_power_of_2(n),
        DRAFT=True,
    )
