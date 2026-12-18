# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The block pass's ring metadata as the torch chain it was before
`atom.spec_decode.dspark_fused_prep.ring_block_meta` fused it: the reference
the kernel is checked against (`tests/gpu/test_dspark_fused_prep.py`) and
the arithmetic the CPU simulation of a request's life runs
(`test_dspark_window_ring.py`).
"""

from __future__ import annotations

import torch


def ring_block_slots(
    row_slots: torch.Tensor,  # [bs] state slot per block request, -1 for none
    block_positions: torch.Tensor,  # [bs, T]
    scheduled_bs: int,
    ring_tokens: int,
    out: torch.Tensor,  # [bs, T] int64
) -> None:
    """The block rows' ring slots; -1 for pad rows (the store kernel's drop)."""
    s = row_slots.to(out.dtype).view(-1, 1)
    torch.add(s * ring_tokens, torch.remainder(block_positions, ring_tokens), out=out)
    out.masked_fill_(s < 0, -1)
    out[scheduled_bs:].fill_(-1)


def ring_window_avail(
    tags: torch.Tensor,  # [slots, R] int32
    row_slots: torch.Tensor,  # [bs]
    anchors: torch.Tensor,  # [bs] each request's last context position
    window: int,
) -> torch.Tensor:
    """Per request, the first position from which every context position up
    to the anchor is tagged in its ring, over the keys block row 0 reads
    (``[anchor + 2 - W, anchor]``). Equal to the window's start when nothing
    is missing."""
    ring_tokens = tags.shape[1]
    anchors = anchors.to(torch.int64)
    lo = (anchors + 2 - window).clamp(min=0)
    pos = lo.view(-1, 1) + torch.arange(window - 1, device=tags.device)
    slot = row_slots.to(torch.int64).clamp(min=0).view(-1, 1)
    have = tags.view(-1)[slot * ring_tokens + torch.remainder(pos, ring_tokens)]
    missing = (have.to(torch.int64) != pos) & (pos <= anchors.view(-1, 1))
    last_missing = torch.where(missing, pos, -1).amax(dim=1)
    return torch.maximum(last_missing + 1, lo)


def fill_ring_rows(
    row_slots: torch.Tensor,  # [bs]
    block_positions: torch.Tensor,  # [bs, T]
    avail: torch.Tensor,  # [bs] `ring_window_avail`
    scheduled_bs: int,
    window: int,
    page_tokens: int,
    pages: int,
    row_tables: torch.Tensor,  # [>= bs * T, NCOL] out, int32
    row_lens: torch.Tensor,  # [>= bs * T] out, int32
) -> None:
    """Each block row's page table into the ring and its key count.

    Row ``(b, i)`` at ``P`` reads its window ``(P - W, P]`` from the page
    holding its first key; the kernel's window mask trims that page's head.
    When the ring misses a key of the window (``avail[b]`` past its start),
    the span starts at ``avail[b]`` rounded up to a page instead, so a key the
    ring does not hold is never inside it, except in the row's own page,
    which a row always keeps.
    Rows at or past ``scheduled_bs``, or without a slot, read ring page 0 with
    one key.
    """
    bs, T = block_positions.shape
    ncol = row_tables.shape[1]
    E = page_tokens
    pos = block_positions.to(torch.int64)
    first = (pos - window + 1).clamp(min=0)
    avail = avail.to(torch.int64).view(-1, 1)
    base = torch.where(
        avail > first,
        torch.div(avail + E - 1, E, rounding_mode="floor"),
        torch.div(first, E, rounding_mode="floor"),
    )
    # shortcut: a hole inside the anchor's own page is still read (a page table
    # cannot drop part of a page); no normal path leaves one, and verify is
    # lossless, so it can only cost acceptance. Upgrade to a per-row key floor
    # if a path that punches such holes appears.
    base = torch.minimum(base, torch.div(pos, E, rounding_mode="floor"))
    cols = base.unsqueeze(-1) + torch.arange(ncol, device=pos.device)
    slot = row_slots.to(torch.int64).view(bs, 1, 1)
    pad = (slot < 0).view(bs, 1)
    if scheduled_bs < bs:
        pad = pad.clone()
        pad[scheduled_bs:] = True
    tables = row_tables[: bs * T].view(bs, T, ncol)
    tables.copy_(slot.clamp(min=0) * pages + torch.remainder(cols, pages))
    lens = row_lens[: bs * T].view(bs, T)
    lens.copy_(pos - base * E + 1)
    tables.masked_fill_(pad.view(bs, 1, 1), 0)
    lens.masked_fill_(pad, 1)


def write_ring_tags(
    tag_store: torch.Tensor, slots: torch.Tensor, positions: torch.Tensor
) -> None:
    """The context rows' tag write: each row's position at its ring slot, a
    row with no slot into the dump element."""
    dump = tag_store.shape[0] - 1
    tag_store.index_copy_(
        0, torch.where(slots >= 0, slots, dump), positions.to(torch.int32)
    )
