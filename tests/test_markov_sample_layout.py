# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The sampling buffers' host side on the CPU: over TP ranks, at every TP
degree a build takes (16 too, which this machine cannot launch), the sample
peer buffer's regions are disjoint whole cache lines holding every token,
and the launch's schedule -- each phase pushed for every token of a CTA
before it waits on the next, at any grid a rank holds -- finishes."""

import itertools

import pytest

from atom.model_ops.spec_sampling.draft.sample_peer_buffer import (
    CACHE_LINE_BYTES,
    CLAIM_BYTES,
    PAIR_BYTES,
    Q_ROW_WORDS,
    candidate_row_words,
    owned_tokens,
    replicated_entries,
    replicated_index,
    replicated_tokens,
    sample_peer_layout,
)

TP_SIZES = (2, 4, 8, 16)
MAX_NUM_TOKENS = (1, 7, 256, 1024)


@pytest.mark.parametrize("tp_size", TP_SIZES)
@pytest.mark.parametrize("max_num_tokens", MAX_NUM_TOKENS)
@pytest.mark.parametrize("num_rank_blocks", (1, 2, 16))
def test_the_regions_are_disjoint_whole_cache_lines(
    tp_size, max_num_tokens, num_rank_blocks
):
    layout = sample_peer_layout(max_num_tokens, num_rank_blocks, tp_size)
    num_owned = owned_tokens(max_num_tokens, tp_size)
    # every token's owner index within its rank's owned tokens
    assert all(t // tp_size < num_owned for t in range(max_num_tokens))
    num_replicated = replicated_entries(max_num_tokens, tp_size)
    # every replicated entry, both halves, within the regions
    small = replicated_tokens(max_num_tokens)
    entries = [
        replicated_index(parity, t, r, tp_size)
        for parity in (0, 1)
        for t in range(small)
        for r in range(tp_size)
    ]
    assert all(0 <= entry < num_replicated for entry in entries)
    # no two (half, token, source rank) share an entry: a launch's half never
    # aliases the other's (the kernel indexes a replicated candidate row and
    # its flag both by `replicated_index`)
    assert len(set(entries)) == len(entries)
    regions = [
        (0, num_owned * tp_size * PAIR_BYTES),
        (layout.q_row_flags_offset, max_num_tokens * PAIR_BYTES),
        (layout.replicated_flags_offset, num_replicated * PAIR_BYTES),
        (
            layout.claims_offset,
            max(max_num_tokens + num_owned, 2 * small) * CLAIM_BYTES,
        ),
        (
            layout.candidates_offset,
            num_owned * tp_size * candidate_row_words(num_rank_blocks) * 4,
        ),
        (layout.q_rows_offset, max_num_tokens * Q_ROW_WORDS * 4),
        (
            layout.replicated_rows_offset,
            num_replicated * candidate_row_words(num_rank_blocks) * 4,
        ),
    ]
    for (offset, size), (next_offset, _) in itertools.pairwise(regions):
        assert offset % CACHE_LINE_BYTES == 0
        assert offset + size <= next_offset
    offset, size = regions[-1]
    assert offset % CACHE_LINE_BYTES == 0
    assert offset + size <= layout.nbytes < offset + size + CACHE_LINE_BYTES
    assert layout.data_byte_offset == layout.candidates_offset


def _schedule_finishes(tp_size, num_tokens, grids):
    """`markov_sample_across_ranks`' three phases on ``tp_size`` ranks of
    ``num_tokens`` tokens, rank r's CTAs ``grids[r]``: each CTA runs a phase
    for every token it holds (tokens ``grid`` apart; the owner phase its
    rank's owned tokens) before the next; the owner's phase waits on every
    rank's candidates of the token, the store phase on the token's owner.
    Every CTA stepped while any can: whether all finish."""
    candidates, q_rows = set(), set()

    def work(tp_rank, phase, first, grid):
        if phase == 1:
            owned = [t for t in range(num_tokens) if t % tp_size == tp_rank]
            return owned[first::grid]
        return list(range(first, num_tokens, grid))

    ctas = [
        {"tp_rank": tp_rank, "first": first, "grid": grid, "phase": 0, "done": 0}
        for tp_rank, grid in enumerate(grids)
        for first in range(grid)
    ]

    def ready(phase, tp_rank, token_idx):
        if phase == 1:
            return all((r, token_idx) in candidates for r in range(tp_size))
        if phase == 2:
            return token_idx in q_rows
        return True

    moved = True
    while moved:
        moved = False
        for cta in ctas:
            if cta["phase"] == 3:
                continue
            tokens = work(cta["tp_rank"], cta["phase"], cta["first"], cta["grid"])
            if cta["done"] == len(tokens):
                cta["phase"], cta["done"], moved = cta["phase"] + 1, 0, True
                continue
            token_idx = tokens[cta["done"]]
            if not ready(cta["phase"], cta["tp_rank"], token_idx):
                continue
            if cta["phase"] == 0:
                candidates.add((cta["tp_rank"], token_idx))
            if cta["phase"] == 1:
                q_rows.add(token_idx)
            cta["done"], moved = cta["done"] + 1, True
    return all(cta["phase"] == 3 for cta in ctas)


@pytest.mark.parametrize("tp_size", TP_SIZES)
@pytest.mark.parametrize("num_tokens", (1, 3, 9, 40))
def test_the_schedule_finishes_at_any_grid(tp_size, num_tokens):
    for grid in sorted({1, 2, 3, num_tokens // 2 or 1, num_tokens}):
        # every rank its own grid: residency differs by rank
        grids = [
            max(1, min(num_tokens, grid + tp_rank % 2)) for tp_rank in range(tp_size)
        ]
        assert _schedule_finishes(tp_size, num_tokens, grids), grids


@pytest.mark.parametrize(
    "env, arch, cap",
    [
        (None, "gfx950", 8),
        (None, "gfx942", 0),
        (None, None, 0),
        ("0", "gfx950", 0),
        ("4", "gfx950", 4),
        ("4", "gfx942", 4),
        ("99", "gfx950", 8),
    ],
)
def test_the_replicated_launch_cap_follows_its_switch(monkeypatch, env, arch, cap):
    """``ATOM_SPEC_LOSSLESS_REPLICATED_TOKENS`` sets the replicated launch's
    batch (0: owner launches only), never past the buffer's
    `REPLICATED_MAX_TOKENS`; unset, the replicated launch is the default only
    on the GPUs it was measured on. The regions keep their size."""
    from atom.model_ops.spec_sampling.draft import sample_peer_buffer as spb

    monkeypatch.setattr(spb, "_runtime_arch", lambda: arch)
    if env is None:
        monkeypatch.delenv("ATOM_SPEC_LOSSLESS_REPLICATED_TOKENS", raising=False)
    else:
        monkeypatch.setenv("ATOM_SPEC_LOSSLESS_REPLICATED_TOKENS", env)
    spb.replicated_launch_cap.cache_clear()
    try:
        assert spb.replicated_launch_cap() == cap
        assert spb.replicated_entries(64, 8) == 2 * spb.REPLICATED_MAX_TOKENS * 8
    finally:
        spb.replicated_launch_cap.cache_clear()
