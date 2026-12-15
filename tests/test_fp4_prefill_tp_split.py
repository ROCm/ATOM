# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The FP4 prefill indexer's rows split over TP gather back to the unsplit
layout.

Under the split, each TP rank scores `[first, end)` of a step's index rows
into its slot, and the slots are all-gathered in place. The selections then
equal the unsplit run's only if every row is scored by exactly one rank and
lands at its own row: the ranks' shares must tile the rows in order, each
rank's slot must start at its first row, and a run without the split must keep
the split it was handed. Each row is still scored on its own against the whole
replicated index cache, so that layout is the whole of what the split changes.

`_prefill_fp4_row_split` runs unbound on a stub, with the TP rank it reads
supplied per call. `aiter_mla` is loaded against AITER's stand-ins on a host
without a GPU (the CPU job), and with the real AITER on a GPU host.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
from aiter_stub import atom_without_aiter

with atom_without_aiter() as load:
    aiter_mla = load("atom.model_ops.attentions.aiter_mla")

split_of = aiter_mla.AiterMLAMetadataBuilder._prefill_fp4_row_split


def _shares(monkeypatch, rows, world):
    out = []
    for rank in range(world):
        # The builder imports get_tp_group at call time; hand it this rank.
        monkeypatch.setitem(
            sys.modules,
            "aiter.dist.parallel_state",
            SimpleNamespace(
                get_tp_group=lambda rank=rank: SimpleNamespace(rank_in_group=rank)
            ),
        )
        builder = SimpleNamespace(_index_prefill_tp_world=world)
        out.append(split_of(builder, rows, dcp_split=None))
    return out


@pytest.mark.parametrize("world", [2, 4, 8])
@pytest.mark.parametrize("rows", [1, 7, 8, 9, 2047, 16384])
def test_tp_shares_tile_the_rows_in_place(monkeypatch, rows, world):
    shares = _shares(monkeypatch, rows, world)
    covered = []
    for rank, split in enumerate(shares):
        assert split.group == "tp" and split.world == world
        assert not split.stripe
        assert split.slot == rank * split.stride
        if split.end > split.first:
            # The gather puts this rank's slot at rank * stride: row i at row i.
            assert split.first == split.slot
        covered.extend(range(split.first, split.end))
    assert covered == list(range(rows))
    assert world * shares[0].stride >= rows


def test_no_split_keeps_the_split_it_was_handed():
    handed = object()
    builder = SimpleNamespace(_index_prefill_tp_world=1)
    assert split_of(builder, 16384, dcp_split=handed) is handed
