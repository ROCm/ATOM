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
The gate is pinned too: only an FP4, non-pooled, DCP-1 indexer under plain TP
splits (no DP attention, TBO, PCP, P/D decode instance or simulated TP).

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


def _gate(monkeypatch, *, tp=8, physical_tp=None, pcp=1, consumer=False, **cfg):
    """The builder's split width for one deployment, the TP group stood in."""
    monkeypatch.setitem(
        sys.modules,
        "aiter.dist.parallel_state",
        SimpleNamespace(
            get_tensor_model_parallel_world_size=lambda: tp,
            get_tp_group=lambda: SimpleNamespace(device_group=None),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "atom.kv_transfer.disaggregation.factory",
        SimpleNamespace(is_pd_consumer=lambda kv_transfer_config: consumer),
    )
    monkeypatch.setattr(
        aiter_mla.torch.distributed,
        "get_world_size",
        lambda group=None: tp if physical_tp is None else physical_tp,
    )
    monkeypatch.setattr(aiter_mla, "get_pcp_world_size", lambda: pcp)
    builder = SimpleNamespace(
        _indexer_fp4=cfg.pop("fp4", True),
        index_kpool=cfg.pop("kpool", 1),
        dcp_world_size=cfg.pop("dcp", 1),
    )
    config = SimpleNamespace(
        enable_dp_attention=cfg.pop("dp_attention", False),
        enable_tbo=cfg.pop("tbo", False),
        kv_transfer_config=None,
    )
    assert not cfg, cfg
    return aiter_mla.AiterMLAMetadataBuilder._prefill_indexer_tp_world(builder, config)


@pytest.mark.parametrize("tp", [2, 4, 8])
def test_fp4_plain_tp_splits_over_the_tp_group(monkeypatch, tp):
    assert _gate(monkeypatch, tp=tp) == tp


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"fp4": False}, id="fp8-index"),
        pytest.param({"kpool": 4}, id="pooled-indexer"),
        pytest.param({"dcp": 2}, id="dcp"),
        pytest.param({"tp": 1}, id="tp1"),
        pytest.param({"dp_attention": True}, id="dp-attention"),
        pytest.param({"tbo": True}, id="tbo"),
        pytest.param({"pcp": 2}, id="pcp"),
        pytest.param({"consumer": True}, id="pd-decode-instance"),
        pytest.param({"physical_tp": 4}, id="simulated-tp"),
    ],
)
def test_no_split_outside_fp4_plain_tp(monkeypatch, kwargs):
    assert _gate(monkeypatch, **kwargs) == 1
