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
So is the wiring: `__init__` sizes the split and warms its all-gather, the FP4
prefill takes the split for its rows, and the top-k buffer holds the gathered
rows.

`_prefill_fp4_row_split` runs unbound on a stub, with the TP rank it reads
supplied per call. `aiter_mla` is loaded against AITER's stand-ins on a host
without a GPU (the CPU job), and with the real AITER on a GPU host.
"""

from __future__ import annotations

import ast
import inspect
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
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


def _calls(func):
    """Names `func`'s source calls, as plain names or attributes."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(func)))
    return [
        node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, (ast.Attribute, ast.Name))
    ]


def test_the_builder_sizes_and_warms_the_split():
    """`__init__` computes the split width and, when it splits, warms the TP
    all-gather before the memory profile: the builder is too heavy to construct
    here, so its source is read. Without these the split is off, or RCCL's first
    all-gather allocation lands outside the KV budget."""
    calls = _calls(aiter_mla.AiterMLAMetadataBuilder.__init__)
    assert calls.count("_prefill_indexer_tp_world") == 1
    assert calls.count("warm_qsplit_gather") == 1


def test_fp4_prefill_rows_take_the_tp_split(monkeypatch):
    """`_finish_prefill_index_rows` hands the FP4 prefill the split
    `_prefill_fp4_row_split` returns for the step's rows."""
    rows, seen = 37, {}

    def row_split(n, dcp_split):
        seen["row_split"] = (n, dcp_split)
        return "tp split"

    def fp4_rows(ends, width, metadata, cu_seqlens_q, max_seqlen_q, split):
        seen["split"] = split
        return "index rows"

    builder = SimpleNamespace(
        index_kpool=1,
        _indexer_fp4=True,
        dcp_rank=0,
        dcp_world_size=1,
        model_runner=SimpleNamespace(
            forward_vars={"index_row_ends": SimpleNamespace(gpu=torch.arange(rows))}
        ),
        _prefill_fp4_row_split=row_split,
        _prefill_fp4_rows=fp4_rows,
    )
    metadata = SimpleNamespace(cu_seqlens_q=torch.arange(4), max_seqlen_q=rows)
    staged = SimpleNamespace(query_starts=None, rows=rows, width=128)
    aiter_mla.AiterMLAMetadataBuilder._finish_prefill_index_rows(
        builder, metadata, 3, staged, total_kv=0, prefix=""
    )
    assert seen["row_split"] == (rows, aiter_mla.RowSplit.of(rows, 0, 1))
    assert seen["split"] == "tp split"
    assert metadata.index_rows == "index rows"


def test_topk_buffer_holds_the_gathered_rows():
    """`sparse_attn_indexer` sizes its top-k buffer to at least the rows the
    split's all-gather writes (`IndexRows.out_rows`, up to TP - 1 past the
    step's rows); a buffer of the step's rows alone would hand the gather a
    short slice whenever the rows do not divide by TP."""
    path = Path(aiter_mla.__file__).parents[1] / "indexer" / "indexer_forward.py"
    tree = ast.parse(path.read_text())
    [func] = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "sparse_attn_indexer"
    ]
    [alloc] = [
        n.value
        for n in ast.walk(func)
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "topk_indices" for t in n.targets)
        and isinstance(n.value, ast.Call)
        and ast.unparse(n.value.func) == "torch.empty"
    ]
    assert "out_rows" in ast.dump(alloc.args[0])
