# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The sampled prefill top-k's gate reads how full each band is, not just the
plane's width: a band of short rows in a wide plane (a fresh prompt batched
with a long cached request) stays on the one-block kernel. CPU: the kernels
are fakes; `_score_paged` and the builder's `_finish_prefill_index_rows` are
the production bodies."""

import ast
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from atom.model_ops.indexer import sampled_select

ROOT = Path(__file__).resolve().parents[2]
SCORE = ROOT / "atom/model_ops/indexer/score.py"
AITER_MLA = ROOT / "atom/model_ops/attentions/aiter_mla.py"


@pytest.fixture
def gate(monkeypatch):
    """The sampled kernels present and taking every shape, on CPU."""
    monkeypatch.setattr(sampled_select, "_STABLE", True)
    monkeypatch.setattr(sampled_select, "_supports", lambda *args: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)


def test_takes_reads_the_band_fill(gate):
    plane = torch.empty(1).expand(512, 131072)
    assert not sampled_select.takes(plane, 2048, fill=2048 / 131072)
    assert not sampled_select.takes(plane, 2048, fill=0.15)
    assert sampled_select.takes(plane, 2048, fill=0.25)
    assert sampled_select.takes(plane, 2048, fill=1.0)
    assert sampled_select.takes(plane, 2048)  # unknown: the plane alone
    assert not sampled_select.takes(torch.empty(1).expand(512, 32768), 2048, fill=1.0)


def _production(path, name, namespace, cls=None):
    """The production body of `name` (a method of `cls`), exec'd into namespace."""
    body = ast.parse(path.read_text()).body
    if cls is not None:
        body = next(n for n in body if getattr(n, "name", None) == cls).body
    nodes = [n for n in body if getattr(n, "name", None) == name]
    exec(  # noqa: S102 - the production body with CPU kernel fakes
        compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"),
        namespace,
    )
    return namespace[name]


def test_short_band_keeps_the_one_block_kernel_long_band_takes_sampled(
    gate, monkeypatch
):
    monkeypatch.setattr(sampled_select, "MIN_ROWS", 4)
    monkeypatch.setattr(sampled_select, "MIN_WIDTH", 64)
    one_block, sampled = [], []
    monkeypatch.setattr(
        sampled_select,
        "stable_sampled_topk",
        lambda scores, ends, out, k: sampled.append(tuple(ends.tolist())),
    )

    def decode_topk(scores, group, ends, out, *args, **kwargs):
        one_block.append(tuple(ends.tolist()))

    score_paged = _production(
        SCORE,
        "_score_paged",
        {
            "__name__": "atom.model_ops.indexer.score",
            "__package__": "atom.model_ops.indexer",
            "torch": torch,
            "_fp4_band_logits": lambda *args: None,
            "top_k_per_row_decode": decode_topk,
        },
    )
    # Band 0: rows ending at 1-4 in a 128-column plane; band 1: rows near it.
    ends = torch.tensor([1, 2, 3, 4, 125, 126, 127, 128], dtype=torch.int32)

    def run(band_fills):
        one_block.clear(), sampled.clear()
        rows = SimpleNamespace(
            workspace=None,
            bands=((0, 4), (4, 8)),
            width=128,
            next_n=1,
            packed_offsets=None,
            row_ends=ends,
            band_fills=band_fills,
        )
        query = (torch.zeros(8, 1), torch.zeros(8, 1))
        out = torch.zeros(8, 2048, dtype=torch.int32)
        cache = SimpleNamespace(fp4=True)
        score_paged(
            query,
            torch.zeros(8, 1),
            cache,
            rows,
            2048,
            1.0,
            True,
            None,
            out,
            sampled=True,
        )

    run((2.5 / 128, 126.5 / 128))
    assert one_block == [(1, 2, 3, 4)]
    assert sampled == [(125, 126, 127, 128)]
    # A builder that records no fills: both bands read the plane alone.
    run(None)
    assert one_block == [] and len(sampled) == 2


def test_index_rows_carries_band_fills():
    """The field the builder writes and `_score_paged` reads (rows.py imports
    aiter, so read off its source)."""
    rows_py = ROOT / "atom/model_ops/indexer/rows.py"
    cls = next(
        n
        for n in ast.parse(rows_py.read_text()).body
        if getattr(n, "name", None) == "IndexRows"
    )
    fields = [n.target.id for n in cls.body if isinstance(n, ast.AnnAssign)]
    assert "band_fills" in fields


def test_builder_records_each_band_fill_off_the_host_bounds():
    """Under a DCP split (rank 1 of 2) the bands index the step's rows; each
    band's fill is its own rows' host bounds over rows x the plane width."""
    host = np.array([5, 9, 2, 7, 100, 128, 64, 1, 3, 30], dtype=np.int32)
    calls = []
    rows_t = namedtuple("Rows", "width bands band_fills", defaults=(None,))

    def fp4_rows(ends, width, attn_metadata, cu_seqlens_q, max_q, split):
        calls.append((ends.tolist(), width, split))
        return rows_t(width, ((5, 8), (8, 10)))

    finish = _production(
        AITER_MLA,
        "_finish_prefill_index_rows",
        {
            "np": np,
            "AttentionMetaData": object,
            "StagedIndexRows": object,
            "DcpGather": object,
            "RowSplit": SimpleNamespace(
                of=lambda rows, rank, world: (rows, rank, world)
            ),
        },
        cls="AiterMLAMetadataBuilder",
    )
    builder = SimpleNamespace(
        index_kpool=1,
        _indexer_fp4=True,
        dcp_rank=1,
        dcp_world_size=2,
        model_runner=SimpleNamespace(
            forward_vars={
                "index_row_ends": SimpleNamespace(np=host, gpu=torch.from_numpy(host))
            }
        ),
        _prefill_fp4_rows=fp4_rows,
    )
    metadata = SimpleNamespace(cu_seqlens_q=torch.zeros(3), max_seqlen_q=8)
    staged = SimpleNamespace(rows=10, width=128, query_starts=None)
    finish(builder, metadata, 2, staged, 0, "")
    assert calls == [(host.tolist(), 128, (10, 1, 2))]
    assert metadata.index_rows.band_fills == (
        (128 + 64 + 1) / (3 * 128),
        (3 + 30) / (2 * 128),
    )
