# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The sampled prefill top-k's gate reads each band's longest row, not the
plane's width: a band of short rows in a wide plane (a fresh prompt batched
with a long cached request) stays on the one-block kernel. CPU: the kernels
are fakes; `_score_paged` is the production body."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from atom.model_ops.indexer import sampled_select

SCORE = Path(__file__).resolve().parents[2] / "atom/model_ops/indexer/score.py"


@pytest.fixture
def gate(monkeypatch):
    """The sampled kernels present and taking every shape, on CPU."""
    monkeypatch.setattr(sampled_select, "_STABLE", True)
    monkeypatch.setattr(sampled_select, "_supports", lambda *args: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)


def test_takes_reads_the_band_longest_row(gate):
    plane = torch.empty(1).expand(512, 131072)
    assert not sampled_select.takes(plane, 2048, longest=4096)
    assert sampled_select.takes(plane, 2048, longest=131072)
    assert sampled_select.takes(plane, 2048)  # unknown: the plane's width


def _score_paged(namespace):
    tree = ast.parse(SCORE.read_text())
    nodes = [n for n in tree.body if getattr(n, "name", None) == "_score_paged"]
    exec(  # noqa: S102 - the production body with CPU kernel fakes
        compile(ast.Module(body=nodes, type_ignores=[]), str(SCORE), "exec"),
        namespace,
    )
    return namespace["_score_paged"]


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

    score_paged = _score_paged(
        {
            "__name__": "atom.model_ops.indexer.score",
            "__package__": "atom.model_ops.indexer",
            "torch": torch,
            "_fp4_band_logits": lambda *args: None,
            "top_k_per_row_decode": decode_topk,
        }
    )
    # Band 0: rows ending at 1-4 in a 128-column plane; band 1: rows near it.
    ends = torch.tensor([1, 2, 3, 4, 125, 126, 127, 128], dtype=torch.int32)

    def run(band_widths):
        one_block.clear(), sampled.clear()
        rows = SimpleNamespace(
            workspace=None,
            bands=((0, 4), (4, 8)),
            width=128,
            next_n=1,
            packed_offsets=None,
            row_ends=ends,
            band_widths=band_widths,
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

    run((4, 128))
    assert one_block == [(1, 2, 3, 4)]
    assert sampled == [(125, 126, 127, 128)]
    # A builder that records no band widths: both bands read the plane's.
    run(None)
    assert one_block == [] and len(sampled) == 2
