# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Which scorer `qsa_paged_mqa_logits` picks for a prefill batch: aiter's
FlyDSL MFMA kernel only for the geometry it is built for, the Triton MFMA
kernel otherwise.

The FlyDSL kernel hard-codes 4 index heads x 128, a compress ratio of 4 and a
16-group page, and raises on anything else, so a gate that misses any of them
sends that geometry into it and turns a prefill into a `ValueError`. The
scorers here are spies: no GPU and no AITER build needed.
"""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

# aiter's `qsa_flydsl_layout.py` constants, the ones its kernel asserts on.
FLYDSL_HEADS, FLYDSL_DIM, FLYDSL_RATIO, FLYDSL_PAGE = 4, 128, 4, 16
ROWS, PAGES = 257, 8


@pytest.fixture(scope="module")
def qsa():
    with atom_without_aiter() as load:
        yield load("atom.model_ops.qwen4_exp.ops.qsa")


class _TritonKernel:
    """A Triton kernel called as `kernel[(grid,)](...)`; records the launch."""

    def __init__(self, calls, name):
        self.calls, self.name = calls, name

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append(self.name)

        return launch


def _stub_scorers(qsa, monkeypatch, calls):
    """Both scorers record instead of running; the gate stays under test."""
    monkeypatch.setattr(
        qsa,
        "qsa_flydsl_layout",
        SimpleNamespace(
            Q_HEADS=FLYDSL_HEADS,
            HDIMS=FLYDSL_DIM,
            COMPRESS_RATIO=FLYDSL_RATIO,
            PAGE_SIZE=FLYDSL_PAGE,
            qsa_paged_mqa_logits_flydsl=lambda *a, **kw: calls.append("flydsl"),
        ),
    )
    monkeypatch.setattr(
        qsa,
        "_qsa_paged_mqa_logits_mfma_kernel",
        _TritonKernel(calls, "mfma"),
    )


def _prefill_batch(index_heads, head_dim, page_size, table_width=4):
    """A >256-row prefill, the row count at which the FlyDSL scorer applies."""
    return {
        "q": torch.zeros(ROWS, index_heads, head_dim, dtype=torch.bfloat16),
        "compressed_k_cache": torch.zeros(
            PAGES, page_size, 1, head_dim, dtype=torch.bfloat16
        ),
        "page_table": torch.zeros(2, table_width, dtype=torch.int32),
        "token_to_request": torch.zeros(ROWS, dtype=torch.int32),
        "query_positions": torch.arange(ROWS, dtype=torch.int32),
        "context_lens": torch.full((2,), ROWS, dtype=torch.int32),
    }


@pytest.mark.parametrize(
    "index_heads,head_dim,compress_ratio,page_size,scorer",
    [
        (FLYDSL_HEADS, FLYDSL_DIM, FLYDSL_RATIO, FLYDSL_PAGE, "flydsl"),
        (8, FLYDSL_DIM, FLYDSL_RATIO, FLYDSL_PAGE, "mfma"),
        (FLYDSL_HEADS, 64, FLYDSL_RATIO, FLYDSL_PAGE, "mfma"),
        # A 32-token KV block at ratio 2 also yields a 16-group page.
        (FLYDSL_HEADS, FLYDSL_DIM, 2, FLYDSL_PAGE, "mfma"),
        (FLYDSL_HEADS, FLYDSL_DIM, FLYDSL_RATIO, 32, "mfma"),
    ],
    ids=["4-heads", "8-heads", "head-dim-64", "ratio-2", "page-32"],
)
def test_prefill_scorer_follows_the_kernels_geometry(
    qsa, monkeypatch, index_heads, head_dim, compress_ratio, page_size, scorer
):
    """4 index heads x 128 at ratio 4 over a 16-group page take the FlyDSL
    kernel; any other head count, head dim, ratio or page size takes the Triton
    MFMA scorer rather than raising."""
    calls = []
    _stub_scorers(qsa, monkeypatch, calls)
    logits, visible = qsa.qsa_paged_mqa_logits(
        **_prefill_batch(index_heads, head_dim, page_size),
        compress_ratio=compress_ratio,
        allow_flydsl=True,
    )
    assert calls == [scorer]
    assert logits.shape == (ROWS, 4 * page_size)
    assert visible.shape == (ROWS,)
