# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""NVFP4 sparse attention glue that imports the Triton index scorer: the index
scorer record picks its FP4 page views and scorers. The CPU-checkable row layout
stays in tests/test_minimax_m3_nvfp4_attention.py."""

import pytest

from atom.model_ops.minimax_m3 import index_topk
from atom.model_ops.minimax_m3.index_buffers import IndexScoreBuffers


@pytest.mark.parametrize("nvfp4", [False, True])
def test_the_index_scorer_record_picks_its_fp4_page_views_and_scorers(
    monkeypatch, nvfp4
):
    names = (
        "minimax_m3_index_score_prefill_nvfp4_flydsl",
        "minimax_m3_index_score_nvfp4_flydsl",
        "minimax_m3_index_score_prefill_fp4_flydsl",
        "minimax_m3_index_score_fp4_flydsl",
    )
    ops = type("Ops", (), {n: n for n in names})
    monkeypatch.setattr(index_topk, "flydsl_ops", lambda: ops)
    views, prefill, decode = index_topk._fp4_index_ops(
        IndexScoreBuffers(scores=None, nvfp4=nvfp4)
    )
    kind = "nvfp4" if nvfp4 else "fp4"
    assert (prefill, decode) == (
        f"minimax_m3_index_score_prefill_{kind}_flydsl",
        f"minimax_m3_index_score_{kind}_flydsl",
    )
    assert (views is index_topk.nvfp4_page_views) == nvfp4
