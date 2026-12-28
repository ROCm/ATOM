# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Exercise AITER's real public capability API using CPU tensor metadata.

The compile-only lane requires the actual AITER / FlyDSL stack and guards
against GPU initialization. Missing APIs or dependencies must fail, not skip.
There is deliberately no local implementation of AITER's geometry predicate.
"""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch
from aiter.ops.qsa import qsa_paged_mqa_logits_supports_flydsl


@pytest.mark.parametrize("rows", [1, 256, 257])
def test_supported_index_geometry_is_independent_of_prefill_row_threshold(rows):
    q = torch.empty(rows, 4, 128, dtype=torch.bfloat16)
    cache = torch.empty(8, 16, 1, 128, dtype=torch.bfloat16)
    # Non-contiguous request rows remain supported; only column stride is fixed.
    table = torch.empty(4, 4, dtype=torch.int32)[::2]
    assert qsa_paged_mqa_logits_supports_flydsl(q, cache, table, 4) is True


@pytest.mark.parametrize(
    "change",
    [
        "heads-8",
        "dim-64",
        "ratio-2",
        "page-32",
        "query-fp32",
        "cache-fp32",
        "query-strided",
        "cache-strided",
        "table-column-strided",
        "no-requests",
    ],
)
def test_unsupported_index_geometry_is_refused_by_real_aiter(change):
    q = torch.empty(257, 4, 128, dtype=torch.bfloat16)
    cache = torch.empty(8, 16, 1, 128, dtype=torch.bfloat16)
    table = torch.empty(2, 4, dtype=torch.int32)
    ratio = 4
    if change == "heads-8":
        q = torch.empty(257, 8, 128, dtype=torch.bfloat16)
    elif change == "dim-64":
        q = torch.empty(257, 4, 64, dtype=torch.bfloat16)
        cache = torch.empty(8, 16, 1, 64, dtype=torch.bfloat16)
    elif change == "ratio-2":
        ratio = 2
    elif change == "page-32":
        cache = torch.empty(8, 32, 1, 128, dtype=torch.bfloat16)
    elif change == "query-fp32":
        q = q.float()
    elif change == "cache-fp32":
        cache = cache.float()
    elif change == "query-strided":
        q = torch.empty(257, 4, 256, dtype=torch.bfloat16)[..., ::2]
    elif change == "cache-strided":
        cache = torch.empty(8, 16, 1, 256, dtype=torch.bfloat16)[..., ::2]
    elif change == "table-column-strided":
        table = torch.empty(2, 8, dtype=torch.int32)[:, ::2]
    elif change == "no-requests":
        table = torch.empty(0, 4, dtype=torch.int32)
    assert qsa_paged_mqa_logits_supports_flydsl(q, cache, table, ratio) is False


def test_native_empty_rows_work_without_optional_flydsl_api(monkeypatch):
    from aiter.ops import qsa as aiter_qsa

    monkeypatch.delattr(aiter_qsa, "qsa_paged_mqa_logits_supports_flydsl")
    path = Path(__file__).resolve().parents[3] / "atom/model_ops/qwen4_exp/ops/qsa.py"
    name = "atom.model_ops.qwen4_exp.ops._native_scorer_import_test"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)

    logits, visible = module.qsa_paged_mqa_logits(
        torch.empty(0, 4, 128, dtype=torch.bfloat16),
        torch.empty(1, 16, 1, 128, dtype=torch.bfloat16),
        torch.zeros(1, 1, dtype=torch.int32),
        torch.empty(0, dtype=torch.int32),
        torch.empty(0, dtype=torch.int32),
        torch.zeros(1, dtype=torch.int32),
        allow_flydsl=False,
    )
    assert logits.shape == (0, 16) and logits.dtype == torch.float32
    assert visible.shape == (0,) and visible.dtype == torch.int32
    assert logits.device.type == visible.device.type == "cpu"
