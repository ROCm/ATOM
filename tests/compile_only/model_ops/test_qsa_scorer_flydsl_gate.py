# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Real AITER capability with CPU metadata and an explicitly simulated GPU.

The stack and both public scorer APIs are required, never skipped. Geometry
coverage is not evidence that a kernel ran on the simulated architecture.
"""

import pytest
import torch
from aiter.ops import qsa as aiter_qsa


@pytest.fixture(autouse=True)
def simulated_gfx942(monkeypatch):
    monkeypatch.setattr(aiter_qsa, "get_gfx_runtime", lambda: "gfx942")


@pytest.mark.parametrize("rows", [1, 256, 257])
def test_supported_index_geometry_is_independent_of_prefill_row_threshold(rows):
    q = torch.empty(rows, 4, 128, dtype=torch.bfloat16)
    cache = torch.empty(8, 16, 1, 128, dtype=torch.bfloat16)
    table = torch.empty(4, 4, dtype=torch.int32)[::2]
    assert aiter_qsa.qsa_paged_mqa_logits_supports_flydsl(q, cache, table, 4)
    scorer = aiter_qsa.bind_qsa_paged_mqa_logits_flydsl(q, cache, 4)
    assert scorer.supports(q, table)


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
    assert not aiter_qsa.qsa_paged_mqa_logits_supports_flydsl(q, cache, table, ratio)


def test_capability_covers_live_gpu_not_cpu_tensor_placement(monkeypatch):
    q = torch.empty(257, 4, 128, dtype=torch.bfloat16)
    cache = torch.empty(8, 16, 1, 128, dtype=torch.bfloat16)
    table = torch.empty(2, 4, dtype=torch.int32)
    for arch in ("gfx942", "gfx950", "gfx1250"):
        monkeypatch.setattr(aiter_qsa, "get_gfx_runtime", lambda arch=arch: arch)
        supported = aiter_qsa.qsa_paged_mqa_logits_supports_flydsl(q, cache, table, 4)
        assert supported is (arch != "gfx1250")
