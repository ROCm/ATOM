# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Which layers take `triton_topk_softmax` and up to how many rows, on the
GPU-less CI (through `tests/aiter_stub.py`)."""

from types import SimpleNamespace

import pytest
from aiter_stub import atom_under_stubs


@pytest.fixture(scope="module")
def topK():
    with atom_under_stubs() as load:
        yield load("atom.model_ops.topK")


@pytest.fixture
def gpu(topK, monkeypatch):
    cfg = SimpleNamespace(enable_rapidserve=False, disagg_constrained=False)
    monkeypatch.setattr(topK, "get_current_atom_config", lambda: cfg)

    def set_gpu(arch="gfx950", cus=256):
        monkeypatch.setattr(topK, "get_gfx_runtime", lambda: arch)
        monkeypatch.setattr(topK, "get_cu_num", lambda: cus)
        topK.triton_topk_softmax_rows.cache_clear()

    set_gpu()
    yield set_gpu
    topK.triton_topk_softmax_rows.cache_clear()


@pytest.mark.parametrize(
    "experts,k,shared,scoring,renormalize",
    [
        (1024, 8, 0, None, True),  # AITER: moeSoftmax + moeTopK
        (1024, 10, 1, "sigmoid", True),
        (8, 2, 0, None, True),  # Mixtral
        (16, 4, 0, None, True),
        (160, 8, 0, None, True),  # Qwen3-Coder-480B
        (513, 10, 0, None, True),
        (512, 33, 0, None, True),
        (512, 0, 0, None, True),
        (128, 1, 0, None, True),  # Triton slower near the cutoff
        (512, 2, 0, None, True),
        (512, 10, 3, "sigmoid", True),
        (512, 10, 1, "softplus", True),
        (512, 10, 1, "", True),  # AITER refuses shared columns unscored by ""
    ],
)
def test_other_layers_stay_on_aiter(
    experts, k, shared, scoring, renormalize, topK, gpu
):
    rows = topK.triton_topk_softmax_rows(experts, k, renormalize, shared, scoring)
    assert rows is None


def test_unscored_shared_experts_route_like_none(topK, gpu):
    # Without a scoring func the shared columns are prefilled, not routed.
    assert topK.triton_topk_softmax_rows(512, 10, True, 3, None) == 5120


@pytest.mark.parametrize(
    "arch,cus,qwen_rows,other_rows",
    [
        ("gfx950", 256, 5120, 5120),
        ("gfx950", 128, 2560, 2560),
        ("gfx942", 80, 64, 64),
        ("gfx942", 79, None, None),
        ("gfx942", 81, None, None),
        ("gfx942", 304, None, None),
        ("gfx1250", 256, None, None),
    ],
)
def test_cutoff_counts_the_cus(arch, cus, qwen_rows, other_rows, topK, gpu):
    gpu(arch, cus)
    assert topK.triton_topk_softmax_rows(512, 10, True, 1, "sigmoid") == qwen_rows
    assert topK.triton_topk_softmax_rows(32, 4, True, 0, None) == other_rows


@pytest.mark.parametrize(
    "case,expected",
    [
        ({"rows": 0}, "triton"),
        ({"rows": 1}, "triton"),
        ({"rows": 4}, "triton"),
        ({"rows": 5}, "triton"),
        ({"rows": 64}, "triton"),
        ({"rows": 65}, "aiter"),
        ({"rows": 128}, "aiter"),
        ({"dtype": "float16"}, "triton"),
        ({"dtype": "float32"}, "triton"),
        ({"width": 257}, "triton"),
        ({"topk": 8}, "triton"),
        ({"renormalize": False}, "aiter"),
        ({"scoring": None, "width": 512}, "triton"),
        ({"scoring": None}, "aiter"),  # 513 routed experts are unsupported
        ({"shared": 2, "width": 514}, "triton"),
        ({"shared": 3, "width": 515}, "aiter"),
        ({"cus": 79}, "aiter"),
        ({"cus": 81}, "aiter"),
        ({"cus": 304}, "aiter"),
        ({"cus": 40}, "aiter"),
        ({"arch": "gfx950"}, "triton"),
        ({"arch": "gfx950", "dtype": "float16"}, "triton"),
        ({"arch": "gfx950", "dtype": "float32"}, "triton"),
        ({"arch": "gfx950", "renormalize": False}, "triton"),
        ({"arch": "gfx1250"}, "aiter"),
    ],
)
def test_structural_dispatch_preserves_shared_storage_and_valid_rows(
    case, expected, topK, gpu, monkeypatch
):
    import aiter
    import torch

    gpu(case.get("arch", "gfx942"), case.get("cus", 80))
    rows = case.get("rows", 64)
    width = case.get("width", 513)
    logits = torch.empty(
        (rows, width), dtype=getattr(torch, case.get("dtype", "bfloat16"))
    )
    weights = torch.empty((rows, 14))
    ids = torch.empty((rows, 14), dtype=torch.int32)
    valid_rows = torch.tensor([max(rows - 1, 0)], dtype=torch.int32)
    calls = []

    def triton_call(*args, **kwargs):
        calls.append(("triton", args))
        assert kwargs == {"renormalize": case.get("renormalize", True)}

    def aiter_call(*args):
        calls.append(("aiter", args))

    def unexpected_stride(*args):
        pytest.fail("dispatch must not inspect tensor strides before the launcher")

    monkeypatch.setattr(torch.Tensor, "stride", unexpected_stride)
    monkeypatch.setattr(topK, "topk_meta_rows", lambda n, layout: (weights, ids))
    monkeypatch.setattr(topK, "triton_topk_softmax", triton_call)
    monkeypatch.setattr(aiter, "topk_softmax", aiter_call, raising=False)
    result = topK.rocm_aiter_topk_softmax_impl(
        logits,
        case.get("topk", 10),
        case.get("renormalize", True),
        num_fused_shared_experts=case.get("shared", 1),
        num_routing_experts=width - case.get("shared", 1),
        fused_shared_experts_scoring_func=case.get("scoring", "sigmoid"),
        num_valid_rows=valid_rows,
    )
    assert len(calls) == 1
    path, args = calls[0]
    assert path == expected
    assert args[0] is weights
    assert args[-1] is valid_rows
    assert any(value is logits for value in args)
    assert result[0] is weights and result[1] is ids


@pytest.mark.parametrize("renormalize", [False, True])
def test_direct_launcher_uses_one_fp_mode(renormalize, topK, monkeypatch):
    import importlib

    import torch

    kernel = importlib.import_module("atom.model_ops.triton_topk_softmax")
    launches = []

    class RecordedKernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                launches.append(kwargs)

            return launch

    monkeypatch.setattr(kernel, "_topk_softmax_kernel", RecordedKernel())
    logits = torch.empty((1, 513), dtype=torch.bfloat16)
    weights = torch.empty((1, 11))
    ids = torch.empty((1, 10), dtype=torch.int32)
    kernel.triton_topk_softmax(weights, ids, logits, 1, renormalize=renormalize)
    assert len(launches) == 1
    assert launches[0]["RENORMALIZE"] is renormalize
    assert "FLUSH_SUBNORMALS" not in launches[0]
