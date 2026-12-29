# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU tests for the class-level LayerNorm route: patch_torch_layernorm."""

import importlib.util
import sys
import types
from pathlib import Path

import torch
from torch import nn

ROUTES = Path(__file__).parents[3] / "atomrl/lumen/ops/normalization/class_routes.py"
_spec = importlib.util.spec_from_file_location("lumen_norm_class_routes", ROUTES)
routes = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(routes)


def test_torch_layernorm_route_keeps_cpu_and_affine_free_calls():
    original = nn.LayerNorm.forward
    routes.patch_torch_layernorm()
    try:
        # CPU tensors never reach the AITER kernel
        x = torch.randn(2, 3, 8, dtype=torch.bfloat16)
        affine = nn.LayerNorm(8).bfloat16()
        plain = nn.LayerNorm(8, elementwise_affine=False).bfloat16()
        for norm in (affine, plain):
            assert torch.equal(norm(x), original(norm, x))
    finally:
        routes.unpatch_torch_layernorm()
    assert nn.LayerNorm.forward is original


def test_torch_layernorm_route_hands_rows_to_aiter(monkeypatch):
    """A stand-in for AITER's Triton ``layer_norm``: affine bf16 calls reach it as a
    (rows, n) view with the weights and eps, and come back in the input's shape."""
    calls = []

    def layer_norm(x, weight, bias, eps):
        calls.append((tuple(x.shape), eps))
        y = nn.functional.layer_norm(
            x.float(), (x.shape[-1],), weight.float(), bias.float(), eps
        )
        return y.to(x.dtype)

    # the normalization package probes the GPU on import
    pkg = "atomrl.lumen.ops.normalization"
    layernorm = types.ModuleType(f"{pkg}.layernorm")
    layernorm._get_triton_layer_norm = lambda: layer_norm
    monkeypatch.setitem(sys.modules, pkg, types.ModuleType(pkg))
    monkeypatch.setitem(sys.modules, layernorm.__name__, layernorm)
    monkeypatch.setattr(routes, "_is_cuda", lambda x: True)
    original = nn.LayerNorm.forward
    before = routes.torch_layernorm_stats()
    routes.patch_torch_layernorm()
    try:
        norm = nn.LayerNorm(8, eps=1e-5).bfloat16()
        with torch.no_grad():
            norm.weight.uniform_(0.5, 1.5)
            norm.bias.uniform_(-0.5, 0.5)
        x = torch.randn(2, 3, 8, dtype=torch.bfloat16)
        out = norm(x)
        assert calls == [((6, 8), 1e-5)]
        assert out.shape == x.shape
        torch.testing.assert_close(out, original(norm, x), rtol=2e-2, atol=2e-2)
        # affine-free and fp32 calls keep PyTorch's forward
        nn.LayerNorm(8, elementwise_affine=False).bfloat16()(x)
        nn.LayerNorm(8)(x.float())
        assert len(calls) == 1
    finally:
        routes.unpatch_torch_layernorm()
    after = routes.torch_layernorm_stats()
    assert after["aiter"] - before["aiter"] == 1
    assert after["torch"] - before["torch"] == 2
