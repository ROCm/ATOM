# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU tests for the class-level norm routes: patch_torch_layernorm, patch_rmsnorm_class."""

import importlib.util
import sys
import types
from pathlib import Path

import pytest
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


class _Norm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        r = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * r).to(x.dtype) * self.weight


def _ref_rms_norm(x, weight, eps):
    xf = x.float()
    r = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * r * weight.float()).to(x.dtype)


@pytest.fixture
def fake_ck(monkeypatch):
    """A stand-in for AITER's CK ``rms_norm``; the tests' CPU tensors count as GPU tensors."""
    calls = []

    def rms_norm(x, weight, eps):
        calls.append(tuple(x.shape))
        return _ref_rms_norm(x, weight, eps)

    module = types.ModuleType("aiter.ops.rmsnorm")
    module.rms_norm = rms_norm
    monkeypatch.setitem(sys.modules, "aiter.ops.rmsnorm", module)
    monkeypatch.setattr(routes, "_is_cuda", lambda x: True)
    yield calls
    routes.unpatch_rmsnorm_class(_Norm)


def test_rmsnorm_class_route_keeps_cpu_tensors(fake_ck, monkeypatch):
    monkeypatch.setattr(routes, "_is_cuda", lambda x: x.is_cuda)
    routes.patch_rmsnorm_class(_Norm, widths=[16])
    norm = _Norm(16).bfloat16()
    x = torch.randn(2, 16, dtype=torch.bfloat16)
    assert torch.equal(norm(x), _Norm.forward._lumen_previous(norm, x))
    assert fake_ck == []


def test_rmsnorm_class_route_filters_widths_and_dtypes(fake_ck):
    assert routes.patch_rmsnorm_class(_Norm, widths=[16])
    assert not routes.patch_rmsnorm_class(_Norm, widths=[16])
    wide = _Norm(16).bfloat16()
    narrow = _Norm(8).bfloat16()
    wide(torch.randn(2, 16, dtype=torch.bfloat16))
    narrow(torch.randn(2, 8, dtype=torch.bfloat16))
    _Norm(16)(torch.randn(2, 16))
    assert fake_ck == [(2, 16)]


def test_rmsnorm_class_route_hands_rows_to_the_kernel(fake_ck):
    # AITER sends 2-D input to its tuned HIP kernel and other ranks to a generic one
    routes.patch_rmsnorm_class(_Norm)
    norm = _Norm(16).bfloat16()
    x = torch.randn(2, 3, 16, dtype=torch.bfloat16)
    out = norm(x)
    assert fake_ck == [(6, 16)]
    assert out.shape == x.shape
    assert torch.equal(out, _ref_rms_norm(x, norm.weight, norm.eps))
    xg = x.clone().requires_grad_(True)
    norm(xg).sum().backward()
    assert fake_ck == [(6, 16), (6, 16)]
    assert xg.grad.shape == x.shape and norm.weight.grad.shape == (16,)


def test_rmsnorm_class_route_backward_is_the_fp32_formula(fake_ck):
    routes.patch_rmsnorm_class(_Norm)
    norm = _Norm(16).bfloat16()
    with torch.no_grad():
        norm.weight.uniform_(0.5, 1.5)
    x = torch.randn(4, 16, dtype=torch.bfloat16, requires_grad=True)
    grad = torch.randn(4, 16, dtype=torch.bfloat16)
    norm(x).backward(grad)
    xr = x.detach().double().requires_grad_(True)
    wr = norm.weight.detach().double().requires_grad_(True)
    r = torch.rsqrt(xr.pow(2).mean(dim=-1, keepdim=True) + norm.eps)
    (xr * r * wr).backward(grad.double())
    torch.testing.assert_close(x.grad.double(), xr.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(norm.weight.grad.double(), wr.grad, rtol=2e-2, atol=5e-2)
    routes.unpatch_rmsnorm_class(_Norm)
    assert _Norm.forward.__name__ == "forward"
    assert not getattr(_Norm.forward, "_lumen_ck_rmsnorm", False)
