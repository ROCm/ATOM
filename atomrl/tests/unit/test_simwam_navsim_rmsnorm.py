# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU tests for the SimWAM NAVSIM example's RMSNorm route (rmsnorm.py, ``aiter_rmsnorm``)."""

import sys
import types

import pytest
import torch
from examples.SimWAM_NAVSIM import rmsnorm as routes
from torch import nn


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


def test_rmsnorm_class_route_triton_backward_for_frozen_weights(fake_ck, monkeypatch):
    seen = []

    def rms_norm_backward(grad, x, weight, eps, need_weight_grad):
        seen.append((tuple(grad.shape), need_weight_grad))
        return torch.zeros_like(x), None

    module = types.ModuleType("aiter.ops.triton.normalization.rmsnorm")
    module.rms_norm_backward = rms_norm_backward
    monkeypatch.setitem(sys.modules, "aiter.ops.triton.normalization.rmsnorm", module)
    routes.patch_rmsnorm_class(_Norm, triton_backward=True)
    norm = _Norm(16).bfloat16()
    x = torch.randn(2, 3, 16, dtype=torch.bfloat16, requires_grad=True)
    norm(x).sum().backward()
    # a trainable weight needs its gradient: the fp32 formula
    assert seen == []
    assert norm.weight.grad is not None
    norm.weight.requires_grad_(False)
    x.grad = None
    norm(x).sum().backward()
    assert seen == [((6, 16), False)]
    assert torch.equal(x.grad, torch.zeros_like(x))
    # the Triton kernel only computes dx, so it runs only when x needs a gradient
    ctx = types.SimpleNamespace(
        saved_tensors=(x.detach(), norm.weight.detach()),
        eps=norm.eps,
        triton_backward=True,
        needs_input_grad=(False, False, False, False, False),
    )
    routes._CKRMSNorm.backward(ctx, torch.ones_like(x))
    assert seen == [((6, 16), False)]
