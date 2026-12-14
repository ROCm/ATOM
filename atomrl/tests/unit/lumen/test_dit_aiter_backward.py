# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU tests for the DiT SDPA ``aiter_backward`` route (``hf_patch.install_aiter_backward``,
``LumenConfig(dit_sdpa_efficient="aiter_backward")``)."""

import sys
import types

import pytest
import torch
import torch.nn.functional as F
from atomrl.lumen.config import LumenConfig


@pytest.fixture
def route(load_hf_patch, monkeypatch):
    """The wrapper over a recording stand-in route; CPU tensors count as GPU tensors."""
    hf_patch = load_hf_patch()
    calls = []
    torch_sdpa = torch._C._nn.scaled_dot_product_attention

    def inner(query, key, value, attn_mask=None, *args, **kwargs):
        calls.append(attn_mask)
        return torch_sdpa(query, key, value, attn_mask, *args, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", inner)
    monkeypatch.setattr(hf_patch, "_on_gpu", lambda t: True)
    aiter = []

    def fake_apply(q, k, v, scale, deterministic):
        aiter.append((scale, deterministic))
        return torch_sdpa(q, k, v, None, scale=scale)

    monkeypatch.setattr(hf_patch.FlashFwdAiterBwd, "apply", fake_apply)
    monkeypatch.setattr(hf_patch, "_aiter_bwd_stats", {"aiter_backward": 0, "torch": 0})
    hf_patch.install_aiter_backward()
    yield types.SimpleNamespace(hf_patch=hf_patch, inner=calls, aiter=aiter)
    hf_patch.uninstall_aiter_backward()


def _qkv(requires_grad=False, dtype=torch.bfloat16, heads=(4, 4, 4), d=16, s=8):
    g = torch.Generator().manual_seed(0)
    return tuple(
        torch.randn(2, h, s, d, generator=g).to(dtype).requires_grad_(requires_grad)
        for h in heads
    )


def test_grad_enabled_unmasked_calls_take_the_aiter_backward(route):
    F.scaled_dot_product_attention(*_qkv(True))
    F.scaled_dot_product_attention(*_qkv(True), scale=0.25)
    F.scaled_dot_product_attention(*_qkv(True), None, 0.0, False, 0.5)
    # 1/sqrt(head_dim) unless a scale is given; always deterministic
    assert route.aiter == [(16**-0.5, True), (0.25, True), (0.5, True)]
    assert route.inner == []


def test_no_grad_unmasked_calls_take_pytorch(route):
    q, k, v = _qkv()
    out = F.scaled_dot_product_attention(q, k, v)
    with torch.no_grad():
        F.scaled_dot_product_attention(*_qkv(True))
    assert route.aiter == [] and route.inner == []
    assert torch.equal(out, torch._C._nn.scaled_dot_product_attention(q, k, v, None))
    assert route.hf_patch.aiter_backward_stats() == {"aiter_backward": 0, "torch": 2}


@pytest.mark.parametrize(
    "make, kwargs",
    [
        (lambda: _qkv(True), {"attn_mask": torch.ones(8, 8, dtype=torch.bool)}),
        (lambda: _qkv(True), {"attn_mask": torch.zeros(8, 8, dtype=torch.bfloat16)}),
        (lambda: _qkv(True), {"is_causal": True}),
        (lambda: _qkv(True), {"dropout_p": 0.1}),
        (lambda: _qkv(True, dtype=torch.float32), {}),
        (lambda: _qkv(True, heads=(4, 2, 2)), {"enable_gqa": True}),
        (lambda: _qkv(True, d=320), {}),
    ],
    ids=["bool_mask", "float_mask", "causal", "dropout", "fp32", "gqa", "head_dim_320"],
)
def test_other_calls_go_to_the_route_below(route, make, kwargs):
    F.scaled_dot_product_attention(*make(), **kwargs)
    assert route.aiter == [] and len(route.inner) == 1


def test_cpu_tensors_go_to_the_route_below(route, monkeypatch):
    monkeypatch.setattr(route.hf_patch, "_on_gpu", lambda t: t.is_cuda)
    F.scaled_dot_product_attention(*_qkv(True))
    assert route.aiter == [] and len(route.inner) == 1


def test_wraps_without_claiming_the_sdpa_mode(route):
    wrapper = F.scaled_dot_product_attention
    assert wrapper._lumen_aiter_backward and route.hf_patch._active_mode is None
    route.hf_patch.install_aiter_backward()
    assert F.scaled_dot_product_attention is wrapper
    route.hf_patch.uninstall_aiter_backward()
    assert F.scaled_dot_product_attention is wrapper._lumen_inner


def test_combines_with_the_lumen_route(load_hf_patch, monkeypatch):
    lumen = []

    def attention(q, k, v, **kwargs):
        lumen.append(kwargs.get("bias"))
        return torch._C._nn.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        ).transpose(1, 2)

    hf_patch = load_hf_patch(attention)
    monkeypatch.setattr(hf_patch, "_on_gpu", lambda t: True)
    monkeypatch.setattr(hf_patch.FlashFwdAiterBwd, "apply", lambda *a: a[0])
    hf_patch.patch_sdpa()
    hf_patch.install_aiter_backward()
    try:
        assert F.scaled_dot_product_attention._lumen_inner.__name__ == "_lumen_sdpa"
        # head dim 320 is not for the AITER backward: Lumen's route takes it
        F.scaled_dot_product_attention(*_qkv(d=320))
        F.scaled_dot_product_attention(*_qkv(True))
    finally:
        hf_patch.uninstall_aiter_backward()
        hf_patch.uninstall_sdpa_patch()
    assert lumen == [None]


@pytest.fixture
def unquantized(monkeypatch):
    # the quantization config imports AITER; nothing here is quantized
    monkeypatch.setattr(
        LumenConfig, "quant_config", types.SimpleNamespace(is_quantized=False)
    )


def test_lumen_config_installs_it_and_keeps_flash(unquantized, monkeypatch):
    calls = []
    stub = types.ModuleType("atomrl.lumen.ops.attention.hf_patch")
    stub.install_aiter_backward = lambda: calls.append("aiter_backward")
    stub.prefer_efficient_backend = lambda: calls.append("efficient")
    stub.patch_sdpa = lambda: calls.append("lumen")
    pkg = types.ModuleType("atomrl.lumen.ops.attention")
    pkg.hf_patch = stub
    monkeypatch.setitem(sys.modules, pkg.__name__, pkg)
    monkeypatch.setitem(sys.modules, stub.__name__, stub)
    LumenConfig(
        scaling="none", hf_attn_patch=True, dit_sdpa_efficient="aiter_backward"
    ).enable(torch.nn.Linear(2, 2))
    # after the Lumen route, so it wraps it; flash stays on
    assert calls == ["lumen", "aiter_backward"]


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"dit_sdpa_efficient": "flash"}, "'aiter_backward'"),
        (
            {"dit_sdpa_efficient": "aiter_backward", "dit_sdpa_triton_forward": True},
            "requires dit_sdpa_efficient",
        ),
    ],
)
def test_invalid_values(kwargs, match):
    with pytest.raises(ValueError, match=match):
        LumenConfig(scaling="none", **kwargs).enable(torch.nn.Linear(2, 2))
