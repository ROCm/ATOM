# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU tests for how ``patch_sdpa`` hands masks to Lumen attention, with and without
``mask_fallback``.

``hf_patch.py`` is loaded on its own and ``atomrl.lumen.ops.attention`` is a
stand-in whose ``attention`` computes the same additive-bias softmax in fp32,
so no AITER kernel is needed.
"""

import importlib.util
import math
import sys
import types
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

HF_PATCH = (
    Path(__file__).resolve().parents[3]
    / "atomrl"
    / "lumen"
    / "ops"
    / "attention"
    / "hf_patch.py"
)


def _reference_attention(
    q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, bias=None
):
    """(B, T, H, D) attention with an additive (B, H, Sq, Sk) bias."""
    assert dropout_p == 0.0 and not causal
    scale = softmax_scale or 1.0 / math.sqrt(q.shape[-1])
    scores = torch.einsum("bqhd,bkhd->bhqk", q.float(), k.float()) * scale
    if bias is not None:
        scores = scores + bias.float()
    probs = scores.softmax(-1)
    return torch.einsum("bhqk,bkhd->bqhd", probs, v.float()).to(q.dtype)


def _load(monkeypatch, mask_fallback):
    calls = []

    def attention(q, k, v, **kwargs):
        calls.append({"batch": q.shape[0], "bias": kwargs.get("bias")})
        return _reference_attention(q, k, v, **kwargs)

    fake = types.ModuleType("atomrl.lumen.ops.attention")
    fake.attention = attention
    monkeypatch.setitem(sys.modules, "atomrl.lumen.ops.attention", fake)
    spec = importlib.util.spec_from_file_location("_test_hf_patch", HF_PATCH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.patch_sdpa(mask_fallback=mask_fallback)
    module.calls = calls
    return module


@pytest.fixture
def hf_patch(monkeypatch):
    original = F.scaled_dot_product_attention
    module = _load(monkeypatch, mask_fallback=True)
    yield module
    module.uninstall_sdpa_patch()
    assert F.scaled_dot_product_attention is original


@pytest.fixture
def hf_patch_plain(monkeypatch):
    original = F.scaled_dot_product_attention
    module = _load(monkeypatch, mask_fallback=False)
    yield module
    module.uninstall_sdpa_patch()
    assert F.scaled_dot_product_attention is original


def _qkv(b=2, h=2, sq=5, sk=7, d=8, requires_grad=False):
    torch.manual_seed(0)
    return tuple(
        torch.randn(b, h, s, d, requires_grad=requires_grad) for s in (sq, sk, sk)
    )


def test_bool_keep_mask_matches_torch(hf_patch):
    q, k, v = _qkv()
    mask = torch.rand(q.shape[2], k.shape[2]) > 0.3
    mask[:, 0] = True
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    ref = hf_patch._original_sdpa(q, k, v, attn_mask=mask)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
    (call,) = hf_patch.calls
    assert call["bias"].shape == (2, 2, 5, 7)
    assert call["bias"].stride()[:2] == (0, 0)


def test_per_batch_mask_launches_one_batch_at_a_time(hf_patch):
    q, k, v = _qkv()
    mask = torch.rand(2, 1, q.shape[2], k.shape[2]) > 0.3
    mask[..., 0] = True
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    ref = hf_patch._original_sdpa(q, k, v, attn_mask=mask)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
    assert [c["batch"] for c in hf_patch.calls] == [1, 1]
    assert all(c["bias"].stride(1) == 0 for c in hf_patch.calls)


def test_additive_mask_is_passed_through(hf_patch):
    q, k, v = _qkv()
    bias = torch.randn(2, 2, q.shape[2], k.shape[2])
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
    ref = hf_patch._original_sdpa(q, k, v, attn_mask=bias)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
    assert [c["batch"] for c in hf_patch.calls] == [1, 1]


def test_masked_call_with_grad_stays_on_torch(hf_patch):
    q, k, v = _qkv(requires_grad=True)
    mask = torch.ones(q.shape[2], k.shape[2], dtype=torch.bool)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    out.sum().backward()
    assert hf_patch.calls == []
    assert hf_patch.stats() == {"routed": 0, "stock": 1}
    assert q.grad is not None


def test_masked_call_without_grad_takes_lumen(hf_patch):
    q, k, v = _qkv(requires_grad=True)
    mask = torch.ones(q.shape[2], k.shape[2], dtype=torch.bool)
    with torch.no_grad():
        F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    assert len(hf_patch.calls) == 1
    assert hf_patch.stats() == {"routed": 1, "stock": 0}


def test_unmasked_call_with_grad_takes_lumen(hf_patch):
    q, k, v = _qkv(requires_grad=True)
    F.scaled_dot_product_attention(q, k, v)
    (call,) = hf_patch.calls
    assert call["bias"] is None


def test_unsupported_kwargs_stay_on_torch(hf_patch):
    q, k, v = _qkv()
    F.scaled_dot_product_attention(q, k, v, enable_gqa=False)
    assert hf_patch.calls == []


def test_unbroadcastable_mask_is_rejected(hf_patch):
    q, k, v = _qkv()
    with pytest.raises(ValueError, match="not broadcastable"):
        F.scaled_dot_product_attention(
            q, k, v, attn_mask=torch.ones(3, q.shape[2], k.shape[2], dtype=torch.bool)
        )


# mask_fallback=False (the default) keeps the route as it was: every call takes
# Lumen and the mask is the bias as given.


def test_default_passes_the_mask_through_unchanged(hf_patch_plain):
    q, k, v = _qkv()
    mask = torch.ones(q.shape[2], k.shape[2], dtype=torch.bool)
    F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    (call,) = hf_patch_plain.calls
    assert call["bias"] is mask and call["batch"] == q.shape[0]


def test_default_sends_masked_grad_calls_to_lumen(hf_patch_plain):
    q, k, v = _qkv(requires_grad=True)
    bias = torch.zeros(q.shape[2], k.shape[2])
    F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
    assert len(hf_patch_plain.calls) == 1


def test_default_ignores_extra_kwargs(hf_patch_plain):
    q, k, v = _qkv()
    F.scaled_dot_product_attention(q, k, v, enable_gqa=False)
    assert len(hf_patch_plain.calls) == 1
