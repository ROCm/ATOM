# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU tests for how ``patch_sdpa`` and ``patch_sdpa_mask_fallback`` hand masks to Lumen
attention.

``hf_patch.py`` is loaded on its own and ``atomrl.lumen.ops.attention`` is a
stand-in whose ``attention`` computes the same additive-bias softmax in fp32,
so no AITER kernel is needed.
"""

import math

import pytest
import torch
import torch.nn.functional as F


def _reference_attention(
    q,
    k,
    v,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    bias=None,
    backend_type="auto",
):
    """(B, T, H, D) attention with an additive (B, H, Sq, Sk) bias."""
    assert dropout_p == 0.0 and not causal
    scale = softmax_scale or 1.0 / math.sqrt(q.shape[-1])
    scores = torch.einsum("bqhd,bkhd->bhqk", q.float(), k.float()) * scale
    if bias is not None:
        scores = scores + bias.float()
    probs = scores.softmax(-1)
    return torch.einsum("bhqk,bkhd->bqhd", probs, v.float()).to(q.dtype)


@pytest.fixture
def hf_patch(request, load_hf_patch):
    """``patch_sdpa_mask_fallback()``, or ``patch_sdpa()`` when parametrized with False."""
    calls = []

    def attention(q, k, v, **kwargs):
        calls.append({"batch": q.shape[0], "bias": kwargs.get("bias")})
        return _reference_attention(q, k, v, **kwargs)

    module = load_hf_patch(attention)
    if getattr(request, "param", True):
        module.patch_sdpa_mask_fallback()
    else:
        module.patch_sdpa()
    module.calls = calls
    yield module
    module.uninstall_sdpa_patch()


plain = pytest.mark.parametrize("hf_patch", [False], indirect=True)


def _qkv(b=2, h=2, sq=5, sk=7, d=8, requires_grad=False):
    torch.manual_seed(0)
    return tuple(
        torch.randn(b, h, s, d, requires_grad=requires_grad) for s in (sq, sk, sk)
    )


def _bool_mask(shape):
    mask = torch.rand(shape) > 0.3
    mask[..., 0] = True
    return mask


@pytest.mark.parametrize(
    "make_mask, batches",
    [
        # broadcast keep-mask: one launch, bias expanded with stride 0 over batch and heads
        (lambda sq, sk: _bool_mask((sq, sk)), [2]),
        # per-batch keep-mask: one launch per batch (the kernel ignores the bias batch stride)
        (lambda sq, sk: _bool_mask((2, 1, sq, sk)), [1, 1]),
        # additive bias, passed through
        (lambda sq, sk: torch.randn(2, 2, sq, sk), [1, 1]),
    ],
)
def test_masks_match_torch(hf_patch, make_mask, batches):
    q, k, v = _qkv()
    mask = make_mask(q.shape[2], k.shape[2])
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    ref = hf_patch._original_sdpa(q, k, v, attn_mask=mask)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
    assert [c["batch"] for c in hf_patch.calls] == batches
    if mask.dtype == torch.bool:
        assert all(c["bias"].stride(1) == 0 for c in hf_patch.calls)


@pytest.mark.parametrize("grad, routed", [(True, 0), (False, 1)])
def test_masked_calls_need_no_grad_to_take_lumen(hf_patch, grad, routed):
    q, k, v = _qkv(requires_grad=True)
    mask = torch.ones(q.shape[2], k.shape[2], dtype=torch.bool)
    with torch.set_grad_enabled(grad):
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    assert len(hf_patch.calls) == routed
    assert hf_patch.stats() == {"routed": routed, "stock": 1 - routed}
    if grad:
        out.sum().backward()
        assert q.grad is not None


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


# patch_sdpa keeps the route as it was on main: every call takes Lumen and the mask
# is the bias as given.


@plain
def test_default_passes_the_mask_through_unchanged(hf_patch):
    q, k, v = _qkv()
    mask = torch.ones(q.shape[2], k.shape[2], dtype=torch.bool)
    F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    (call,) = hf_patch.calls
    assert call["bias"] is mask and call["batch"] == q.shape[0]


@plain
def test_default_sends_masked_grad_calls_to_lumen(hf_patch):
    q, k, v = _qkv(requires_grad=True)
    bias = torch.zeros(q.shape[2], k.shape[2])
    F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
    assert len(hf_patch.calls) == 1


@plain
def test_default_takes_enable_gqa_and_hands_other_kwargs_to_torch(hf_patch):
    q, k, v = _qkv()
    F.scaled_dot_product_attention(q, k, v, enable_gqa=False)
    assert len(hf_patch.calls) == 1
    # not dropped: PyTorch gets it, and rejects an argument it does not know
    with pytest.raises(TypeError):
        F.scaled_dot_product_attention(q, k, v, not_an_sdpa_arg=True)
    assert len(hf_patch.calls) == 1


def test_fully_masked_row_returns_zeros(hf_patch):
    # zero logits, values 2 and 6: the finite bias alone gives their mean, 4, in the hidden row
    q = torch.zeros(1, 1, 2, 4)
    k = torch.zeros(1, 1, 2, 4)
    v = torch.tensor([2.0, 6.0]).view(1, 1, 2, 1).expand(1, 1, 2, 4)
    mask = torch.tensor([[True, False], [False, False]])
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    torch.testing.assert_close(out, hf_patch._original_sdpa(q, k, v, attn_mask=mask))
    assert out[0, 0, 1].eq(0).all() and out[0, 0, 0].eq(2).all()


@pytest.mark.parametrize(
    "shape, batches",
    [((5, 7), [2]), ((2, 1, 5, 7), [1, 1])],
    ids=["broadcast", "per_batch"],
)
def test_partial_and_fully_masked_rows_in_one_call(hf_patch, shape, batches):
    q, k, v = _qkv()
    mask = _bool_mask(shape)
    mask[..., 1, :] = False
    mask[..., 3, :] = False
    mask[..., 3, 2] = True
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    ref = hf_patch._original_sdpa(q, k, v, attn_mask=mask)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
    assert out[:, :, 1].eq(0).all() and out[:, :, 3].ne(0).any()
    assert [c["batch"] for c in hf_patch.calls] == batches


def test_bias_is_built_on_the_query_device(load_hf_patch):
    hf_patch = load_hf_patch()
    q = torch.empty(2, 2, 5, 8, device="meta")
    k = torch.empty(2, 2, 7, 8, device="meta")
    for mask in (torch.ones(5, 7, dtype=torch.bool), torch.zeros(5, 7)):
        bias = hf_patch.keep_mask_to_bias(q, k, mask)
        assert bias.device == q.device and bias.shape == (2, 2, 5, 7)


@pytest.mark.parametrize("fallback", [False, True], ids=["plain", "mask_fallback"])
@pytest.mark.parametrize(
    "env, backend",
    [(None, "auto"), ("triton", "aiter_triton")],
    ids=["unset", "triton"],
)
def test_lumen_attn_backend_reaches_both_routes(
    load_hf_patch, monkeypatch, fallback, env, backend
):
    seen = []

    def attention(q, k, v, **kwargs):
        seen.append(kwargs["backend_type"])
        return _reference_attention(q, k, v, **kwargs)

    module = load_hf_patch(attention)
    if env is None:
        monkeypatch.delenv("LUMEN_ATTN_BACKEND", raising=False)
    else:
        monkeypatch.setenv("LUMEN_ATTN_BACKEND", env)
    (module.patch_sdpa_mask_fallback if fallback else module.patch_sdpa)()
    try:
        q, k, v = _qkv()
        F.scaled_dot_product_attention(q, k, v)
        # a per-sample keep-mask takes one launch per batch on the fallback route
        mask = torch.rand(2, 1, 5, 7, generator=torch.Generator().manual_seed(0)) > 0.3
        mask[..., 0] = True
        F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    finally:
        module.uninstall_sdpa_patch()
    assert len(seen) == (3 if fallback else 2)
    assert set(seen) == {backend}
