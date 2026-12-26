# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU tests for how ``patch_sdpa`` hands masks to Lumen attention: bool keep-masks as additive
biases, float masks and no mask as on main.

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
    assert dropout_p == 0.0
    scale = softmax_scale or 1.0 / math.sqrt(q.shape[-1])
    scores = torch.einsum("bqhd,bkhd->bhqk", q.float(), k.float()) * scale
    if causal:
        sq, sk = scores.shape[-2:]
        scores = scores.masked_fill(
            torch.ones(sq, sk, dtype=torch.bool).triu(1), float("-inf")
        )
    if bias is not None:
        scores = scores + bias.float()
    probs = scores.softmax(-1)
    return torch.einsum("bhqk,bkhd->bqhd", probs, v.float()).to(q.dtype)


@pytest.fixture
def hf_patch(load_hf_patch):
    calls = []

    def attention(q, k, v, **kwargs):
        calls.append({"q": q, "k": k, "v": v, **kwargs})
        return _reference_attention(q, k, v, **kwargs)

    module = load_hf_patch(attention)
    module.patch_sdpa()
    module.calls = calls
    yield module
    module.uninstall_sdpa_patch()


def _qkv(b=2, h=2, sq=5, sk=7, d=8, requires_grad=False):
    torch.manual_seed(0)
    return tuple(
        torch.randn(b, h, s, d, requires_grad=requires_grad) for s in (sq, sk, sk)
    )


def _bool_mask(shape):
    mask = torch.rand(shape) > 0.3
    mask[..., 0] = True
    return mask


# bool keep-masks (True = attend), as Hugging Face passes them for padded batches


@pytest.mark.parametrize(
    "shape, batches",
    [
        # broadcast keep-mask: one launch, bias expanded with stride 0 over batch and heads
        ((5, 7), [2]),
        # per-batch keep-mask, as transformers' sdpa_mask builds it: one launch per batch (the
        # kernel ignores the bias batch stride)
        ((2, 1, 5, 7), [1, 1]),
    ],
)
def test_bool_masks_match_torch(hf_patch, shape, batches):
    q, k, v = _qkv()
    mask = _bool_mask(shape)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    ref = hf_patch._original_sdpa(q, k, v, attn_mask=mask)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
    assert [c["q"].shape[0] for c in hf_patch.calls] == batches
    assert all(c["bias"].stride(1) == 0 for c in hf_patch.calls)


def test_bool_mask_hides_keys(hf_patch):
    # as a 0/1 additive bias (main before this change) the hidden key still got weight 1/(e+1)
    q = torch.zeros(1, 1, 1, 4)
    k = torch.zeros(1, 1, 2, 4)
    v = torch.tensor([2.0, 6.0]).view(1, 1, 2, 1).expand(1, 1, 2, 4)
    out = F.scaled_dot_product_attention(
        q, k, v, attn_mask=torch.tensor([[True, False]])
    )
    assert torch.equal(out, torch.full((1, 1, 1, 4), 2.0))


@pytest.mark.parametrize("grad, routed", [(True, 0), (False, 1)])
def test_bool_masked_calls_need_no_grad_to_take_lumen(hf_patch, grad, routed):
    q, k, v = _qkv(requires_grad=True)
    mask = torch.ones(q.shape[2], k.shape[2], dtype=torch.bool)
    with torch.set_grad_enabled(grad):
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    assert len(hf_patch.calls) == routed
    assert hf_patch.stats() == {"routed": routed, "stock": 1 - routed}
    if grad:
        out.sum().backward()
        assert q.grad is not None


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
    assert [c["q"].shape[0] for c in hf_patch.calls] == batches


def test_unbroadcastable_bool_mask_is_rejected(hf_patch):
    q, k, v = _qkv()
    with pytest.raises(ValueError, match="not broadcastable"):
        F.scaled_dot_product_attention(
            q, k, v, attn_mask=torch.ones(3, q.shape[2], k.shape[2], dtype=torch.bool)
        )


def test_bias_is_built_on_the_query_device(load_hf_patch):
    hf_patch = load_hf_patch()
    q = torch.empty(2, 2, 5, 8, device="meta")
    k = torch.empty(2, 2, 7, 8, device="meta")
    for mask in (torch.ones(5, 7, dtype=torch.bool), torch.zeros(5, 7)):
        bias = hf_patch._keep_mask_to_bias(q, k, mask)
        assert bias.device == q.device and bias.shape == (2, 2, 5, 7)


# float masks and no mask: exactly main's route


def _main_call(
    query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None
):
    """What main's ``_lumen_sdpa`` hands Lumen attention, keywords other than these dropped."""
    return {
        "q": query.transpose(1, 2),
        "k": key.transpose(1, 2),
        "v": value.transpose(1, 2),
        "dropout_p": dropout_p,
        "softmax_scale": scale,
        "causal": is_causal,
        "bias": attn_mask,
        "backend_type": "auto",
    }


def _same_call(got, want):
    # the same values as main's call, made contiguous for Lumen's Triton fallback
    for name in ("q", "k", "v"):
        a, b = got[name], want[name]
        assert a.shape == b.shape and torch.equal(a, b) and a.is_contiguous()
    assert got["bias"] is want["bias"]
    assert {n: got[n] for n in got if n not in ("q", "k", "v", "bias")} == {
        n: want[n] for n in want if n not in ("q", "k", "v", "bias")
    }


@pytest.mark.parametrize("grad", [False, True])
@pytest.mark.parametrize(
    "mask_kind, kwargs",
    [
        ("none", {}),
        ("none", {"is_causal": True}),
        ("none", {"scale": 0.25}),
        # Hugging Face passes enable_gqa=True with fewer K/V heads; main drops it, as any keyword
        ("none", {"enable_gqa": True}),
        ("none", {"not_an_sdpa_arg": 1}),
        ("float_broadcast", {}),
        ("float_per_batch", {}),
    ],
)
def test_float_and_no_mask_take_mains_route(
    hf_patch, monkeypatch, mask_kind, kwargs, grad
):
    monkeypatch.delenv("LUMEN_ATTN_BACKEND", raising=False)
    q, k, v = _qkv(requires_grad=grad)
    mask = {
        "none": None,
        "float_broadcast": torch.randn(5, 7),
        "float_per_batch": torch.randn(2, 2, 5, 7),
    }[mask_kind]
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, **kwargs)
    (call,) = hf_patch.calls
    main_kwargs = {n: kwargs[n] for n in ("is_causal", "scale") if n in kwargs}
    _same_call(call, _main_call(q, k, v, attn_mask=mask, **main_kwargs))
    ref = _reference_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        softmax_scale=main_kwargs.get("scale"),
        causal=main_kwargs.get("is_causal", False),
        bias=mask,
    ).transpose(1, 2)
    assert torch.equal(out, ref)
    assert hf_patch.stats() == {"routed": 0, "stock": 0}


def test_contiguous_inputs_reach_lumen_without_a_copy(hf_patch):
    # Hugging Face projects to (B, T, H, D) and transposes to SDPA's (B, H, T, D): the transpose
    # back is contiguous, so Lumen gets the same memory, as on main
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, s, 2, 8).transpose(1, 2) for s in (5, 7, 7))
    F.scaled_dot_product_attention(q, k, v)
    F.scaled_dot_product_attention(q, k, v, attn_mask=torch.randn(5, 7))
    for call in hf_patch.calls:
        for name, x in (("q", q), ("k", k), ("v", v)):
            assert call[name].data_ptr() == x.data_ptr()


def test_non_contiguous_inputs_reach_lumen_contiguous(hf_patch):
    # SimWAM's VAE attention: q / k / v are chunks of one tensor along the last dimension, so
    # the (B, T, H, D) views are not contiguous; Lumen's Triton fallback asserts they are
    torch.manual_seed(0)
    q, k, v = torch.randn(1, 1, 9, 3 * 16).chunk(3, dim=-1)
    assert not q.transpose(1, 2).is_contiguous()
    out = F.scaled_dot_product_attention(q, k, v)
    (call,) = hf_patch.calls
    assert all(call[name].is_contiguous() for name in ("q", "k", "v"))
    torch.testing.assert_close(
        out, hf_patch._original_sdpa(q, k, v), rtol=1e-5, atol=1e-5
    )


@pytest.mark.parametrize(
    "env, backend",
    [(None, "auto"), ("triton", "aiter_triton")],
    ids=["unset", "triton"],
)
def test_lumen_attn_backend_reaches_every_call(
    load_hf_patch, monkeypatch, env, backend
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
    module.patch_sdpa()
    try:
        q, k, v = _qkv()
        F.scaled_dot_product_attention(q, k, v)
        F.scaled_dot_product_attention(q, k, v, attn_mask=torch.randn(5, 7))
        # a per-sample keep-mask takes one launch per batch
        mask = torch.rand(2, 1, 5, 7, generator=torch.Generator().manual_seed(0)) > 0.3
        mask[..., 0] = True
        F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    finally:
        module.uninstall_sdpa_patch()
    assert len(seen) == 4
    assert set(seen) == {backend}
