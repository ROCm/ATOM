# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU tests for hf_patch.install_drop_true_masks and LumenConfig.sdpa_drop_true_masks."""

import pytest
import torch
import torch.nn.functional as F
from atomrl.lumen.config import LumenConfig


@pytest.fixture
def hf_patch(load_hf_patch):
    return load_hf_patch()


@pytest.fixture
def recorder(monkeypatch, hf_patch):
    calls = []
    stock = F.scaled_dot_product_attention

    def inner(query, key, value, attn_mask=None, *args, **kwargs):
        calls.append(attn_mask)
        return stock(query, key, value, attn_mask, *args, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", inner)
    yield calls
    hf_patch.uninstall_drop_true_masks()


def _qkv(requires_grad=False):
    g = torch.Generator().manual_seed(0)
    q, k, v = (
        torch.randn(2, 4, 8, 16, generator=g).requires_grad_(requires_grad)
        for _ in range(3)
    )
    return q, k, v


def test_passes_through_outside_a_declaration(recorder, hf_patch):
    hf_patch.install_drop_true_masks()
    q, k, v = _qkv()
    mask = torch.ones(8, 8, dtype=torch.bool)
    F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    assert recorder == [mask]


def test_drops_declared_bool_masks(recorder, hf_patch):
    hf_patch.install_drop_true_masks()
    q, k, v = _qkv()
    mask = torch.ones(8, 8, dtype=torch.bool)
    with hf_patch.sdpa_masks_all_true():
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        float_bias = torch.zeros(8, 8)
        F.scaled_dot_product_attention(q, k, v, attn_mask=float_bias)
    assert recorder == [float_bias]
    ref = torch._C._nn.scaled_dot_product_attention(q, k, v, None)
    assert torch.equal(out, ref)


def test_declaration_nests_and_restores(recorder, hf_patch):
    hf_patch.install_drop_true_masks()
    q, k, v = _qkv()
    mask = torch.ones(8, 8, dtype=torch.bool)
    with hf_patch.sdpa_masks_all_true():
        with hf_patch.sdpa_masks_all_true(False):
            F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    assert recorder == [mask, mask]


def test_install_is_idempotent_and_uninstalls(recorder, hf_patch):
    inner = F.scaled_dot_product_attention
    hf_patch.install_drop_true_masks()
    wrapped = F.scaled_dot_product_attention
    hf_patch.install_drop_true_masks()
    assert F.scaled_dot_product_attention is wrapped
    hf_patch.uninstall_drop_true_masks()
    assert F.scaled_dot_product_attention is inner


def test_aiter_backward_only_for_grad_enabled_dropped_calls(
    recorder, hf_patch, monkeypatch
):
    seen = []

    def fake_apply(q, k, v, scale, deterministic):
        seen.append((scale, deterministic))
        return torch._C._nn.scaled_dot_product_attention(q, k, v, None)

    monkeypatch.setattr(hf_patch.FlashFwdAiterBwd, "apply", fake_apply)
    hf_patch.install_drop_true_masks(aiter_backward=True, deterministic=True)
    mask = torch.ones(8, 8, dtype=torch.bool)
    with hf_patch.sdpa_masks_all_true():
        F.scaled_dot_product_attention(*_qkv(), attn_mask=mask)
        F.scaled_dot_product_attention(*_qkv(True), attn_mask=mask, dropout_p=0.1)
        F.scaled_dot_product_attention(*_qkv(True), attn_mask=mask)
        # an explicit scale is kept, 0.0 included; None means 1/sqrt(head_dim)
        F.scaled_dot_product_attention(*_qkv(True), attn_mask=mask, scale=0.0)
        F.scaled_dot_product_attention(*_qkv(True), mask, 0.0, False, 0.25)
    assert seen == [(16**-0.5, True), (0.0, True), (0.25, True)]
    assert recorder == []


def test_aiter_backward_needs_drop_masks():
    with pytest.raises(ValueError, match="sdpa_drop_true_masks"):
        LumenConfig(scaling="none", sdpa_aiter_backward=True).enable(
            torch.nn.Linear(2, 2)
        )
