# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""value_loss with bf16 values against float32 returns and old values."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from atomrl.algorithms.loss_functions import value_loss

CLIP = 0.2
MASK = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 0, 0]], dtype=torch.float32)


def _inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(0)
    values = torch.randn(2, 5, generator=gen)
    old_values = values + 0.3 * torch.randn(2, 5, generator=gen)
    returns = torch.randn(2, 5, generator=gen)
    return values, old_values, returns


def _value_loss_before(values, old_values, returns, clip_ratio, *, mask=None):
    # value_loss as it was before the dtype cast.
    values_clipped = old_values + torch.clamp(
        values - old_values, -clip_ratio, clip_ratio
    )
    loss_unclipped = F.mse_loss(values, returns, reduction="none")
    loss_clipped = F.mse_loss(values_clipped, returns, reduction="none")
    vf = torch.maximum(loss_unclipped, loss_clipped)
    if mask is not None:
        w = mask.to(dtype=vf.dtype)
        denom = torch.clamp(w.sum(), min=1.0)
        return (vf * w).sum() / denom
    return vf.mean()


@pytest.mark.parametrize("mask", [MASK, None], ids=["mask", "no_mask"])
def test_bf16_values_with_float32_targets_backward(mask):
    # A critic without a value head gives the model's bf16 token log-probs as
    # its values; returns and old values are float32.
    values, old_values, returns = _inputs()
    v = values.to(torch.bfloat16).requires_grad_()
    loss = value_loss(v, old_values, returns, CLIP, mask=mask)
    loss.backward()

    assert v.grad is not None
    assert v.grad.dtype == torch.bfloat16

    v32 = v.detach().float().requires_grad_()
    expected = value_loss(v32, old_values, returns, CLIP, mask=mask)
    expected.backward()
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(v.grad, v32.grad.to(torch.bfloat16))


def test_mse_loss_gets_one_dtype(monkeypatch):
    # With torch 2.10, the version in the release image, F.mse_loss on bf16
    # values and float32 returns fails in the backward with "Found dtype Float
    # but expected BFloat16". Newer torch casts the gradient instead, so check
    # the inputs directly.
    real_mse_loss = F.mse_loss
    seen = []

    def one_dtype_mse_loss(inp, target, *args, **kwargs):
        seen.append((inp.dtype, target.dtype))
        return real_mse_loss(inp, target, *args, **kwargs)

    monkeypatch.setattr(F, "mse_loss", one_dtype_mse_loss)
    values, old_values, returns = _inputs()
    v = values.to(torch.bfloat16).requires_grad_()
    value_loss(v, old_values, returns, CLIP, mask=MASK).backward()

    assert seen
    assert all(a == b for a, b in seen), seen


@pytest.mark.parametrize("mask", [MASK, None], ids=["mask", "no_mask"])
def test_float32_inputs_unchanged(mask):
    values, old_values, returns = _inputs()
    v = values.clone().requires_grad_()
    loss = value_loss(v, old_values, returns, CLIP, mask=mask)
    loss.backward()

    v_ref = values.clone().requires_grad_()
    ref = _value_loss_before(v_ref, old_values, returns, CLIP, mask=mask)
    ref.backward()

    assert loss.dtype == torch.float32
    assert torch.equal(loss, ref)
    assert torch.equal(v.grad, v_ref.grad)
