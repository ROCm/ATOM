# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The fused mHC kernels against the model's own `Block.hc_mixes`, `Block.hc_pre` and `_hc_post`
(forward) and against the same arithmetic in float64 (gradients), at DeepSeek-V4.1's hc 4,
20 Sinkhorn iterations and epsilons.

On a host without a GPU they run under Triton's interpreter (TRITON_INTERPRET=1)."""

import os
from types import SimpleNamespace

import pytest
import torch
from atomrl.models.deepseek_v41.model import Block, _hc_post

triton = pytest.importorskip("triton")
if not torch.cuda.is_available() and os.environ.get("TRITON_INTERPRET") != "1":
    pytest.skip("needs a GPU, or TRITON_INTERPRET=1", allow_module_level=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
HC, ITERS, NORM_EPS, HC_EPS = 4, 20, 1e-20, 1e-6


def _inputs(b=2, s=37, d=512, seed=0, grads=False):
    g = torch.Generator().manual_seed(seed)
    mix = (2 + HC) * HC
    x = torch.randn(b, s, HC, d, generator=g).to(torch.bfloat16)
    pre_mix = torch.sigmoid(torch.randn(b, s, HC, generator=g))
    fn = torch.randn(mix, HC * d, generator=g) / (HC * d) ** 0.5
    scale = torch.rand(3, generator=g) + 0.5
    base = torch.randn(mix, generator=g)
    tensors = [t.to(DEVICE) for t in (x, pre_mix, fn, scale, base)]
    for t in tensors[:2] + (tensors[2:] if grads else []):
        t.requires_grad_()
    return tensors


def _reference(x, pre_mix, fn, scale, base):
    block = SimpleNamespace(
        norm_eps=NORM_EPS, hc_mult=HC, hc_sinkhorn_iters=ITERS, hc_eps=HC_EPS
    )
    return (Block.hc_pre(x, pre_mix), *Block.hc_mixes(block, x, fn, scale, base))


def _gold(x, pre_mix, fn, scale, base):
    """`_reference`'s arithmetic in float64."""
    x, pre_mix, fn, scale, base = (t.double() for t in (x, pre_mix, fn, scale, base))
    out = torch.sum(pre_mix.unsqueeze(-1) * x, dim=2)
    flat = x.flatten(2)
    m = torch.nn.functional.linear(flat, fn) * torch.rsqrt(
        flat.square().mean(-1, keepdim=True) + NORM_EPS
    )
    pre = torch.sigmoid(m[..., :HC] * scale[0] + base[:HC]) + HC_EPS
    post = 2 * torch.sigmoid(m[..., HC : 2 * HC] * scale[1] + base[HC : 2 * HC])
    comb = (m[..., 2 * HC :] * scale[2] + base[2 * HC :]).unflatten(
        -1, (HC, HC)
    ).softmax(-1) + HC_EPS
    comb = comb / (comb.sum(-2, keepdim=True) + HC_EPS)
    for _ in range(ITERS - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + HC_EPS)
        comb = comb / (comb.sum(-2, keepdim=True) + HC_EPS)
    return out, pre, post, comb


def _backward(outputs, grads, inputs):
    torch.autograd.backward(outputs, grads)
    result = [t.grad.clone() for t in inputs]
    for t in inputs:
        t.grad = None
    return result


def _assert_near(got, want, rtol, what):
    """|got - want| within `rtol` of want, plus `rtol` / 100 of want's largest entry."""
    got, want = got.double(), want.double()
    bound = rtol * want.abs() + rtol / 100 * want.abs().max()
    worst = ((got - want).abs() - bound).max().item()
    assert worst <= 0, f"{what}: off by {worst:.3g} beyond rtol {rtol}"


@pytest.mark.parametrize("d", [512, 5120])
def test_mix_pre_forward_is_the_models(d):
    from atomrl.models.deepseek_v41.kernels.mhc import hc_mix_pre

    x, pre_mix, fn, scale, base = _inputs(d=d, s=37 if d == 512 else 9)
    with torch.no_grad():
        want = _reference(x, pre_mix, fn, scale, base)
        got = hc_mix_pre(x, pre_mix, fn, scale, base, NORM_EPS, HC_EPS, ITERS)
    assert got[0].dtype == x.dtype
    torch.testing.assert_close(got[0], want[0], rtol=1.6e-2, atol=1e-5)
    for name, g, w in zip(("pre", "post", "comb"), got[1:], want[1:]):
        torch.testing.assert_close(
            g, w, rtol=2e-5, atol=2e-6, msg=lambda m, name=name: f"{name}: {m}"
        )


@pytest.mark.parametrize("params", [False, True])
def test_mix_pre_gradients_are_the_float64_ones(params):
    from atomrl.models.deepseek_v41.kernels.mhc import hc_mix_pre

    inputs = _inputs(grads=params)
    wanted = [t for t in inputs if t.requires_grad]
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        shapes = [t.shape for t in _gold(*inputs)]
    grads = [torch.randn(sh, generator=g).to(DEVICE) for sh in shapes]
    grads[0] = grads[0].to(torch.bfloat16)
    want = _backward(_gold(*inputs), [t.double() for t in grads], wanted)
    got = _backward(hc_mix_pre(*inputs, NORM_EPS, HC_EPS, ITERS), grads, wanted)
    names = ["dx", "dpre_mix", "dfn", "dscale", "dbase"]
    for name, gt, wt in zip(names, got, want):
        _assert_near(gt, wt, 1.6e-2 if gt.dtype == torch.bfloat16 else 1e-4, name)


def test_mix_pre_takes_unused_outputs():
    from atomrl.models.deepseek_v41.kernels.mhc import hc_mix_pre

    x, pre_mix, fn, scale, base = _inputs()
    out, _, _, comb = hc_mix_pre(x, pre_mix, fn, scale, base, NORM_EPS, HC_EPS, ITERS)
    (out.float().sum() + comb.sum()).backward()
    assert torch.isfinite(x.grad.float()).all() and torch.isfinite(pre_mix.grad).all()


@pytest.mark.parametrize("d", [1024, 5120])
def test_post_is_the_models_and_its_gradients_the_float64_ones(d):
    from atomrl.models.deepseek_v41.kernels.mhc import hc_post

    g = torch.Generator().manual_seed(2)
    b, s = 2, 11
    x = torch.randn(b, s, d, generator=g).to(torch.bfloat16)
    residual = torch.randn(b, s, HC, d, generator=g).to(torch.bfloat16)
    post = 2 * torch.sigmoid(torch.randn(b, s, HC, generator=g))
    comb = torch.rand(b, s, HC, HC, generator=g)
    inputs = [t.to(DEVICE).requires_grad_() for t in (x, residual, post, comb)]
    dy = torch.randn(b, s, HC, d, generator=g).to(DEVICE, torch.bfloat16)

    with torch.no_grad():
        torch.testing.assert_close(
            hc_post(*inputs), _hc_post(*inputs), rtol=1.6e-2, atol=1e-5
        )
    want = _backward(_hc_post(*(t.double() for t in inputs)), dy.double(), inputs)
    got = _backward(hc_post(*inputs), dy, inputs)
    for name, gt, wt in zip(("dx", "dresidual", "dpost", "dcomb"), got, want):
        _assert_near(gt, wt, 1.6e-2 if gt.dtype == torch.bfloat16 else 1e-4, name)


def test_shapes_the_kernels_would_read_out_of_bounds_are_refused():
    from atomrl.models.deepseek_v41.kernels import mhc

    x, pre_mix, fn, scale, base = _inputs(b=1, s=2, d=64)
    settings = (NORM_EPS, HC_EPS, ITERS)
    for bad_x, bad_fn in ((x[:, :, :2], fn), (x, fn[:12]), (x, fn[:, :-64])):
        with pytest.raises(ValueError, match="hc_mix_pre takes hc 4"):
            mhc.hc_mix_pre(bad_x, pre_mix, bad_fn, scale, base, *settings)
    narrow = x[..., :40]
    with pytest.raises(ValueError, match="D a multiple of 64, got 40"):
        mhc.hc_mix_pre(narrow, pre_mix, fn[:, : HC * 40], scale, base, *settings)
    post, comb = torch.ones(1, 2, HC), torch.ones(1, 2, HC, HC)
    with pytest.raises(ValueError, match="hc_post takes hc 4"):
        mhc.hc_post(x[:, :, 0], x[:, :, :2], post, comb)
    wide = torch.zeros(1, 2, HC, 520)
    with pytest.raises(ValueError, match="D a multiple of 512, got 520"):
        mhc.hc_post(wide[:, :, 0], wide, post, comb)
