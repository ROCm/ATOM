# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""fp32 GEMMs of bf16 values as bf16 GEMMs that accumulate in fp32 (`linear_bf16_f32`), on a GPU
where there is one: only there do they run as bf16 GEMMs."""

import torch
from atomrl.utils.torch_functional import linear_bf16_f32, mm_f32_bf16

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _bf16_valued(*shape, seed):
    return (
        torch.randn(*shape, generator=torch.Generator().manual_seed(seed))
        .bfloat16()
        .float()
        .to(DEVICE)
    )


def test_the_split_product_keeps_far_more_than_a_bf16_rounding():
    a = torch.randn(16, 64, generator=torch.Generator().manual_seed(0)).to(DEVICE)
    b = _bf16_valued(64, 8, seed=1).bfloat16()
    exact = a.double() @ b.double()

    split = (mm_f32_bf16(a, b).double() - exact).abs().max()
    rounded = (a.bfloat16().double() @ b.double() - exact).abs().max()

    assert split < rounded / 50


def test_it_is_the_fp32_linear_for_bf16_values_and_so_are_its_gradients():
    x = _bf16_valued(2, 5, 64, seed=2).requires_grad_()
    w = _bf16_valued(24, 64, seed=3).requires_grad_()
    upstream = torch.randn(2, 5, 24, generator=torch.Generator().manual_seed(4))
    upstream = upstream.to(DEVICE)

    want = torch.nn.functional.linear(x, w)
    want_grads = torch.autograd.grad((want * upstream).sum(), (x, w))
    got = linear_bf16_f32(x, w)
    got_grads = torch.autograd.grad((got * upstream).sum(), (x, w))

    assert got.dtype == torch.float32
    if DEVICE == "cpu":
        assert torch.equal(got, want)
    # a GPU sums in another order than the fp32 GEMM does
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
    for g, ref in zip(
        got_grads, want_grads
    ):  # entries of magnitude ~5; a bf16 rounding is off by ~1e-2
        assert g.dtype == ref.dtype
        torch.testing.assert_close(g, ref, rtol=1e-4, atol=1e-4)


def test_a_bf16_input_gets_a_bf16_gradient():
    x = _bf16_valued(3, 64, seed=5).bfloat16().requires_grad_()
    w = _bf16_valued(8, 64, seed=6)

    linear_bf16_f32(x, w).sum().backward()

    assert x.grad.dtype == torch.bfloat16
    torch.testing.assert_close(
        x.grad.float(), w.sum(0).expand(3, -1).bfloat16().float()
    )
