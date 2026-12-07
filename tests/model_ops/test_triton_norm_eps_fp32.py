# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Under torch.compile the Q/K RMSNorm and the weight-free RMSNorm Triton
kernels write the bytes they write eagerly.

Inductor passes a user Triton kernel's float arguments as FP64 (eager Triton:
FP32). Without a cast of ``eps`` the normalization from ``var + eps`` on would
run in FP64 inside a compiled model and round to BF16 differently, about one
value in 1e5 by one ulp, so the inputs here are millions of values.

The shapes are static (``dynamic=False``): with symbolic shapes Inductor does
not specialize the kernels' integer arguments as eager Triton does, which can
change their reduction order and, on its own, a few BF16 values (4 in 4.2M at
torch 2.11).
"""

import pytest
import torch
from aiter_stub import atom_without_aiter

EPS = 1e-6

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.fixture(scope="module")
def layernorm():
    with atom_without_aiter() as load:
        yield load("atom.model_ops.layernorm")


def _same_bytes(got, want):
    return torch.equal(got.view(torch.int16), want.view(torch.int16))


@pytest.mark.parametrize("add_unit_offset", [False, True])
@pytest.mark.parametrize("head_dim", [128, 512])
@pytest.mark.parametrize("tokens", [1, 2048])
def test_compiled_qk_norm_writes_the_eager_bytes(
    layernorm, tokens, head_dim, add_unit_offset
):
    torch.manual_seed(tokens + head_dim)
    q = torch.randn(tokens, 16, head_dim, device="cuda").bfloat16()
    k = torch.randn(tokens, 2, head_dim, device="cuda").bfloat16()
    q_weight = torch.randn(head_dim, device="cuda").bfloat16()
    k_weight = torch.randn(head_dim, device="cuda").bfloat16()

    def norm(q, k):
        return layernorm.fused_qk_norm(
            q, k, q_weight, k_weight, EPS, add_unit_offset=add_unit_offset
        )

    eager = norm(q, k)
    compiled = torch.compile(norm, dynamic=False, fullgraph=True)(q, k)
    for got, want in zip(compiled, eager):
        assert _same_bytes(got, want)


@pytest.mark.parametrize("dim", [128, 512])
@pytest.mark.parametrize("rows", [1, 8192])
def test_compiled_weight_free_rmsnorm_writes_the_eager_bytes(rows, dim):
    from atom.model_ops.triton_rmsnorm_nw import rmsnorm_nw

    torch.manual_seed(rows + dim)
    x = (torch.randn(rows, dim, device="cuda") * 4).bfloat16()

    def norm(x):
        return rmsnorm_nw(x, EPS)

    eager = norm(x)
    compiled = torch.compile(norm, dynamic=False, fullgraph=True)(x)
    assert _same_bytes(compiled, eager)


def _bytes(t):
    return t.contiguous().view(torch.uint8)


@pytest.mark.parametrize("with_residual", [False, True])
@pytest.mark.parametrize("rows", [1, 4096])
def test_compiled_gemma_rmsnorm_mxfp8_writes_the_eager_bytes(rows, with_residual):
    """MiniMax-M3.1's add + Gemma RMSNorm + MXFP8 quant, which a compiled
    decoder layer launches directly where no all-reduce runs (TP 1)."""
    gemma = pytest.importorskip("atom.model_ops.gemma_rmsnorm_mxfp8")

    torch.manual_seed(rows)
    x = (torch.randn(rows, 6144, device="cuda") * 3).bfloat16()
    residual = torch.randn(rows, 6144, device="cuda").bfloat16()
    weight = (torch.randn(6144, device="cuda") * 0.1).bfloat16()

    def norm(x, residual):
        return gemma.gemma_rmsnorm_mxfp8(
            x, weight, EPS, residual if with_residual else None
        )

    eager = norm(x, residual)
    compiled = torch.compile(norm, dynamic=False, fullgraph=True)(x, residual)
    for got, want in zip(compiled, eager):
        assert (got is None) == (want is None)
        if want is not None:
            assert torch.equal(_bytes(got), _bytes(want))
