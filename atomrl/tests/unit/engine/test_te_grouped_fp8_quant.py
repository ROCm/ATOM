# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The fused grouped FP8 quantize must produce TE's bytes, split by split."""

from __future__ import annotations

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

te = pytest.importorskip("transformer_engine.pytorch", exc_type=ImportError)
pytest.importorskip("triton", exc_type=ImportError)

import transformer_engine_torch as tex
from atomrl.engine.training import te_grouped_fp8_quant as gq
from transformer_engine.common import recipe
from transformer_engine.pytorch.tensor.float8_tensor import (
    Float8CurrentScalingQuantizer,
)


def _quantizers(n, dtype, columnwise, pow2=False, eps=0.0, internal=False):
    qs = []
    for _ in range(n):
        q = Float8CurrentScalingQuantizer(
            dtype,
            torch.device("cuda"),
            rowwise=True,
            columnwise=columnwise,
            force_pow_2_scales=pow2,
            amax_epsilon=eps,
        )
        q.internal = internal
        qs.append(q)
    return qs


def _bytes(t):
    return t.view(torch.uint8) if t.dtype != torch.uint8 else t


def _input(splits, k, dtype):
    gen = torch.Generator(device="cuda").manual_seed(1234 + k + len(splits))
    parts = []
    for i, m in enumerate(splits):
        # Very different magnitudes per split, one all-zero split, a split with
        # values that land in FP8's subnormal range after scaling.
        mag = [1e-3, 1.0, 37.0, 0.0, 3e4, 1e-6][i % 6]
        parts.append(
            torch.randn(m, k, device="cuda", dtype=torch.float32, generator=gen) * mag
        )
    return torch.cat(parts).to(dtype)


CASES = [
    ([7], 768),
    ([1024, 0, 513, 64], 2048),
    ([333] * 16, 1536),
    ([0, 0, 5, 900, 1, 2, 3, 4] * 4, 768),
    ([129, 2049, 17, 1000, 0, 31, 256, 640], 2048),
]


@pytest.mark.parametrize("splits,k", CASES)
@pytest.mark.parametrize("columnwise", [False, True])
@pytest.mark.parametrize("fp8", [tex.DType.kFloat8E4M3, tex.DType.kFloat8E5M2])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_matches_te_split_by_split(splits, k, columnwise, fp8, dtype):
    x = _input(splits, k, dtype)
    ref_q = _quantizers(len(splits), fp8, columnwise)
    new_q = _quantizers(len(splits), fp8, columnwise)
    ref = tex.split_quantize(x, splits, ref_q)
    fused = gq._Fused(gq._TE())
    q0 = fused.plan(x, splits, new_q, {})
    assert q0 is not None
    out = fused(x, splits, new_q, q0)
    assert len(out) == len(ref)
    for i, (a, b) in enumerate(zip(ref, out)):
        if splits[i] == 0:
            continue
        assert torch.equal(_bytes(a._data), _bytes(b._data)), f"split {i} data"
        assert torch.equal(
            a._scale_inv.view(torch.int32), b._scale_inv.view(torch.int32)
        ), i
        assert torch.equal(
            ref_q[i].scale.view(torch.int32), new_q[i].scale.view(torch.int32)
        ), i
        assert torch.equal(ref_q[i].amax, new_q[i].amax), i
        if columnwise:
            assert torch.equal(
                _bytes(a._transpose), _bytes(b._transpose)
            ), f"split {i} transpose"
        else:
            assert b._transpose is None
        assert torch.equal(a.dequantize(), b.dequantize()), i


@pytest.mark.parametrize("pow2,eps", [(True, 0.0), (False, 1e-2), (True, 1e-2)])
def test_scale_options(pow2, eps):
    splits, k = [300, 0, 77, 512], 1024
    x = _input(splits, k, torch.bfloat16)
    ref_q = _quantizers(4, tex.DType.kFloat8E4M3, True, pow2, eps)
    new_q = _quantizers(4, tex.DType.kFloat8E4M3, True, pow2, eps)
    ref = tex.split_quantize(x, splits, ref_q)
    fused = gq._Fused(gq._TE())
    out = fused(x, splits, new_q, fused.plan(x, splits, new_q, {}))
    for i, (a, b) in enumerate(zip(ref, out)):
        if splits[i]:
            assert torch.equal(_bytes(a._data), _bytes(b._data)), i
            assert torch.equal(_bytes(a._transpose), _bytes(b._transpose)), i
            assert torch.equal(
                a._scale_inv.view(torch.int32), b._scale_inv.view(torch.int32)
            ), i


def test_internal_storage_and_fallbacks():
    splits, k = [64, 32], 256
    x = _input(splits, k, torch.bfloat16)
    fused = gq._Fused(gq._TE())
    qs = _quantizers(2, tex.DType.kFloat8E4M3, False, internal=True)
    out = fused(x, splits, qs, fused.plan(x, splits, qs, {}))
    assert all(type(o).__name__ == "Float8TensorStorage" for o in out)
    # Mixed settings, use_existing_amax and CPU offloading stay on TE's path.
    mixed = _quantizers(1, tex.DType.kFloat8E4M3, False) + _quantizers(
        1, tex.DType.kFloat8E4M3, True
    )
    assert fused.plan(x, splits, mixed, {}) is None
    existing = _quantizers(2, tex.DType.kFloat8E4M3, False)
    existing[1].use_existing_amax = True
    assert fused.plan(x, splits, existing, {}) is None
    reduced = _quantizers(2, tex.DType.kFloat8E4M3, False)
    reduced[0].with_amax_reduction = True
    assert fused.plan(x, splits, reduced, {}) is None
    assert (
        fused.plan(
            x,
            splits,
            _quantizers(2, tex.DType.kFloat8E4M3, False),
            {"disable_bulk_allocation": True},
        )
        is None
    )


@pytest.mark.parametrize("num_gemms,in_f,out_f", [(16, 2048, 1536), (32, 768, 2048)])
def test_grouped_linear_forward_backward_bitwise(monkeypatch, num_gemms, in_f, out_f):
    """A TE GroupedLinear under FP8 current scaling: same output and gradients."""
    from transformer_engine.pytorch.module import grouped_linear

    torch.manual_seed(0)
    layer = te.GroupedLinear(
        num_gemms, in_f, out_f, bias=False, params_dtype=torch.bfloat16
    ).cuda()
    gen = torch.Generator(device="cuda").manual_seed(7)
    splits = [
        int(s)
        for s in torch.randint(
            0, 600, (num_gemms,), generator=gen, device="cuda"
        ).tolist()
    ]
    x = torch.randn(
        sum(splits), in_f, device="cuda", dtype=torch.bfloat16, generator=gen
    )
    dy = torch.randn(
        sum(splits), out_f, device="cuda", dtype=torch.bfloat16, generator=gen
    )
    rec = recipe.Float8CurrentScaling()

    def run():
        xi = x.clone().requires_grad_(True)
        for p in layer.parameters():
            p.grad = None
        with te.fp8_autocast(enabled=True, fp8_recipe=rec):
            y = layer(xi, splits)
        y.backward(dy)
        return (
            y.detach().clone(),
            xi.grad.clone(),
            [p.grad.clone() for p in layer.parameters()],
        )

    ref = run()
    real = grouped_linear.tex
    monkeypatch.setattr(grouped_linear, "tex", gq._TexProxy(real, gq._Fused(gq._TE())))
    calls = []
    orig_call = gq._Fused.__call__
    monkeypatch.setattr(
        gq._Fused, "__call__", lambda self, *a: calls.append(1) or orig_call(self, *a)
    )
    new = run()
    assert calls, "the fused path was never taken"
    assert torch.equal(ref[0], new[0])
    assert torch.equal(ref[1], new[1])
    for a, b in zip(ref[2], new[2]):
        assert torch.equal(a, b)
