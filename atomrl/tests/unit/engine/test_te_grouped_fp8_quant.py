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
from atomrl.lumen.kernels import te_grouped_fp8_quant as gq
from transformer_engine.common import recipe
from transformer_engine.pytorch.tensor.float8_tensor import (
    Float8CurrentScalingQuantizer,
)

pytestmark = pytest.mark.gpu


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
    ([3, 9000, 0, 1, 64, 0], 768),  # one split of 282 tiles among short ones
    ([0, 0], 768),
]


def _same_values(a, b):
    """Equal, with NaN in the same places."""
    return torch.equal(a.isnan(), b.isnan()) and torch.equal(
        a.nan_to_num(), b.nan_to_num()
    )


def _assert_same_split(ref, out, rows, where, te_zero_inv):
    """`out` is what TE made of the split: type, fields and bytes. TE returns before it writes an
    empty split's scale_inv; here it is `te_zero_inv`, TE's for a split of zeros."""
    assert type(out) is type(ref), where
    assert out._fp8_dtype == ref._fp8_dtype, where
    assert out._transpose_invalid == ref._transpose_invalid, where
    for name in ("_data", "_transpose"):
        a, b = getattr(ref, name), getattr(out, name)
        assert (a is None) == (b is None), (where, name)
        # equal shapes too, which is all there is to compare of an empty split
        assert a is None or torch.equal(_bytes(a), _bytes(b)), (where, name)
    assert out._scale_inv.shape == ref._scale_inv.shape, where
    a, b = ref._scale_inv if rows else te_zero_inv, out._scale_inv
    assert torch.equal(a.view(torch.int32), b.view(torch.int32)), where
    a, b = ref.dequantize(), out.dequantize()
    assert a.dtype == b.dtype and _same_values(a, b), where


def _te_zero_inv(k, dtype, quantizers):
    """TE's scale_inv for one row of zeros; `quantizers` is a list of one."""
    zeros = torch.zeros(1, k, device="cuda", dtype=dtype)
    return tex.split_quantize(zeros, [1], quantizers)[0]._scale_inv


@pytest.mark.parametrize("splits,k", CASES)
@pytest.mark.parametrize("columnwise", [False, True])
@pytest.mark.parametrize("fp8", [tex.DType.kFloat8E4M3, tex.DType.kFloat8E5M2])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("internal", [False, True])
def test_matches_te_split_by_split(splits, k, columnwise, fp8, dtype, internal):
    x = _input(splits, k, dtype)
    ref_q = _quantizers(len(splits), fp8, columnwise, internal=internal)
    new_q = _quantizers(len(splits), fp8, columnwise, internal=internal)
    ref = tex.split_quantize(x, splits, ref_q)
    fused = gq._Fused(gq._TE())
    q0 = fused.plan(x, splits, new_q, {})
    assert q0 is not None
    out = fused(x, splits, new_q, q0)
    assert len(out) == len(ref)
    zero_inv = _te_zero_inv(k, dtype, _quantizers(1, fp8, columnwise))
    for i, (a, b) in enumerate(zip(ref, out)):
        assert (type(b).__name__ == "Float8TensorStorage") is internal
        _assert_same_split(a, b, splits[i], f"split {i}", zero_inv)
        if not splits[i]:
            continue  # TE leaves the quantizer's amax and scale as they were
        assert torch.equal(
            ref_q[i].scale.view(torch.int32), new_q[i].scale.view(torch.int32)
        ), i
        assert torch.equal(ref_q[i].amax, new_q[i].amax), i


@pytest.mark.parametrize("fp8", [tex.DType.kFloat8E4M3, tex.DType.kFloat8E5M2])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("pow2", [False, True])
def test_non_finite_and_tiny_splits_match_te(fp8, dtype, pow2):
    """A gradient that overflowed, and a maximum so small that the scale overflows."""
    k, splits = 256, [40] * 7
    x = _input([40] * 7, k, torch.float32)
    x = x / x.abs().max()
    for i, value in enumerate((float("inf"), float("-inf"), float("nan"))):
        x[40 * i + 33, 17] = value
        # finite, and over both formats' maximum at a scale of 1
        x[40 * i + 34, 18] = -1e5
    x[40 * 3 + 5, 200] = float("inf")
    x[40 * 3 + 6, 201] = float("nan")
    x[40 * 4 : 40 * 5] = float("nan")
    gen = torch.Generator(device="cuda").manual_seed(5)
    x[40 * 5 : 40 * 6] = 1e-37 * (torch.rand(40, k, device="cuda", generator=gen) - 0.5)
    x = x.to(dtype)
    ref_q = _quantizers(7, fp8, True, pow2)
    new_q = _quantizers(7, fp8, True, pow2)
    ref = tex.split_quantize(x, splits, ref_q)
    fused = gq._Fused(gq._TE())
    out = fused(x, splits, new_q, fused.plan(x, splits, new_q, {}))
    for i, (a, b) in enumerate(zip(ref, out)):
        assert _same_values(ref_q[i].amax, new_q[i].amax), i
        assert _same_values(ref_q[i].scale, new_q[i].scale), i
        _assert_same_split(a, b, splits[i], f"split {i}", None)


def test_a_reused_upload_slot_waits_for_its_last_copy_and_grows():
    """The GPU is kept busy, so every copy of the first round is still queued when the ring wraps."""
    k, ring = 64, gq._Fused._RING
    small = _input([300], k, torch.bfloat16)
    # more tiles than a slot first holds
    large = _input([33 * gq._TILE_ROWS] * 130, k, torch.bfloat16)
    calls = [(small, [i + 1, 299 - i]) for i in range(ring + 4)]
    calls += [(large, [i, large.shape[0] - i]) for i in (5, 4096)]
    fp8 = tex.DType.kFloat8E4M3
    refs = [tex.split_quantize(x, s, _quantizers(2, fp8, True)) for x, s in calls]
    warm = gq._Fused(gq._TE())
    q = _quantizers(2, fp8, True)
    warm(small, [1, 299], q, warm.plan(small, [1, 299], q, {}))
    quantizers = [_quantizers(2, fp8, True) for _ in calls]
    busy = torch.randn(16384, 16384, device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize()

    fused = gq._Fused(gq._TE())
    for _ in range(40):
        busy @ busy
    outs = [
        fused(x, s, q, fused.plan(x, s, q, {})) for (x, s), q in zip(calls, quantizers)
    ]

    assert len(fused._slots) == ring
    assert max(host.numel() for host, _ in fused._slots) > 4096
    for n, (ref, out) in enumerate(zip(refs, outs)):
        for i, (a, b) in enumerate(zip(ref, out)):
            _assert_same_split(a, b, 1, f"call {n}, split {i}", None)


@pytest.mark.parametrize("pow2,eps", [(True, 0.0), (False, 1e-2), (True, 1e-2)])
def test_scale_options(pow2, eps):
    splits, k = [300, 0, 77, 512], 1024
    x = _input(splits, k, torch.bfloat16)
    ref_q = _quantizers(4, tex.DType.kFloat8E4M3, True, pow2, eps)
    new_q = _quantizers(4, tex.DType.kFloat8E4M3, True, pow2, eps)
    ref = tex.split_quantize(x, splits, ref_q)
    fused = gq._Fused(gq._TE())
    out = fused(x, splits, new_q, fused.plan(x, splits, new_q, {}))
    one_q = _quantizers(1, tex.DType.kFloat8E4M3, True, pow2, eps)
    zero_inv = _te_zero_inv(k, torch.bfloat16, one_q)
    assert (
        eps == 0.0 or zero_inv.item() != 1.0
    )  # an empty split follows amax_epsilon too
    for i, (a, b) in enumerate(zip(ref, out)):
        _assert_same_split(a, b, splits[i], f"split {i}", zero_inv)


def test_mixed_settings_existing_amax_and_cpu_offloading_stay_on_te():
    splits, k = [64, 32], 256
    x = _input(splits, k, torch.bfloat16)
    fused = gq._Fused(gq._TE())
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


@pytest.mark.parametrize("splits", [[-1, 97], [97, -1], [-32, 64, 64]])
def test_a_split_before_the_first_row_never_reaches_a_kernel(splits):
    """Each adds up to the 96 rows, and TE refuses it with an error of its own."""
    x = _input([96], 256, torch.bfloat16)
    tex_like = gq._TexProxy(tex, gq._Fused(gq._TE()))
    quantizers = _quantizers(len(splits), tex.DType.kFloat8E4M3, True)
    assert tex_like._fused.plan(x, splits, quantizers, {}) is None
    with pytest.raises((TypeError, ValueError, RuntimeError)):
        tex_like.split_quantize(x, splits, quantizers)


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
