# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""``power2`` WGrad padding: the quantizers pad the token axis themselves.

The two backward quantizers take ``target_rows`` and write the zero rows
directly. That must be bit-identical to padding their inputs first, must not
compile a kernel per token count, and must leave ``"block"`` padding on the
path it took before.
"""

import logging
import random

import atomrl.lumen.ops.quantize.linear as lin
import atomrl.lumen.ops.quantize.ops as quant_ops
import pytest
import torch
from atomrl.lumen.kernels import mxfp4 as mxfp4_kernels
from atomrl.lumen.ops.quantize.ops import (
    convert_to_mxfp4,
    dequant_hadamard_quant_mxfp4,
    dual_layout_quant_mxfp4,
)

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="MXFP4 needs a GPU"),
]

BLOCK = 32
G = 16
POLICY = "atomrl.lumen.mxfp4_policy"
# (logical rows, the power2 target they pad to)
ROWS = [(1, 256), (33, 256), (255, 256), (257, 512), (4097, 8192)]


def _pad_rows(t, rows):
    return torch.cat([t, t.new_zeros((rows - t.shape[0], t.shape[1]))])


def _run_linear(x, w, dy, padding="block", scaling_type="mxfp4"):
    random.seed(0)
    x = x.detach().clone().requires_grad_(True)
    w = w.detach().clone().requires_grad_(True)
    # autograd.Function.apply takes no keywords, so mxfp4_wgrad_padding is
    # reached through the defaults of the ten parameters before it.
    leading = (x, w, None, None, scaling_type, None, 32, "weight")
    defaults = (True, True, False, False, None, False, None, None, None, None)
    out = lin.QuantizedLinearFunction.apply(*leading, *defaults, padding)
    out.backward(dy)
    return out, x.grad, w.grad


def _record_gemms(monkeypatch):
    calls = []
    dispatch = lin.gemm_mxfp4_dispatch

    def record(a, b, sa, sb, **kwargs):
        calls.append((kwargs.get("direction"), tuple(a.shape), tuple(b.shape)))
        return dispatch(a, b, sa, sb, **kwargs)

    monkeypatch.setattr(lin, "gemm_mxfp4_dispatch", record)
    return calls


def _pad_quantizers_explicitly(monkeypatch):
    dual, dequant = (
        quant_ops.dual_layout_quant_mxfp4,
        quant_ops.dequant_hadamard_quant_mxfp4,
    )

    def dual_padded(x, *args, target_rows=None, **kwargs):
        if target_rows is not None:
            x = _pad_rows(x, target_rows)
        return dual(x, *args, **kwargs)

    def dequant_padded(data, scales, *args, target_rows=None, **kwargs):
        if target_rows is not None:
            data = _pad_rows(data, target_rows)
            scales = _pad_rows(scales, target_rows)
        return dequant(data, scales, *args, **kwargs)

    monkeypatch.setattr(quant_ops, "dual_layout_quant_mxfp4", dual_padded)
    monkeypatch.setattr(quant_ops, "dequant_hadamard_quant_mxfp4", dequant_padded)


def _compiled_variants(kernel):
    caches = getattr(kernel, "device_caches", None)
    if caches is not None:
        return sum(len(entry[0]) for entry in caches.values())
    return sum(len(cache) for cache in kernel.cache.values())


@pytest.mark.parametrize("use_sr", [False, True])
@pytest.mark.parametrize("rows,target", ROWS)
def test_dual_layout_target_rows_matches_explicit_padding(use_sr, rows, target):
    torch.manual_seed(31)
    x = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16)
    sign = torch.ones(G, device=x.device, dtype=torch.bfloat16)
    kwargs = {
        "block_size": BLOCK,
        "g": G,
        "use_sr_row": use_sr,
        "use_sr_transposed": use_sr,
        "philox_seed": 1234,
        "philox_offset": 5678,
    }

    expected = dual_layout_quant_mxfp4(_pad_rows(x, target), sign, **kwargs)
    got = dual_layout_quant_mxfp4(x, sign, target_rows=target, **kwargs)

    for actual, want in zip(got, expected):
        torch.testing.assert_close(actual, want, rtol=0, atol=0)


@pytest.mark.parametrize("use_sr", [False, True])
@pytest.mark.parametrize("rows,target", ROWS)
def test_dequant_hadamard_target_rows_matches_explicit_padding(use_sr, rows, target):
    torch.manual_seed(37)
    x = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16)
    data, scales = convert_to_mxfp4(x, block_size=BLOCK, axis=-1, use_sr=False)
    sign = torch.ones(G, device=x.device, dtype=torch.bfloat16)
    kwargs = {
        "block_size": BLOCK,
        "g": G,
        "use_sr": use_sr,
        "philox_seed": 1234,
        "philox_offset": 5678,
    }

    expected = dequant_hadamard_quant_mxfp4(
        _pad_rows(data, target), _pad_rows(scales, target), sign, **kwargs
    )
    got = dequant_hadamard_quant_mxfp4(data, scales, sign, target_rows=target, **kwargs)

    for actual, want in zip(got, expected):
        torch.testing.assert_close(actual, want, rtol=0, atol=0)


def test_power2_padding_compiles_once_per_bucket():
    sign = torch.ones(G, device="cuda", dtype=torch.bfloat16)
    dual = mxfp4_kernels._dual_layout_quant_mxfp4_kernel
    dequant = mxfp4_kernels._dequant_hadamard_quant_mxfp4_kernel

    def quantize(rows):
        x = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16)
        dual_layout_quant_mxfp4(x, sign, block_size=BLOCK, g=G, target_rows=512)
        data, scales = convert_to_mxfp4(x, block_size=BLOCK, axis=-1, use_sr=False)
        dequant_hadamard_quant_mxfp4(
            data, scales, sign, block_size=BLOCK, g=G, use_sr=True, target_rows=512
        )

    quantize(300)
    before = (_compiled_variants(dual), _compiled_variants(dequant))
    for rows in (400, 500):
        quantize(rows)

    assert (_compiled_variants(dual), _compiled_variants(dequant)) == before


@pytest.mark.parametrize("rows,target", ROWS)
def test_power2_backward_matches_explicitly_padded_quantizers(
    monkeypatch, rows, target
):
    torch.manual_seed(41)
    x = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16)
    dy = torch.randn_like(x)

    calls = _record_gemms(monkeypatch)
    got = _run_linear(x, w, dy, padding="power2")

    assert [shape for direction, shape, _ in calls if direction == "wgrad"] == [
        (256, target // 2)
    ]
    assert got[1].shape == x.shape
    _pad_quantizers_explicitly(monkeypatch)
    expected = _run_linear(x, w, dy, padding="power2")
    for actual, want in zip(got, expected):
        torch.testing.assert_close(actual, want, rtol=0, atol=0)


@pytest.mark.parametrize("rows", [33, 257, 4097])
def test_block_padding_keeps_the_explicit_padding_path(monkeypatch, rows):
    torch.manual_seed(43)
    x = torch.randn((rows, 256), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16)
    dy = torch.randn_like(x)
    seen = []
    dual, dequant = (
        quant_ops.dual_layout_quant_mxfp4,
        quant_ops.dequant_hadamard_quant_mxfp4,
    )

    def dual_seen(*args, target_rows=None, **kwargs):
        seen.append(target_rows)
        return dual(*args, target_rows=target_rows, **kwargs)

    def dequant_seen(*args, target_rows=None, **kwargs):
        seen.append(target_rows)
        return dequant(*args, target_rows=target_rows, **kwargs)

    monkeypatch.setattr(quant_ops, "dual_layout_quant_mxfp4", dual_seen)
    monkeypatch.setattr(quant_ops, "dequant_hadamard_quant_mxfp4", dequant_seen)
    calls = _record_gemms(monkeypatch)

    _, dx, dw = _run_linear(x, w, dy, padding="block")

    assert seen == [None, None]
    padded = -(-rows // BLOCK) * BLOCK
    assert [shape for direction, shape, _ in calls if direction == "wgrad"] == [
        (256, padded // 2)
    ]
    assert dx.shape == x.shape and dw.shape == w.shape


@pytest.mark.parametrize(
    "in_features,out_features,padding,stays_mxfp4",
    [
        (64, 256, "power2", True),
        (256, 64, "power2", False),
        (256, 64, "block", True),
    ],
    ids=["gradient_read_at_logical_rows", "dgrad_output_padded", "block"],
)
def test_power2_padding_past_int32_keeps_layer_bf16(
    monkeypatch, caplog, in_features, out_features, padding, stays_mxfp4
):
    rows, padded_rows = 300, 512
    torch.manual_seed(47)
    x = torch.randn((rows, in_features), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((out_features, in_features), device="cuda", dtype=torch.bfloat16)
    dy = torch.randn((rows, out_features), device="cuda", dtype=torch.bfloat16)
    # A scaled-down 2**31: every logical operand fits under it, but the
    # padded DGrad output of a wide input does not.
    monkeypatch.setattr(
        lin, "_MXFP4_MAX_OPERAND_ELEMS", (rows + padded_rows) // 2 * 256
    )
    monkeypatch.setattr(f"{POLICY}._FALLBACK_WARNED", set())
    calls = _record_gemms(monkeypatch)

    with caplog.at_level(logging.WARNING):
        got = _run_linear(x, w, dy, padding=padding)

    if stays_mxfp4:
        assert calls
        return
    assert not calls
    messages = [r.getMessage() for r in caplog.records]
    assert any(
        m.startswith("MXFP4 BF16 fallback:") and f"padded to {padded_rows} rows" in m
        for m in messages
    )
    expected = _run_linear(x, w, dy, scaling_type="none")
    for actual, want in zip(got, expected):
        torch.testing.assert_close(actual, want, rtol=0, atol=0)
