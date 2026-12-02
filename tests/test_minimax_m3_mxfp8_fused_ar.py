# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MiniMax-M3 native MXFP8 fused all-reduce: the gate and the helper.

Loaded through ``atom_without_aiter``, so these run in the CPU job against the
AITER stand-ins, and on a GPU host against the real modules.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from aiter_stub import atom_without_aiter

ROWS, HIDDEN = 3, 256
MXFP8 = ("per_1x32", torch.float8_e4m3fn)


@pytest.fixture
def mods():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            layernorm=load("atom.model_ops.layernorm"),
            blockscale=load("atom.model_ops.blockscale"),
        )


def _linear(**kw):
    base = {
        "params_dtype": torch.float8_e4m3fn,
        "native_a8_group_rows": 1,
        "runs_bf16": False,
    }
    return SimpleNamespace(**{**base, **kw})


@pytest.mark.parametrize(
    "kw, gfx, want",
    [
        ({}, "gfx1250", True),  # 1x32 weight scales
        ({"native_a8_group_rows": 32}, "gfx1250", True),  # 32x32 weight scales
        ({}, "gfx950", False),
        ({"params_dtype": torch.float8_e4m3fnuz}, "gfx1250", False),
        ({"params_dtype": torch.float4_e2m1fn_x2}, "gfx1250", False),
        ({"native_a8_group_rows": None}, "gfx1250", False),
        ({"runs_bf16": True}, "gfx1250", False),
    ],
)
def test_the_fused_op_feeds_only_native_e4m3fn_group32_linears_on_gfx1250(
    mods, monkeypatch, kw, gfx, want
):
    ln = mods.layernorm
    monkeypatch.setattr(ln, "get_gfx_runtime", lambda: gfx)
    assert ln.fused_allreduce_gemma_rms_norm_mxfp8_supported(_linear(**kw)) is want


def _fake_fused_quant(**kw):
    """aiter's op: (values, residual, scales), the scales shaped by the quant
    asked for: one a row for per-token, one a group of 32 for per_1x32."""
    m, n = ROWS, HIDDEN
    groups = n // 32 if kw["quant_type"] == "per_1x32" else 1
    return (
        torch.empty(m, n, dtype=torch.float8_e4m3fn),
        torch.empty(m, n, dtype=torch.bfloat16),
        torch.empty(m, groups),
    )


def _norm():
    norm = Mock()
    norm.weight, norm.variance_epsilon = object(), 1e-6
    return norm


@pytest.mark.parametrize(
    "quant, kernel_quant, scale_shape",
    [
        ((), ("per_token", None), (ROWS, 1)),  # the default
        (MXFP8, MXFP8, (ROWS, HIDDEN // 32)),
    ],
)
def test_the_helper_asks_the_fused_op_for_its_quant(
    mods, monkeypatch, quant, kernel_quant, scale_shape
):
    ln = mods.layernorm
    monkeypatch.setattr(ln, "get_tensor_model_parallel_world_size", lambda: 4)
    fused = Mock(side_effect=lambda *a, **kw: _fake_fused_quant(**kw))
    monkeypatch.setattr(
        ln, "tensor_model_parallel_fused_allreduce_rmsnorm_quant", fused
    )
    norm = _norm()
    x = torch.randn(ROWS, HIDDEN)
    residual = torch.randn_like(x)

    values, scales, residual_out = ln.fused_allreduce_gemma_rms_norm_quant(
        x, residual, norm, *quant
    )

    quant_type, quant_dtype = kernel_quant
    fused.assert_called_once_with(
        x,
        residual,
        norm.weight,
        norm.variance_epsilon,
        quant_type=quant_type,
        gemma_norm=True,
        quant_dtype=quant_dtype,
    )
    # (values, scales, residual): aiter returns (values, residual, scales)
    assert values.dtype == torch.float8_e4m3fn
    assert scales.shape == scale_shape
    assert residual_out.shape == (ROWS, HIDDEN)
    assert residual_out.dtype == torch.bfloat16


def test_tp1_mxfp8_norms_then_quantizes_to_mxfp8(mods, monkeypatch):
    """At TP 1 there is no all-reduce: the norm, then ``quantize_fp8`` (MXFP8),
    not the per-token quant."""
    ln = mods.layernorm
    monkeypatch.setattr(ln, "get_tensor_model_parallel_world_size", lambda: 1)
    fused = Mock()
    monkeypatch.setattr(
        ln, "tensor_model_parallel_fused_allreduce_rmsnorm_quant", fused
    )
    values = torch.empty(ROWS, HIDDEN, dtype=torch.float8_e4m3fn)
    scales = torch.empty(ROWS, HIDDEN // 32)
    quantize = Mock(return_value=(values, scales))
    monkeypatch.setattr(mods.blockscale, "quantize_fp8", quantize)
    normed = torch.randn(ROWS, HIDDEN)
    residual_out = torch.randn(ROWS, HIDDEN)
    norm = Mock(return_value=(normed, residual_out))
    norm.weight, norm.variance_epsilon = object(), 1e-6
    x = torch.randn(ROWS, HIDDEN)
    residual = torch.randn_like(x)

    out = ln.fused_allreduce_gemma_rms_norm_quant(x, residual, norm, *MXFP8)

    norm.assert_called_once_with(x, residual)
    quantize.assert_called_once_with(normed)
    fused.assert_not_called()
    assert out[0] is values and out[1] is scales and out[2] is residual_out
    assert out[1].shape == (ROWS, HIDDEN // 32)


@pytest.mark.parametrize(
    "quant_type, quant_dtype",
    [
        ("per_1x32", None),  # MXFP4: not this op's
        ("per_1x32", torch.float8_e4m3fnuz),
        ("per_token", torch.float8_e4m3fn),
        ("per_1x128", torch.float8_e4m3fn),
    ],
)
def test_other_quants_raise(mods, quant_type, quant_dtype):
    x = torch.randn(ROWS, HIDDEN)
    with pytest.raises(ValueError, match="no fused AR"):
        mods.layernorm.fused_allreduce_gemma_rms_norm_quant(
            x, torch.randn_like(x), _norm(), quant_type, quant_dtype
        )
