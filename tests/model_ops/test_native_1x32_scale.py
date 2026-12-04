# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A preshuffled native 1x32 FP8 weight's scale takes aiter's GEMM layout."""

from types import SimpleNamespace

import pytest
import torch
from conftest import require_gpu_stack
from torch import nn

require_gpu_stack("aiter")

from aiter import QuantType, dtypes
from aiter.ops.shuffle import shuffle_mxfp8_bpreshuffle_scale

from atom.model_ops.linear import LinearBase
from atom.rollout.weight_updater import WeightUpdaterMixin

N, K, u8 = 128, 256, torch.uint8
_g = torch.Generator().manual_seed(0)
OLD, NEW = torch.randint(0, 255, (2, N, K // 32), dtype=u8, generator=_g)


def _want(raw):
    return shuffle_mxfp8_bpreshuffle_scale(raw.view(dtypes.fp8_e8m0)).view(u8)


def _layer(rows, scale):
    layer = SimpleNamespace(
        weight=nn.Parameter(
            torch.randn(len(scale) * rows, scale.shape[1] * 32).to(dtypes.fp8),
            requires_grad=False,
        ),
        weight_scale=nn.Parameter(
            scale.clone().view(dtypes.fp8_e8m0), requires_grad=False
        ),
        quant_type=QuantType.per_1x32,
        params_dtype=dtypes.fp8,
        needs_preshuffled_weight=True,  # shuffled on every arch
        native_a8_group_rows=rows,
        runs_bf16=False,  # the group32 FP8 GEMM path, not the BF16 fallback
        weight_scale_row_group=rows,
        bias=None,
        _parameters={},
    )
    LinearBase.process_weights_after_loading(layer)
    return layer


@pytest.fixture
def layer():
    return _layer(1, OLD)


def test_load(layer):
    assert layer.weight.is_shuffled
    assert torch.equal(layer.weight_scale.view(u8), _want(OLD))


def test_sync(layer):
    weight, ptr = layer.weight.view(u8).clone(), layer.weight_scale.data_ptr()
    layer.weight_scale.data.copy_(NEW.view(dtypes.fp8_e8m0))
    WeightUpdaterMixin()._post_process_fp8_weight(layer, layer.weight_scale)
    assert torch.equal(layer.weight_scale.view(u8), _want(NEW))
    assert layer.weight_scale.data_ptr() == ptr
    assert torch.equal(layer.weight.view(u8), weight)
    WeightUpdaterMixin()._post_process_fp8_weight(layer, layer.weight)
    assert torch.equal(layer.weight_scale.view(u8), _want(NEW))


def test_sync_32x32():
    # A native 32x32 scale stays row-major at load and after a sync. Its
    # (16, 32) shape is one the old 16x16 `shuffle_weights` would permute.
    old, new = torch.randint(0, 255, (2, 16, 32), dtype=u8, generator=_g)
    layer = _layer(32, old)
    assert layer.weight.is_shuffled
    assert torch.equal(layer.weight_scale.view(u8), old)
    layer.weight_scale.data.copy_(new.view(dtypes.fp8_e8m0))
    WeightUpdaterMixin()._post_process_fp8_weight(layer, layer.weight_scale)
    assert torch.equal(layer.weight_scale.view(u8), new)


@pytest.mark.parametrize("start", [0, 16, 32, 48, 96])
def test_row_view(layer, start):
    if start % 32:
        with pytest.raises(ValueError, match="32-row boundaries"):
            LinearBase.make_row_view(layer, start, 32)
    else:
        view = LinearBase.make_row_view(layer, start, 32)
        want = _want(OLD[start : start + 32])
        assert torch.equal(view.weight_scale.view(u8), want)


# --- the MXFP8 decode GEMM route (model_ops/mxfp8_decode_linear.py), aiter's op stubbed ---

DECODE_MIN = 33  # the stub serves 33+ rows, like aiter's o_proj rows


class _FakeDecodeOp:
    """Stands in for ``aiter.ops.flydsl.mxfp8_decode_linear``: rows for any shape from
    DECODE_MIN rows, a scale copy that is the scales + 1, and an output that says which
    path ran (7.0 here, 3.0 from the stubbed ``native_quant_linear``)."""

    MAX_ROWS = 512

    def __init__(self):
        self.warmed = []

    def config(self, m, n, k):
        return (64, 64, 1, None) if DECODE_MIN <= m <= self.MAX_ROWS else None

    def supported(self, m, n, k):
        return self.config(m, n, k) is not None

    def shuffle_weight_scale(self, s):
        return (s.view(u8) + 1).view(s.dtype)

    def warmup(self, weight, scale):
        self.warmed.append(scale)

    def mxfp8_decode_linear(self, x, weight, scale):
        return torch.full((x.shape[0], weight.shape[0]), 7.0, dtype=torch.bfloat16)


@pytest.fixture
def decode_layer(monkeypatch):
    if dtypes.fp8 != torch.float8_e4m3fn:
        pytest.skip("the decode route serves OCP e4m3 weights (gfx950) only")
    from atom.model_ops import blockscale
    from atom.model_ops import mxfp8_decode_linear as route

    op = _FakeDecodeOp()
    monkeypatch.setattr(route, "_op", lambda: op)
    monkeypatch.setattr(
        blockscale,
        "native_quant_linear",
        lambda x, w, *a, **kw: torch.full(
            (x.shape[0], w.shape[0]), 3.0, dtype=torch.bfloat16
        ),
    )
    layer = _layer(1, OLD)
    layer.__dict__.update(
        prefix="t.o_proj",
        is_output_padded=False,
        tp_dim=1,
        tp_size=1,
        reduce_results=False,
    )
    return layer, op


def _run(layer, rows, dtype=torch.bfloat16):
    return LinearBase.forward(layer, torch.zeros(rows, K, dtype=dtype))


def test_decode_prepare(decode_layer):
    layer, op = decode_layer
    # the copy: the GEMM's order of the (load-shuffled) scales, compiled at load
    assert torch.equal(
        layer._mxfp8_decode_scale.view(u8), layer.weight_scale.view(u8) + 1
    )
    assert op.warmed == [layer._mxfp8_decode_scale]


def test_decode_dispatch(decode_layer):
    layer, _ = decode_layer
    assert bool((_run(layer, 64) == 7.0).all())  # a row count aiter serves
    assert bool((_run(layer, 16) == 3.0).all())  # below its rows: native
    assert bool((_run(layer, 64, torch.float16) == 3.0).all())  # not bf16: native


def test_decode_sync_refreshes_in_place(decode_layer):
    layer, _ = decode_layer
    ptr = layer._mxfp8_decode_scale.data_ptr()
    layer.weight_scale.data.copy_(NEW.view(dtypes.fp8_e8m0))
    WeightUpdaterMixin()._post_process_fp8_weight(layer, layer.weight_scale)
    assert layer._mxfp8_decode_scale.data_ptr() == ptr
    assert torch.equal(layer._mxfp8_decode_scale.view(u8), _want(NEW) + 1)


def test_decode_sleep(decode_layer):
    layer, _ = decode_layer
    shape = layer._mxfp8_decode_scale.shape
    LinearBase.release_weight_memory(layer)
    assert layer._mxfp8_decode_scale is None
    assert bool((_run(layer, 64) == 3.0).all())  # released: native
    LinearBase.resume_weight_memory(layer)
    assert layer._mxfp8_decode_scale.shape == shape
    layer.weight_scale.data.copy_(NEW.view(dtypes.fp8_e8m0))
    WeightUpdaterMixin()._post_process_fp8_weight(layer, layer.weight_scale)
    assert torch.equal(layer._mxfp8_decode_scale.view(u8), _want(NEW) + 1)
