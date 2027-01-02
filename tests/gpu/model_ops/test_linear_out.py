# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`Linear.forward(out=)`: the result is written into the caller's tensor, as
a graph boundary reads it at one address (the unquantised GEMM) or as a row
range of a larger buffer (the per-token FP8 GEMM)."""

from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("rows", [1, 8, 384])
def test_an_unquantised_linear_writes_its_result_into_out(monkeypatch, rows):
    from atom.model_ops import linear

    group = SimpleNamespace(rank_in_group=0, world_size=1)
    monkeypatch.setattr(linear, "get_tp_group", lambda: group)
    layer = linear.ReplicatedLinear(
        7168, 64, bias=False, quant_config=None, prefix="weights_proj"
    )
    torch.manual_seed(0)
    layer.weight.data = torch.randn(64, 7168, dtype=torch.bfloat16)
    layer = layer.cuda()
    x = torch.randn(rows, 7168, device="cuda", dtype=torch.bfloat16)

    out = torch.full((rows, 64), float("nan"), device="cuda", dtype=torch.bfloat16)
    assert layer.supports_out()
    got = layer(x, out=out)

    assert got.data_ptr() == out.data_ptr()
    # A split-K backend accumulates in no fixed order, so two plain calls can
    # differ; the result written into `out` may differ from one by no more.
    ref, again = layer(x), layer(x)
    spread = (again.float() - ref.float()).abs().max().item()
    assert not out.isnan().any()
    assert (out.float() - ref.float()).abs().max().item() <= 4 * spread


# aiter's gemm_a8w8_bpreshuffle_out runs on these only.
@pytest.mark.arch("gfx942", "gfx950")
def test_a_per_token_fp8_linear_writes_a_row_range_of_out(monkeypatch):
    """The per-token FP8 preshuffle GEMM (`supports_rows_out`) writes a row
    range of a larger buffer in place, as sequence parallelism's input
    projection does, and leaves the rows around it untouched."""
    from aiter import QuantType, dtypes

    from atom.config import QuantizationConfig
    from atom.model_ops import linear
    from atom.quant_spec import LayerQuantConfig

    group = SimpleNamespace(rank_in_group=0, world_size=1)
    monkeypatch.setattr(linear, "get_tp_group", lambda: group)
    config = QuantizationConfig()
    config.global_spec = LayerQuantConfig(
        quant_type=QuantType.per_Token, quant_dtype=dtypes.fp8
    )
    n, k = 256, 512
    layer = linear.ReplicatedLinear(k, n, bias=False, quant_config=config, prefix="p")
    torch.manual_seed(0)
    w = torch.randn(n, k) * 0.05
    scale = w.abs().amax(-1, keepdim=True) / torch.finfo(dtypes.fp8).max
    layer.weight.data = (w / scale).to(dtypes.fp8)
    layer.weight_scale.data = scale.float()
    layer = layer.cuda()
    layer.process_weights_after_loading()
    assert layer.supports_rows_out() and not layer.supports_out()

    x = torch.randn(100, k, device="cuda", dtype=torch.bfloat16)
    out = torch.full((128, n), float("nan"), device="cuda", dtype=torch.bfloat16)
    rows = out[8:108]
    got = layer(x, out=rows)

    assert got.data_ptr() == rows.data_ptr()
    assert out[:8].isnan().all() and out[108:].isnan().all()
    ref, again = layer(x), layer(x)
    spread = (again.float() - ref.float()).abs().max().item()
    assert not rows.isnan().any()
    assert (rows.float() - ref.float()).abs().max().item() <= 4 * spread
