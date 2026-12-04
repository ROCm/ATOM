# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Exercise HC dispatch through weight preparation and the actual mix methods."""

from types import MethodType
from types import SimpleNamespace as NS

import pytest
import torch
from aiter_stub import atom_under_stubs


@pytest.fixture(scope="module")
def hc_module():
    with atom_under_stubs() as load:
        yield load("atom.model_ops.qwen4_exp.hyperconnection")


@pytest.fixture
def make_layer(hc_module, monkeypatch):
    def make(
        *,
        arch="gfx942",
        cus=80,
        hidden=2560,
        count=4,
        rank=320,
        inject=True,
        norm_dtype=torch.bfloat16,
        up_dtype=torch.bfloat16,
        strided_up=False,
    ):
        dim = hidden * count
        up = torch.empty(dim, rank * (2 if strided_up else 1), dtype=up_dtype)
        if strided_up:
            up = up[:, ::2]
        chunks = hc_module.hc_row_chunks(hidden, count)
        layer = NS(
            hidden_size=hidden,
            hc_count=count,
            hc_dim=dim,
            row_chunks=chunks,
            rows_max=hc_module.HC_ROWS_MAX if chunks else 0,
            input_mix_weight_down=NS(
                weight=torch.empty(rank, dim, dtype=torch.bfloat16)
            ),
            input_mix_weight_up=NS(weight=up),
            block_inject_weight=(
                NS(weight=torch.empty(count, dim, dtype=torch.bfloat16))
                if inject
                else None
            ),
            hc_norm=NS(
                weight=torch.empty(dim, dtype=norm_dtype), variance_epsilon=1e-6
            ),
        )
        monkeypatch.setattr(hc_module, "get_gfx_runtime", lambda: arch)
        monkeypatch.setattr(hc_module, "get_cu_num", lambda: cus)
        hc_module.Qwen4ExpHyperConnection.process_weights_after_loading(layer)
        layer._mix_fused = MethodType(
            hc_module.Qwen4ExpHyperConnection._mix_fused, layer
        )

        def unexpected_arch_probe():
            pytest.fail("mix must use eligibility cached after weight loading")

        monkeypatch.setattr(hc_module, "get_gfx_runtime", unexpected_arch_probe)
        monkeypatch.setattr(hc_module, "get_cu_num", unexpected_arch_probe)
        return layer

    return make


@pytest.fixture
def install_ops(hc_module, monkeypatch):
    def install(layer, x):
        rows = x.shape[0]
        result = NS(
            calls=[],
            h=torch.full_like(x, 11),
            normed=torch.full_like(x, 13),
            mixed=torch.full((rows, layer.hidden_size), 17, dtype=x.dtype),
            raw=(
                torch.full((rows, layer.hc_count), 23, dtype=x.dtype)
                if layer.block_inject_weight is not None
                else None
            ),
            down=torch.full((rows, layer.fused_w_cat.shape[0]), 29, dtype=x.dtype),
            gate=torch.full((rows, layer.fused_rank), 31, dtype=x.dtype),
            up=torch.full_like(x, 37),
            q=torch.empty(rows, layer.hidden_size, dtype=torch.float8_e4m3fnuz),
            scale=torch.ones(rows, 1, dtype=torch.float32),
        )

        def hc_rows(*args):
            result.calls.append(("hc_rows", args, {}))
            return result.h, result.mixed, result.raw

        def combine(*args, **kwargs):
            result.calls.append(("hc_combine_norm", args, kwargs))
            h_out = kwargs["h_out"]
            return result.h if h_out is None else h_out, result.normed

        def mm(x, weight, **kwargs):
            result.calls.append(("tgemm", (x, weight), kwargs))
            return result.down if weight is layer.fused_w_cat else result.up

        def silu(*args):
            result.calls.append(("scaled_silu", args, {}))
            return result.gate

        def mean(*args, out):
            result.calls.append(("hc_gated_mean", args, {"out": out}))
            return result.mixed if out is None else out

        def mean_quant(*args):
            result.calls.append(("hc_gated_mean_quant", args, {}))
            return result.mixed, result.q, result.scale

        for name, fn in (
            ("hc_rows", hc_rows),
            ("hc_combine_norm", combine),
            ("scaled_silu", silu),
            ("hc_gated_mean", mean),
            ("hc_gated_mean_quant", mean_quant),
        ):
            monkeypatch.setattr(hc_module, name, fn)
        # Replace the binding, not a lazy MagicMock child removed by pytest teardown.
        monkeypatch.setattr(hc_module, "tgemm", NS(mm=mm))
        return result

    return install


@pytest.mark.parametrize("inject", [False, True])
@pytest.mark.parametrize("combine", [False, True])
def test_m3_routes_through_hc_rows(make_layer, install_ops, inject, combine):
    layer = make_layer(inject=inject)
    assert type(layer._hc_rows_max) is int and layer._hc_rows_max == 3
    x = torch.empty(3, layer.hc_dim, dtype=torch.bfloat16)
    ops = install_ops(layer, x)
    pending = (
        (torch.empty(3, layer.hidden_size), torch.empty(3, layer.hc_count))
        if combine
        else None
    )
    mixed, quantized, residuals = layer._mix_fused(x, pending, None)
    assert [call[0] for call in ops.calls] == ["hc_rows"]
    args = ops.calls[0][1]
    assert args[0] is x and args[1] is layer.hc_norm.weight
    assert args[2] is layer.fused_w_cat
    assert args[3] is layer.input_mix_weight_up.weight
    assert args[6] is inject
    assert args[7] == layer.row_chunks
    assert args[8] is (pending[0] if combine else None)
    assert args[9] is (pending[1] if combine else None)
    assert mixed is ops.mixed and quantized is None
    assert residuals[0] is ops.h and residuals[1] is ops.raw


@pytest.mark.parametrize("rows", [1, 2])
@pytest.mark.parametrize("arch", ["gfx942", "gfx950", "gfx1250"])
def test_existing_small_row_route_is_unchanged(make_layer, install_ops, rows, arch):
    layer = make_layer(arch=arch)
    x = torch.empty(rows, layer.hc_dim, dtype=torch.bfloat16)
    ops = install_ops(layer, x)
    _, quantized, _ = layer._mix_fused(x, None, torch.float8_e4m3fnuz)
    assert [call[0] for call in ops.calls] == ["hc_rows"]
    assert quantized is None
    assert ops.calls[0][1][7] == layer.row_chunks
    assert ops.calls[0][1][8:] == (None, None)


@pytest.mark.parametrize(
    "options,rows",
    [
        ({}, 4),
        ({"cus": 304}, 3),
        ({"cus": 40}, 3),
        ({"norm_dtype": torch.float32}, 3),
        ({}, 5),
        ({}, 8),
        ({"arch": "gfx90a"}, 3),
        ({"arch": "gfx950"}, 3),
        ({"arch": "gfx1250"}, 3),
        ({"hidden": 1280}, 3),
        ({"count": 2}, 3),
        ({"rank": 128}, 3),
        ({"norm_dtype": torch.float16}, 3),
        ({"up_dtype": torch.float16}, 3),
        ({"strided_up": True}, 3),
        ({"hidden": 2304}, 1),
        ({"hidden": 2304}, 2),
        ({"count": 2}, 1),
        ({"count": 2}, 2),
    ],
)
def test_excluded_cases_run_the_gemm_route(make_layer, install_ops, options, rows):
    layer = make_layer(**options)
    x = torch.empty(rows, layer.hc_dim, dtype=torch.bfloat16)
    ops = install_ops(layer, x)
    mixed, quantized, (h, raw) = layer._mix_fused(x, None, None)
    assert [call[0] for call in ops.calls] == [
        "hc_combine_norm",
        "tgemm",
        "scaled_silu",
        "tgemm",
        "hc_gated_mean",
    ]
    assert ops.calls[0][1][4:] == (None, None)
    assert ops.calls[1][1][0] is ops.normed
    assert ops.calls[1][1][1] is layer.fused_w_cat
    assert ops.calls[3][1][0] is ops.gate
    assert ops.calls[3][1][1] is layer.input_mix_weight_up.weight
    assert mixed is ops.mixed and quantized is None and h is ops.h
    assert torch.equal(raw, ops.down[:, layer.fused_rank :])


def test_runtime_uses_only_row_count(make_layer, install_ops):
    layer = make_layer()
    x = torch.empty(3, layer.hc_dim, dtype=torch.bfloat16)
    ops = install_ops(layer, x)

    class RowOnlyInput:
        shape = (3, layer.hc_dim)

        @property
        def dtype(self):
            pytest.fail("dtype is a load-time invariant")

        def is_contiguous(self):
            pytest.fail("input layout is a load-time invariant")

    layer._mix_fused(RowOnlyInput(), None, None)
    assert [call[0] for call in ops.calls] == ["hc_rows"]


@pytest.mark.parametrize("inject", [False, True])
@pytest.mark.parametrize("quantized_consumer", [False, True])
def test_gemm_pending_buffers_and_quantized_consumer(
    make_layer, install_ops, inject, quantized_consumer
):
    # M3 with a quantized consumer must use GEMMs; M4 checks the nonquantized
    # fallback's caller-owned output path as well.
    layer = make_layer(inject=inject)
    rows = 3 if quantized_consumer else 4
    x = torch.empty(rows, layer.hc_dim, dtype=torch.bfloat16)
    ops = install_ops(layer, x)
    pending = (torch.empty(rows, layer.hidden_size), torch.empty(rows, layer.hc_count))
    h_out = torch.empty_like(x)
    mixed_out = torch.empty(rows, layer.hidden_size, dtype=x.dtype)
    quant_dtype = torch.float8_e4m3fnuz if quantized_consumer else None
    mixed, quantized, (h, raw) = layer._mix_fused(
        x, pending, quant_dtype, h_out=h_out, mixed_out=mixed_out
    )
    assert [call[0] for call in ops.calls] == [
        "hc_combine_norm",
        "tgemm",
        "scaled_silu",
        "tgemm",
        "hc_gated_mean_quant" if quantized_consumer else "hc_gated_mean",
    ]
    combine = ops.calls[0]
    assert combine[1][4] is pending[0] and combine[1][5] is pending[1]
    assert combine[2]["h_out"] is h_out and h is h_out
    if quantized_consumer:
        assert mixed is ops.mixed
        assert quantized[0] is ops.q and quantized[1] is ops.scale
        assert ops.calls[-1][1][-1] is quant_dtype
    else:
        assert mixed is mixed_out and quantized is None
        assert ops.calls[-1][2]["out"] is mixed_out
    if inject:
        assert torch.equal(raw, ops.down[:, layer.fused_rank :])
    else:
        assert raw is None


def test_m3_rows_copy_into_caller_owned_buffers(hc_module, make_layer, install_ops):
    layer = make_layer()
    x = torch.empty(6, layer.hc_dim, dtype=torch.bfloat16)
    selected = slice(1, 4)
    ops = install_ops(layer, x[selected])
    pending = (torch.empty(3, layer.hidden_size), torch.zeros(6, layer.hc_count))
    mixed_out = torch.full((3, layer.hidden_size), -5, dtype=x.dtype)
    h_out = torch.full_like(x, -5)
    raw_out = torch.full((6, layer.hc_count), -5, dtype=x.dtype)
    hc_module.Qwen4ExpHyperConnection.mix_fused_rows(
        layer,
        x,
        pending,
        selected,
        mixed_out=mixed_out,
        h_out=h_out,
        raw_out=raw_out,
    )
    assert [call[0] for call in ops.calls] == ["hc_rows"]
    assert ops.calls[0][1][7] == layer.row_chunks
    assert ops.calls[0][1][8] is pending[0]
    assert torch.equal(ops.calls[0][1][9], pending[1][selected])
    assert torch.equal(mixed_out, ops.mixed)
    assert torch.equal(h_out[selected], ops.h)
    assert torch.equal(raw_out[selected], ops.raw)
    assert torch.all(h_out[[0, 4, 5]] == -5)
    assert torch.all(raw_out[[0, 4, 5]] == -5)


@pytest.mark.parametrize("options", [{"hidden": 2304}, {"count": 2}])
@pytest.mark.parametrize("rows", [1, 2])
def test_unsupported_geometry_quantizes_through_gemm(
    make_layer, install_ops, options, rows
):
    layer = make_layer(**options)
    assert layer.rows_max == layer._hc_rows_max == 0
    x = torch.empty(rows, layer.hc_dim, dtype=torch.bfloat16)
    ops = install_ops(layer, x)
    mixed, quantized, _ = layer._mix_fused(x, None, torch.float8_e4m3fnuz)
    assert [call[0] for call in ops.calls] == [
        "hc_combine_norm",
        "tgemm",
        "scaled_silu",
        "tgemm",
        "hc_gated_mean_quant",
    ]
    assert mixed is ops.mixed
    assert quantized[0] is ops.q and quantized[1] is ops.scale
