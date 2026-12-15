# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Both places that make a linear native group32 FP8 refuse, at load, what the
group32 GEMM would get wrong: `LinearBase.__init__` for a checkpoint's native
weight and `process_weights_after_loading` for online MXFP8, through one
`_use_native_group32`. The refusals come before any AITER call, so they run on
the CPU."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter
from torch import nn

E4M3 = torch.float8_e4m3fn
N, K = 64, 256


@pytest.fixture(scope="module")
def m():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            linear=load("atom.model_ops.linear"),
            quant_spec=load("atom.quant_spec"),
            config=load("atom.config"),
        )


def _checkpoint_linear(m, monkeypatch, cls, *, input_size, output_size, block, tp):
    """A native FP8 checkpoint linear of ``block`` source blocks, built by its
    own __init__ on rank 0 of TP ``tp``."""
    group = SimpleNamespace(world_size=tp, rank_in_group=0)
    monkeypatch.setattr(m.linear, "get_tp_group", lambda: group)
    qc = m.config.QuantizationConfig()
    qc.global_spec = m.quant_spec.LayerQuantConfig(
        quant_type=m.linear.QuantType.per_1x32,
        quant_dtype=E4M3,
        weight_block_size=block,
    )
    return getattr(m.linear, cls)(
        input_size,
        output_size,
        bias=False,
        quant_config=qc,
        prefix="layers.0.mlp.proj",
    )


@pytest.mark.parametrize("block", [(1, 32), (32, 32)], ids=["1x32", "32x32"])
def test_a_checkpoint_rank_whose_k_ends_mid_block_is_refused(m, monkeypatch, block):
    """Row-parallel at TP2, a rank's K of 48 ends inside a 1x32 block."""
    with pytest.raises(ValueError, match="TP partitions must align"):
        _checkpoint_linear(
            m,
            monkeypatch,
            "RowParallelLinear",
            input_size=96,
            output_size=N,
            block=block,
            tp=2,
        )


def test_a_checkpoint_rank_whose_rows_end_mid_block_is_refused(m, monkeypatch):
    """Column-parallel at TP2, a rank's 48 rows end inside a 32x32 block."""
    with pytest.raises(ValueError, match="TP partitions must align"):
        _checkpoint_linear(
            m,
            monkeypatch,
            "ColumnParallelLinear",
            input_size=K,
            output_size=96,
            block=(32, 32),
            tp=2,
        )


@pytest.mark.parametrize("block", [(1, 32), (32, 32)], ids=["1x32", "32x32"])
def test_an_aligned_checkpoint_linear_is_native_group32(m, monkeypatch, block):
    layer = _checkpoint_linear(
        m,
        monkeypatch,
        "RowParallelLinear",
        input_size=2 * K,
        output_size=N,
        block=block,
        tp=2,
    )
    assert layer.native_a8_group_rows == block[0]


def _online_layer(m, fp8_dtype, input_size=K):
    """A linear whose online quantization has just produced MXFP8 bytes of
    ``fp8_dtype``; *input_size* is this rank's K."""

    def online_quantize_weight():
        weight = torch.zeros(N, input_size, dtype=torch.uint8).view(fp8_dtype)
        layer.weight = nn.Parameter(weight, requires_grad=False)
        layer.weight_scale = nn.Parameter(
            torch.zeros(N, input_size // 32, dtype=torch.uint8), requires_grad=False
        )
        layer.quant_type = m.linear.QuantType.per_1x32
        layer.params_dtype = fp8_dtype

    layer = SimpleNamespace(
        prefix="layers.0.mlp.down_proj",
        input_size=input_size,
        output_partition_sizes=[N],
        weight=nn.Parameter(
            torch.zeros(N, input_size, dtype=torch.bfloat16), requires_grad=False
        ),
        weight_scale=None,
        quant_type=m.linear.QuantType.No,
        params_dtype=torch.bfloat16,
        quant_config=SimpleNamespace(online_quant=True),
        native_a8_group_rows=None,
        runs_bf16=False,
        needs_preshuffled_weight=False,
        weight_loader_process=None,
        bias=None,
        _parameters={},
        online_quantize_weight=online_quantize_weight,
    )
    return layer


def test_online_mxfp8_refuses_an_fnuz_weight(m, monkeypatch):
    """gfx942's FP8 is FNUZ: no group32 GEMM, and the BF16 fallback dequantizes
    only E4M3FN, so the FP8 weight would reach the BF16 GEMM."""
    monkeypatch.setattr(m.linear.dtypes, "fp8", torch.float8_e4m3fnuz)
    layer = _online_layer(m, torch.float8_e4m3fnuz)
    with pytest.raises(ValueError, match="E4M3FN"):
        m.linear.LinearBase.process_weights_after_loading(layer)


def test_online_mxfp8_refuses_a_rank_whose_k_ends_mid_block(m, monkeypatch):
    """A row-parallel rank's K must make whole 1x32 blocks: the load scales the
    row it quantizes, a sync this rank's shard alone."""
    monkeypatch.setattr(m.linear.dtypes, "fp8", E4M3)
    layer = _online_layer(m, E4M3, input_size=K + 16)
    with pytest.raises(ValueError, match="TP partitions must align"):
        m.linear.LinearBase.process_weights_after_loading(layer)
