# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Online MXFP8 linears are native 1x32 FP8 ones, and a sync requantises them
into the bytes the load built."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

pytest.importorskip("aiter")
if not torch.cuda.is_available():
    pytest.skip("aiter's MXFP8 quantiser runs on the GPU", allow_module_level=True)

from aiter import QuantType, dtypes
from aiter.jit.utils.chip_info import get_gfx
from aiter.ops.shuffle import shuffle_mxfp8_bpreshuffle_scale

from atom.model_ops.linear import LinearBase
from atom.quantization.quark.utils import quant_weight_online
from atom.rollout.reload_policy import _requantise_per_1x32

N, K = 256, 512
_g = torch.Generator(device="cuda").manual_seed(0)
W = torch.randn(N, K, device="cuda", generator=_g).to(torch.bfloat16)

# gfx942's FP8 is FNUZ, which online MXFP8 refuses at load.
needs_e4m3fn = pytest.mark.skipif(
    dtypes.fp8 != torch.float8_e4m3fn, reason="online MXFP8 needs an E4M3FN FP8"
)


def _hold(monkeypatch, preshuffled):
    """Hold the weight preshuffled or row-major as asked: on gfx950,
    ATOM_GROUP32_WEIGHT_PRESHUFFLE would shuffle a row-major one too."""
    if preshuffled:
        return
    if get_gfx() == "gfx1250":
        pytest.skip("gfx1250's only group32 GEMM reads a preshuffled weight")
    monkeypatch.setenv("ATOM_GROUP32_WEIGHT_PRESHUFFLE", "0")


def _online_layer(preshuffled, *, input_size=K, quantize=None):
    """A linear whose online quantization has just produced MXFP8; *input_size*
    is this rank's K."""

    def online_quantize_weight():
        if quantize is None:
            q, s = quant_weight_online(W, QuantType.per_1x32, dtypes.fp8)
        else:
            q, s = quantize()
        layer.weight = nn.Parameter(q, requires_grad=False)
        layer.weight_scale = nn.Parameter(s, requires_grad=False)
        layer.quant_type = QuantType.per_1x32
        layer.params_dtype = q.dtype

    layer = SimpleNamespace(
        prefix="layers.0.mlp.down_proj",
        input_size=input_size,
        output_partition_sizes=[N],
        weight=nn.Parameter(W.clone(), requires_grad=False),
        weight_scale=None,
        quant_type=QuantType.No,
        params_dtype=torch.bfloat16,
        quant_config=SimpleNamespace(online_quant=True),
        native_a8_group_rows=None,
        runs_bf16=False,
        needs_preshuffled_weight=preshuffled,
        weight_loader_process=None,
        bias=None,
        _parameters={},
        online_quantize_weight=online_quantize_weight,
    )
    LinearBase.process_weights_after_loading(layer)
    return layer


@needs_e4m3fn
@pytest.mark.parametrize("preshuffled", [False, True])
def test_online_mxfp8_becomes_native_1x32(monkeypatch, preshuffled):
    _hold(monkeypatch, preshuffled)
    layer = _online_layer(preshuffled)
    assert layer.native_a8_group_rows == 1
    if layer.runs_bf16:
        assert layer.weight.dtype == torch.bfloat16 and layer.weight_scale is None
        return
    q, s = quant_weight_online(W, QuantType.per_1x32, dtypes.fp8)
    assert layer.weight.dtype == dtypes.fp8
    assert layer.weight_scale.shape == (N, K // 32)
    assert getattr(layer.weight, "is_shuffled", False) == preshuffled
    want = shuffle_mxfp8_bpreshuffle_scale(s) if preshuffled else s
    assert torch.equal(layer.weight_scale.view(torch.uint8), want.view(torch.uint8))
    if not preshuffled:
        assert torch.equal(layer.weight.view(torch.uint8), q.view(torch.uint8))


@needs_e4m3fn
@pytest.mark.parametrize("preshuffled", [False, True])
def test_requantised_sync_matches_the_load(monkeypatch, preshuffled):
    _hold(monkeypatch, preshuffled)
    layer = _online_layer(preshuffled)
    if layer.runs_bf16:
        pytest.skip("no group32 FP8 GEMM on this build: the layer runs in BF16")
    q, s = _requantise_per_1x32(layer, W.float(), dtypes.fp8)
    want_q, _ = quant_weight_online(W, QuantType.per_1x32, dtypes.fp8)
    assert torch.equal(q.view(torch.uint8), want_q.view(torch.uint8))
    # in the dtype and layout the layer stores it in: the updater's
    # `scale.to(weight_scale.dtype)` must not convert E8M0 bytes
    assert s.dtype == layer.weight_scale.dtype
    assert torch.equal(s.view(torch.uint8), layer.weight_scale.view(torch.uint8))


def test_online_mxfp8_needs_an_e4m3fn_weight(monkeypatch):
    """gfx942's FP8 is FNUZ, which has no group32 GEMM, and the BF16 fallback
    dequantizes only E4M3FN: the FP8 weight would reach the BF16 GEMM."""
    with pytest.raises(ValueError, match="E4M3FN"):
        _online_layer(False, quantize=_zeros(monkeypatch, torch.float8_e4m3fnuz))


def test_online_mxfp8_refuses_a_rank_whose_k_ends_mid_block(monkeypatch):
    """A row-parallel rank's K must make whole 1x32 blocks: the load scales the
    row it quantizes, a sync this rank's shard alone."""
    with pytest.raises(ValueError, match="TP partitions must align"):
        _online_layer(
            False,
            input_size=K // 2 + 16,
            quantize=_zeros(monkeypatch, torch.float8_e4m3fn),
        )


def _zeros(monkeypatch, fp8_dtype):
    """An online quantizer that returns zero MXFP8 bytes of *fp8_dtype*, the
    FP8 this arch is taken to have."""
    monkeypatch.setattr(dtypes, "fp8", fp8_dtype)

    def quantize():
        weight = torch.zeros(N, K, dtype=fp8_dtype, device="cuda")
        scale = torch.zeros(N, K // 32, dtype=torch.uint8, device="cuda")
        return weight, scale.view(dtypes.fp8_e8m0)

    return quantize
