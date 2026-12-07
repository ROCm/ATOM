# SPDX-License-Identifier: MIT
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
from aiter.ops.shuffle import shuffle_mxfp8_bpreshuffle_scale

from atom.model_ops.linear import LinearBase
from atom.quantization.quark.utils import quant_weight_online
from atom.rollout.reload_policy import _requantise_per_1x32

N, K = 256, 512
_g = torch.Generator(device="cuda").manual_seed(0)
W = torch.randn(N, K, device="cuda", generator=_g).to(torch.bfloat16)


def _online_layer(preshuffled):
    """A linear whose online quantization has just produced MXFP8."""

    def online_quantize_weight():
        q, s = quant_weight_online(W, QuantType.per_1x32, dtypes.fp8)
        layer.weight = nn.Parameter(q, requires_grad=False)
        layer.weight_scale = nn.Parameter(s, requires_grad=False)
        layer.quant_type = QuantType.per_1x32
        layer.params_dtype = dtypes.fp8

    layer = SimpleNamespace(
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


@pytest.mark.parametrize("preshuffled", [False, True])
def test_online_mxfp8_becomes_native_1x32(preshuffled):
    layer = _online_layer(preshuffled)
    assert layer.native_a8_group_rows == 1
    if layer.runs_bf16:
        assert layer.weight.dtype == torch.bfloat16 and layer.weight_scale is None
        return
    q, s = quant_weight_online(W, QuantType.per_1x32, dtypes.fp8)
    assert layer.weight.dtype == dtypes.fp8
    assert layer.weight_scale.shape == (N, K // 32)
    want = shuffle_mxfp8_bpreshuffle_scale(s) if layer.weight.is_shuffled else s
    assert torch.equal(layer.weight_scale.view(torch.uint8), want.view(torch.uint8))
    if not layer.weight.is_shuffled:
        assert torch.equal(layer.weight.view(torch.uint8), q.view(torch.uint8))


@pytest.mark.parametrize("preshuffled", [False, True])
def test_requantised_sync_matches_the_load(preshuffled):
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
