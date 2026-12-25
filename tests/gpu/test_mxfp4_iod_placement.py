# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""One rank's DeepSeek-V4.1-Flash EP4 expert weights, without a checkpoint."""

from types import SimpleNamespace

import pytest
import torch
from conftest import atom_config_double

from atom.config import use_custom_atom_config
from atom.model_ops.moe import Mxfp4MoEMethod
from atom.models.deepseek_v41.moe import mark_inplace_expert_readers


@pytest.mark.arch("gfx1250")
@pytest.mark.parametrize("experts", [384, 128], ids=["target", "draft"])
@pytest.mark.parametrize("enabled", [True, False], ids=["default", "opt-out"])
def test_ep4_dspark_iod_placement(monkeypatch, experts, enabled):
    from aiter import QuantType, dtypes
    from aiter.ops.flydsl import iod_locality

    if enabled:
        monkeypatch.delenv("AITER_IOD_PLACE", raising=False)
    else:
        monkeypatch.setenv("AITER_IOD_PLACE", "0")
    monkeypatch.setenv("ATOM_MORI_V2", "1")
    monkeypatch.setenv("ATOM_MONO_ENABLE", "1")
    monkeypatch.delenv("ATOM_USE_TRITON_MOE", raising=False)
    monkeypatch.delenv("ATOM_PRELOAD", raising=False)
    # After DP attention folds the four TP ranks into four DP workers.
    config = atom_config_double(
        tensor_parallel_size=1,
        enable_dp_attention=True,
        enable_expert_parallel=True,
        parallel_config=SimpleNamespace(data_parallel_size=4),
        speculative_config=SimpleNamespace(method="dspark", num_speculative_tokens=5),
        kv_cache_dtype="fp4",
        index_cache_dtype="fp4",
        index_cache_layout="natural",
    )
    config.is_multinode_tp = False
    hidden, inter = 5120, 2304
    moe = SimpleNamespace(
        use_ep=True,
        use_mori_kernels=True,
        mxfp4_fp8_activations=True,
        a_quant_dtype=None,
        in_dtype=torch.bfloat16,
        hidden_dim=hidden,
    )
    quant = SimpleNamespace(
        quant_type=QuantType.per_1x32,
        quant_dtype=dtypes.fp4x2,
        quant_method=None,
        is_dynamic=True,
    )
    layer = torch.nn.Module()
    layer.hidden_size = hidden
    layer.intermediate_size_per_partition = inter
    layer.has_bias = layer.has_inplace_expert_reader = False
    with use_custom_atom_config(config):
        mark_inplace_expert_readers(
            [SimpleNamespace(ffn=SimpleNamespace(experts=layer))]
        )
        method = Mxfp4MoEMethod(quant, moe)
        with torch.device("cuda"):
            method.create_weights(layer, experts // 4, hidden, inter, dtypes.fp4x2)
        method.process_weights_after_loading(layer)

    # Use the Parameters retained by ATOM, not the temporary shuffle results.
    # lookup also checks that the scale is the one registered with the weight.
    for stage in ("w13_weight", "w2_weight"):
        w, scale = getattr(layer, stage), getattr(layer, stage + "_scale")
        table, _, _ = iod_locality.lookup(
            w, scale, w.shape[1], w.shape[2] * 2, 256, 128
        )
        assert (table is not None) is enabled, stage
