# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Probe the checkpoint writer on an actual offline block-FP8 MoE, without GPUs."""

import os
from types import SimpleNamespace

import pytest
import torch
from aiter import QuantType, dtypes
from conftest import atom_config_double
from torch import nn

from atom.config import use_custom_atom_config
from atom.quant_spec import LayerQuantConfig
from atom.rollout.checkpoint_sync import unsupported_layouts
from atom.rollout.weight_updater import WeightUpdaterMixin


@pytest.fixture
def aiter_quant_arch(monkeypatch):
    # AITER's quant module probes the driver at import, ignoring ARCH.
    from aiter.ops.triton.utils._triton import arch_info

    monkeypatch.setattr(arch_info, "get_arch", lambda: os.environ["ARCH"])


@pytest.fixture
def experts(monkeypatch, aiter_quant_arch):
    from atom.model_ops import moe

    tp = SimpleNamespace(world_size=8, rank_in_group=0)
    dp = SimpleNamespace(world_size=1, rank_in_group=0)
    monkeypatch.setattr(moe, "get_tp_group", lambda: tp)
    monkeypatch.setattr(moe, "get_dp_group", lambda: dp)
    monkeypatch.setattr(
        moe.FusedMoEParallelConfig,
        "make",
        lambda tp, dp, cfg: moe.FusedMoEParallelConfig(tp, dp, 1, 0, 0, 0, False, 1),
    )
    spec = LayerQuantConfig(quant_type=QuantType.per_1x128, quant_dtype=dtypes.fp8)
    quant = SimpleNamespace(
        online_quant=False, get_layer_quant_config=lambda name, **kwargs: spec
    )
    config = atom_config_double(torch_dtype=torch.bfloat16, quant_config=quant)
    with use_custom_atom_config(config):
        layer = moe.FusedMoE(
            num_experts=2,
            top_k=1,
            hidden_size=128,
            intermediate_size=1024,
            prefix="layers.0.ffn.experts",
            quant_config=quant,
        )
        assert isinstance(layer.quant_method, moe.Fp8MoEMethod)
        yield layer


def test_tp8_fp8_experts_accept_checkpoint_sync(experts):
    """A stale shared-expert field used to crash even an unstaged layer at startup."""
    assert experts.shared_expert_staging is None
    assert unsupported_layouts(experts) == []


@pytest.mark.parametrize("field", ["w13_weight", "w2_weight"])
def test_expert_digest_tracks_values_across_shuffle_and_requantization(experts, field):
    runner = SimpleNamespace(_sync_target_model=lambda: experts)
    weight = getattr(experts, field)
    scale = getattr(experts, field + "_scale")
    key = field + ".dequantized"

    def digest():
        return WeightUpdaterMixin.weight_digests(runner, dequantize_blocks=True)[key]

    # Keep the expert axis and all 128x128 blocks distinguishable.
    codes = torch.arange(weight.numel()).reshape(weight.shape) % 7
    codes[1, 0, 0] = 224
    weight.data.copy_(codes.float())
    scale.data.fill_(2)
    baseline = digest()
    codes[1, :128, :128] *= 2
    weight.data.copy_(codes.float())
    scale.data[1, 0, 0] = 1
    experts.quant_method.finish_weight_sync(experts)
    assert digest() == baseline
    scale.data[1, 0, 0] = 0.5
    assert digest() != baseline


def test_prepare_leaves_a_shared_routing_bias_on_its_own_loader(aiter_quant_arch):
    """FusedMoE also registers the gate's e_score_correction_bias. Handing it
    the expert loader would require a shard id when loading gate.bias."""
    from atom.model_ops.moe import FusedMoE

    class _Stub(nn.Module):
        def weight_loader(self, *args):
            raise AssertionError("not for the routing bias")

    stub = _Stub()
    stub.w13_weight = nn.Parameter(torch.zeros(2, 2), requires_grad=False)
    stub.w2_weight_scale = nn.Parameter(torch.zeros(2), requires_grad=False)
    stub.e_score_correction_bias = nn.Parameter(torch.zeros(2), requires_grad=False)

    FusedMoE.prepare_weight_sync(stub)

    assert stub.w13_weight.weight_loader == stub.weight_loader
    assert stub.w2_weight_scale.weight_loader == stub.weight_loader
    assert not hasattr(stub.e_score_correction_bias, "weight_loader")
