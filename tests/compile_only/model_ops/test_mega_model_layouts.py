# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The experts each model builds for `--moe-backend mega` under DP attention
pass AITER's own MegaMoE limits: the model's MoE block through its constructor,
nothing of AITER's answer replaced. The check runs inside `FusedMoE.__init__`,
so what it asks must be what the finished layer builds MegaMoE with."""

from types import SimpleNamespace

import pytest
import torch
from aiter import QuantType, dtypes
from aiter.dist import parallel_state
from aiter.jit.utils import chip_info
from conftest import atom_config_double

from atom.config import use_custom_atom_config
from atom.quant_spec import LayerQuantConfig

CAPACITY = 16384


def _minimax_m3(quant_config):
    from atom.models.minimax_m3.model import MiniMaxM3MoE

    config = SimpleNamespace(
        num_local_experts=128,
        num_experts_per_tok=4,
        hidden_size=6144,
        intermediate_size=3072,
    )
    return MiniMaxM3MoE(config, layer_id=3, quant_config=quant_config, prefix="moe")


def _deepseek_v4_pro(quant_config):
    from atom.models.deepseek_v4 import DeepseekV4Args, MoE

    args = DeepseekV4Args.from_hf_config(
        SimpleNamespace(
            vocab_size=129280,
            hidden_size=7168,
            num_hidden_layers=61,
            num_attention_heads=128,
            moe_intermediate_size=3072,
            n_routed_experts=384,
        )
    )
    args.quant_config = quant_config
    return MoE(5, args, prefix="moe")


def _deepseek_v41_flash(quant_config):
    from atom.models.deepseek_v41.moe import MoE

    config = SimpleNamespace(
        vocab_size=129280,
        hidden_size=5120,
        num_hidden_layers=40,
        num_attention_heads=64,
        moe_intermediate_size=2304,
        n_routed_experts=384,
        fp4ptpc=False,
    )
    return MoE(config, 5, prefix="moe", quant_config=quant_config)


def _deepseek_v41_flash_draft(quant_config):
    from atom.models.deepseek_v41.moe import MoE

    config = SimpleNamespace(
        vocab_size=129280,
        hidden_size=5120,
        num_hidden_layers=40,
        num_attention_heads=64,
        moe_intermediate_size=2304,
        n_routed_experts=128,
        num_experts_per_tok=3,
        fp4ptpc=False,
    )
    return MoE(config, 40, prefix="moe", quant_config=quant_config, enable_eplb=False)


def _kimi_k3(quant_config):
    from atom.models.kimi_k3.model import KimiSparseMoeBlock

    config = SimpleNamespace(
        hidden_size=7168,
        routed_expert_hidden_size=3584,
        moe_intermediate_size=3072,
        num_experts=896,
        num_experts_per_token=16,
        moe_renormalize=True,
        moe_router_activation_func="sigmoid",
        activation_situ_beta=4.0,
        activation_situ_linear_beta=25.0,
    )
    return KimiSparseMoeBlock(config, quant_config=quant_config, prefix="moe")


def _glm52(quant_config):
    from atom.models.deepseek_v2 import DeepseekV2MoE

    config = SimpleNamespace(
        hidden_size=6144,
        moe_intermediate_size=2048,
        n_routed_experts=256,
        n_shared_experts=None,
        num_experts_per_tok=8,
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        topk_method="noaux_tc",
        scoring_func="sigmoid",
        routed_scaling_factor=2.5,
        hidden_act="silu",
    )
    return DeepseekV2MoE(config, quant_config=quant_config, prefix="moe")


def _glm5_next(quant_config):
    from atom.models.glm5_next import Glm5NextMoE

    config = SimpleNamespace(
        hidden_size=4096,
        moe_intermediate_size=2048,
        n_routed_experts=288,
        n_shared_experts=0,
        num_experts_per_tok=8,
        norm_topk_prob=True,
        routed_scaling_factor=2.5,
    )
    return Glm5NextMoE(config, quant_config=quant_config, prefix="moe")


@pytest.fixture
def quant_config(monkeypatch):
    """Rank 0 of an EP8 gfx950 deployment under DP attention, on meta: MXFP4
    experts, every other layer unquantized."""
    # AITER's quant module probes the driver at import, ignoring ARCH.
    from aiter.ops.triton.utils._triton import arch_info

    monkeypatch.setattr(arch_info, "get_arch", lambda: "gfx950")
    from atom.model_ops import moe

    monkeypatch.setattr(chip_info, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(moe, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(moe, "_has_module", lambda name: name == "mori")
    for name, world_size in (("_TP", 1), ("_PCP", 1), ("_DP", 8), ("_EP", 8)):
        group = SimpleNamespace(
            world_size=world_size,
            rank_in_group=0,
            device_group=SimpleNamespace(size=lambda n=world_size: n),
        )
        monkeypatch.setattr(parallel_state, name, group)

    experts = LayerQuantConfig(quant_type=QuantType.per_1x32, quant_dtype=dtypes.fp4x2)
    quant = SimpleNamespace(
        online_quant=False,
        global_quant_config=LayerQuantConfig.no_quant(),
        get_layer_quant_config=lambda name, **kwargs: (
            experts if name.endswith(".experts") else LayerQuantConfig.no_quant()
        ),
    )
    config = atom_config_double(
        moe_backend="mega",
        enable_expert_parallel=True,
        enable_dp_attention=True,
        torch_dtype=torch.bfloat16,
        max_num_batched_tokens=CAPACITY,
        parallel_config=SimpleNamespace(
            data_parallel_size=8, data_parallel_size_local=8
        ),
        compilation_config=SimpleNamespace(static_forward_context={}),
        quant_config=quant,
    )
    with use_custom_atom_config(config), torch.device("meta"):
        yield quant


@pytest.mark.parametrize(
    ("build", "act", "swiglu_limit"),
    [
        (_minimax_m3, "swigluoai", 7.0),
        (_deepseek_v4_pro, "silu", 10.0),
        (_deepseek_v41_flash, "silu", 10.0),
        (_deepseek_v41_flash_draft, "silu", 10.0),
        (_kimi_k3, "situv2", 0.0),
        (_glm52, "silu", 0.0),
        (_glm5_next, "silu", 10.0),
    ],
)
def test_a_models_experts_are_asked_as_they_are_built(
    monkeypatch, quant_config, build, act, swiglu_limit
):
    from aiter.ops.flydsl.kernels.mega_moe import mega_moe_config

    from atom.model_ops.fused_moe import flydsl_mega_experts as mega

    asked = []
    fused_limit_violation = mega_moe_config.fused_limit_violation

    def record(**layout):
        asked.append(layout)
        return fused_limit_violation(**layout)

    monkeypatch.setattr(mega_moe_config, "fused_limit_violation", record)
    experts = build(quant_config).experts

    # What `mega_route` reads of the finished layer at the first forward.
    method, moe = experts.quant_method, experts.moe_config
    model_dim, inter_dim = method.mega_dims(experts)
    assert asked == [
        {
            "arch": "gfx950",
            "world_size": 8,
            "model_dim": model_dim,
            "inter_dim": inter_dim,
            "experts": experts.global_num_experts,
            "topk": experts.top_k + experts.num_fused_shared_experts,
            "quant": method.mega_quant(moe),
            "swiglu_limit": mega.mega_swiglu_limit(experts),
            "act": mega.mega_act(experts),
            "mtpr": CAPACITY,
        }
    ]
    assert (asked[0]["act"], asked[0]["swiglu_limit"]) == (act, swiglu_limit)
