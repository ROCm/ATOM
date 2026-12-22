# SPDX-License-Identifier: MIT
"""DeepSeek-V3 / R1 rounds the routed weights at the model's gate boundary."""

from types import SimpleNamespace

import pytest
import torch
from conftest import atom_config_double


def _experts(atom_modules, monkeypatch, *, shared=False, **overrides):
    moe, v2 = atom_modules.moe, atom_modules.deepseek_v2
    config = SimpleNamespace(
        model_type="deepseek_v3",
        architectures=["DeepseekV3ForCausalLM"],
        hidden_act="silu",
        hidden_size=16,
        moe_intermediate_size=16,
        n_routed_experts=8,
        n_shared_experts=1 if shared else None,
        num_experts_per_tok=2,
        n_group=2,
        topk_group=1,
        norm_topk_prob=True,
        scoring_func="sigmoid",
        topk_method="noaux_tc",
        routed_scaling_factor=2.5,
    )
    vars(config).update(overrides)
    monkeypatch.setattr(v2, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(v2, "ReplicatedLinear", lambda *a, **k: torch.nn.Module())
    monkeypatch.setattr(
        v2, "is_rocm_aiter_fusion_shared_expert_enabled", lambda **_: shared
    )
    parallel = moe.FusedMoEParallelConfig(
        tp_size=1,
        tp_rank=0,
        dp_size=1,
        dp_rank=0,
        ep_size=1,
        ep_rank=0,
        use_ep=False,
        local_ep_size=1,
        requested_all2all_backend="none",
    )
    monkeypatch.setattr(moe.FusedMoEParallelConfig, "make", lambda *_: parallel)
    group = SimpleNamespace(world_size=1, rank_in_group=0)
    monkeypatch.setattr(moe, "get_dp_group", lambda: group)
    monkeypatch.setattr(moe, "get_tp_group", lambda: group)
    monkeypatch.setattr(
        moe,
        "is_rocm_aiter_fusion_shared_expert_enabled_for_quant_config",
        lambda *a, **k: shared,
    )
    monkeypatch.setattr(moe, "init_aiter_topK_meta_data", lambda **kw: None)
    cfg = atom_config_double(
        torch_dtype=torch.bfloat16,
        hf_config=config,
        max_num_batched_tokens=16,
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    monkeypatch.setattr(moe, "get_current_atom_config", lambda: cfg)
    return v2.DeepseekV2MoE(config, layer_id=3, prefix="model.layers.3.mlp").experts


@pytest.mark.parametrize(
    "method", ["UnquantizedFusedMoEMethod", "Mxfp4MoEMethod", "MegaMxfp4MoEMethod"]
)
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_v3_rounds_after_grouped_topk(atom_modules, monkeypatch, method, shared, dtype):
    moe = atom_modules.moe
    layer = _experts(atom_modules, monkeypatch, shared=shared)
    # The router does not need quantized expert matrices.
    if method != "UnquantizedFusedMoEMethod":
        layer.quant_method = object.__new__(getattr(moe, method))
        layer.quant_method.use_flydsl_herd = False
    weights = torch.tensor(
        [[1.00390625, 1.49609375], [0.4568542, 2.0431458], [0.0, -0.0]]
    )
    ids = torch.tensor([[1, 0], [7, 6], [-1, -1]], dtype=torch.int32)
    if shared:
        # Prefilled shared and EP sentinel columns belong to the dispatch layout.
        weights = torch.cat((weights, torch.full((3, 2), 0.1234567)), dim=1)
        ids = torch.cat((ids, torch.tensor([[8, -1]] * 3, dtype=torch.int32)), dim=1)
    expected = weights.clone()
    if dtype == torch.bfloat16:
        expected[:, :2] = weights[:, :2].bfloat16().float()
    original_ids = ids.clone()
    x = torch.empty(3, 16, dtype=dtype)
    logits = torch.empty(3, 8, dtype=x.dtype)
    count = torch.tensor(2, dtype=torch.int32)

    def select(**kwargs):
        assert kwargs["gating_output"] is logits
        assert kwargs["num_valid_rows"] is count
        assert kwargs["renormalize"] and kwargs["routed_scaling_factor"] == 2.5
        assert kwargs["num_fused_shared_experts"] == int(shared)
        return weights, ids

    monkeypatch.setattr(moe, "pass_scheduled_tokens_gpu", lambda _: count)
    monkeypatch.setattr(moe, "grouped_topk", select)
    out, selected, placed = layer._route(x, logits, may_place=not shared)
    assert not placed and out is weights and selected is ids
    assert torch.equal(out.view(torch.int32), expected.view(torch.int32))
    assert torch.equal(selected, original_ids)


@pytest.mark.parametrize(
    "config",
    [
        {"model_type": "deepseek_v2"},
        {"model_type": "glm_moe_dsa"},
        {"index_share_for_mtp_iteration": True},
        {"moe_router_dtype": "float32"},
        {"architectures": ["DeepseekV4ForCausalLM"]},
        {"architectures": ["KimiK2ForCausalLM"]},
        {"architectures": ["DeepseekV32ForCausalLM"]},
        {"index_topk": 2048},
        {"architectures": None},
        {"topk_method": "greedy"},
    ],
)
def test_other_routers_keep_fp32_weights(atom_modules, monkeypatch, config):
    moe = atom_modules.moe
    layer = _experts(atom_modules, monkeypatch, **config)
    weights = torch.tensor([[1.00390625, 1.49609375]])
    ids = torch.tensor([[0, 1]], dtype=torch.int32)
    expected = weights.clone()
    monkeypatch.setattr(moe, "pass_scheduled_tokens_gpu", lambda _: None)
    monkeypatch.setattr(moe, "grouped_topk", lambda **kw: (weights, ids))
    x = torch.empty(1, 16, dtype=torch.bfloat16)
    out, selected, _ = layer._route(x, x[:, :8], may_place=True)
    assert out is weights and selected is ids
    assert torch.equal(out, expected)
