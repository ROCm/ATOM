# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""DeepSeek-V3 / R1 rounds the routed weights at the model's gate boundary."""

from types import SimpleNamespace

import pytest
import torch
from conftest import atom_config_double


def _experts(atom_modules, monkeypatch, *, shared=False, mtp=False, **overrides):
    moe, v2 = atom_modules.moe, atom_modules.deepseek_v2
    config = SimpleNamespace(
        model_type="deepseek_v3",
        architectures=["DeepseekV3ForCausalLM"],
        kv_lora_rank=8,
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
    if mtp:
        from atom.config import SpeculativeConfig

        # SGLang NextN builds the MoE from the rewritten config.
        config.update = vars(config).update
        SpeculativeConfig.hf_config_override(config)
        assert config.model_type == "deepseek_mtp"
        assert config.architectures == ["DeepSeekMTPModel"]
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
    if mtp:
        from atom.models.deepseek_mtp import DeepSeekMultiTokenPredictorLayer

        # Build the real NextN decoder and MoE without allocating attention.
        config.update(
            num_attention_heads=2,
            qk_nope_head_dim=4,
            qk_rope_head_dim=4,
            v_head_dim=8,
            rms_norm_eps=1e-6,
            first_k_dense_replace=3,
            moe_layer_freq=1,
        )
        monkeypatch.setattr(
            v2, "DeepseekV2MLAAttention", lambda **kw: torch.nn.Module()
        )
        block = DeepSeekMultiTokenPredictorLayer.build_mtp_block(
            cfg, "model.layers.61", 61, None
        )
        return block.mlp.experts
    return v2.DeepseekV2MoE(config, layer_id=3, prefix="model.layers.3.mlp").experts


@pytest.mark.parametrize(
    "method, layout",
    [
        ("UnquantizedFusedMoEMethod", "none"),
        ("UnquantizedFusedMoEMethod", "prefilled"),
        ("Mxfp4MoEMethod", "none"),
        ("Mxfp4MoEMethod", "prefilled"),
        ("Mxfp4MoEMethod", "all2all"),
        ("MegaMxfp4MoEMethod", "none"),
        ("MegaMxfp4MoEMethod", "prefilled"),
        ("MegaMxfp4MoEMethod", "all2all"),
    ],
)
@pytest.mark.parametrize("mtp", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_v3_rounds_after_grouped_topk(
    atom_modules, monkeypatch, method, layout, dtype, mtp
):
    moe = atom_modules.moe
    layer = _experts(atom_modules, monkeypatch, shared=layout != "none", mtp=mtp)
    if layout == "all2all":
        # Dispatch appends the shared expert after logical selection.
        layer.expert_layout = moe.MoEExpertLayout.make(
            num_routed=8,
            num_fused_shared_experts=1,
            num_configured_redundant=0,
            ep_size=2,
            use_all2all=True,
            eplb_enabled=False,
        )
        assert layer.routing_folds_routed_scale
    prefilled = layout == "prefilled"
    # The router does not need quantized expert matrices.
    if method != "UnquantizedFusedMoEMethod":
        layer.quant_method = object.__new__(getattr(moe, method))
        layer.quant_method.use_flydsl_herd = False
    weights = torch.tensor(
        [[1.00390625, 1.49609375], [0.4568542, 2.0431458], [0.0, -0.0]]
    )
    ids = torch.tensor([[1, 0], [7, 6], [-1, -1]], dtype=torch.int32)
    if prefilled:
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

    def select(
        gating, bias, groups, selected_groups, norm, k, scale, fused, valid, rounded
    ):
        assert gating is logits and bias is layer.e_score_correction_bias
        assert (groups, selected_groups, norm, k, scale) == (2, 1, True, 2, 2.5)
        assert valid is count and fused == int(prefilled)
        assert rounded is (dtype == torch.bfloat16)
        if rounded:
            weights[:, :k] = weights[:, :k].bfloat16()
        return weights, ids

    monkeypatch.setattr(moe, "pass_scheduled_tokens_gpu", lambda _: count)
    monkeypatch.setattr(
        torch.ops.aiter, "rocm_aiter_biased_grouped_topk_impl", select, raising=False
    )
    out, selected, placed = layer._route(x, logits, may_place=not prefilled)
    assert not placed and out is weights and selected is ids
    assert torch.equal(out.view(torch.int32), expected.view(torch.int32))
    assert torch.equal(selected, original_ids)


# Kimi-K2-Base declares DeepseekV3ForCausalLM. Serializing its config
# through DeepseekV3Config can also turn model_type into deepseek_v3.
_KIMI_K2 = {
    "n_group": 1,
    "topk_group": 1,
    "n_routed_experts": 384,
    "num_experts_per_tok": 8,
    "routed_scaling_factor": 2.827,
}


@pytest.mark.parametrize(
    "config",
    [
        {"model_type": "deepseek_v2"},
        {"model_type": "glm_moe_dsa"},
        {"index_share_for_mtp_iteration": True},
        {"moe_router_dtype": "float32"},
        {"architectures": ["DeepseekV4ForCausalLM"]},
        {**_KIMI_K2, "model_type": "kimi_k2"},
        pytest.param({"topk_group": 2}, id="all_groups"),
        pytest.param({"topk_group": 2, "mtp": True}, id="all_groups_mtp"),
        pytest.param(_KIMI_K2, id="kimi_k2_v3_schema"),
        pytest.param({**_KIMI_K2, "mtp": True}, id="kimi_k2_v3_schema_mtp"),
        {"architectures": ["DeepseekV32ForCausalLM"]},
        {"index_topk": 2048},
        {"architectures": None},
        pytest.param({"mtp": True, "architectures": None}, id="mtp_null_architectures"),
        {"topk_method": "greedy"},
        {"norm_topk_prob": False},
        {"mtp": True, "model_type": "glm_moe_dsa"},
        {"mtp": True, "model_type": "deepseek_v32", "index_topk": 2048},
        {"mtp": True, "index_topk": 2048},
        {"mtp": True, "moe_router_dtype": "float32"},
        {"mtp": True, "architectures": ["KimiK25ForConditionalGeneration"]},
        {"model_type": "deepseek_mtp", "architectures": ["DeepSeekMTPModel"]},
    ],
)
def test_other_routers_keep_fp32_weights(atom_modules, monkeypatch, config):
    moe = atom_modules.moe
    layer = _experts(atom_modules, monkeypatch, **config)
    assert layer.select_experts is moe.FusedMoE.select_experts
    weights = torch.full((1, layer.top_k), 1.00390625)
    ids = torch.arange(layer.top_k, dtype=torch.int32).unsqueeze(0)
    expected = weights.clone()
    monkeypatch.setattr(moe, "pass_scheduled_tokens_gpu", lambda _: None)

    def select(*args):
        # The biased op carries the precision choice as its last argument.
        if layer.e_score_correction_bias is not None:
            assert args[-1] is False
        return weights, ids

    op = (
        "rocm_aiter_grouped_topk_impl"
        if layer.e_score_correction_bias is None
        else "rocm_aiter_biased_grouped_topk_impl"
    )
    monkeypatch.setattr(torch.ops.aiter, op, select, raising=False)
    x = torch.empty(1, 16, dtype=torch.bfloat16)
    logits = x.new_empty(1, layer.global_num_experts)
    out, selected, _ = layer._route(x, logits, may_place=True)
    assert out is weights and selected is ids
    assert torch.equal(out, expected)


@pytest.mark.parametrize(
    "groups, expected",
    [
        ({"n_group": 2, "topk_group": 1}, True),
        ({"n_group": 2, "topk_group": 0}, False),
        ({"n_group": 2}, False),
        ({"topk_group": 1}, False),
        ({"n_group": 2, "topk_group": 3}, False),
    ],
)
def test_v3_group_limits_before_and_after_mtp_rewrite(atom_modules, groups, expected):
    from atom.config import SpeculativeConfig

    config = SimpleNamespace(
        model_type="deepseek_v3",
        architectures=["DeepseekV3ForCausalLM"],
        kv_lora_rank=8,
        **groups,
    )
    config.update = vars(config).update
    eligible = atom_modules.deepseek_v2.is_deepseek_v3_moe_config
    # Incomplete group counts can be seen during config normalization.
    # Do not forward them to a native grouped Top-K call.
    assert eligible(config) is expected
    for _ in range(2):
        SpeculativeConfig.hf_config_override(config)
        assert config.model_type == "deepseek_mtp"
        assert eligible(config) is expected


def test_rounded_grouped_topk_requires_a_bias(atom_modules):
    x = torch.zeros((2, 8), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="correction bias"):
        atom_modules.moe.grouped_topk(
            x, x, 2, True, 2, 1, scoring_func="sigmoid", round_bf16_weights=True
        )


def test_v3_draft_keeps_its_config_when_reading_original_identity(atom_modules):
    from transformers import DeepseekV3Config

    from atom.config import SpeculativeConfig

    config = DeepseekV3Config(
        architectures=["DeepseekV3ForCausalLM"], n_group=8, topk_group=4
    )
    eligible = atom_modules.deepseek_v2.is_deepseek_v3_moe_config
    assert eligible(config)
    SpeculativeConfig.hf_config_override(config)
    assert eligible(config)
    assert config.model_type == "deepseek_mtp"
    assert config.architectures == ["DeepSeekMTPModel"]
    assert config.mtp_source == ("deepseek_v3", ["DeepseekV3ForCausalLM"])
    # Transformers writes the class model_type rather than the override.
    draft = DeepseekV3Config.from_dict(config.to_dict())
    assert eligible(draft)
    SpeculativeConfig.hf_config_override(draft)
    assert eligible(draft)
    assert draft.architectures == ["DeepSeekMTPModel"]


@pytest.mark.parametrize("rounded", [False, True])
def test_biased_grouped_topk_selects_aiter_entry(atom_modules, monkeypatch, rounded):
    from atom.model_ops import topK

    logits = torch.zeros(3, 8, dtype=torch.bfloat16)
    bias = logits.new_zeros(8)
    count = torch.tensor([2], dtype=torch.int32)
    called = []

    def store(gating, correction, weights, ids, groups, selected, norm, scale, valid):
        assert gating is logits and correction is bias and valid is count
        assert (groups, selected, norm, scale) == (2, 1, True, 2.5)
        assert weights.shape == ids.shape == (3, 2)
        assert weights.dtype == torch.float32 and ids.dtype == torch.int32
        called.append((weights, ids))

    def wrong_entry(*args):
        pytest.fail("wrong AITER writeback precision")

    monkeypatch.setattr(
        topK.aiter,
        "biased_grouped_topk",
        wrong_entry if rounded else store,
        raising=False,
    )
    monkeypatch.setattr(
        topK.aiter,
        "biased_grouped_topk_bf16_round",
        store if rounded else wrong_entry,
        raising=False,
    )
    kwargs = {"round_bf16_weights": True} if rounded else {}
    weights, ids = topK.rocm_aiter_biased_grouped_topk_impl(
        logits, bias, 2, 1, True, 2, 2.5, num_valid_rows=count, **kwargs
    )
    assert len(called) == 1
    assert weights is called[0][0] and ids is called[0][1]


@pytest.mark.parametrize("model_type", ["mimo_v2", "mimo_v2_flash"])
def test_mimo_keeps_its_draft_rewrite(atom_modules, model_type):
    from atom.config import SpeculativeConfig

    config = SimpleNamespace(
        model_type=model_type, architectures=["MiMoV2FlashForCausalLM"]
    )
    config.update = vars(config).update
    SpeculativeConfig.hf_config_override(config)
    assert config.model_type == "mimo_v2_mtp"
    assert config.architectures == ["MiMoV2FlashMTPModel"]
    assert config.n_predict == config.num_nextn_predict_layers == 3
    assert "mtp_source" not in vars(config)


@pytest.mark.parametrize(
    "source",
    [
        {"model_type": "deepseek_v32", "architectures": ["DeepseekV32ForCausalLM"]},
        {"model_type": "glm_moe_dsa", "architectures": ["GlmMoeDsaForCausalLM"]},
        {"model_type": "deepseek_v3", "architectures": ["DeepseekV4ForCausalLM"]},
        {"model_type": "deepseek_v3", "architectures": ["DeepSeekMTPModel"]},
        pytest.param({"model_type": "deepseek_v3"}, id="missing_architectures"),
        pytest.param(
            {"model_type": "deepseek_v3", "architectures": None},
            id="null_architectures",
        ),
    ],
)
def test_unrelated_drafts_get_no_v3_source(atom_modules, source):
    from atom.config import SpeculativeConfig

    config = SimpleNamespace(**source)
    config.update = vars(config).update
    SpeculativeConfig.hf_config_override(config)
    assert config.architectures == ["DeepSeekMTPModel"]
    assert "mtp_source" not in vars(config)
