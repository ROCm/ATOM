# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""GLM-5.3 DSA target contracts for the public DFlash2 draft."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs
from torch import nn

from tests.dflash2_profile_fixtures import dflash2_profile_configs


def _deepseek():
    with atom_under_stubs() as load:
        return load("atom.models.deepseek_v2")


def _dflash():
    with atom_under_stubs() as load:
        return load("atom.models.qwen38.dflash2")


def test_glm53_profile_is_exact_and_tp4_only():
    from atom.models.qwen38.dflash2_contract import validate_dflash2_admission

    draft, target = dflash2_profile_configs("glm53")
    geometry = validate_dflash2_admission(
        draft,
        target,
        7,
        tensor_parallel_size=4,
        enable_expert_parallel=False,
        decode_context_parallel_size=1,
    )

    assert geometry.hidden_size == 6144
    assert geometry.num_target_layers == 78
    assert geometry.num_hidden_layers == 6
    assert geometry.num_attention_heads == 64
    assert geometry.num_key_value_heads == 8
    assert geometry.head_dim == 128
    assert geometry.intermediate_size == 12288
    assert geometry.target_layer_ids == (5, 19, 33, 47, 61, 75)
    assert geometry.tap_width == 6 * 6144
    assert geometry.mask_token_id == 154856
    assert geometry.selector_top_k == 16

    for kwargs, message in (
        ({"tensor_parallel_size": 1}, "TP4"),
        ({"tensor_parallel_size": 8}, "TP4"),
        ({"enable_expert_parallel": True}, "expert parallelism"),
        ({"decode_context_parallel_size": 2}, "decode context parallelism"),
        ({"enable_tbo": True}, "TBO"),
        ({"kv_transfer_config": {"kv_connector": "x"}}, "KV transfer/offload"),
    ):
        with pytest.raises(ValueError, match=message):
            validate_dflash2_admission(draft, target, 7, **kwargs)


@pytest.mark.parametrize("proposals", [1, 3, 7])
def test_glm53_profile_accepts_every_supported_runtime_width(proposals):
    from atom.models.qwen38.dflash2_contract import validate_dflash2_admission

    draft, target = dflash2_profile_configs("glm53")
    geometry = validate_dflash2_admission(
        draft,
        target,
        proposals,
        tensor_parallel_size=4,
        enable_expert_parallel=False,
        decode_context_parallel_size=1,
    )
    assert geometry.proposal_count == proposals
    assert geometry.block_size == 8


@pytest.mark.parametrize("fused", [False, True])
def test_deepseek_layer_owns_exact_post_layer_materialization(monkeypatch, fused):
    deepseek = _deepseek()
    calls = []

    def all_reduce(value):
        calls.append(value.clone())
        value.mul_(4)
        return value

    monkeypatch.setattr(deepseek, "tensor_model_parallel_all_reduce", all_reduce)
    layer = deepseek.DeepseekV2DecoderLayer.__new__(deepseek.DeepseekV2DecoderLayer)
    nn.Module.__init__(layer)
    layer.hidden_size = 2
    layer.fuse_ar_input_norm = fused
    mlp_output = torch.tensor([[1.0, 2.0]], dtype=torch.bfloat16)
    original_mlp = mlp_output.clone()
    residual = torch.tensor([[10.0, 20.0]], dtype=torch.bfloat16)

    hidden = layer.aux_hidden_state((mlp_output, residual))

    expected = residual + original_mlp * (4 if fused else 1)
    torch.testing.assert_close(hidden, expected, rtol=0, atol=0)
    assert len(calls) == int(fused)
    torch.testing.assert_close(
        mlp_output,
        original_mlp,
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize(
    "output",
    [
        torch.zeros(2, 6144),
        (torch.zeros(2, 6144),),
        (torch.zeros(2, 6144), torch.zeros(2, 6144), torch.zeros(2, 6144)),
    ],
)
def test_deepseek_materializer_rejects_non_layer_output(output):
    deepseek = _deepseek()
    layer = deepseek.DeepseekV2DecoderLayer.__new__(deepseek.DeepseekV2DecoderLayer)
    nn.Module.__init__(layer)
    layer.hidden_size = 6144
    layer.fuse_ar_input_norm = False
    with pytest.raises(TypeError, match="\\(mlp_output, residual\\)"):
        layer.aux_hidden_state(output)


def test_deepseek_materializer_rejects_wrong_hidden_geometry():
    deepseek = _deepseek()
    layer = deepseek.DeepseekV2DecoderLayer.__new__(deepseek.DeepseekV2DecoderLayer)
    nn.Module.__init__(layer)
    layer.hidden_size = 6144
    layer.fuse_ar_input_norm = False
    with pytest.raises(TypeError, match=r"\[T,6144\]"):
        layer.aux_hidden_state((torch.zeros(2, 4096), torch.zeros(2, 4096)))


def test_glm53_native_taps_use_zero_based_ids_and_target_materializer():
    deepseek = _deepseek()
    dflash = _dflash()
    draft, target = dflash2_profile_configs("glm53")
    profile = dflash.dflash2_contract.resolve_dflash2_profile(draft, target)
    model = dflash.DFlash2Model.__new__(dflash.DFlash2Model)
    nn.Module.__init__(model)
    model.profile = profile
    model._tap_adapter = dflash.dflash2_tap_adapter(profile)
    layers = []
    for index in range(78):
        layer = deepseek.DeepseekV2DecoderLayer.__new__(deepseek.DeepseekV2DecoderLayer)
        nn.Module.__init__(layer)
        layer.layer_idx = index
        layer.hidden_size = 6144
        layer.fuse_ar_input_norm = False
        layers.append(layer)

    spec = model.target_aux_capture_spec(
        (5, 19, 33, 47, 61, 75),
        6144,
        nn.ModuleList(layers),
    )

    assert spec.layer_ids == (5, 19, 33, 47, 61, 75)
    mlp = torch.ones(2, 6144, dtype=torch.bfloat16)
    residual = torch.full_like(mlp, 3)
    torch.testing.assert_close(
        spec.extract((mlp, residual), layers[33]),
        torch.full_like(mlp, 4),
        rtol=0,
        atol=0,
    )


def test_glm53_checkpoint_surface_has_six_layers_and_no_embedding_or_head():
    dflash = _dflash()
    profile = next(
        profile
        for profile in dflash.dflash2_contract.DFLASH2_PROFILES
        if profile.profile_id == "glm53"
    )
    model = dflash.DFlash2Model.__new__(dflash.DFlash2Model)
    nn.Module.__init__(model)
    model.profile = profile

    names = set(model.checkpoint_weight_names())

    assert "fc.weight" in names
    assert "layers.5.attention_conv.base_kernel" in names
    assert "layers.5.mlp_conv.kernel_projection.weight" in names
    assert not any(name.startswith("layers.6.") for name in names)
    assert not any(name.startswith(("embed_tokens.", "lm_head.")) for name in names)


def _glm53_full_synthetic_model_and_weights():
    dflash = _dflash()
    profile = next(
        profile
        for profile in dflash.dflash2_contract.DFLASH2_PROFILES
        if profile.profile_id == "glm53"
    )
    model = dflash.DFlash2Model.__new__(dflash.DFlash2Model)
    nn.Module.__init__(model)
    model.profile = profile

    def parameter(owner, name, shape):
        value = nn.Parameter(torch.zeros(shape))
        setattr(owner, name, value)
        return value

    model.fc = nn.Linear(2, 2, bias=False)
    model.hidden_norm = nn.Module()
    parameter(model.hidden_norm, "weight", (2,))
    model.final_norm = nn.Module()
    parameter(model.final_norm, "weight", (2,))
    model.layers = nn.ModuleList()
    checkpoint = []
    serial = 1

    def direct(name, param):
        nonlocal serial
        checkpoint.append((name, torch.full_like(param, serial)))
        serial += 1

    def packed(name, param, shards):
        nonlocal serial
        width = param.shape[0] // len(shards)

        def load(target, value, shard_id):
            offset = shards.index(shard_id) * width
            target.data[offset : offset + width].copy_(value)

        param.weight_loader = load
        for shard_id, source in zip(shards, name, strict=True):
            checkpoint.append((source, torch.full_like(param[:width], serial)))
            serial += 1

    direct("fc.weight", model.fc.weight)
    direct("hidden_norm.weight", model.hidden_norm.weight)
    direct("norm.weight", model.final_norm.weight)

    for index in range(6):
        prefix = f"layers.{index}"
        layer = nn.Module()
        layer.attention_conv = nn.Module()
        parameter(layer.attention_conv, "base_kernel", (2, 2, 2))
        layer.attention_conv.kernel_projection = nn.Linear(2, 4, bias=False)
        layer.self_attn = nn.Module()
        layer.self_attn.qkv_proj = nn.Module()
        qkv = parameter(layer.self_attn.qkv_proj, "weight", (6, 2))
        layer.self_attn.o_proj = nn.Linear(2, 2, bias=False)
        layer.self_attn.q_norm = nn.Module()
        parameter(layer.self_attn.q_norm, "weight", (2,))
        layer.self_attn.k_norm = nn.Module()
        parameter(layer.self_attn.k_norm, "weight", (2,))
        layer.input_layernorm = nn.Module()
        parameter(layer.input_layernorm, "weight", (2,))
        layer.post_attention_layernorm = nn.Module()
        parameter(layer.post_attention_layernorm, "weight", (2,))
        layer.mlp = nn.Module()
        layer.mlp.gate_up_proj = nn.Module()
        gate_up = parameter(layer.mlp.gate_up_proj, "weight", (4, 2))
        layer.mlp.down_proj = nn.Linear(2, 2, bias=False)
        layer.mlp_conv = nn.Module()
        parameter(layer.mlp_conv, "base_kernel", (2, 2, 2))
        layer.mlp_conv.kernel_projection = nn.Linear(2, 4, bias=False)
        model.layers.append(layer)

        direct(
            f"{prefix}.attention_conv.base_kernel",
            layer.attention_conv.base_kernel,
        )
        direct(
            f"{prefix}.attention_conv.kernel_projection.weight",
            layer.attention_conv.kernel_projection.weight,
        )
        packed(
            (
                f"{prefix}.self_attn.q_proj.weight",
                f"{prefix}.self_attn.k_proj.weight",
                f"{prefix}.self_attn.v_proj.weight",
            ),
            qkv,
            ("q", "k", "v"),
        )
        direct(f"{prefix}.self_attn.o_proj.weight", layer.self_attn.o_proj.weight)
        direct(f"{prefix}.self_attn.q_norm.weight", layer.self_attn.q_norm.weight)
        direct(f"{prefix}.self_attn.k_norm.weight", layer.self_attn.k_norm.weight)
        direct(f"{prefix}.input_layernorm.weight", layer.input_layernorm.weight)
        direct(
            f"{prefix}.post_attention_layernorm.weight",
            layer.post_attention_layernorm.weight,
        )
        packed(
            (
                f"{prefix}.mlp.gate_proj.weight",
                f"{prefix}.mlp.up_proj.weight",
            ),
            gate_up,
            (0, 1),
        )
        direct(f"{prefix}.mlp.down_proj.weight", layer.mlp.down_proj.weight)
        direct(f"{prefix}.mlp_conv.base_kernel", layer.mlp_conv.base_kernel)
        direct(
            f"{prefix}.mlp_conv.kernel_projection.weight",
            layer.mlp_conv.kernel_projection.weight,
        )

    model.candidate_selector = nn.Module()
    parameter(model.candidate_selector, "predecessor_codebook", (3, 2))
    parameter(model.candidate_selector, "successor_codebook", (3, 2))
    model.candidate_selector.hidden_projection = nn.Linear(2, 2, bias=False)
    direct(
        "candidate_selector.predecessor_codebook",
        model.candidate_selector.predecessor_codebook,
    )
    direct(
        "candidate_selector.successor_codebook",
        model.candidate_selector.successor_codebook,
    )
    direct(
        "candidate_selector.hidden_projection.weight",
        model.candidate_selector.hidden_projection.weight,
    )
    return model, checkpoint


def test_glm53_full_synthetic_checkpoint_loads_all_six_layers_and_groups():
    model, checkpoint = _glm53_full_synthetic_model_and_weights()
    checkpoint.extend(
        [
            ("embed_tokens.weight", torch.ones(3, 2)),
            ("lm_head.weight", torch.ones(3, 2)),
        ]
    )

    loaded = model.load_weights(iter(checkpoint))

    expected = {name for name, _ in model.named_parameters()}
    assert loaded == expected
    assert len(model.layers) == 6
    assert all(
        torch.count_nonzero(param) == param.numel() for param in model.parameters()
    )
    assert not any(name.startswith(("embed_tokens.", "lm_head.")) for name in loaded)


def test_glm53_full_synthetic_checkpoint_rejects_every_missing_group():
    _model, checkpoint = _glm53_full_synthetic_model_and_weights()
    for missing_index, (missing_name, _value) in enumerate(checkpoint):
        model, fresh = _glm53_full_synthetic_model_and_weights()
        without = fresh[:missing_index] + fresh[missing_index + 1 :]
        with pytest.raises(ValueError, match="missing|incomplete"):
            model.load_weights(iter(without))


@pytest.mark.parametrize(
    ("suffix", "message"),
    [
        ("self_attn.q_proj.weight", "qkv_proj.*missing packed shards.*q"),
        ("self_attn.k_proj.weight", "qkv_proj.*missing packed shards.*k"),
        ("self_attn.v_proj.weight", "qkv_proj.*missing packed shards.*v"),
        ("mlp.gate_proj.weight", "gate_up_proj.*missing packed shards.*0"),
        ("mlp.up_proj.weight", "gate_up_proj.*missing packed shards.*1"),
    ],
)
def test_glm53_full_synthetic_checkpoint_rejects_incomplete_packed_groups(
    suffix, message
):
    model, checkpoint = _glm53_full_synthetic_model_and_weights()
    checkpoint = [entry for entry in checkpoint if entry[0] != f"layers.0.{suffix}"]
    with pytest.raises(ValueError, match=message):
        model.load_weights(iter(checkpoint))


@pytest.mark.parametrize(
    "duplicate",
    [
        "fc.weight",
        "layers.0.self_attn.q_proj.weight",
        "layers.0.mlp.gate_proj.weight",
    ],
)
def test_glm53_full_synthetic_checkpoint_rejects_duplicate_weights(duplicate):
    model, checkpoint = _glm53_full_synthetic_model_and_weights()
    repeated = next(entry for entry in checkpoint if entry[0] == duplicate)
    with pytest.raises(ValueError, match="duplicate"):
        model.load_weights(iter([*checkpoint, repeated]))


def test_glm53_full_synthetic_checkpoint_rejects_unexpected_weights():
    model, checkpoint = _glm53_full_synthetic_model_and_weights()
    checkpoint.append(("layers.6.not_a_parameter", torch.ones(2)))
    with pytest.raises(ValueError, match="unexpected.*layers.6.not_a_parameter"):
        model.load_weights(iter(checkpoint))


def test_glm53_shares_target_embedding_head_and_global_topk():
    dflash = _dflash()
    model = dflash.DFlash2Model.__new__(dflash.DFlash2Model)
    nn.Module.__init__(model)
    model.vocab_size = 154880
    model.embed_tokens = model.lm_head = None
    model.candidate_selector = SimpleNamespace(top_k=16)
    embed = nn.Embedding(154880, 2)

    class Head:
        num_embeddings = 154880

        @staticmethod
        def global_topk_candidates(hidden, top_k):
            assert hidden.shape == (3, 2)
            assert top_k == 16
            return torch.arange(48).view(3, 16), torch.ones(3, 16)

    head = Head()
    target = SimpleNamespace(model=SimpleNamespace(embed_tokens=embed), lm_head=head)

    model.share_with_target(target, set())
    assert model.embed_tokens is embed
    assert model.lm_head is head
    ids, scores = model.compute_candidates(torch.zeros(3, 2))
    assert ids.shape == scores.shape == (3, 16)


@pytest.mark.parametrize(
    ("draft_dtype", "torch_dtype"),
    [
        ("bf16", torch.bfloat16),
        ("fp8", torch.float8_e4m3fn),
    ],
)
def test_glm53_draft_reader_uses_resolved_private_pool_dtype(
    monkeypatch, draft_dtype, torch_dtype
):
    with atom_under_stubs() as load:
        draft_kv = load("atom.spec_decode.draft_kv")

    monkeypatch.setattr(
        draft_kv,
        "kv_cache_torch_dtype",
        lambda value: {"bf16": torch.bfloat16, "fp8": torch.float8_e4m3fn}[value],
    )
    config = SimpleNamespace(
        kv_cache_dtype="fp8",
        speculative_config=SimpleNamespace(draft_kv_dtype=draft_dtype),
    )
    assert draft_kv.draft_kv_dtype(config) is torch_dtype


@pytest.mark.parametrize("requested", ["bf16", "fp8"])
def test_glm53_bound_private_kv_reader_matches_allocated_pool(monkeypatch, requested):
    import atom.config as atom_config
    from atom.models.qwen38.dflash2_contract import (
        resolved_dflash2_kv_dtype,
        validate_bound_dflash2_kv,
    )

    dtype = torch.bfloat16 if requested == "bf16" else torch.float8_e4m3fn
    monkeypatch.setattr(
        atom_config,
        "kv_cache_torch_dtype",
        lambda name: {"bf16": torch.bfloat16, "fp8": torch.float8_e4m3fn}[name],
    )
    assert resolved_dflash2_kv_dtype(requested) == dtype
    caches = [[torch.zeros(2, 4, 8, dtype=dtype)] for _ in range(6)]
    assert validate_bound_dflash2_kv(caches, requested, expected_layers=6) == dtype

    wrong = [*caches]
    wrong[4] = [torch.zeros(2, 4, 8, dtype=torch.float32)]
    with pytest.raises(ValueError, match="layer 4.*dtype"):
        validate_bound_dflash2_kv(wrong, requested, expected_layers=6)
    with pytest.raises(ValueError, match="6.*layers"):
        validate_bound_dflash2_kv(caches[:5], requested, expected_layers=6)


@pytest.mark.parametrize(
    ("requested", "wrong_dtype"),
    [
        ("bf16", torch.float16),
        ("fp8", torch.int8),
        ("fp8", torch.uint8),
        ("fp8", torch.float8_e4m3fnuz),
    ],
)
def test_glm53_bound_private_kv_rejects_same_itemsize_wrong_families(
    monkeypatch, requested, wrong_dtype
):
    import atom.config as atom_config
    from atom.models.qwen38.dflash2_contract import validate_bound_dflash2_kv

    monkeypatch.setattr(
        atom_config,
        "kv_cache_torch_dtype",
        lambda name: {"bf16": torch.bfloat16, "fp8": torch.float8_e4m3fn}[name],
    )
    caches = [[torch.zeros(2, 4, 8, dtype=wrong_dtype)] for _ in range(6)]
    with pytest.raises(ValueError, match="dtype"):
        validate_bound_dflash2_kv(caches, requested, expected_layers=6)


def test_forced_acceptance_probe_preserves_target_greedy_tokens():
    from tests.plugin.glm53_dflash2_target_preserving_launcher import (
        target_preserving_rejection_sample,
    )

    seen = []

    def original(draft_token_ids, *args, **kwargs):
        seen.append(draft_token_ids.clone())
        return draft_token_ids

    draft = torch.tensor([9, 8, 7], dtype=torch.int32)
    target_logits = torch.tensor([[0.0, 4.0, 1.0], [5.0, 0.0, 1.0], [0.0, 2.0, 6.0]])
    actual = target_preserving_rejection_sample(
        original,
        draft,
        object(),
        object(),
        object(),
        object(),
        target_logits,
        object(),
        object(),
        synthetic_mode=True,
    )
    assert actual.tolist() == [1, 0, 2]
    assert draft.tolist() == [9, 8, 7]

    target_preserving_rejection_sample(
        original,
        draft,
        object(),
        object(),
        object(),
        object(),
        target_logits,
        object(),
        object(),
        synthetic_mode=False,
    )
    assert seen[-1].tolist() == [9, 8, 7]


@pytest.mark.parametrize("width", [1, 3, 7])
def test_tp4_lifecycle_contract_uses_runtime_width_everywhere(width):
    from tests.plugin.test_vllm_glm53_dsa_dflash2_tp4_integration import (
        accepted_values,
        speculative_config,
    )

    assert accepted_values(width) == (*map(str, range(width + 1)), "real")
    for accepted in accepted_values(width):
        config = speculative_config(width, "bfloat16", accepted, "draft")
        assert config["num_speculative_tokens"] == width
        assert config["kv_cache_dtype"] == "bfloat16"
        if accepted == "real":
            assert "synthetic_acceptance_length" not in config
        else:
            assert config["synthetic_acceptance_length"] == int(accepted) + 1


def test_glm53_plugin_capture_uses_one_based_ids_and_is_inert_when_disabled(
    monkeypatch,
):
    deepseek = _deepseek()

    class Layer(nn.Module):
        def __init__(self, index):
            super().__init__()
            self.layer_idx = index
            self.hidden_size = 6144
            self.fuse_ar_input_norm = False

        def forward(self, positions, hidden_states, residual):
            del positions, residual
            output = torch.full_like(hidden_states, self.layer_idx + 1)
            carried = torch.full_like(hidden_states, 100 * (self.layer_idx + 1))
            return output, carried

        def aux_hidden_state(self, output):
            return deepseek.DeepseekV2DecoderLayer.aux_hidden_state(self, output)

    class FinalNorm(nn.Module):
        def forward(self, hidden, residual):
            return hidden + residual, None

    monkeypatch.setattr(
        deepseek,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    model = deepseek.DeepseekV2Model.__new__(deepseek.DeepseekV2Model)
    nn.Module.__init__(model)
    model.start_layer = 0
    model.end_layer = 78
    model.layers = nn.ModuleList(Layer(index) for index in range(78))
    model.norm = FinalNorm()
    model.get_input_embeddings = lambda _ids: torch.zeros(2, 6144)
    model.aux_hidden_state_layers = ()

    ordinary = deepseek.DeepseekV2Model.forward(
        model,
        torch.zeros(2, dtype=torch.long),
        torch.arange(2),
        None,
    )
    assert isinstance(ordinary, torch.Tensor)

    one_based = (6, 20, 34, 48, 62, 76)
    model.set_aux_hidden_state_layers(one_based)
    final, taps = deepseek.DeepseekV2Model.forward(
        model,
        torch.zeros(2, dtype=torch.long),
        torch.arange(2),
        None,
    )

    assert final.shape == (2, 6144)
    assert len(taps) == 6
    for tap, zero_based in zip(taps, (5, 19, 33, 47, 61, 75), strict=True):
        assert torch.all(tap == 101 * (zero_based + 1))


def test_causal_lm_delegates_plugin_aux_ids_to_strict_inner_contract():
    deepseek = _deepseek()
    seen = []
    outer = deepseek.DeepseekV2ForCausalLM.__new__(deepseek.DeepseekV2ForCausalLM)
    nn.Module.__init__(outer)
    outer.model = SimpleNamespace(
        set_aux_hidden_state_layers=lambda layers: seen.append(layers)
    )

    outer.set_aux_hidden_state_layers((6, 20, 34, 48, 62, 76))

    assert seen == [(6, 20, 34, 48, 62, 76)]
