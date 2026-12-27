# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Focused contracts for Kimi-K3.1-Pro with the RadixArk DFlash2 preview draft."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs
from torch import nn

from atom import config as atom_config
from atom.spec_decode.dflash2_contract import (
    DFLASH2_PROFILES,
    dflash2_max_proposals,
    resolve_dflash2_profile,
    validate_dflash2_admission,
)
from tests.dflash2_profile_fixtures import (
    MLA_FIELDS,
    PROFILE_CASES,
    dflash2_profile_configs,
)

TAPS = (7, 23, 51, 67, 83, 91)
MLA = dict(zip(MLA_FIELDS, (1536, 512, 128, 64, 128)))


def _profile():
    return next(p for p in DFLASH2_PROFILES if p.profile_id == "kimi_k31_pro")


def _published_config():
    """`RadixArk/Kimi-K3.1-Dflash2-Preview`'s config.json, as loaded."""
    return SimpleNamespace(
        architectures=["DFlash2DraftModel"],
        model_type="qwen3",
        hidden_size=7168,
        vocab_size=163840,
        num_target_layers=93,
        num_hidden_layers=5,
        num_attention_heads=96,
        num_key_value_heads=96,
        head_dim=64,
        intermediate_size=14336,
        layer_types=["sliding_attention"] * 5,
        sliding_window=1024,
        max_position_embeddings=1048576,
        rope_parameters={
            "rope_type": "yarn",
            "rope_theta": 50000.0,
            "factor": 32.0,
            "original_max_position_embeddings": 32768,
        },
        attention_bias=False,
        rms_norm_eps=1e-5,
        hidden_act="silu",
        **MLA,
        dflash_config={
            "attention_mode": "mla",
            "aux_hidden_stream": "attn_res",
            "block_size": 5,
            "conv_group_size": 16,
            "conv_kernel_size": 2,
            "mask_token_id": 163824,
            "selector_rank": 256,
            "selector_top_k": 32,
            "target_layer_ids": list(TAPS),
        },
    )


def test_published_mla_config_is_redeclared_as_its_latent_pool():
    draft = _published_config()
    atom_config._normalize_dflash2_config(draft)

    # One KV head of the cached latent (512 + 64) shared by every head.
    assert draft.num_key_value_heads == 1
    assert draft.head_dim == 576
    assert draft.dflash2_mla == {**MLA, "num_key_value_heads": 96, "head_dim": 64}
    assert not any(hasattr(draft, field) for field in MLA_FIELDS)
    assert draft.dspark_target_layer_ids == list(TAPS)

    _, target = dflash2_profile_configs("kimi_k31_pro")
    assert resolve_dflash2_profile(draft, target).profile_id == "kimi_k31_pro"

    # A second pass (config reloaded from the normalized object) keeps it.
    atom_config._normalize_dflash2_config(draft)
    assert draft.num_key_value_heads == 1
    assert draft.dflash2_mla["num_key_value_heads"] == 96


def test_mla_config_missing_a_geometry_field_is_refused():
    draft = _published_config()
    del draft.v_head_dim
    with pytest.raises(ValueError, match="missing 'v_head_dim'"):
        atom_config._normalize_dflash2_config(draft)


@pytest.mark.parametrize(
    "identity",
    [
        ("KimiK31ForConditionalGeneration", "kimi_k31", "kimi_linear"),
        ("KimiK3ForConditionalGeneration", "kimi_linear", "kimi_linear"),
        ("KimiLinearForCausalLM", "kimi_linear", "kimi_linear"),
    ],
)
def test_kimi_profile_accepts_every_normalized_target_identity(identity):
    draft, target = dflash2_profile_configs("kimi_k31_pro")
    target.architectures = [identity[0]]
    target.model_type = identity[1]
    target.text_config.model_type = identity[2]
    assert resolve_dflash2_profile(draft, target).profile_id == "kimi_k31_pro"


@pytest.mark.parametrize("proposals", range(1, 8))
def test_kimi_is_trained_at_width_5_and_served_up_to_width_8(proposals):
    draft, target = dflash2_profile_configs("kimi_k31_pro")
    geometry = validate_dflash2_admission(
        draft,
        target,
        proposals,
        tensor_parallel_size=8,
        enable_expert_parallel=False,
        decode_context_parallel_size=8,
    )
    assert geometry.profile.block_size == 5
    assert dflash2_max_proposals(geometry.profile) == 7


def test_kimi_refuses_a_block_past_its_published_width():
    draft, target = dflash2_profile_configs("kimi_k31_pro")
    with pytest.raises(ValueError, match="between 1 and 7 .*'kimi_k31_pro', got 8"):
        validate_dflash2_admission(draft, target, 8)


@pytest.mark.parametrize(
    "profile_id", [p for p in PROFILE_CASES if p != "kimi_k31_pro"]
)
def test_other_profiles_serve_at_their_trained_width(profile_id):
    draft, target = dflash2_profile_configs(profile_id)
    profile = resolve_dflash2_profile(draft, target)
    assert dflash2_max_proposals(profile) == profile.block_size - 1
    with pytest.raises(ValueError, match="between 1 and 7"):
        validate_dflash2_admission(draft, target, 8)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"tensor_parallel_size": 4}, "validated only at TP8"),
        ({"enable_expert_parallel": True}, "expert parallelism"),
    ],
)
def test_kimi_dflash_is_tp8_without_expert_parallelism(kwargs, message):
    draft, target = dflash2_profile_configs("kimi_k31_pro")
    allowed = {
        "tensor_parallel_size": 8,
        "enable_expert_parallel": False,
        "decode_context_parallel_size": 8,
    }
    with pytest.raises(ValueError, match=message):
        validate_dflash2_admission(draft, target, 7, **{**allowed, **kwargs})


def test_kimi_profile_names_its_model_class_without_generic_dispatch():
    assert _profile().model_class == "atom.models.kimi_k3_dflash2.KimiK3DFlash2"


class _KimiLayer:
    def __init__(self, index, checked):
        self.layer_idx = index
        self._checked = checked

    def check_aggregate_source(self, next_layer):
        self._checked.append((self.layer_idx, next_layer.layer_idx))

    def aggregate_hidden_state(self, output, next_layer):
        prefix_sum, _pending, _pending2, _bank = output
        return prefix_sum + next_layer.layer_idx


def test_kimi_taps_are_the_next_layers_attn_residual_mixture():
    with atom_under_stubs() as load:
        kimi = load("atom.models.kimi_k3_dflash2")
        gqa = load("atom.models.kimi_k3_dspark_gqa")

    profile = _profile()
    model = kimi.KimiK3DFlash2.__new__(kimi.KimiK3DFlash2)
    nn.Module.__init__(model)
    model.profile = profile
    checked = []
    layers = [_KimiLayer(index, checked) for index in range(93)]

    spec = model.target_aux_capture_spec(TAPS, 7168, layers)

    assert spec.layer_ids == TAPS
    assert checked == [(layer_id, layer_id + 1) for layer_id in TAPS]
    output = (torch.zeros(2, 7168), None, None, torch.zeros(1, 2, 7168))
    tap = spec.extract(output, layers[23])
    assert tap.shape == (2, 7168)
    assert torch.all(tap == 24)

    dspark_spec = gqa.KimiK3DSparkGQA.target_aux_capture_spec(None, TAPS, 7168, layers)
    torch.testing.assert_close(
        dspark_spec.extract(output, layers[23]),
        spec.extract(output, layers[23]),
    )
    assert (
        kimi.KimiK3DFlash2.target_aux_capture_spec
        is kimi.DFlash2Model.target_aux_capture_spec
    )


def test_kimi_tap_on_the_last_layer_or_a_non_kimi_target_is_refused():
    with atom_under_stubs() as load:
        kimi = load("atom.models.kimi_k3_dflash2")

    checked = []
    layers = [_KimiLayer(index, checked) for index in range(93)]
    with pytest.raises(ValueError, match="needs a successor"):
        kimi.KimiK3DFlash2._target_aux_extract(None, layers, (92,))

    layers[7] = SimpleNamespace(layer_idx=7)
    with pytest.raises(ValueError, match="Kimi-K3 target only"):
        kimi.KimiK3DFlash2._target_aux_extract(None, layers, TAPS)


def test_kimi_dflash_refuses_a_stack_with_mismatched_layer_indices():
    with atom_under_stubs() as load:
        kimi = load("atom.models.kimi_k3_dflash2")

    checked = []
    layers = [_KimiLayer(index, checked) for index in range(93)]
    layers[23].layer_idx = 22

    with pytest.raises(ValueError, match="layer 23 has layer_idx 22"):
        kimi.KimiK3DFlash2._target_aux_extract(None, layers, TAPS)


def test_post_load_hooks_absorb_kv_b_proj_and_drop_the_context_kv_plan():
    with atom_under_stubs() as load:
        kimi = load("atom.models.kimi_k3_dflash2")

    num_heads, nope, v_head, kv_lora = 2, 3, 4, 5
    attn = kimi.KimiDFlash2MLAAttention.__new__(kimi.KimiDFlash2MLAAttention)
    nn.Module.__init__(attn)
    attn.num_heads, attn.kv_lora_rank = num_heads, kv_lora
    attn.qk_nope_head_dim, attn.v_head_dim = nope, v_head
    attn.kv_b_proj = nn.Linear(kv_lora, num_heads * (nope + v_head), bias=False)
    attn.w_kc = attn.w_vc = None
    model = kimi.KimiK3DFlash2.__new__(kimi.KimiK3DFlash2)
    nn.Module.__init__(model)
    model.layers = nn.ModuleList([nn.Module()])
    model.layers[0].self_attn = attn
    model._ctx_kv = ("binding", "plan")

    # What `load_model` runs once the weights are in: each module's hook.
    for module in model.modules():
        if hasattr(module, "process_weights_after_loading"):
            module.process_weights_after_loading()

    weight = attn.kv_b_proj.weight.view(num_heads, nope + v_head, kv_lora)
    torch.testing.assert_close(attn.w_kc, weight[:, :nope])
    torch.testing.assert_close(attn.w_vc, weight[:, nope:].transpose(1, 2))
    assert model._ctx_kv is None


def _stub_kimi_attention_parts(monkeypatch, kimi):
    """Kimi's MLA attention built on CPU: shapeless linears, norms and rope."""

    class _Module(nn.Module):
        def __init__(self, *_args, **_kwargs):
            super().__init__()

    for name in (
        "MergedReplicatedLinear",
        "ColumnParallelLinear",
        "RowParallelLinear",
        "RMSNorm",
    ):
        monkeypatch.setattr(kimi, name, _Module)
    monkeypatch.setattr(kimi, "get_rope", lambda *_args, **_kwargs: _Module())
    monkeypatch.setattr(kimi, "get_tensor_model_parallel_world_size", lambda: 8)
    monkeypatch.setattr(kimi, "KVCacheBinding", lambda layer_num: None)


@pytest.mark.parametrize("mscale_all_dim", [None, 1.0])
def test_kimi_attention_softmax_scale_carries_the_yarn_mscale(
    monkeypatch, mscale_all_dim
):
    """The scale `DFlash2Model` builds the block reader with: the MLA
    query width's, times the YaRN mscale squared (1 where the checkpoint
    declares no ``mscale_all_dim``)."""
    with atom_under_stubs() as load:
        kimi = load("atom.models.kimi_k3_dflash2")
        deepseek = load("atom.models.deepseek_v2")
    _stub_kimi_attention_parts(monkeypatch, kimi)
    draft = _published_config()
    if mscale_all_dim is not None:
        draft.rope_parameters["mscale_all_dim"] = mscale_all_dim
    atom_config._normalize_dflash2_config(draft)

    attn = kimi.KimiDFlash2MLAAttention(draft, 0, prefix="layers.0.self_attn")

    mscale = deepseek.yarn_get_mscale(32.0, mscale_all_dim or 0.0)
    assert (mscale == 1.0) == (mscale_all_dim is None)
    assert attn.softmax_scale == pytest.approx((128 + 64) ** -0.5 * mscale**2)
    # The rest of what `DFlash2Model` reads off it: one latent KV head.
    assert (attn.num_heads, attn.num_kv_heads, attn.head_dim) == (12, 1, 576)
    assert isinstance(attn.rotary_emb, nn.Module)


def test_kimi_decoder_layer_differs_from_dflash2_only_in_its_attention(
    monkeypatch,
):
    with atom_under_stubs() as load:
        kimi = load("atom.models.kimi_k3_dflash2")
        layers = load("atom.models.dflash2.layers")
    built = []

    class _Part(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            self.args, self.kwargs = args, kwargs

    class _GQA(_Part):
        pass

    class _MLA(_Part):
        pass

    for name in ("RMSNorm", "Qwen3MLP", "DFlash2GroupedConv"):
        monkeypatch.setattr(layers, name, _Part)
    monkeypatch.setattr(layers, "DFlash2Attention", _GQA)
    monkeypatch.setattr(kimi, "KimiDFlash2MLAAttention", _MLA)
    draft = _published_config()
    atom_config._normalize_dflash2_config(draft)

    for layer_class in (layers.DFlash2DecoderLayer, kimi.KimiDFlash2DecoderLayer):
        built.append(layer_class(draft, 3, "quant", prefix="layers.3", block_size=8))
    gqa, mla = built

    assert kimi.KimiDFlash2DecoderLayer.__init__ is layers.DFlash2DecoderLayer.__init__
    assert kimi.KimiDFlash2DecoderLayer.forward is layers.DFlash2DecoderLayer.forward
    assert list(dict(gqa.named_children())) == list(dict(mla.named_children()))
    for name, part in gqa.named_children():
        if name != "self_attn":
            other = getattr(mla, name)
            assert (type(other), other.args, other.kwargs) == (
                type(part),
                part.args,
                part.kwargs,
            )
    assert type(gqa.self_attn) is _GQA
    assert gqa.self_attn.args == (draft, 3, "quant")
    assert gqa.self_attn.kwargs == {"prefix": "layers.3.self_attn", "block_size": 8}
    # MLA is unquantized and takes no block width.
    assert type(mla.self_attn) is _MLA
    assert mla.self_attn.args == (draft, 3)
    assert mla.self_attn.kwargs == {"prefix": "layers.3.self_attn"}
