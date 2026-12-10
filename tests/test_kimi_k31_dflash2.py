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
from atom.models.qwen38.dflash2_contract import (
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
    assert draft.dflash_with_draft is True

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


def test_an_mla_config_builds_the_kimi_draft_and_gqa_the_generic_one():
    with atom_under_stubs() as load:
        dflash = load("atom.models.qwen38.dflash2")
        kimi = load("atom.models.kimi_k3_dflash2")
        mla = dflash.DFlash2Model.__new__(
            dflash.DFlash2Model,
            SimpleNamespace(hf_config=SimpleNamespace(dflash2_mla=dict(MLA))),
        )
        gqa = dflash.DFlash2Model.__new__(
            dflash.DFlash2Model, SimpleNamespace(hf_config=SimpleNamespace())
        )
    assert type(mla) is kimi.KimiK3DFlash2
    assert type(gqa) is dflash.DFlash2Model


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
        dflash = load("atom.models.qwen38.dflash2")

    profile = _profile()
    model = dflash.DFlash2Model.__new__(dflash.DFlash2Model)
    nn.Module.__init__(model)
    model.profile = profile
    model._tap_adapter = dflash.dflash2_tap_adapter(profile)
    checked = []
    layers = [_KimiLayer(index, checked) for index in range(93)]

    spec = model.target_aux_capture_spec(TAPS, 7168, layers)

    assert spec.layer_ids == TAPS
    assert checked == [(layer_id, layer_id + 1) for layer_id in TAPS]
    output = (torch.zeros(2, 7168), None, None, torch.zeros(1, 2, 7168))
    tap = spec.extract(output, layers[23])
    assert tap.shape == (2, 7168)
    assert torch.all(tap == 24)


def test_kimi_tap_adapter_alone_refuses_to_guess_the_stream():
    with atom_under_stubs() as load:
        dflash = load("atom.models.qwen38.dflash2")
    adapter = dflash.dflash2_tap_adapter(_profile())
    with pytest.raises(TypeError, match="kimi_k31_attn_res_extract"):
        adapter((torch.zeros(1, 7168),), nn.Identity())


def test_kimi_tap_on_the_last_layer_or_a_non_kimi_target_is_refused():
    with atom_under_stubs() as load:
        taps = load("atom.models.qwen38.dflash2_taps")

    checked = []
    layers = [_KimiLayer(index, checked) for index in range(93)]
    with pytest.raises(ValueError, match="needs a successor"):
        taps.kimi_k31_attn_res_extract(layers, (92,))

    layers[7] = SimpleNamespace(layer_idx=7)
    with pytest.raises(TypeError, match="needs a Kimi-K3 target"):
        taps.kimi_k31_attn_res_extract(layers, TAPS)
