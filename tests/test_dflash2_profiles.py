# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from __future__ import annotations

from dataclasses import FrozenInstanceError
from itertools import pairwise

import pytest
import torch

from atom.spec_decode.dflash2_contract import (
    DFLASH2_PROFILES,
    DFlash2Profile,
    resolve_dflash2_profile,
    validate_dflash2_admission,
)
from tests.dflash2_profile_fixtures import (
    MLA_FIELDS,
    PROFILE_CASES,
    dflash2_profile_configs,
)


def test_profiles_are_immutable_and_declarative():
    assert tuple(profile.profile_id for profile in DFLASH2_PROFILES) == tuple(
        PROFILE_CASES
    )
    assert all(isinstance(profile, DFlash2Profile) for profile in DFLASH2_PROFILES)
    with pytest.raises(FrozenInstanceError):
        DFLASH2_PROFILES[0].hidden_size = 1


@pytest.mark.parametrize("profile", DFLASH2_PROFILES, ids=list(PROFILE_CASES))
def test_profile_taps_are_increasing_target_layers(profile):
    # Admission matches a checkpoint's taps to these exactly.
    taps = profile.target_layer_ids
    assert all(left < right for left, right in pairwise(taps))
    assert 0 <= taps[0] and taps[-1] < profile.num_target_layers


def test_profiles_name_family_neutral_draft_model_classes():
    model_classes = {
        profile.profile_id: profile.model_class for profile in DFLASH2_PROFILES
    }

    assert model_classes["kimi_k31_pro"] == (
        "atom.models.kimi_k3_dflash2.KimiK3DFlash2"
    )
    assert all(
        path.startswith("atom.models.dflash2.")
        for name, path in model_classes.items()
        if name != "kimi_k31_pro"
    )


@pytest.mark.parametrize("profile_id", PROFILE_CASES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, None])
def test_admission_holds_a_target_to_its_profiles_tap_dtype(profile_id, dtype):
    # GLM-5.3-Flash's taps are read with no per-step check, so admission
    # refuses a target that would not carry the bf16 mHC residual its draft
    # was trained on; every other profile, and a caller that checks the taps
    # where it arms them (None), take any dtype.
    draft, target = dflash2_profile_configs(profile_id)
    if profile_id == "glm53_flash" and dtype is torch.float16:
        with pytest.raises(ValueError, match="requires a torch.bfloat16 target"):
            validate_dflash2_admission(draft, target, 3, target_dtype=dtype)
        return
    admitted = validate_dflash2_admission(draft, target, 3, target_dtype=dtype)
    assert admitted.profile_id == profile_id


@pytest.mark.parametrize("profile_id", PROFILE_CASES)
@pytest.mark.parametrize("proposals", [1, 3, 7])
def test_all_published_profiles_match_exact_configs(profile_id, proposals):
    case = PROFILE_CASES[profile_id]
    draft, target = dflash2_profile_configs(profile_id)
    profile = resolve_dflash2_profile(draft, target)
    admitted = validate_dflash2_admission(draft, target, proposals)
    assert profile.profile_id == profile_id
    assert admitted is profile
    assert admitted.hidden_size == case["hidden_size"]
    assert admitted.num_hidden_layers == case["draft_depth"]
    assert admitted.target_layer_ids == case["taps"]
    assert admitted.selector_top_k == case["top_k"]
    assert admitted.tap_width == case["hidden_size"] * len(case["taps"])
    assert profile.attention_bias is case["attention_bias"]
    assert profile.rms_norm_eps == case["rms_norm_eps"]
    assert profile.hidden_act == case["hidden_act"]


def test_minimax_profile_accepts_published_text_config_without_model_type():
    draft, target = dflash2_profile_configs("minimax_m31_flash")
    del target.text_config.model_type

    profile = resolve_dflash2_profile(draft, target)

    assert profile.profile_id == "minimax_m31_flash"


@pytest.mark.parametrize("text_model_type", ["minimax_m3_vl_text", "minimax_m3_text"])
def test_minimax_profile_accepts_vllm_normalized_text_model_type(text_model_type):
    draft, target = dflash2_profile_configs("minimax_m31_flash")
    target.text_config.model_type = text_model_type

    profile = resolve_dflash2_profile(draft, target)

    assert profile.profile_id == "minimax_m31_flash"


def test_rope_theta_is_the_one_the_draft_builds_its_rope_with():
    # `draft_rope_kwargs` reads no theta under `rope_scaling`: the draft would
    # build its rope with the 10000 default, not the profile's.
    draft, target = dflash2_profile_configs("qwen38")
    theta = draft.rope_parameters["rope_theta"]
    draft.rope_parameters = None
    draft.rope_scaling = {"rope_theta": theta, "rope_type": "default"}
    with pytest.raises(ValueError, match="rope_theta: checkpoint has 10000.0"):
        resolve_dflash2_profile(draft, target)

    draft.rope_theta = theta
    assert resolve_dflash2_profile(draft, target).profile_id == "qwen38"


@pytest.mark.parametrize("profile_id", PROFILE_CASES)
def test_profiles_accept_vllm_eagle_draft_wrapper_model_type(profile_id):
    draft, target = dflash2_profile_configs(profile_id)
    draft.model_type = "eagle"

    profile = resolve_dflash2_profile(draft, target)

    assert profile.profile_id == profile_id


_NEAR_MISS_FIELDS = (
    ("target_architecture", lambda d, t: setattr(t, "architectures", ["Other"])),
    ("target_model_type", lambda d, t: setattr(t, "model_type", "other")),
    ("text_model_type", lambda d, t: setattr(t.text_config, "model_type", "other")),
    ("draft_model_type", lambda d, t: setattr(d, "model_type", "other")),
    ("hidden_size", lambda d, t: setattr(d, "hidden_size", d.hidden_size + 1)),
    ("vocab_size", lambda d, t: setattr(d, "vocab_size", d.vocab_size + 1)),
    (
        "target_hidden_size",
        lambda d, t: setattr(
            t.text_config, "hidden_size", t.text_config.hidden_size + 1
        ),
    ),
    (
        "target_vocab_size",
        lambda d, t: setattr(t.text_config, "vocab_size", t.text_config.vocab_size + 1),
    ),
    (
        "target_num_hidden_layers",
        lambda d, t: setattr(
            t.text_config, "num_hidden_layers", t.text_config.num_hidden_layers + 1
        ),
    ),
    (
        "target_depth",
        lambda d, t: setattr(d, "num_target_layers", d.num_target_layers + 1),
    ),
    (
        "draft_depth",
        lambda d, t: setattr(d, "num_hidden_layers", d.num_hidden_layers + 1),
    ),
    (
        "heads",
        lambda d, t: setattr(d, "num_attention_heads", d.num_attention_heads + 1),
    ),
    (
        "kv_heads",
        lambda d, t: setattr(d, "num_key_value_heads", d.num_key_value_heads + 1),
    ),
    ("head_dim", lambda d, t: setattr(d, "head_dim", d.head_dim + 1)),
    ("mlp", lambda d, t: setattr(d, "intermediate_size", d.intermediate_size + 1)),
    (
        "max_positions",
        lambda d, t: setattr(
            d, "max_position_embeddings", d.max_position_embeddings + 1
        ),
    ),
    (
        "rope_theta",
        lambda d, t: d.rope_parameters.__setitem__(
            "rope_theta", d.rope_parameters["rope_theta"] + 1
        ),
    ),
    ("window", lambda d, t: setattr(d, "sliding_window", d.sliding_window + 1)),
    ("layer_types", lambda d, t: setattr(d, "layer_types", ["full_attention"])),
    (
        "attention_bias",
        lambda d, t: setattr(d, "attention_bias", not d.attention_bias),
    ),
    ("rms_norm_eps", lambda d, t: setattr(d, "rms_norm_eps", d.rms_norm_eps * 10)),
    ("hidden_act", lambda d, t: setattr(d, "hidden_act", "gelu")),
    ("taps", lambda d, t: d.dflash_config.__setitem__("target_layer_ids", [0])),
    ("mask", lambda d, t: d.dflash_config.__setitem__("mask_token_id", 0)),
    (
        "conv_kernel",
        lambda d, t: d.dflash_config.__setitem__("conv_kernel_size", 3),
    ),
    (
        "conv_group",
        lambda d, t: d.dflash_config.__setitem__("conv_group_size", 8),
    ),
    (
        "selector_rank",
        lambda d, t: d.dflash_config.__setitem__("selector_rank", 128),
    ),
    ("top_k", lambda d, t: d.dflash_config.__setitem__("selector_top_k", 1)),
    ("block", lambda d, t: d.dflash_config.__setitem__("block_size", 7)),
    (
        "mla_geometry",
        lambda d, t: setattr(
            d,
            "dflash2_mla",
            {
                **dict.fromkeys(MLA_FIELDS, 64),
                **(getattr(d, "dflash2_mla", None) or {}),
                "kv_lora_rank": 256,
            },
        ),
    ),
)


@pytest.mark.parametrize("profile_id", PROFILE_CASES)
@pytest.mark.parametrize(("_field", "mutate"), _NEAR_MISS_FIELDS)
def test_every_load_bearing_profile_field_rejects_near_misses(
    profile_id, _field, mutate
):
    draft, target = dflash2_profile_configs(profile_id)
    mutate(draft, target)
    with pytest.raises(ValueError, match="no exact DFlash2 profile"):
        resolve_dflash2_profile(draft, target)


def test_profile_matching_rejects_ambiguity(monkeypatch):
    import atom.spec_decode.dflash2_contract as contract

    draft, target = dflash2_profile_configs("qwen38")
    monkeypatch.setattr(
        contract,
        "DFLASH2_PROFILES",
        (*contract.DFLASH2_PROFILES, contract.DFLASH2_PROFILES[0]),
    )
    with pytest.raises(ValueError, match="ambiguous"):
        contract.resolve_dflash2_profile(draft, target)


@pytest.mark.parametrize("profile_id", PROFILE_CASES)
def test_attention_bias_near_miss_is_rejected_before_parameter_layout(profile_id):
    draft, target = dflash2_profile_configs(profile_id)
    draft.attention_bias = True
    with pytest.raises(ValueError, match="attention_bias"):
        validate_dflash2_admission(draft, target, 7)
