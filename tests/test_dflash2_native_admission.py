# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Native DFlash2 admission (`Config._dflash2_admission`) on the configs a
native launch loads: the published Qwen3.8 pair through `get_hf_config`."""

import copy
import json
import logging
from types import SimpleNamespace

import pytest
import torch
from test_draft_kv_dtype import _config as _real_config

from atom.config import Config, SpeculativeConfig, get_hf_config, spec_uses_dflash2
from atom.spec_decode.block_drafter import (
    DFLASH2_BLOCK_DRAFTER,
    MUSE_DFLASH2_BLOCK_DRAFTER,
)
from atom.spec_decode.dflash2_contract import (
    DFLASH2_PROFILES,
    dflash2_max_proposals,
    validate_dflash2_admission,
)
from tests.dflash2_profile_fixtures import dflash2_profile_configs

# `Qwen/Qwen3.8-27B`'s config.json, its vision tower left out.
_QWEN38_TARGET = {
    "architectures": ["Qwen3_5ForConditionalGeneration"],
    "image_token_id": 248056,
    "language_model_only": False,
    "model_type": "qwen3_5",
    "text_config": {
        "attention_bias": False,
        "attention_dropout": 0.0,
        "attn_output_gate": True,
        "bos_token_id": 248044,
        "dtype": "bfloat16",
        "eos_token_id": 248044,
        "full_attention_interval": 4,
        "head_dim": 256,
        "hidden_act": "silu",
        "hidden_size": 5120,
        "initializer_range": 0.02,
        "intermediate_size": 17408,
        "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 16,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_value_head_dim": 128,
        "mamba_ssm_dtype": "float32",
        "max_position_embeddings": 262144,
        "model_type": "qwen3_5_text",
        "mtp_num_hidden_layers": 1,
        "mtp_use_dedicated_embeddings": False,
        "num_attention_heads": 24,
        "num_hidden_layers": 64,
        "num_key_value_heads": 4,
        "output_gate_type": "swish",
        "pad_token_id": None,
        "partial_rotary_factor": 0.25,
        "rms_norm_eps": 1e-06,
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "rope_type": "default",
        },
        "tie_word_embeddings": False,
        "use_cache": True,
        "vocab_size": 248320,
    },
    "tie_word_embeddings": False,
    "video_token_id": 248057,
}

# `incoai/Qwen3.8-27B-DFlash2`'s config.json.
_QWEN38_DRAFT = {
    "architectures": ["DFlash2DraftModel"],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "bos_token_id": None,
    "is_causal": False,
    "dflash_config": {
        "block_size": 8,
        "conv_group_size": 16,
        "conv_kernel_size": 2,
        "mask_token_id": 248070,
        "selector_rank": 256,
        "selector_top_k": 16,
        "target_layer_ids": [5, 19, 33, 47, 61],
    },
    "dtype": "bfloat16",
    "eos_token_id": 248044,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 5120,
    "initializer_range": 0.02,
    "intermediate_size": 17408,
    "layer_types": ["sliding_attention"] * 5,
    "max_position_embeddings": 262144,
    "max_window_layers": 5,
    "model_type": "qwen3",
    "num_attention_heads": 32,
    "num_hidden_layers": 5,
    "num_key_value_heads": 8,
    "num_target_layers": 64,
    "pad_token_id": 248044,
    "rms_norm_eps": 1e-06,
    "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
    "sliding_window": 2048,
    "tie_word_embeddings": False,
    "use_cache": True,
    "use_sliding_window": True,
    "vocab_size": 248320,
}


def _checkpoint(path, config_dict):
    path.mkdir()
    (path / "config.json").write_text(json.dumps(config_dict))
    return str(path)


def _config(speculative_config, hf_config, torch_dtype=torch.bfloat16):
    """A `Config` holding what `_dflash2_admission` reads, the CLI defaults
    for the rest."""
    config = Config.__new__(Config)
    config.speculative_config = speculative_config
    config.hf_config = hf_config
    config.kv_transfer_config = {}
    config.torch_dtype = torch_dtype
    return config


@pytest.mark.parametrize("torch_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("plugin", [False, True], ids=["native", "plugin"])
def test_native_admission_holds_glm53_flash_to_a_bf16_target(
    monkeypatch, torch_dtype, plugin
):
    # Native Config hands admission the dtype the target runs in;
    # GLM-5.3-Flash's profile reads its taps as bf16, with no per-step check.
    # A plugin host resolves its own dtype, so its target checks the taps
    # where it arms them instead.
    monkeypatch.setattr("atom.config.is_plugin_mode", lambda: plugin)
    draft, target = dflash2_profile_configs("glm53_flash")
    spec = SimpleNamespace(
        draft_model_hf_config=draft,
        num_speculative_tokens=3,
        draft_is_multimodal=False,
    )
    config = _config(spec, target, torch_dtype)
    config.tensor_parallel_size = 4
    if torch_dtype is torch.float16 and not plugin:
        with pytest.raises(ValueError, match="requires a torch.bfloat16 target"):
            config._dflash2_admission()
    else:
        assert config._dflash2_admission().profile_id == "glm53_flash"


@pytest.fixture
def qwen38_target(tmp_path):
    return get_hf_config(_checkpoint(tmp_path / "target", _QWEN38_TARGET))


def test_native_qwen38_launch_admits_the_published_pair(tmp_path, qwen38_target):
    # Native ATOM serves the text sub-config, under the checkpoint's
    # architecture.
    assert qwen38_target.architectures == ["Qwen3_5ForConditionalGeneration"]
    assert qwen38_target.model_type == "qwen3_5_text"
    spec = SpeculativeConfig(
        method="dflash",
        model=_checkpoint(tmp_path / "draft", _QWEN38_DRAFT),
        num_speculative_tokens=3,
    )
    assert spec.draft_model_hf_config.model_type == "qwen3"
    assert not spec.draft_is_multimodal

    admitted = _config(spec, qwen38_target)._dflash2_admission()

    assert admitted.profile_id == "qwen38"


def test_native_admission_refuses_an_mrope_draft(tmp_path, qwen38_target):
    draft = copy.deepcopy(_QWEN38_DRAFT)
    draft["rope_parameters"]["mrope_section"] = [11, 11, 10]
    spec = SpeculativeConfig(
        method="dflash",
        model=_checkpoint(tmp_path / "draft", draft),
        num_speculative_tokens=3,
    )

    with pytest.raises(ValueError, match="MRoPE draft"):
        _config(spec, qwen38_target)._dflash2_admission()


def test_native_admission_refuses_a_multimodal_draft(tmp_path, qwen38_target):
    text = get_hf_config(_checkpoint(tmp_path / "draft", _QWEN38_DRAFT))
    spec = SpeculativeConfig(
        method="dflash",
        model="draft",
        num_speculative_tokens=3,
        draft_model_hf_config=SimpleNamespace(
            text_config=text, architectures=["DFlash2DraftModel"]
        ),
    )
    assert spec.draft_is_multimodal

    with pytest.raises(ValueError, match="multimodal draft"):
        _config(spec, qwen38_target)._dflash2_admission()


def test_speculative_config_preserves_native_dflash2_without_dspark_rewrite():
    dflash = {
        "block_size": 8,
        "target_layer_ids": [5, 19, 33, 47, 61],
        "mask_token_id": 248070,
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "selector_rank": 256,
        "selector_top_k": 16,
    }
    hf = SimpleNamespace(
        model_type="qwen3",
        architectures=["DFlash2DraftModel"],
        dflash_config=dflash.copy(),
    )
    SpeculativeConfig.hf_config_override(hf, model_path=None, is_dflash2=True)
    assert hf.architectures == ["DFlash2DraftModel"]
    assert hf.dflash_config == dflash
    assert hf.dspark_target_layer_ids == dflash["target_layer_ids"]
    assert not getattr(hf, "dspark_with_draft", False)

    spec = SpeculativeConfig.__new__(SpeculativeConfig)
    spec.method = "dflash"
    spec.draft_model_hf_config = hf
    spec.block_drafter_profile = DFLASH2_BLOCK_DRAFTER
    assert spec.use_block_drafter_with_draft()
    assert not spec.use_dspark()


@pytest.mark.parametrize(
    ("method", "architecture"),
    [
        ("dflash", "K3DSparkGQAModel"),
        ("dflash", "DSparkMiniMaxDraftModel"),
    ],
)
def test_dflash2_architecture_and_public_method_must_match(method, architecture):
    hf = SimpleNamespace(
        model_type="qwen3",
        architectures=[architecture],
        dflash_config={
            "block_size": 8,
            "target_layer_ids": [5, 19, 33, 47, 61],
            "mask_token_id": 248070,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 256,
            "selector_top_k": 16,
        },
    )
    with pytest.raises(ValueError, match="method dflash|DFlash2DraftModel"):
        SpeculativeConfig(
            method=method,
            model="draft",
            num_speculative_tokens=7,
            draft_model_hf_config=hf,
        )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"pipeline_parallel_size": 2}, "pipeline parallel"),
        ({"prefill_context_parallel_size": 2}, "PCP|prefill context"),
        ({"enable_mixed_prefill_decode": True}, "mixed prefill"),
    ],
)
def test_dflash2_parallel_runtime_restrictions_fail_fast(change, message):
    draft = SimpleNamespace(
        architectures=["DFlash2DraftModel"],
        model_type="qwen3",
        hidden_size=5120,
        vocab_size=248320,
        num_hidden_layers=5,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        intermediate_size=17408,
        num_target_layers=64,
        layer_types=["sliding_attention"] * 5,
        sliding_window=2048,
        max_position_embeddings=262144,
        rope_parameters={"rope_theta": 10000000, "rope_type": "default"},
        attention_bias=False,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        dflash_config={
            "block_size": 8,
            "target_layer_ids": [5, 19, 33, 47, 61],
            "mask_token_id": 248070,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 256,
            "selector_top_k": 16,
        },
    )
    target = SimpleNamespace(
        architectures=["Qwen3_5ForConditionalGeneration"],
        model_type="qwen3_5",
        hidden_size=5120,
        vocab_size=248320,
        num_hidden_layers=64,
    )
    runtime = {
        "pipeline_parallel_size": 1,
        "prefill_context_parallel_size": 1,
        "enable_mixed_prefill_decode": False,
    }
    runtime.update(change)
    with pytest.raises(ValueError, match=message):
        validate_dflash2_admission(draft, target, 7, **runtime)


def test_dflash2_architecture_under_dspark_is_muse_spark_draft():
    """Muse-Spark-Open's DFlash2 draft shares the architecture name; under
    --method dspark it stays a standalone DSpark draft, not native DFlash2."""
    from atom.config import (
        is_muse_dflash2_draft,
        muse_dflash2_target_refusal,
        spec_uses_dflash2,
    )

    hf = SimpleNamespace(
        model_type="qwen3",
        architectures=["DFlash2DraftModel"],
        dflash_config={
            "block_size": 8,
            "target_layer_ids": [5, 19, 33, 47, 61],
            "mask_token_id": 248070,
        },
    )
    SpeculativeConfig.hf_config_override(hf, model_path=None)
    assert hf.dspark_with_draft

    spec = SpeculativeConfig.__new__(SpeculativeConfig)
    spec.method = "dspark"
    spec.draft_model_hf_config = hf
    spec.block_drafter_profile = MUSE_DFLASH2_BLOCK_DRAFTER
    assert is_muse_dflash2_draft(spec)
    assert not spec_uses_dflash2(spec)
    muse = SimpleNamespace(model_type="muse_spark_text", architectures=[])
    qwen = SimpleNamespace(model_type="qwen3", architectures=["Qwen3ForCausalLM"])
    assert muse_dflash2_target_refusal(spec, muse) is None
    assert "--method dflash" in muse_dflash2_target_refusal(spec, qwen)

    spec.method = "dflash"
    spec.block_drafter_profile = DFLASH2_BLOCK_DRAFTER
    assert not is_muse_dflash2_draft(spec)
    assert spec_uses_dflash2(spec)
    assert muse_dflash2_target_refusal(spec, qwen) is None


def test_config_refuses_a_dflash2_draft_under_dspark_beside_a_non_muse_target(
    monkeypatch, tmp_path, qwen38_target
):
    """A launch that names the native draft under --method dspark beside its
    own (non-Muse) target is told to use --method dflash, by `Config` itself."""
    spec = SpeculativeConfig(
        method="dspark",
        model=_checkpoint(tmp_path / "draft", _QWEN38_DRAFT),
        num_speculative_tokens=7,
    )
    assert spec.block_drafter_profile is MUSE_DFLASH2_BLOCK_DRAFTER

    with pytest.raises(ValueError, match="serve native DFlash2 with --method dflash"):
        _real_config(monkeypatch, hf_config=qwen38_target, speculative_config=spec)


def test_dflash2_up_to_its_published_ceiling_does_not_warn(
    monkeypatch, caplog, tmp_path, qwen38_target
):
    """DSpark warns past its draft's training block; DFlash2 does not: a
    profile publishes every width up to `dflash2_max_proposals`, and admission
    refuses anything wider. Even a draft config that names a shorter training
    block stays quiet."""
    (profile,) = (p for p in DFLASH2_PROFILES if p.profile_id == "qwen38")
    max_proposals = dflash2_max_proposals(profile)
    draft = {**_QWEN38_DRAFT, "dspark_block_size": max_proposals - 1}
    spec = SpeculativeConfig(
        method="dflash",
        model=_checkpoint(tmp_path / "draft", draft),
        num_speculative_tokens=max_proposals,
    )

    with caplog.at_level(logging.WARNING, logger="atom"):
        config = _real_config(
            monkeypatch, hf_config=qwen38_target, speculative_config=spec
        )

    assert spec_uses_dflash2(config.speculative_config)
    # Admission resolved the profile once, for the proposer and the model.
    assert config.speculative_config.dflash2_profile is profile
    assert "training block size" not in caplog.text


def test_plugin_mode_leaves_the_hosts_own_dflash_method(monkeypatch):
    """In a plugin, "dflash" with another draft is the host's (vLLM's DFlash
    v1): ATOM builds no DFlash2 profile for it rather than refusing it."""
    import atom.config as config_mod

    monkeypatch.setattr(config_mod, "is_plugin_mode", lambda: True)
    hf = SimpleNamespace(
        model_type="qwen3",
        architectures=["DFlashDraftModel"],
        dflash_config={"target_layer_ids": [1, 2], "mask_token_id": 7},
    )
    spec = SpeculativeConfig(
        method="dflash",
        model="draft",
        num_speculative_tokens=7,
        draft_model_hf_config=hf,
    )
    assert spec.block_drafter_profile is None


def test_plugin_mode_gives_a_dflash2_draft_the_dflash2_profile(monkeypatch, tmp_path):
    """In a plugin, the DFlash2 draft under "dflash" gets the native DFlash2
    profile, not Muse's, the same draft the vLLM plugin's matcher
    (`is_dflash2_speculative_config`) claims; under "dspark" it stays
    Muse-Spark-Open's draft."""
    import atom.config as config_mod
    from atom.config import is_muse_dflash2_draft
    from atom.plugin.vllm.dflash2_target import is_dflash2_speculative_config

    monkeypatch.setattr(config_mod, "is_plugin_mode", lambda: True)
    draft_path = _checkpoint(tmp_path / "draft", _QWEN38_DRAFT)

    spec = SpeculativeConfig(
        method="dflash", model=draft_path, num_speculative_tokens=7
    )
    assert spec.block_drafter_profile is DFLASH2_BLOCK_DRAFTER
    assert spec_uses_dflash2(spec)
    assert not is_muse_dflash2_draft(spec)
    # The plugin reads vLLM's speculative config, whose draft is the same one.
    vllm_spec = SimpleNamespace(
        method=spec.method,
        draft_model_config=SimpleNamespace(hf_config=spec.draft_model_hf_config),
    )
    assert is_dflash2_speculative_config(vllm_spec)

    muse = SpeculativeConfig(
        method="dspark", model=draft_path, num_speculative_tokens=7
    )
    assert muse.block_drafter_profile is MUSE_DFLASH2_BLOCK_DRAFTER
    assert is_muse_dflash2_draft(muse)
    assert not spec_uses_dflash2(muse)


def test_a_draft_config_naming_no_architecture_is_refused_by_name():
    """A `PretrainedConfig` without architectures holds None there, read as
    naming none: --method dflash refuses it for its architecture."""
    from transformers import PretrainedConfig

    draft = PretrainedConfig()
    assert draft.architectures is None

    with pytest.raises(ValueError, match=r"requires draft architecture .*, got \(\)"):
        SpeculativeConfig(
            method="dflash",
            model="draft",
            num_speculative_tokens=3,
            draft_model_hf_config=draft,
        )
