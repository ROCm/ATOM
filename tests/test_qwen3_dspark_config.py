# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU-only configuration tests for the official Qwen3 DSpark checkpoint."""

import types

import pytest


def _draft_config(**overrides):
    fields = {
        "architectures": ["Qwen3DSparkModel"],
        "model_type": "qwen3",
        "block_size": 7,
        "target_layer_ids": [1, 9, 17, 25, 33],
        "mask_token_id": 151669,
        "markov_rank": 256,
        "hidden_size": 4096,
        "vocab_size": 151936,
        "num_hidden_layers": 5,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        **overrides,
    }
    config = types.SimpleNamespace(**fields)
    config.update = lambda values: [
        setattr(config, key, value) for key, value in values.items()
    ]
    return config


def test_qwen3_dspark_official_config_normalize():
    from atom.config import SpeculativeConfig

    config = _draft_config()
    SpeculativeConfig.hf_config_override(config, model_path=None)

    assert config.dspark_block_size == 7
    assert config.dspark_target_layer_ids == [1, 9, 17, 25, 33]
    assert config.dspark_noise_token_id == 151669
    assert config.dspark_markov_rank == 256
    assert config.dspark_with_draft is True


@pytest.mark.parametrize("block_size", [None, 7.5, 0, -1])
def test_qwen3_dspark_rejects_invalid_block_size(block_size):
    from atom.config import SpeculativeConfig

    config = _draft_config()
    if block_size is None:
        del config.block_size
    else:
        config.block_size = block_size

    with pytest.raises(
        ValueError, match=r"Qwen3 DSpark.*block_size.*positive integer"
    ):
        SpeculativeConfig.hf_config_override(config, model_path=None)


@pytest.mark.parametrize(
    ("target_overrides", "message"),
    [
        ({"hidden_size": 2048}, "hidden_size"),
        ({"vocab_size": 151935}, "vocab_size"),
        ({"num_hidden_layers": 33}, "target_layer_ids"),
    ],
)
def test_qwen3_dspark_rejects_incompatible_target(target_overrides, message):
    from atom.config import _validate_dspark_draft_compatibility

    target = types.SimpleNamespace(
        **{
            "hidden_size": 4096,
            "vocab_size": 151936,
            "num_hidden_layers": 36,
            **target_overrides,
        }
    )
    draft = types.SimpleNamespace(
        architectures=["Qwen3DSparkModel"],
        dspark_block_size=7,
        dspark_target_layer_ids=[1, 9, 17, 25, 33],
        hidden_size=4096,
        vocab_size=151936,
    )
    speculative = types.SimpleNamespace(
        draft_model_hf_config=draft,
        num_speculative_tokens=7,
    )

    with pytest.raises(ValueError, match=message):
        _validate_dspark_draft_compatibility(target, speculative)


def test_qwen3_dspark_accepts_shorter_runtime_length():
    from atom.config import _validate_dspark_draft_compatibility

    target = types.SimpleNamespace(
        hidden_size=4096,
        vocab_size=151936,
        num_hidden_layers=36,
    )
    draft = types.SimpleNamespace(
        architectures=["Qwen3DSparkModel"],
        dspark_block_size=7,
        dspark_target_layer_ids=[1, 9, 17, 25, 33],
        hidden_size=4096,
        vocab_size=151936,
    )
    speculative = types.SimpleNamespace(
        draft_model_hf_config=draft,
        num_speculative_tokens=6,
    )

    _validate_dspark_draft_compatibility(target, speculative)


def test_config_construction_runs_qwen3_dspark_compatibility_hook(monkeypatch):
    from atom import config as config_module
    from atom.config import Config

    target = types.SimpleNamespace(
        architectures=["Qwen3ForCausalLM"],
        model_type="qwen3",
        hidden_size=2048,
        vocab_size=151936,
        num_hidden_layers=36,
    )
    monkeypatch.setattr(config_module, "get_hf_config", lambda *args, **kwargs: target)
    speculative = types.SimpleNamespace(
        synthetic_acceptance_rates=None,
        draft_model_hf_config=types.SimpleNamespace(
            architectures=["Qwen3DSparkModel"],
            dspark_block_size=7,
            dspark_target_layer_ids=[1, 9, 17, 25, 33],
            hidden_size=4096,
            vocab_size=151936,
        ),
        num_speculative_tokens=6,
    )

    with pytest.raises(ValueError, match="Qwen3 DSpark draft hidden_size"):
        Config(model="unused-local-config", speculative_config=speculative)
