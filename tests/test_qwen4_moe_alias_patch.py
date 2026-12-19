# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The ``qwen4_moe`` alias has to land before Transformers looks at the name.

`atom.config` already normalizes these names, but only for checkpoints read
through ATOM's own `get_hf_config`. SGLang parses the checkpoint itself inside
`ServerArgs.resolve_once`, through `AutoConfig.from_pretrained`, so a
Qwen4-35B-A3B launch died there:

    ValueError: The checkpoint you are trying to load has model type
    `qwen4_moe` but Transformers does not recognize this architecture.

The patch aliases at `PretrainedConfig.get_config_dict` because that is the one
reader every path funnels through -- `AutoConfig`, SGLang's `_CONFIG_REGISTRY`
reload, and ATOM's own loader. These tests pin the aliasing itself and the fact
that unaffected checkpoints come through unchanged.
"""

import json

import pytest
from transformers import AutoConfig, PretrainedConfig

from atom.plugin.sglang.patches import qwen4_moe_alias_patch as patch


QWEN4_MOE_CONFIG = {
    "architectures": ["Qwen4MoeForConditionalGeneration"],
    "model_type": "qwen4_moe",
    "image_token_id": 248056,
    "text_config": {"model_type": "qwen4_moe_text", "hidden_size": 2048},
    "vision_config": {"model_type": "qwen4_moe_vision", "hidden_size": 1152},
}


def _write_config(tmp_path, config):
    (tmp_path / "config.json").write_text(json.dumps(config))
    return str(tmp_path)


@pytest.fixture
def patched():
    """Apply the patch for one test and restore the original afterwards."""
    original = PretrainedConfig.get_config_dict
    patch.apply_qwen4_moe_alias_patch()
    try:
        yield
    finally:
        PretrainedConfig.get_config_dict = original


def test_qwen4_moe_names_are_aliased(tmp_path, patched):
    """The three model types and the architecture name are rewritten."""
    config_dict, _ = PretrainedConfig.get_config_dict(_write_config(tmp_path, QWEN4_MOE_CONFIG))
    assert config_dict["model_type"] == "qwen4_exp"
    assert config_dict["text_config"]["model_type"] == "qwen4_exp_text"
    assert config_dict["vision_config"]["model_type"] == "qwen4_exp_vision"
    assert config_dict["architectures"] == ["Qwen4ExpForConditionalGeneration"]


def test_other_configs_are_untouched(tmp_path, patched):
    """A recognized model_type is not rewritten."""
    other = {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3"}
    config_dict, _ = PretrainedConfig.get_config_dict(_write_config(tmp_path, other))
    assert config_dict["model_type"] == "qwen3"
    assert config_dict["architectures"] == ["Qwen3ForCausalLM"]


def test_alias_applies_to_autoconfig(tmp_path, patched):
    """End to end: what used to raise now yields the aliased config class."""
    config = AutoConfig.from_pretrained(_write_config(tmp_path, QWEN4_MOE_CONFIG))
    assert type(config).__name__ == "Qwen4ExpConfig"
    assert config.model_type == "qwen4_exp"
    assert config.architectures == ["Qwen4ExpForConditionalGeneration"]


def test_registry_reload_keeps_the_alias(tmp_path, patched):
    """A second read must stay aliased.

    SGLang's `_CONFIG_REGISTRY` reloads the checkpoint after the first parse;
    an alias applied only to the AutoConfig result was undone there, which is
    why the patch sits at `get_config_dict` instead.
    """
    model = _write_config(tmp_path, QWEN4_MOE_CONFIG)
    first = AutoConfig.from_pretrained(model)
    second = AutoConfig.from_pretrained(model)
    assert first.model_type == second.model_type == "qwen4_exp"
    assert second.architectures == ["Qwen4ExpForConditionalGeneration"]


def test_revision_and_kwargs_pass_through_once(tmp_path, patched):
    """Caller kwargs must reach the original read exactly once.

    An earlier version forwarded `revision` positionally and left it in
    `**kwargs`, which is a TypeError at launch.
    """
    model = _write_config(tmp_path, QWEN4_MOE_CONFIG)
    config = AutoConfig.from_pretrained(model, revision=None)
    assert config.model_type == "qwen4_exp"


def test_patch_is_idempotent(tmp_path, patched):
    """Applying twice must not wrap twice, or the alias runs per nesting level.

    `classmethod` hands out a fresh bound method per attribute access, so the
    identity check has to look at the underlying function.
    """
    before = PretrainedConfig.get_config_dict.__func__
    patch.apply_qwen4_moe_alias_patch()
    assert PretrainedConfig.get_config_dict.__func__ is before
    config = AutoConfig.from_pretrained(_write_config(tmp_path, QWEN4_MOE_CONFIG))
    assert config.model_type == "qwen4_exp"
