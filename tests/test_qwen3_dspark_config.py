# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""A Qwen3 DSpark draft may keep its fields under ``dflash_config``."""

from types import SimpleNamespace

from atom.config import (
    _normalize_draft_dspark_config,
    _normalize_specforge_qwen_dspark_config,
)


def _nested_qwen_draft():
    return SimpleNamespace(
        model_type="qwen3",
        architectures=["DSparkDraftModel"],
        block_size=7,
        dflash_config={
            "projector_type": "dspark",
            "target_layer_ids": [2, 5],
            "mask_token_id": 151665,
        },
    )


def test_target_layer_ids_only_under_dflash_config_is_recognized_as_qwen3():
    config = _nested_qwen_draft()

    assert _normalize_specforge_qwen_dspark_config(config)
    assert config.architectures == ["Qwen3DSparkModel"]


def test_nested_dflash_fields_reach_the_canonical_dspark_names():
    config = _nested_qwen_draft()
    _normalize_specforge_qwen_dspark_config(config)

    _normalize_draft_dspark_config(config)

    assert config.dspark_target_layer_ids == [2, 5]
    assert config.dspark_noise_token_id == 151665
