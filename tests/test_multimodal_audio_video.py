# SPDX-License-Identifier: MIT
"""Media cache seeds with audio and video, and the registry entries of the
native GLM-OCR and WeMM models."""

import numpy as np
import pytest
import torch

from atom.model_engine.multimodal_runtime import multimodal_cache_seed


def image_payload():
    return {
        "pixel_values": torch.zeros(2, 4),
        "image_grid_thw": np.array([[1, 2, 2]]),
        "embedding_spans": [(3, 1)],
    }


def test_cache_seed_is_stable_and_covers_layout():
    assert multimodal_cache_seed(image_payload()) == multimodal_cache_seed(
        image_payload()
    )
    assert multimodal_cache_seed(image_payload()) != multimodal_cache_seed(
        {**image_payload(), "image_grid_thw": np.array([[1, 1, 4]])}
    )


@pytest.mark.parametrize(
    "field, value",
    [
        ("video_grid_thw", np.array([[1, 2, 2]])),
        ("vision_grid_thw", np.array([[1, 2, 2]])),
        ("audio_feature", torch.zeros(1, 128, 3000)),
        ("audio_embedding_spans", [(10, 300)]),
    ],
)
def test_cache_seed_changes_with_audio_and_video(field, value):
    # two requests with the same text and image but different audio or video
    # must not share a prefix-cache entry
    assert multimodal_cache_seed(image_payload()) != multimodal_cache_seed(
        {**image_payload(), field: value}
    )


def test_cache_seed_follows_audio_values():
    loud = {**image_payload(), "audio_feature": torch.full((1, 128, 3000), 0.5)}
    quiet = {**image_payload(), "audio_feature": torch.zeros(1, 128, 3000)}
    assert multimodal_cache_seed(loud) != multimodal_cache_seed(quiet)


def test_registries_know_both_models():
    from atom.config import _MULTIMODAL_MODEL_TYPES
    from atom.models.registry import support_model_arch_dict
    from atom.multimodal.registry import (
        _MULTIMODAL_ARCH_TO_INPUT_BUILDER,
        _MULTIMODAL_ARCH_TO_MODEL,
        _MULTIMODAL_ARCH_TO_PROCESSOR,
    )

    for name in ("GlmOcrForConditionalGeneration", "WeMMVideoForConditionalGeneration"):
        assert name in support_model_arch_dict
        assert name in _MULTIMODAL_ARCH_TO_MODEL
        assert name in _MULTIMODAL_ARCH_TO_INPUT_BUILDER
        assert _MULTIMODAL_ARCH_TO_MODEL[name].startswith("atom.models.")
    assert (
        _MULTIMODAL_ARCH_TO_INPUT_BUILDER["GlmOcrForConditionalGeneration"]
        == "atom.models.glm_ocr.build_glm_ocr_inputs"
    )
    assert (
        _MULTIMODAL_ARCH_TO_INPUT_BUILDER["WeMMVideoForConditionalGeneration"]
        == "atom.models.wemm_video.build_wemm_inputs"
    )
    assert (
        _MULTIMODAL_ARCH_TO_PROCESSOR["WeMMVideoForConditionalGeneration"]
        == "atom.models.wemm_video.WeMMProcessor"
    )
    assert "GlmOcrForConditionalGeneration" not in _MULTIMODAL_ARCH_TO_PROCESSOR
    assert (
        _MULTIMODAL_MODEL_TYPES["glm_ocr"]
        == _MULTIMODAL_MODEL_TYPES["qwen3_5"]
        == "text_config"
    )
