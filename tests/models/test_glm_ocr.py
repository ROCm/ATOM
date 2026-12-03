# SPDX-License-Identifier: MIT
"""Unit tests for GLM-OCR's request-level MRoPE positions; no weights.

The golden positions were read off transformers' ``GlmOcrModel.get_rope_index``.
"""

import numpy as np
import pytest

from atom.models.glm_ocr import GlmOcrForConditionalGeneration, glm_ocr_mrope_positions

IMAGE, MERGE = 59280, 2  # the checkpoint's image token and spatial merge size


def positions(tokens, grids):
    got, delta = glm_ocr_mrope_positions(tokens, grids, IMAGE, MERGE)
    assert got.dtype == np.int64 and got.shape == (3, len(tokens))
    return got.tolist(), delta


def image(t, h, w):
    """The image's merged tokens, t * h * w // merge**2 of them."""
    return [IMAGE] * (t * h * w // MERGE**2)


def test_text_only_positions_advance_together():
    assert positions([100, 101, 102], []) == ([[0, 1, 2]] * 3, 0)


def test_one_image():
    tokens = [100] + image(1, 4, 6) + [101, 102]
    assert positions(tokens, [[1, 4, 6]]) == (
        [
            [0, 1, 1, 1, 1, 1, 1, 4, 5],
            [0, 1, 1, 1, 2, 2, 2, 4, 5],
            [0, 1, 2, 3, 1, 2, 3, 4, 5],
        ],
        -3,
    )


def test_two_images():
    tokens = [100] + image(1, 4, 6) + [101] + image(2, 2, 4) + [101, 102]
    assert positions(tokens, [[1, 4, 6], [2, 2, 4]]) == (
        [
            [0, 1, 1, 1, 1, 1, 1, 4, 5, 5, 6, 6, 7, 8],
            [0, 1, 1, 1, 2, 2, 2, 4, 5, 5, 5, 5, 7, 8],
            [0, 1, 2, 3, 1, 2, 3, 4, 5, 6, 5, 6, 7, 8],
        ],
        -5,
    )


def test_temporal_grid():
    tokens = [100] + image(3, 2, 2) + [101, 102]
    assert positions(tokens, [[3, 2, 2]]) == (
        [[0, 1, 2, 3, 2, 3], [0, 1, 1, 1, 2, 3], [0, 1, 1, 1, 2, 3]],
        -2,
    )


def test_wide_then_tall_images():
    tokens = [100] + image(2, 2, 2) + [101] + image(1, 6, 2) + [101, 102]
    assert positions(tokens, [[2, 2, 2], [1, 6, 2]]) == (
        [
            [0, 1, 2, 2, 3, 3, 3, 6, 7],
            [0, 1, 1, 2, 3, 4, 5, 6, 7],
            [0, 1, 1, 2, 3, 3, 3, 6, 7],
        ],
        -1,
    )


def test_image_token_count_must_match_the_grid():
    with pytest.raises(
        ValueError, match="5 image tokens but its grid .* gives 6 merged positions"
    ):
        positions([100] + [IMAGE] * 5 + [101], [[1, 4, 6]])
    with pytest.raises(ValueError, match="More image token runs than image grids"):
        positions([100] + image(1, 2, 2) + [101] + image(1, 2, 2), [[1, 2, 2]])


def test_weight_names_are_qkv_only():
    # Llama's mapping would also rewrite the ViT's separate gate/up projections
    # and the checkpoint's already-fused decoder MLP
    assert GlmOcrForConditionalGeneration.packed_modules_mapping == {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
    }
    assert GlmOcrForConditionalGeneration.hf_to_atom_mapper == {
        "model.visual.": "visual.",
        "lm_head.": "language_model.lm_head.",
        "model.language_model.": "language_model.model.",
    }
