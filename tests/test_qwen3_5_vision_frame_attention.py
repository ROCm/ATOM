# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Images and video frames that share a vision forward must not mix."""

from types import SimpleNamespace

import pytest
import torch

from atom.models.qwen3_5_vl import Qwen3VisionTransformer

PATCH_DIM = 3 * 2 * 4 * 4


@pytest.fixture
def visual():
    torch.manual_seed(0)
    config = SimpleNamespace(
        hidden_size=32,
        num_heads=2,
        num_position_embeddings=16,
        patch_size=4,
        spatial_merge_size=2,
        temporal_patch_size=2,
        in_channels=3,
        intermediate_size=64,
        out_hidden_size=16,
        depth=2,
    )
    return Qwen3VisionTransformer(config).eval()


@pytest.mark.parametrize(
    "grid_thw, alone",
    [
        ([[1, 4, 4], [1, 2, 6]], [[1, 4, 4], [1, 2, 6]]),
        ([[2, 4, 4]], [[1, 4, 4], [1, 4, 4]]),
    ],
    ids=["two_images", "two_frames"],
)
@torch.inference_mode()
def test_encoding_together_matches_encoding_alone(visual, grid_thw, alone):
    patches = torch.randn(sum(t * h * w for t, h, w in grid_thw), PATCH_DIM)
    together = visual(patches, torch.tensor(grid_thw))
    pieces = patches.split([t * h * w for t, h, w in alone])
    expected = torch.cat(
        [visual(p, torch.tensor([grid])) for p, grid in zip(pieces, alone)]
    )
    torch.testing.assert_close(together, expected)
