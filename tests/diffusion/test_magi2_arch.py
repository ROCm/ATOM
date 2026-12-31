# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""MAGI-2 sizes come from the checkpoint's config."""

import json
import os
from pathlib import Path

import pytest

from atom.diffusion.models.magi2.arch import Magi2Arch
from atom.diffusion.models.magi2.dit import Magi2DiT

CONFIG = {
    "num_layers": 6,
    "hidden_size": 256,
    "head_dim": 16,
    "num_heads_q": 8,
    "num_heads_kv": 2,
    "video_in_channels": 4,
    "audio_in_channels": 5,
    "text_in_channels": 7,
    "intermediate_size": 512,
    "mm_layers": [0, 5],
    "mhc_config": {"num_stream": 2},
    "moe_config": {
        "num_experts": 32,
        "top_k": 3,
        "route_scale": 1.5,
        "num_heads": 4,
        "moe_layers": [1, 2, 3, 4],
        "expert_intermediate_size": 96,
        "shared_expert_intermediate_size": 48,
        "modality_specific_expert_intermediate_size": 48,
        "split_merge_intermediate_size": 64,
    },
}


def test_sizes_come_from_the_config():
    a = Magi2Arch.from_config(CONFIG)
    assert (a.num_layers, a.multimodal_layers, a.num_streams) == (6, (0, 5), 2)
    assert (a.num_heads, a.num_kv_heads, a.dense_intermediate) == (8, 2, 512)
    assert (a.moe_heads, a.experts_per_head, a.moe_head_dim) == (4, 32, 16)
    assert (a.experts_per_token, a.moe_intermediate, a.route_scale) == (3, 96, 1.5)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"moe_layers": [1, 2, 3]}, "every layer"),
        ({"moe_layers": [0, 1, 2, 3, 4]}, "every layer"),
        ({"modality_specific_expert_intermediate_size": 96}, "same width"),
        ({"split_merge_intermediate_size": 66}, "MoE heads"),
    ],
)
def test_a_layout_the_code_does_not_implement_is_refused(change, message):
    moe = {**CONFIG["moe_config"], **change}
    with pytest.raises(ValueError, match=message):
        Magi2Arch.from_config({**CONFIG, "moe_config": moe})


@pytest.mark.skipif("MAGI2_ROOT" not in os.environ, reason="needs the checkpoint")
def test_defaults_are_the_released_model():
    path = Path(os.environ["MAGI2_ROOT"], "base", "config.json")
    assert Magi2Arch.from_config(json.loads(path.read_text())) == Magi2Arch()


def test_an_attention_backend_without_the_lse_is_refused(monkeypatch):
    monkeypatch.setenv("ATOM_DIFFUSION_ATTN_BACKEND", "sdpa")
    with pytest.raises(ValueError, match="log-sum-exp"):
        Magi2DiT(Magi2Arch.from_config(CONFIG))
