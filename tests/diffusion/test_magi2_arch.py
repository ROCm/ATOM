# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""MAGI-2 sizes come from the checkpoint's config."""

from types import SimpleNamespace

import pytest
import torch

from atom.diffusion.models.magi2.arch import Magi2Arch
from atom.diffusion.models.magi2.dit import Magi2DiT, RoutedExperts
from atom.diffusion.models.magi2.layout import time_features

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


def test_an_attention_backend_without_the_lse_is_refused(monkeypatch):
    monkeypatch.setenv("ATOM_DIFFUSION_ATTN_BACKEND", "sdpa")
    with pytest.raises(ValueError, match="log-sum-exp"):
        Magi2DiT(Magi2Arch.from_config(CONFIG))


def test_experts_are_prepared_exactly_once():
    experts = RoutedExperts(Magi2Arch.from_config(CONFIG), heads=1)
    with pytest.raises(RuntimeError, match="prepare_weights"):
        experts(torch.zeros(1, 1, 16))
    experts.W_gate_up.is_shuffled = True
    with pytest.raises(RuntimeError, match="already"):
        experts.prepare_weights()


@pytest.mark.parametrize("world", [1, 2])
@torch.no_grad()
def test_each_row_is_embedded_with_its_own_modality_and_time(world):
    arch, times = Magi2Arch.from_config(CONFIG), (1.0, 0.5, 0.0)
    torch.manual_seed(0)
    rows = torch.randn(4, 4), torch.randn(3, 5), torch.randn(4, 7)
    shards = []
    for rank in range(world):
        dit = Magi2DiT(arch, SimpleNamespace(world_size=world, rank=rank))
        pre = dit.pre_adapter
        embedders = pre.video_embedder, pre.audio_embedder, pre.text_embedder
        want = []
        for i, (source, t, embed) in enumerate(zip(rows, times, embedders)):
            for p in embed.parameters():
                p.normal_(generator=torch.Generator().manual_seed(i))
            part = embed(source)
            part[:, : arch.time_dim] = time_features(t, dim=arch.time_dim, device="cpu")
            want.append(part)
        layout = dit.layout((1, 2, 2), audio=3, text=4)
        shards.append(dit._embed(rows, times, layout))
    got, want = torch.cat(shards), torch.cat(want).bfloat16()
    assert torch.equal(got[: len(want)], want)
    assert not got[len(want) :].any()


def test_rows_that_do_not_match_the_layout_are_refused():
    dit = Magi2DiT(Magi2Arch.from_config(CONFIG))
    layout = dit.layout((1, 2, 2), audio=3, text=5)
    rows = torch.zeros(4, 4), torch.zeros(3, 5), torch.zeros(4, 7)
    with pytest.raises(ValueError, match="layout"):
        dit(*rows, video_t=1.0, audio_t=1.0, layout=layout, rope=None)
