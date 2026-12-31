# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""MAGI-2 weight loading: each rank's share, and what is refused."""

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from atom.diffusion.models.magi2 import weights
from atom.diffusion.models.magi2.arch import Magi2Arch
from atom.diffusion.models.magi2.dit import Magi2DiT, RoutedExperts
from atom.diffusion.models.magi2.weights import (
    AUDIO_STATS_FILE,
    build_dit,
    load_weights,
)

ARCH = Magi2Arch(
    num_layers=2,
    multimodal_layers=(0,),
    hidden_size=32,
    num_streams=2,
    num_heads=4,
    num_kv_heads=2,
    head_dim=8,
    dense_intermediate=16,
    moe_heads=2,
    experts_per_head=4,
    moe_head_dim=8,
    moe_intermediate=16,
    shared_intermediate=16,
)
EXPERTS = "block.layers.1.mlp.moe_mlp.W_down"
NORM = "block.layers.1.attention.q_norm.weight"


@pytest.fixture(autouse=True)
def _no_kernel_layout(monkeypatch):
    monkeypatch.setattr(RoutedExperts, "prepare_weights", lambda self: None)


@pytest.fixture
def state():
    torch.manual_seed(0)
    return {k: torch.randn_like(v) for k, v in Magi2DiT(ARCH).state_dict().items()}


def model(world=1, rank=0):
    return Magi2DiT(ARCH, SimpleNamespace(world_size=world, rank=rank))


def write(path, state):
    save_file(state, path / "model.safetensors")
    # Released in the same directory, and not a DiT weight.
    save_file({"mean": torch.zeros(4)}, path / AUDIO_STATS_FILE)
    return str(path)


def test_each_rank_loads_its_own_experts(tmp_path, state):
    path = write(tmp_path, state)
    whole = model()
    assert load_weights(whole, path) == len(state)
    assert all(torch.equal(v, state[k]) for k, v in whole.state_dict().items())
    for rank in range(2):
        part = model(2, rank)
        load_weights(part, path)
        got = part.state_dict()
        assert torch.equal(got[EXPERTS], state[EXPERTS].chunk(2)[rank])
        assert torch.equal(got[NORM], state[NORM])


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda s: s.pop(NORM), "1 missing"),
        (lambda s: s.update(extra=torch.zeros(1)), "1 unexpected"),
        (lambda s: s.update({NORM: torch.zeros(3)}), "checkpoint shape"),
        (lambda s: s.update({EXPERTS: s[EXPERTS][:4]}), "checkpoint shape"),
        (lambda s: s.update({NORM: s[NORM].half()}), "checkpoint dtype"),
    ],
)
def test_a_checkpoint_that_does_not_match_is_refused(tmp_path, state, change, message):
    change(state)
    with pytest.raises((RuntimeError, ValueError), match=message):
        load_weights(model(), write(tmp_path, state))


def test_a_world_size_that_does_not_divide_the_heads_is_refused():
    with pytest.raises(ValueError, match="num_kv_heads"):
        model(world=4)


@pytest.mark.parametrize(
    "gfx, message", [("gfx950", "use more GPUs"), ("gfx942", "gfx950 only")]
)
def test_unfit_gpus_are_refused_before_anything_is_allocated(
    tmp_path, monkeypatch, gfx, message
):
    monkeypatch.setattr(weights, "_gfx", lambda: gfx)
    monkeypatch.setattr(Magi2Arch, "from_config", lambda config: ARCH)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (1000, 1000))
    (tmp_path / "config.json").write_text(json.dumps({}))
    with pytest.raises(ValueError, match=message):
        build_dit(str(tmp_path), device="cuda")


def test_quantized_experts_are_given_this_ranks_bf16_slice(
    tmp_path, state, monkeypatch
):
    got = {}
    monkeypatch.setattr(
        RoutedExperts,
        "load_quantized",
        lambda self, name, weight: got.update({name: weight.clone()}),
    )
    part = Magi2DiT(ARCH, SimpleNamespace(world_size=2, rank=1), "mxfp8")
    assert load_weights(part, write(tmp_path, state)) == len(state)
    assert got.keys() == {"W_gate_up", "W_down"}
    assert torch.equal(got["W_down"], state[EXPERTS][ARCH.experts_per_head :])
