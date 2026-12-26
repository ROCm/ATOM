# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The checkpoint writer's layer hooks on actual offline block-FP8 linears and
MoEs, with AITER's own types and shuffles, without GPUs."""

import os
from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch
from aiter import QuantType, dtypes
from conftest import atom_config_double

from atom.config import QuantizationConfig, use_custom_atom_config
from atom.quant_spec import LayerQuantConfig
from atom.rollout.checkpoint_sync import unsupported_layouts

HIDDEN, INTERMEDIATE, NUM_EXPERTS = 128, 1024, 2


@pytest.fixture(autouse=True)
def aiter_quant_arch(monkeypatch):
    # AITER's quant module probes the driver at import, ignoring ARCH.
    from aiter.ops.triton.utils._triton import arch_info

    monkeypatch.setattr(arch_info, "get_arch", lambda: os.environ["ARCH"])


@pytest.fixture
def make_experts(monkeypatch):
    """Build a FusedMoE through its own constructor, on rank 0 of TP8; it
    stays under its config for the rest of the test."""
    from atom.model_ops import moe

    tp = SimpleNamespace(world_size=8, rank_in_group=0)
    dp = SimpleNamespace(world_size=1, rank_in_group=0)
    monkeypatch.setattr(moe, "get_tp_group", lambda: tp)
    monkeypatch.setattr(moe, "get_dp_group", lambda: dp)
    contexts = ExitStack()

    def make(prefix="layers.0.ffn.experts"):
        # tp, dp, ep sizes; tp, dp, ep ranks; use_ep, local_ep_size
        monkeypatch.setattr(
            moe.FusedMoEParallelConfig,
            "make",
            lambda tp_size, dp_size, cfg: moe.FusedMoEParallelConfig(
                tp_size, dp_size, 1, 0, 0, 0, False, 1
            ),
        )
        spec = LayerQuantConfig(quant_type=QuantType.per_1x128, quant_dtype=dtypes.fp8)
        quant = SimpleNamespace(
            online_quant=False,
            get_layer_quant_config=lambda name, **kwargs: spec,
        )
        config = atom_config_double(torch_dtype=torch.bfloat16, quant_config=quant)
        contexts.enter_context(use_custom_atom_config(config))
        return moe.FusedMoE(
            num_experts=NUM_EXPERTS,
            top_k=1,
            hidden_size=HIDDEN,
            intermediate_size=INTERMEDIATE,
            prefix=prefix,
            quant_config=quant,
        )

    with contexts:
        yield make


def test_tp8_fp8_experts_accept_checkpoint_sync(make_experts):
    """A stale shared-expert field used to crash even an unstaged layer at startup."""
    from atom.model_ops.moe import Fp8MoEMethod

    experts = make_experts()
    assert isinstance(experts.quant_method, Fp8MoEMethod)
    assert experts.shared_expert_staging is None
    assert unsupported_layouts(experts) == []


def _expert_tensors(seed):
    """Every per-expert checkpoint tensor of a 128x128 block-FP8 MoE:
    ``(param, shard_id, expert_id, tensor)``."""
    gen = torch.Generator().manual_seed(seed)
    shapes = {
        "w1": (INTERMEDIATE, HIDDEN),
        "w3": (INTERMEDIATE, HIDDEN),
        "w2": (HIDDEN, INTERMEDIATE),
    }
    tensors = []
    for expert_id in range(NUM_EXPERTS):
        for shard_id, (rows, cols) in shapes.items():
            param = "w2" if shard_id == "w2" else "w13"
            weight = torch.randn(rows, cols, generator=gen).to(torch.float8_e4m3fn)
            scale = torch.rand(rows // 128, cols // 128, generator=gen) + 0.5
            tensors.append((f"{param}_weight", shard_id, expert_id, weight))
            tensors.append((f"{param}_weight_scale", shard_id, expert_id, scale))
    return tensors


def _write_experts(layer, seed):
    for name, shard_id, expert_id, tensor in _expert_tensors(seed):
        param = getattr(layer, name)
        param.weight_loader(param, tensor, name, shard_id, expert_id)


def _post_process(layer):
    """What the loader runs on a module once its weights are in: its own hook,
    then its quant method's (`load_model`)."""
    layer.process_weights_after_loading()
    layer.quant_method.process_weights_after_loading(layer)


def test_synced_experts_match_a_fresh_load_in_place(make_experts):
    """Fp8MoEMethod's finish redoes the load's shuffle, over the storage the
    load left (a captured graph's), once the rewrapped parameters have their
    loaders back."""
    fresh = make_experts(prefix="layers.0.ffn.experts")
    _write_experts(fresh, seed=1)
    row_major = fresh.w13_weight.detach().clone()
    _post_process(fresh)
    # The load did shuffle: a no-op finish would not match it.
    assert not torch.equal(
        fresh.w13_weight.view(torch.uint8), row_major.view(torch.uint8)
    )

    synced = make_experts(prefix="layers.1.ffn.experts")
    _write_experts(synced, seed=0)
    _post_process(synced)
    addresses = {n: p.data_ptr() for n, p in synced.named_parameters()}
    synced.prepare_checkpoint_sync()
    _write_experts(synced, seed=1)
    synced.finish_checkpoint_sync()

    for name, param in synced.named_parameters():
        assert param.data_ptr() == addresses[name], name
        expected = fresh.get_parameter(name)
        assert torch.equal(param.view(torch.uint8), expected.view(torch.uint8)), name


def _block_fp8_linear(prefix):
    from atom.model_ops.linear import ReplicatedLinear

    quant_config = QuantizationConfig()
    quant_config.global_spec = LayerQuantConfig(
        quant_type=QuantType.per_1x128, quant_dtype=dtypes.fp8
    )
    return ReplicatedLinear(256, 256, quant_config=quant_config, prefix=prefix)


def _write_linear(layer, seed):
    gen = torch.Generator().manual_seed(seed)
    weight = torch.randn(256, 256, generator=gen).to(torch.float8_e4m3fn)
    scale = torch.rand(2, 2, generator=gen) + 0.5
    layer.weight.weight_loader(layer.weight, weight)
    layer.weight_scale.weight_loader(layer.weight_scale, scale)


def test_a_synced_block_fp8_linear_matches_a_fresh_load_in_place(monkeypatch):
    """LinearBase's finish takes the load's shuffle decision again and
    shuffles the row-major bytes a sync wrote, where the load put them."""
    from atom.model_ops import linear

    group = SimpleNamespace(world_size=1, rank_in_group=0)
    monkeypatch.setattr(linear, "get_tp_group", lambda: group)
    monkeypatch.setenv("ATOM_FP8_BLOCKSCALE_WEIGHT_PRESHUFFLE", "1")
    fresh = _block_fp8_linear("fresh")
    _write_linear(fresh, seed=1)
    fresh.process_weights_after_loading()

    synced = _block_fp8_linear("synced")
    _write_linear(synced, seed=0)
    synced.process_weights_after_loading()
    assert unsupported_layouts(synced) == []
    address = synced.weight.data_ptr()
    _write_linear(synced, seed=1)
    synced.finish_checkpoint_sync()

    assert synced.weight.data_ptr() == address
    for name in ("weight", "weight_scale"):
        actual, expected = getattr(synced, name), getattr(fresh, name)
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)), name
    # The fresh load did shuffle: a no-op finish would not have matched it.
    row_major = _block_fp8_linear("row_major")
    _write_linear(row_major, seed=1)
    assert not torch.equal(
        row_major.weight.view(torch.uint8), fresh.weight.view(torch.uint8)
    )
