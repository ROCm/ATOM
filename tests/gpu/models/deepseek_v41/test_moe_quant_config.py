# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Model-owned MoE quantization, including engine online overrides."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from aiter import QuantType

from atom.models.deepseek_v41 import dspark, model
from atom.models.deepseek_v41.layers import native_quant_config


@pytest.mark.parametrize(
    "online",
    [
        None,
        {"global_quant_config": "ptpc_fp8"},
        {"layer_quant_config": {"*.ffn.experts*": "ptpc_fp8"}},
        # Names the shared experts too, which stay pinned.
        {"layer_quant_config": {"*experts*": "ptpc_fp8"}},
    ],
)
@pytest.mark.parametrize("entrypoint", ["runtime", "offline", "draft"])
def test_model_owns_and_forwards_expert_quantization(
    monkeypatch, single_rank, unallocated_moe, build_v41, entrypoint, online
):
    hf = unallocated_moe
    owner = dspark if entrypoint.startswith("draft") else model
    build = Mock(wraps=owner.make_v4_quant_config)
    monkeypatch.setattr(owner, "make_v4_quant_config", build)
    instance = build_v41(entrypoint, online)

    build.assert_called_once()
    assert build.call_args.kwargs == {
        "online_quant_config": online,
        "shared_expert_spec": native_quant_config().global_spec,
        "online_routed_experts": True,
    }
    config = instance.moe_quant_config
    assert config.online_quant_config_raw is online
    assert config.online_quant == bool(online)
    draft = entrypoint.startswith("draft")
    blocks = instance.mtp if draft else instance.layers
    assert len(blocks) == (3 if draft else 40)
    assert hf.n_routed_experts == 384  # Draft must not mutate the target config.
    for index, block in enumerate(blocks):
        moe = block.ffn
        assert moe.quant_config is config
        assert moe.prefix == f"{'mtp' if draft else 'layers'}.{index}.ffn"
        assert moe.n_routed_experts == (128 if draft else 384)
        assert moe.n_activated_experts == (3 if draft else 6)
        routed = f"{moe.prefix}.experts"
        # A global online spec keeps the checkpoint FP4 experts; a layer
        # pattern that names them converts them.
        source = config.get_layer_quant_config(routed)
        assert source.quant_type == QuantType.per_1x32
        online_routed = config.get_layer_quant_config(routed, use_online_quant=True)
        if online and "layer_quant_config" in online:
            assert online_routed.quant_type == QuantType.per_Token
        else:
            assert online_routed == source
        # Shared experts keep the native spec on both lookups.
        shared = f"{moe.prefix}.shared_experts.gate_up_proj"
        assert config.get_layer_quant_config(shared).quant_type == QuantType.per_1x32
        online_shared = config.get_layer_quant_config(shared, use_online_quant=True)
        assert online_shared.quant_type == QuantType.per_1x32


@pytest.mark.parametrize("entrypoint", ["runtime", "offline", "draft"])
def test_fp4ptpc_shared_expert_is_per_channel_on_the_backbone_only(
    monkeypatch, single_rank, unallocated_moe, build_v41, entrypoint
):
    """An FP4PTPC backbone's shared expert is per-channel FP8 like its
    attention projections, on both lookups; the draft's stays native."""
    monkeypatch.setattr(unallocated_moe, "fp4ptpc", True)
    online = {
        "global_quant_config": "per_block_fp8",
        "layer_quant_config": {"*.ffn.experts*": "ptpc_fp8"},
    }
    instance = build_v41(entrypoint, online)
    draft = entrypoint.startswith("draft")
    config = instance.moe_quant_config
    for block in instance.mtp if draft else instance.layers:
        shared = f"{block.ffn.prefix}.shared_experts.gate_up_proj"
        source = config.get_layer_quant_config(shared)
        online = config.get_layer_quant_config(shared, use_online_quant=True)
        assert source.quant_type == (
            QuantType.per_1x32 if draft else QuantType.per_Token
        )
        assert online == source


def test_fp4ptpc_refuses_an_unfused_shared_expert(
    monkeypatch, single_rank, unallocated_moe, build_v41
):
    """Whatever leaves an FP4PTPC backbone's shared expert standalone (an
    unconverted or excluded layer, a topology) is refused at build."""
    from atom.models.deepseek_v4 import MoE as V4MoE

    record = V4MoE.__init__

    def unfused(self, *args, **kwargs):
        record(self, *args, **kwargs)
        self._fuse_shared_into_routed = False
        # an unfused layer has its own shared expert
        self.shared_experts = SimpleNamespace(gate_up_proj=None)

    monkeypatch.setattr(V4MoE, "__init__", unfused)
    build_v41("offline")  # The native checkpoint's is its own module.
    monkeypatch.setattr(unallocated_moe, "fp4ptpc", True)
    with pytest.raises(ValueError, match="FP4PTPC needs its routed experts"):
        build_v41("offline")


@pytest.mark.parametrize(
    "online", [None, {"layer_quant_config": {"layers.*.ffn.experts*": "ptpc_fp8"}}]
)
def test_fp4ptpc_refuses_unconverted_draft_experts(
    monkeypatch, single_rank, unallocated_moe, build_v41, online
):
    monkeypatch.setattr(unallocated_moe, "fp4ptpc", True)
    with pytest.raises(ValueError, match="FP4PTPC needs its routed experts"):
        build_v41("draft", online)


def test_shared_loading_follows_any_fused_layer():
    """Online quant can leave a layer unfused; the loader then decides per layer."""
    from torch import nn

    from atom.models.deepseek_v4 import DeepseekV4ForCausalLM

    moe = type("MoE", (nn.Module,), {})
    layers = nn.ModuleList([moe(), moe()])
    layers[0]._fuse_shared_into_routed = False
    layers[1]._fuse_shared_into_routed = True
    probe = DeepseekV4ForCausalLM.disable_fused_shared_loading.fget
    assert probe(Mock(model=layers)) is False
    layers[1]._fuse_shared_into_routed = False
    assert probe(Mock(model=layers)) is True


@pytest.mark.parametrize("entrypoint", ["runtime", "offline", "draft"])
def test_loader_shared_expert_rename_asks_with_the_published_quant_config(
    monkeypatch, single_rank, unallocated_moe, build_v41, entrypoint
):
    """The backbone and the draft publish their MoE quant config as
    `quant_config`, which `_fuse_shared_expert` asks with."""
    from atom.model_loader import loader

    instance = build_v41(entrypoint)
    assert instance.quant_config is instance.moe_quant_config

    class _Stop(Exception):
        pass

    captured, asked = {}, []

    def capture(**kwargs):
        captured.update(kwargs)
        raise _Stop

    monkeypatch.setattr(loader, "load_weights_into_model", capture)
    monkeypatch.setattr(
        loader,
        "is_rocm_aiter_fusion_shared_expert_enabled_for_quant_config",
        lambda quant_config, **_: asked.append(quant_config) or True,
    )
    with pytest.raises(_Stop):
        loader.load_model(instance, "unused", hf_config=None)
    fuse = captured["fuse_shared_expert"]
    assert fuse("layers.0.ffn.shared_experts", "layers.0.ffn.experts")
    assert asked == [instance.moe_quant_config]
