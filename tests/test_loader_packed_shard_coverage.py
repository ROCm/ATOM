# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The loader's coverage check sees a packed parameter's missing shard.

A packed parameter (`packed_modules_mapping`: ``q_proj`` / ``k_proj`` /
``v_proj`` into ``qkv_proj``) counted as loaded once any shard was, so a
checkpoint without one layer's ``k_proj`` loaded without a word (#4861).
`unloaded_param_names` now names such a parameter with its missing shards;
the loader only warns about it. A tensor that writes the parameter whole, a
module with no slot for a shard, a module that declares no shard ids (not a
`PackedModule`), a scale shipped only for the quantized
shards, and routed MoE experts (which an expert-parallel rank loads only some
of) are never reported.

Synthetic models only: `loading_core` and `weight_dispatch` import no AITER.
"""

from __future__ import annotations

from typing import ClassVar

import pytest
import torch
from torch import nn

from atom.model_loader import loading_core
from atom.model_loader.loading_core import (
    load_weights_into_model,
    unloaded_param_names,
)
from atom.model_loader.weight_dispatch import LoadedWeightsRecord, PackedModule

HIDDEN_SIZE = 2


class _PackedLinear(nn.Module, PackedModule):
    """A packed linear: its weight's loader takes one of `shard_ids`, or none
    for the whole parameter (as `MergedColumnParallelLinear.weight_loader`),
    and it declares them as `QKVParallelLinear` and the merged linears do."""

    def __init__(self, shard_ids):
        super().__init__()
        self._shard_ids = frozenset(shard_ids)
        self.weight = nn.Parameter(torch.zeros(len(shard_ids), HIDDEN_SIZE))
        self.weight.weight_loader = lambda param, tensor, shard_id=None: None

    @property
    def shard_ids(self) -> frozenset:
        return self._shard_ids


def _packed_parameter(owner: nn.Module, name: str, shard_ids) -> None:
    setattr(owner, name, _PackedLinear(shard_ids))


def _dense_parameter(owner: nn.Module, name: str) -> None:
    module = nn.Module()
    setattr(owner, name, module)
    module.weight = nn.Parameter(torch.zeros(1, HIDDEN_SIZE))


class _QKVModel(nn.Module):
    """Two layers of ``qkv_proj`` + ``gate_up_proj``, packed from shards."""

    packed_modules_mapping: ClassVar[dict] = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }

    def __init__(self, num_layers: int = 2):
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            layer = nn.Module()
            layer.self_attn = nn.Module()
            layer.mlp = nn.Module()
            _packed_parameter(layer.self_attn, "qkv_proj", ("q", "k", "v"))
            _dense_parameter(layer.self_attn, "o_proj")
            _packed_parameter(layer.mlp, "gate_up_proj", (0, 1))
            self.layers.append(layer)


def _qkv_checkpoint(num_layers: int = 2) -> list[tuple[str, torch.Tensor]]:
    checkpoint = []
    for index in range(num_layers):
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            checkpoint.append(
                (f"layers.{index}.self_attn.{name}.weight", torch.ones(1, 2))
            )
        for name in ("gate_proj", "up_proj"):
            checkpoint.append((f"layers.{index}.mlp.{name}.weight", torch.ones(1, 2)))
    return checkpoint


def _load(model, checkpoint, monkeypatch, hf_config=None, **kwargs):
    """`load_weights_into_model` on `checkpoint`; what it loaded, and the
    coverage warning it logged (its arguments), or None."""
    monkeypatch.setenv("ATOM_LOADER_NUM_THREADS", "1")
    warnings = []
    monkeypatch.setattr(
        loading_core.logger,
        "warning",
        lambda message, *args: warnings.append((message, args)),
    )

    def weights_iterator(_path, _disable_mmap, wants=None):
        for name, tensor in checkpoint:
            if wants is None or wants(name):
                yield name, tensor

    loaded = load_weights_into_model(
        model=model,
        model_name_or_path="<synthetic>",
        hf_config=hf_config or _HFConfig(len(getattr(model, "layers", ()))),
        default_weight_loader=lambda param, weight: param.data.copy_(weight),
        fuse_shared_expert=lambda *_: False,
        is_rank0=lambda: True,
        weights_iterator=weights_iterator,
        **kwargs,
    )
    coverage = [
        args
        for message, args in warnings
        if message.startswith("load_model: %d/%d model parameters")
    ]
    return loaded, (coverage[0] if coverage else None)


class _HFConfig:
    def __init__(self, num_hidden_layers: int, n_routed_experts: int = 0):
        self.num_hidden_layers = num_hidden_layers
        self.n_routed_experts = n_routed_experts


def _param_names(model) -> list[str]:
    return [name for name, _ in model.named_parameters()]


def test_every_shard_loaded_is_not_reported(monkeypatch):
    model = _QKVModel()

    loaded, coverage = _load(model, _qkv_checkpoint(), monkeypatch)

    assert loaded.missing_shards == {}
    assert unloaded_param_names(_param_names(model), loaded) == []
    assert coverage is None


def test_a_missing_shard_is_named_and_only_warned_about(monkeypatch):
    model = _QKVModel()
    dropped = {"layers.1.self_attn.k_proj.weight", "layers.0.mlp.up_proj.weight"}
    checkpoint = [(n, t) for n, t in _qkv_checkpoint() if n not in dropped]

    loaded, coverage = _load(model, checkpoint, monkeypatch)

    # The packed parameters are still written, as before.
    assert loaded == set(_param_names(model))
    expected = [
        "layers.0.mlp.gate_up_proj.weight (shard 1 missing)",
        "layers.1.self_attn.qkv_proj.weight (shard k missing)",
    ]
    assert unloaded_param_names(_param_names(model), loaded) == expected
    assert coverage[-1] == expected


def test_several_missing_shards_are_named_together(monkeypatch):
    model = _QKVModel(num_layers=1)
    checkpoint = [
        (name, tensor)
        for name, tensor in _qkv_checkpoint(num_layers=1)
        if not name.endswith(("k_proj.weight", "v_proj.weight"))
    ]

    loaded, _coverage = _load(model, checkpoint, monkeypatch)

    assert unloaded_param_names(_param_names(model), loaded) == [
        "layers.0.self_attn.qkv_proj.weight (shards k, v missing)"
    ]


class _DottedQKVModel(_QKVModel):
    """Dotted rules (MiniMax-M3's): a fused ``.qkv_proj`` tensor matches none
    of them and loads through the generic path."""

    packed_modules_mapping: ClassVar[dict] = {
        ".q_proj": (".qkv_proj", "q"),
        ".k_proj": (".qkv_proj", "k"),
        ".v_proj": (".qkv_proj", "v"),
        ".gate_proj": (".gate_up_proj", 0),
        ".up_proj": (".gate_up_proj", 1),
    }


class _WholeRuleQKVModel(_QKVModel):
    """A rule with no shard id (Qwen3.5's ``in_proj_qkvzba``): the
    checkpoint's tensor is already fused."""

    packed_modules_mapping: ClassVar[dict] = {
        "wqkv": ("qkv_proj", None),
        **_QKVModel.packed_modules_mapping,
    }


@pytest.mark.parametrize(
    "model_class, fused_name",
    [(_DottedQKVModel, "qkv_proj"), (_WholeRuleQKVModel, "wqkv")],
)
def test_a_tensor_fused_whole_counts_as_every_shard(
    monkeypatch, model_class, fused_name
):
    model = model_class()
    checkpoint = [
        (name, tensor)
        for name, tensor in _qkv_checkpoint()
        if not name.endswith(("q_proj.weight", "k_proj.weight", "v_proj.weight"))
    ]
    checkpoint += [
        (f"layers.{index}.self_attn.{fused_name}.weight", torch.ones(3, 2))
        for index in range(2)
    ]
    # Whole, then a shard of the same parameter: still whole.
    checkpoint.append(("layers.0.self_attn.q_proj.weight", torch.ones(1, 2)))

    loaded, coverage = _load(model, checkpoint, monkeypatch)

    assert loaded == set(_param_names(model))
    assert loaded.missing_shards == {}
    assert coverage is None


class _IndexerLayersModel(nn.Module):
    """MiniMax-M3's layout: the rules route index_q / index_k into every
    ``qkv_proj``, but only the indexer layers' have a slot for them."""

    packed_modules_mapping: ClassVar[dict] = {
        ".index_q_proj": (".qkv_proj", "index_q"),
        ".index_k_proj": (".qkv_proj", "index_k"),
        ".q_proj": (".qkv_proj", "q"),
        ".k_proj": (".qkv_proj", "k"),
        ".v_proj": (".qkv_proj", "v"),
    }

    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList()
        for shard_ids in (
            ("q", "k", "v"),
            ("q", "k", "v", "index_q", "index_k"),
        ):
            layer = nn.Module()
            layer.self_attn = nn.Module()
            _packed_parameter(layer.self_attn, "qkv_proj", shard_ids)
            self.layers.append(layer)


def _indexer_checkpoint():
    names = [f"layers.0.self_attn.{s}_proj.weight" for s in ("q", "k", "v")]
    names += [
        f"layers.1.self_attn.{s}_proj.weight"
        for s in ("q", "k", "v", "index_q", "index_k")
    ]
    return [(name, torch.ones(1, 2)) for name in names]


def test_a_shard_the_module_has_no_slot_for_is_not_expected(monkeypatch):
    model = _IndexerLayersModel()

    loaded, coverage = _load(model, _indexer_checkpoint(), monkeypatch)

    assert loaded.missing_shards == {}
    assert coverage is None


def test_a_missing_shard_the_module_has_a_slot_for_is_named(monkeypatch):
    model = _IndexerLayersModel()
    checkpoint = [
        (name, tensor)
        for name, tensor in _indexer_checkpoint()
        if name != "layers.1.self_attn.index_k_proj.weight"
    ]

    loaded, _coverage = _load(model, checkpoint, monkeypatch)

    assert unloaded_param_names(_param_names(model), loaded) == [
        "layers.1.self_attn.qkv_proj.weight (shard index_k missing)"
    ]


class _UndeclaredQKVModel(_QKVModel):
    """A ``qkv_proj`` written shard by shard whose module declares no shard
    ids (not a `PackedModule`)."""

    def __init__(self):
        super().__init__(num_layers=1)
        _dense_parameter(self.layers[0].self_attn, "qkv_proj")
        weight = self.layers[0].self_attn.qkv_proj.weight
        weight.weight_loader = lambda param, tensor, shard_id=None: None


def test_a_module_declaring_no_shard_ids_is_not_tracked(monkeypatch):
    model = _UndeclaredQKVModel()
    checkpoint = [
        (name, tensor)
        for name, tensor in _qkv_checkpoint(num_layers=1)
        if name != "layers.0.self_attn.k_proj.weight"
    ]

    loaded, coverage = _load(model, checkpoint, monkeypatch)

    assert loaded == set(_param_names(model))
    assert loaded.missing_shards == {}
    assert coverage is None


class _SharedExpertGateModel(nn.Module):
    """Qwen3.5's router rules: ``shared_expert_gate`` packs into ``gate``, a
    name ``gate_up_proj`` contains too; no rule routes a checkpoint tensor
    from ``shared_expert_gate`` into ``gate_up_proj``. The router's shard ids
    are named here, and ``gate_up_proj`` declares ``shared`` too, so that one
    wrongly expected would show."""

    packed_modules_mapping: ClassVar[dict] = {
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
        ".gate.": (".gate.", "routed"),
        "shared_expert_gate": ("gate", "shared"),
    }

    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Module()])
        self.layers[0].mlp = nn.Module()
        _packed_parameter(self.layers[0].mlp, "gate", ("routed", "shared"))
        _packed_parameter(self.layers[0].mlp, "gate_up_proj", (0, 1, "shared"))


def test_a_rule_routing_into_another_parameter_is_not_expected(monkeypatch):
    model = _SharedExpertGateModel()
    checkpoint = [
        (f"layers.0.mlp.{name}.weight", torch.ones(1, 2))
        for name in ("gate", "shared_expert_gate", "gate_proj", "up_proj")
    ]

    loaded, coverage = _load(model, checkpoint, monkeypatch)

    assert loaded == set(_param_names(model))
    assert loaded.missing_shards == {}
    assert coverage is None

    without_shared = [(n, t) for n, t in checkpoint if "shared" not in n]
    loaded, _coverage = _load(_SharedExpertGateModel(), without_shared, monkeypatch)

    assert unloaded_param_names(_param_names(model), loaded) == [
        "layers.0.mlp.gate.weight (shard shared missing)"
    ]


class _PartlyQuantizedModel(nn.Module):
    """DeepSeek-V3.2's ``indexer.wk_weights_proj``: an FP8 ``wk`` ships a
    scale, the BF16 ``weights_proj`` beside it none."""

    packed_modules_mapping: ClassVar[dict] = {
        "indexer.wk": ("indexer.wk_weights_proj", 0),
        "indexer.weights_proj": ("indexer.wk_weights_proj", 1),
    }

    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Module()])
        self.layers[0].indexer = nn.Module()
        _packed_parameter(self.layers[0].indexer, "wk_weights_proj", (0, 1))
        linear = self.layers[0].indexer.wk_weights_proj
        linear.weight_scale = nn.Parameter(torch.zeros(1, HIDDEN_SIZE))
        linear.weight_scale.weight_loader = lambda param, tensor, shard_id=None: None


def test_a_scale_shipped_for_some_shards_only_is_not_reported(monkeypatch):
    model = _PartlyQuantizedModel()
    checkpoint = [
        (f"layers.0.indexer.{name}", torch.ones(1, 2))
        for name in ("wk.weight", "wk.weight_scale", "weights_proj.weight")
    ]

    loaded, coverage = _load(model, checkpoint, monkeypatch)

    assert loaded == set(_param_names(model))
    assert loaded.missing_shards == {}
    assert coverage is None


def test_a_missing_weight_shard_beside_a_scale_is_named(monkeypatch):
    model = _PartlyQuantizedModel()
    checkpoint = [
        (f"layers.0.indexer.{name}", torch.ones(1, 2))
        for name in ("wk.weight", "wk.weight_scale")
    ]

    loaded, _coverage = _load(model, checkpoint, monkeypatch)

    assert unloaded_param_names(_param_names(model), loaded) == [
        "layers.0.indexer.wk_weights_proj.weight (shard 1 missing)"
    ]


NUM_ROUTED_EXPERTS = 4


class _Experts(nn.Module):
    """A fused-MoE stand-in: per-expert, per-shard (w1 / w2 / w3) writes
    into stacked parameters; an expert-parallel rank holds only some
    experts and drops the others' tensors."""

    def __init__(self, local_experts):
        super().__init__()
        self.local_experts = list(local_experts)
        num_local_experts = len(self.local_experts)
        self.w13_weight = nn.Parameter(torch.zeros(num_local_experts, 2, HIDDEN_SIZE))
        self.w2_weight = nn.Parameter(torch.zeros(num_local_experts, 1, HIDDEN_SIZE))
        self.w13_weight.weight_loader = self.weight_loader
        self.w2_weight.weight_loader = self.weight_loader

    def weight_loader(self, param, tensor, weight_name, shard_id, expert_id):
        if expert_id in self.local_experts:
            row = {"w1": 0, "w3": 1, "w2": 0}[shard_id]
            param.data[self.local_experts.index(expert_id), row].copy_(tensor[0])


class _MoEModel(nn.Module):
    """A MoE layer whose packed rules also match its routed experts' tensor
    names (``experts.0.gate_proj``); its shared expert is a dense, packed
    ``gate_up_proj``."""

    packed_modules_mapping: ClassVar[dict] = {
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }

    def __init__(self, local_experts):
        super().__init__()
        self.layers = nn.ModuleList()
        layer = nn.Module()
        layer.mlp = nn.Module()
        layer.mlp.experts = _Experts(local_experts)
        layer.mlp.shared_experts = nn.Module()
        _packed_parameter(layer.mlp.shared_experts, "gate_up_proj", (0, 1))
        self.layers.append(layer)

    def get_expert_mapping(self):
        return [
            (
                "experts.w13_" if weight in ("gate_proj", "up_proj") else "experts.w2_",
                f"experts.{expert_id}.{weight}.",
                expert_id,
                shard_id,
            )
            for expert_id in range(NUM_ROUTED_EXPERTS)
            for shard_id, weight in (
                ("w1", "gate_proj"),
                ("w2", "down_proj"),
                ("w3", "up_proj"),
            )
        ]


def _moe_checkpoint(experts=range(NUM_ROUTED_EXPERTS)):
    checkpoint = [
        (f"layers.0.mlp.experts.{expert_id}.{weight}.weight", torch.ones(1, 2))
        for expert_id in experts
        for weight in ("gate_proj", "up_proj", "down_proj")
    ]
    checkpoint += [
        (f"layers.0.mlp.shared_experts.{weight}.weight", torch.ones(1, 2))
        for weight in ("gate_proj", "up_proj")
    ]
    return checkpoint


@pytest.mark.parametrize("local_experts", [range(4), (0, 1), (2, 3)])
def test_moe_experts_are_never_tracked_by_shard(monkeypatch, local_experts):
    """Every expert-parallel rank of a complete checkpoint: nothing new."""
    model = _MoEModel(local_experts)

    loaded, coverage = _load(
        model,
        _moe_checkpoint(),
        monkeypatch,
        hf_config=_HFConfig(1, NUM_ROUTED_EXPERTS),
    )

    assert loaded == set(_param_names(model))
    assert loaded.missing_shards == {}
    assert coverage is None


def test_moe_shared_expert_missing_a_shard_is_named(monkeypatch):
    model = _MoEModel(range(NUM_ROUTED_EXPERTS))
    checkpoint = [
        (name, tensor)
        for name, tensor in _moe_checkpoint()
        if name != "layers.0.mlp.shared_experts.up_proj.weight"
    ]

    loaded, _coverage = _load(
        model, checkpoint, monkeypatch, hf_config=_HFConfig(1, NUM_ROUTED_EXPERTS)
    )

    assert unloaded_param_names(_param_names(model), loaded) == [
        "layers.0.mlp.shared_experts.gate_up_proj.weight (shard 1 missing)"
    ]


def test_a_prefixed_load_reports_names_without_the_prefix(monkeypatch):
    model = _QKVModel(num_layers=1)
    checkpoint = [
        (name, tensor)
        for name, tensor in _qkv_checkpoint(num_layers=1)
        if name != "layers.0.self_attn.v_proj.weight"
    ]

    loaded, coverage = _load(model, checkpoint, monkeypatch, prefix="draft.")

    assert loaded.missing_shards == {"draft.layers.0.self_attn.qkv_proj.weight": {"v"}}
    assert coverage[-1] == ["layers.0.self_attn.qkv_proj.weight (shard v missing)"]


def test_a_record_with_no_missing_shards_names_the_unwritten_parameters():
    loaded = LoadedWeightsRecord({"a.weight"})

    assert unloaded_param_names(["a.weight", "b.weight"], loaded) == ["b.weight"]
