# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Checkpoint sync must be bitwise equivalent to a fresh, post-processed load."""

from types import SimpleNamespace
from typing import ClassVar

import pytest
import safetensors.torch
import torch
from aiter_stub import atom_under_stubs
from torch import nn

from atom.model_loader.loading_core import load_weights_into_model
from atom.model_loader.weight_iterator import safetensors_weights_iterator, tensor_table
from atom.rollout.checkpoint_sync import CheckpointFormatSync, unsupported_layouts

FP8 = torch.float8_e4m3fn
HF = SimpleNamespace(num_hidden_layers=1, n_routed_experts=2)


def _copy(param, tensor):
    param.data.copy_(tensor)


def _pack(tensor):
    return (tensor * 16).round().int()


def _shuffle(tensor):
    return tensor.view(torch.uint8).roll(1, -1).view(tensor.dtype)


class Toy(nn.Module):
    hf_to_atom_mapper: ClassVar = {"layers.0.": "block."}
    weights_mapping: ClassVar = {".scale": ".weight_scale"}
    packed_modules_mapping: ClassVar = {"q_proj": ("qk", 0), "k_proj": ("qk", 1)}

    def __init__(self):
        super().__init__()
        self.events = []
        self.block = block = nn.Module()
        block.fn = nn.Parameter(torch.zeros(4), requires_grad=False)
        block.sync_weight = self._sync_fn
        block.finish_weight_sync = lambda: self.events.append("parent")
        block.qk = qk = nn.Module()
        qk.weight = nn.Parameter(torch.zeros(8, 4, dtype=FP8), requires_grad=False)
        qk.weight_scale = nn.Parameter(torch.zeros(2, 1), requires_grad=False)
        for param in qk.parameters():
            param.weight_loader = lambda p, t, i: p.data.chunk(2)[i].copy_(t)
        qk.finish_weight_sync = lambda: self._finish(qk.weight, "linear")
        block.experts = experts = nn.Module()
        experts.w13_weight = nn.Parameter(
            torch.zeros(2, 8, 4, dtype=FP8), requires_grad=False
        )
        experts.prepare_weight_sync = self._prepare
        experts.finish_weight_sync = lambda: self._finish(experts.w13_weight, "experts")
        self._prepare()

    def get_expert_mapping(self):
        return [
            ("experts.w13_", f"experts.{e}.w{i}.", e, i)
            for e in range(2)
            for i in range(2)
        ]

    def _prepare(self):
        self.block.experts.w13_weight.weight_loader = (
            lambda p, t, name, i, e: p.data[e].chunk(2)[i].copy_(t)
        )

    def _sync_fn(self, name, tensor, shard):
        if name != "fn":
            return False
        self.events.append("pack")
        _copy(self.block.fn, _pack(tensor))
        return True

    def _finish(self, param, label):
        self.events.append(label)
        _copy(param, _shuffle(param.data))


def _load(path, seed):
    gen = torch.Generator().manual_seed(seed)
    tensors = {
        "layers.0.fn": torch.randn(4, generator=gen),
        "mtp.0.weight": torch.ones(1),
    }
    for name in ("q_proj", "k_proj"):
        tensors[f"layers.0.{name}.scale"] = torch.rand(1, 1, generator=gen)
    for name in ["q_proj", "k_proj"] + [
        f"experts.{e}.w{i}" for e in range(2) for i in range(2)
    ]:
        tensors[f"layers.0.{name}.weight"] = torch.randn(4, 4, generator=gen).to(FP8)
    path.mkdir()
    safetensors.torch.save_file(tensors, path / "model.safetensors")
    model = Toy()
    load_weights_into_model(
        model,
        str(path),
        HF,
        default_weight_loader=_copy,
        fuse_shared_expert=lambda *_: False,
        is_rank0=lambda: True,
        weights_iterator=safetensors_weights_iterator,
    )
    b = model.block
    b.fn.data = _pack(b.fn.data)
    b.qk.weight.data = _shuffle(b.qk.weight.data)
    # As in block FP8 MoE, a new Parameter loses the original loader.
    b.experts.w13_weight = nn.Parameter(
        _shuffle(b.experts.w13_weight.data), requires_grad=False
    )
    return model, tensors


def _sync(model, table):
    owners = {}
    for name, param in model.named_parameters():
        parent, _, leaf = name.rpartition(".")
        owners[name] = (model.get_submodule(parent), leaf, param)
    return CheckpointFormatSync(
        model,
        HF,
        table,
        default_weight_loader=_copy,
        fuse_shared_expert=lambda *_: False,
        fence=lambda p: model.events.append("fence"),
        param_to_module=owners,
    )


@pytest.mark.parametrize("seed, reverse", [(0, False), (1, False), (1, True)])
def test_sync_matches_fresh_load(tmp_path, monkeypatch, seed, reverse):
    monkeypatch.setenv("ATOM_LOADER_NUM_THREADS", "1")
    model, _ = _load(tmp_path / "a", 0)
    expected, tensors = _load(tmp_path / "b", seed)
    assert not unsupported_layouts(model)
    sync = _sync(model, tensor_table(str(tmp_path / "a")))
    for name in sorted(tensors, reverse=reverse):
        if not name.startswith("mtp"):
            sync.apply(name, tensors[name])
    assert model.events.count("fence") == len(tensors) - 1
    assert model.events[model.events.index("pack") - 1] == "fence"
    before_finish = len(model.events)
    assert sync.finish() == 3
    assert model.events[before_finish:] == ["fence", "experts", "linear", "parent"]
    for name, p in model.named_parameters():
        assert torch.equal(
            p.view(torch.uint8), expected.get_parameter(name).view(torch.uint8)
        ), name


@pytest.mark.parametrize("send", [False, True])
@pytest.mark.parametrize(
    "key",
    [
        "unused.output_scale",
        "q_proj.output_scale",
        "kv_scale",
        "inv_freq",
        "alias.output_scale",
    ],
)
def test_missing_metadata_is_optional(key, send):
    name = "layers.0." + key
    model = Toy()
    model.weights_mapping = {"alias.output_scale": "alias.unused_scale"}
    sync = _sync(model, {name: ("F32", (1,))})
    if send:
        sync.apply(name, torch.ones(1))
    assert sync.finish() == 0


def test_real_scale_and_unknown_names_are_not_optional():
    model = Toy()
    model.output_scale = nn.Parameter(torch.zeros(1))
    sync = _sync(model, {"output_scale": ("F32", (1,))})
    with pytest.raises(RuntimeError, match="output_scale"):
        sync.finish()
    sync.apply("output_scale", torch.ones(1))
    assert sync.finish() == 0 and model.output_scale.item() == 1
    with pytest.raises(KeyError, match="no parameter"):
        _sync(model, {"typo": ("F32", (1,))}).apply("typo", torch.ones(1))


@pytest.mark.parametrize("shard", ["q_proj", "experts.0.w0"])
def test_output_scale_renamed_to_a_real_shard_scale_is_required(shard):
    model = Toy()
    model.weights_mapping = {".output_scale": ".weight_scale"}
    experts = model.block.experts
    experts.w13_weight_scale = nn.Parameter(torch.zeros(2, 2, 1))
    key = f"layers.0.{shard}.output_scale"
    sync = _sync(model, {key: ("F32", (1, 1))})
    experts.w13_weight_scale.weight_loader = experts.w13_weight.weight_loader
    with pytest.raises(RuntimeError, match="output_scale"):
        sync.finish()
    sync.apply(key, torch.ones(1, 1))
    scale = (
        model.block.qk.weight_scale if shard == "q_proj" else experts.w13_weight_scale
    )
    assert sync.finish() == 2 and scale.flatten()[0].item() == 1


def test_invalid_writes_and_incomplete_sync_cannot_rebuild_layouts():
    model = Toy()
    table = {"layers.0.fn": ("F32", (4,)), "layers.0.q_proj.scale": ("F32", (1, 1))}
    sync = _sync(model, table)
    with pytest.raises(KeyError, match="not a tensor"):
        sync.apply("extra", torch.ones(1))
    for bad in (torch.ones(4, dtype=torch.bfloat16), torch.ones(3)):
        with pytest.raises(ValueError, match="checkpoint stores"):
            sync.apply("layers.0.fn", bad)
    assert not model.events
    sync.apply("layers.0.fn", torch.ones(4))
    with pytest.raises(ValueError, match="twice"):
        sync.apply("layers.0.fn", torch.ones(4))
    with pytest.raises(RuntimeError, match="q_proj.scale"):
        sync.finish()
    assert model.events == ["fence", "pack"]
    sync.apply("layers.0.q_proj.scale", torch.ones(1, 1))
    assert sync.finish() == 2 and "experts" not in model.events


@pytest.mark.parametrize("handled", [True, False])
def test_fused_loader_is_fenced_and_only_success_counts(handled):
    model = Toy()
    expert = model.block.experts.w13_weight
    model.fused = nn.Parameter(torch.zeros_like(expert), requires_grad=False)
    model.detect_fused_expert_format = lambda name: name == "fused"
    model.get_fused_expert_mapping = lambda: [
        ("block.experts.w13_weight", "fused", "w1")
    ]

    def load(name, mapped, params, tensor, *args):
        assert model.events == ["fence"] and params[mapped] is expert
        if handled:
            _copy(expert, tensor)
        return handled

    model.load_fused_expert_weights = load
    src = torch.arange(expert.numel()).reshape(expert.shape).to(FP8)
    sync = _sync(model, {"fused": ("F8_E4M3", tuple(src.shape))})
    sync.apply("fused", src)
    assert sync.finish() == (2 if handled else 0)
    actual, expected = (expert, _shuffle(src)) if handled else (model.fused, src)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


def test_dsv4_mhc_sync_matches_load_without_replacing_packed_storage(monkeypatch):
    with atom_under_stubs() as load:
        v4 = load("atom.models.deepseek_v4")
        monkeypatch.setenv("ATOM_MHC_USE_BF16", "1")

        def shuffle_fn(tensor):
            assert tensor.is_contiguous() and tensor.dtype == torch.float32
            return (tensor * 16).round().int()

        monkeypatch.setattr(v4.aiter, "mhc_shuffle_fn", shuffle_fn, raising=False)
        new = torch.arange(12, dtype=torch.bfloat16).view(3, 4).T
        for cls, names in (
            (v4.Block, ("hc_attn_fn", "hc_ffn_fn")),
            (v4.DeepseekV4Model, ("hc_head_fn",)),
        ):
            layer = nn.Module()
            layer.enable_hc_fn_pack_bf16 = True
            for name in names:
                setattr(
                    layer, name, nn.Parameter(torch.zeros(4, 3), requires_grad=False)
                )
                assert not cls.sync_weight(layer, name, new)
            cls.process_weights_after_loading(layer)
            assert not cls.sync_weight(layer, "other", new)
            for name in names:
                fn = getattr(layer, name)
                ptr = fn.data_ptr()
                assert cls.sync_weight(layer, name, new)
                assert getattr(layer, name).data_ptr() == ptr
                assert torch.equal(fn, shuffle_fn(new.contiguous().float()))
