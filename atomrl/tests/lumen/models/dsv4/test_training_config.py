# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DSV4 settings shared by Lumen pretraining and AtomRL (CPU)."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

REPO_ROOT = Path(__file__).parents[4]

_spec = importlib.util.spec_from_file_location(
    "_dsv4_training_config",
    REPO_ROOT / "atomrl/lumen/models/dsv4/megatron/training_config.py",
)
tc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tc)


def _megatron_config(**overrides):
    transformer_config = pytest.importorskip(
        "megatron.core.transformer.transformer_config"
    )
    kwargs = {
        "num_layers": 4,
        "hidden_size": 256,
        "num_attention_heads": 4,
        "ffn_hidden_size": 512,
        "num_moe_experts": 8,
        "moe_router_topk": 2,
        "moe_ffn_hidden_size": 128,
        "gated_linear_unit": True,
        "bias_activation_fusion": False,
    }
    kwargs.update(overrides)
    return transformer_config.MLATransformerConfig(**kwargs)


@pytest.mark.parametrize("linear_fp8", [False, True])
def test_apply_sets_the_dsv4_recipe(linear_fp8, monkeypatch):
    monkeypatch.delenv("LUMEN_FUSED_SWIGLU_QUANT", raising=False)
    config = _megatron_config()
    # Set after construction: Megatron has these fields only once the DSV4 source patch is applied.
    config.moe_router_freeze_gate = True
    config.freeze_e_score_correction_bias = True
    tc.apply_dsv4_training_config(config, linear_fp8=linear_fp8, vocab_size=129280)
    assert tc.dsv4_training_config_items(config) == {
        "dsv4_csa_mode": "sparse",
        "dsa_indexer_loss_coeff": 0.0,
        "dsv4_indexer_replay": False,
        "dsv4_sample_isolation": False,
        "activation_func_clamp_value": 10.0,
        "activation_func_clamp_shared_expert": True,
        "moe_router_freeze_gate": False,
        "freeze_e_score_correction_bias": False,
        "moe_router_enable_expert_bias": True,
        "moe_router_bias_update_rate": 1e-3,
        "lumen_dsv4_linear_fp8": linear_fp8,
        "vocab_size": 129280,
    }
    assert config.fp8 is None
    # Megatron hands copies of the config to submodules; the non-field settings must survive.
    for clone in (copy.deepcopy(config), copy.copy(config)):
        assert tc.dsv4_training_config_items(clone) == tc.dsv4_training_config_items(
            config
        )


@pytest.mark.parametrize(
    ("freeze_gate", "freeze_bias"), [(True, False), (False, True), (True, True)]
)
def test_apply_leaves_router_freezing_to_the_caller(
    freeze_gate, freeze_bias, monkeypatch
):
    monkeypatch.delenv("LUMEN_FUSED_SWIGLU_QUANT", raising=False)
    config = _megatron_config()
    tc.apply_dsv4_training_config(
        config,
        linear_fp8=True,
        freeze_router_gate=freeze_gate,
        freeze_expert_bias=freeze_bias,
    )
    assert config.moe_router_freeze_gate is freeze_gate
    assert config.freeze_e_score_correction_bias is freeze_bias
    assert config.moe_router_bias_update_rate == (0.0 if freeze_bias else 1e-3)
    assert config.moe_router_enable_expert_bias is True
    assert config.activation_func_clamp_value == 10.0
    assert config.lumen_dsv4_linear_fp8 is True


def test_apply_logs_overrides(capsys, monkeypatch):
    monkeypatch.delenv("LUMEN_FUSED_SWIGLU_QUANT", raising=False)
    config = _megatron_config(moe_router_bias_update_rate=0.0)
    tc.apply_dsv4_training_config(config, linear_fp8=False)
    out = capsys.readouterr().out
    assert "moe_router_bias_update_rate: 0.0 -> 0.001" in out
    tc.apply_dsv4_training_config(config, linear_fp8=False)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "overrides",
    [
        {"bias_activation_fusion": True},
        {"use_te_activation_func": True},
        {"moe_shared_expert_overlap": True},
        {"first_last_layers_bf16": True},
        {"fp8": "e4m3"},
    ],
)
def test_apply_rejects_paths_that_break_the_recipe(overrides, monkeypatch):
    monkeypatch.delenv("LUMEN_FUSED_SWIGLU_QUANT", raising=False)
    config = SimpleNamespace(**overrides)
    with pytest.raises(ValueError):
        tc.apply_dsv4_training_config(config, linear_fp8=True)


def test_apply_rejects_fused_swiglu_quant(monkeypatch):
    monkeypatch.setenv("LUMEN_FUSED_SWIGLU_QUANT", "1")
    with pytest.raises(ValueError, match="LUMEN_FUSED_SWIGLU_QUANT"):
        tc.apply_dsv4_training_config(SimpleNamespace(), linear_fp8=True)


@pytest.mark.parametrize(
    ("mode", "coeff", "bias_rate"),
    [
        ("dense", 0.0, 1e-3),
        ("warmup", 0.1, 0.0),
        ("sparse", 0.0, 1e-3),
        ("sparse", 0.01, 1e-3),
    ],
)
def test_apply_sets_the_csa_mode(mode, coeff, bias_rate, monkeypatch):
    monkeypatch.delenv("LUMEN_FUSED_SWIGLU_QUANT", raising=False)
    config = _megatron_config()
    tc.apply_dsv4_training_config(
        config, linear_fp8=False, csa_mode=mode, indexer_loss_coeff=coeff
    )
    assert (config.dsv4_csa_mode, config.dsa_indexer_loss_coeff) == (mode, coeff)
    # warmup trains the indexer only, the expert bias included.
    assert config.moe_router_bias_update_rate == bias_rate


def test_apply_reads_an_unset_indexer_loss_coeff_as_zero(monkeypatch):
    monkeypatch.delenv("LUMEN_FUSED_SWIGLU_QUANT", raising=False)
    config = _megatron_config()
    tc.apply_dsv4_training_config(
        config, linear_fp8=False, csa_mode="dense", indexer_loss_coeff=None
    )
    assert config.dsa_indexer_loss_coeff == 0.0


@pytest.mark.parametrize(
    ("mode", "coeff", "overrides", "match"),
    [
        ("full", 0.0, {}, "dsv4_csa_mode"),
        ("warmup", 0.0, {}, "must be > 0"),
        ("dense", 0.01, {}, "must be 0"),
        (
            "sparse",
            0.01,
            {"tensor_model_parallel_size": 2},
            "tensor_model_parallel_size=1",
        ),
        ("warmup", 0.1, {"context_parallel_size": 2}, "context_parallel_size=1"),
    ],
)
def test_apply_rejects_unsupported_csa_modes(
    mode, coeff, overrides, match, monkeypatch
):
    monkeypatch.delenv("LUMEN_FUSED_SWIGLU_QUANT", raising=False)
    with pytest.raises(ValueError, match=match):
        tc.apply_dsv4_training_config(
            SimpleNamespace(**overrides),
            linear_fp8=False,
            csa_mode=mode,
            indexer_loss_coeff=coeff,
        )


def test_apply_sets_sample_isolation(monkeypatch):
    monkeypatch.delenv("LUMEN_FUSED_SWIGLU_QUANT", raising=False)
    config = _megatron_config()
    tc.apply_dsv4_training_config(config, linear_fp8=False, sample_isolation=True)
    assert config.dsv4_sample_isolation is True


def test_apply_sets_indexer_replay(monkeypatch):
    monkeypatch.delenv("LUMEN_FUSED_SWIGLU_QUANT", raising=False)
    config = _megatron_config()
    tc.apply_dsv4_training_config(config, linear_fp8=False, indexer_replay=True)
    assert config.dsv4_indexer_replay is True


def _isolation_args(**overrides):
    args = {
        "reset_attention_mask": True,
        "reset_position_ids": True,
        "eod_mask_loss": True,
        "create_attention_mask_in_dataloader": False,
        "micro_batch_size": 1,
        "tensor_model_parallel_size": 1,
        "context_parallel_size": 1,
        "virtual_pipeline_model_parallel_size": None,
    }
    args.update(overrides)
    return SimpleNamespace(**args)


def test_sample_isolation_args():
    tc.check_dsv4_sample_isolation_args(_isolation_args())
    tc.check_dsv4_sample_isolation_args(
        _isolation_args(reset_attention_mask=False, reset_position_ids=False)
    )
    with pytest.raises(ValueError, match="without --reset-attention-mask"):
        tc.check_dsv4_sample_isolation_args(_isolation_args(reset_attention_mask=False))


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"reset_position_ids": False}, "--reset-position-ids"),
        ({"eod_mask_loss": False}, "--eod-mask-loss"),
        (
            {"create_attention_mask_in_dataloader": True},
            "--no-create-attention-mask-in-dataloader",
        ),
        ({"micro_batch_size": 2}, "--micro-batch-size 1"),
        ({"tensor_model_parallel_size": 2}, "--tensor-model-parallel-size 1"),
        ({"context_parallel_size": 2}, "--context-parallel-size 1"),
        ({"virtual_pipeline_model_parallel_size": 2}, "no virtual pipeline stages"),
    ],
)
def test_sample_isolation_rejects_unsupported_args(overrides, match):
    with pytest.raises(ValueError, match=match):
        tc.check_dsv4_sample_isolation_args(_isolation_args(**overrides))


class _Linear(torch.nn.Module):
    pass


class _Other(torch.nn.Module):
    pass


def _dsv4_like_tree(extra: str | None = None) -> torch.nn.Module:
    """Module names of one DSV4 layer: attention, compressor, indexer, router, experts."""

    def node(**children):
        module = torch.nn.Module()
        for name, child in children.items():
            module.add_module(name, child)
        return module

    attention = node(
        wq_a=_Linear(),
        wq_b=_Linear(),
        wkv=_Linear(),
        wo_a=_Linear(),
        wo_b=_Linear(),
        compressor=node(wkv=_Other(), wgate=_Other()),
        indexer=node(
            linear_wq_b=_Linear(),
            linear_weights_proj=_Linear(),
            compressor=node(wkv=_Other()),
        ),
    )
    mlp = node(
        router=_Other(),
        experts=node(linear_fc1=_Linear(), linear_fc2=_Linear()),
        shared_experts=node(linear_fc1=_Linear(), linear_fc2=_Linear()),
    )
    layer = node(self_attention=attention, mlp=mlp)
    if extra:
        layer.add_module(extra, _Linear())
    return node(
        decoder=node(layers=torch.nn.ModuleList([layer])), output_layer=_Other()
    )


def test_select_quantizes_listed_linears_only():
    selected, unexpected = tc.select_dsv4_fp8_linears(
        _dsv4_like_tree().named_modules(), (_Linear,)
    )
    assert unexpected == []
    assert sorted(name.removeprefix("decoder.layers.0.") for name, _ in selected) == [
        "mlp.experts.linear_fc1",
        "mlp.experts.linear_fc2",
        "mlp.shared_experts.linear_fc1",
        "mlp.shared_experts.linear_fc2",
        "self_attention.indexer.linear_wq_b",
        "self_attention.wkv",
        "self_attention.wo_b",
        "self_attention.wq_a",
        "self_attention.wq_b",
    ]


def test_select_quantizes_the_mtp_layer():
    tree = _dsv4_like_tree()
    mtp_layer = torch.nn.Module()
    mtp_layer.add_module("e_proj", _Linear())
    mtp_layer.add_module("h_proj", _Linear())
    mtp_layer.add_module("mtp_model_layer", _dsv4_like_tree().decoder.layers[0])
    mtp = torch.nn.Module()
    mtp.add_module("layers", torch.nn.ModuleList([mtp_layer]))
    tree.add_module("mtp", mtp)
    selected, unexpected = tc.select_dsv4_fp8_linears(tree.named_modules(), (_Linear,))
    assert unexpected == []
    names = {name for name, _ in selected}
    assert {"mtp.layers.0.e_proj", "mtp.layers.0.h_proj"} <= names
    assert "mtp.layers.0.mtp_model_layer.self_attention.wq_a" in names
    assert "mtp.layers.0.mtp_model_layer.mlp.experts.linear_fc1" in names


def test_select_reports_unknown_linears():
    _, unexpected = tc.select_dsv4_fp8_linears(
        _dsv4_like_tree("new_proj").named_modules(), (_Linear,)
    )
    assert unexpected == ["decoder.layers.0.new_proj"]


def test_named_modules_prefixes_virtual_pipeline_chunks():
    names = [
        name for name, _ in tc._named_modules([_dsv4_like_tree(), _dsv4_like_tree()])
    ]
    assert "0.decoder.layers.0.self_attention.wq_a" in names
    assert "1.decoder.layers.0.self_attention.wq_a" in names
    assert "decoder.layers.0.self_attention.wq_a" in [
        name for name, _ in tc._named_modules(_dsv4_like_tree())
    ]
