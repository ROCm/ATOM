# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Exercise the Native loader rules reached through SGLang's Qwen4Exp wrapper.

BF16 checkpoints stack routed experts; FP8 checkpoints name each expert
individually. Both must retain Native's name rewriting, including its visual
skip prefixes, rather than applying the prepare-time quantization mapper.

CPU jobs import the wrapper with the shared external-module stand-ins. These
serve every external name its import chain reads, including AITER enums and
``aiter.dist.parallel_state``, not kernels. Importable SGLang and a runnable
AITER/Triton stack are kept real. Modules are restored after the fixture exits.
The tests themselves run the real CPU loading core and Native stacked loaders
against tiny torch Parameters; they do not initialize a serving model or GPU.
"""

import importlib
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter, stubbed_external_kernel_modules
from torch import nn


@contextmanager
def _sglang_stand_in():
    """Keep importable SGLang; otherwise borrow the shared isolated stand-ins."""
    try:
        importlib.import_module("sglang")
    except ImportError:
        with stubbed_external_kernel_modules(prefixes=("sglang",)):
            yield
    else:
        yield


@pytest.fixture(scope="module")
def wrapper_module():
    with _sglang_stand_in(), atom_without_aiter() as load:
        yield load("atom.plugin.sglang.models.qwen4_exp")


@pytest.fixture
def loader_case(wrapper_module, monkeypatch):
    """Use Native metadata and real writes without constructing GPU layers.

    Only the plugin's host-specific loader boundary is replaced: its received
    model, mapper and prefix go straight into the real loading core. Capture
    the rewriter that core actually constructs, including skip prefixes.
    """
    from atom.model_loader import loader as loader_module
    from atom.model_loader import loading_core
    from atom.model_loader.loader import default_weight_loader
    from atom.models import qwen4_exp as native_module

    monkeypatch.setenv("ATOM_LOADER_NUM_THREADS", "1")
    native = wrapper_module._NativeQwen4Exp.__new__(wrapper_module._NativeQwen4Exp)
    nn.Module.__init__(native)
    native.config = SimpleNamespace(
        num_hidden_layers=8,
        num_experts=4,
        architectures=["Qwen4ExpForConditionalGeneration"],
    )
    native.fused_shared_experts = 0
    native.model = nn.Module()
    native.model.layers = nn.ModuleList([nn.Module()])
    native.model.layers[0].mlp = nn.Module()
    experts = nn.Module()
    experts.w13_weight = nn.Parameter(torch.zeros(4, 4, 2, dtype=torch.bfloat16))
    experts.w2_weight = nn.Parameter(torch.zeros(4, 2, 2, dtype=torch.bfloat16))
    experts.moe_parallel_config = SimpleNamespace(tp_rank=0, tp_size=1)
    experts.expert_layout = SimpleNamespace(num_routed=4)
    experts.w13_weight.weight_loader = default_weight_loader
    experts.w2_weight.weight_loader = default_weight_loader
    native_module.install_stacked_expert_loaders(experts)
    native.model.layers[0].mlp.experts = experts

    wrapper_type = wrapper_module.Qwen4ExpForConditionalGeneration
    wrapper = wrapper_type.__new__(wrapper_type)
    nn.Module.__init__(wrapper)
    wrapper.__dict__["_atom_lm"] = native
    wrapper.model = native.model
    wrapper.atom_config = SimpleNamespace(hf_config=native.config)
    case = SimpleNamespace(native=native, experts=experts, materialized=[])
    real_rewriter = loading_core.CheckpointNameRewriter

    def capture_rewriter(**kwargs):
        case.rewriter = real_rewriter(**kwargs)
        return case.rewriter

    monkeypatch.setattr(loading_core, "CheckpointNameRewriter", capture_rewriter)

    def load(checkpoint, *, with_vision=False):
        # Match Native's instance policy: without a tower the checkpoint-side
        # prefix must be skipped BEFORE its model.visual. -> visual. rename.
        native.skip_weight_prefixes = list(type(native).skip_weight_prefixes)
        if with_vision:
            native.visual = nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
        else:
            native.visual = None
            native.skip_weight_prefixes.append("model.visual.")
        wrapper.visual = native.visual

        def weights_iterator(path, disable_mmap, wants):
            for name, tensor in checkpoint:
                if wants(name):
                    case.materialized.append(name)
                    yield name, tensor

        def load_checkpoint(*, model, config, prefix="", weights_mapper=None):
            return loading_core.load_weights_into_model(
                model=model,
                model_name_or_path="<qwen4-exp-checkpoint>",
                hf_config=config.hf_config,
                prefix=prefix,
                weights_mapper=weights_mapper,
                default_weight_loader=default_weight_loader,
                fuse_shared_expert=lambda *_: True,
                is_rank0=lambda: True,
                weights_iterator=weights_iterator,
            )

        monkeypatch.setattr(loader_module, "load_model_in_plugin_mode", load_checkpoint)
        case.loaded = wrapper.load_weights(iter(()))
        return case

    return load


@pytest.mark.parametrize("with_vision", [False, True])
def test_bf16_stacked_experts_load_exact_values(loader_case, with_vision):
    gate_up = torch.arange(32, dtype=torch.bfloat16).reshape(4, 4, 2)
    down = torch.arange(16, dtype=torch.bfloat16).reshape(4, 2, 2) + 100
    visual = torch.tensor([[3, 5], [7, 11]], dtype=torch.bfloat16)
    checkpoint = [
        ("model.language_model.layers.0.mlp.experts.gate_up_proj", gate_up),
        ("model.language_model.layers.0.mlp.experts.down_proj", down),
        ("model.visual.weight", visual),
    ]
    case = loader_case(checkpoint, with_vision=with_vision)

    torch.testing.assert_close(case.experts.w13_weight, gate_up, rtol=0, atol=0)
    torch.testing.assert_close(case.experts.w2_weight, down, rtol=0, atol=0)
    expected = {
        "model.layers.0.mlp.experts.w13_weight",
        "model.layers.0.mlp.experts.w2_weight",
    }
    if with_vision:
        expected.add("visual.weight")
        torch.testing.assert_close(case.native.visual.weight, visual, rtol=0, atol=0)
        assert case.rewriter.rewrite("model.visual.weight") == "visual.weight"
        assert "model.visual.weight" in case.materialized
    else:
        assert case.rewriter.rewrite("model.visual.weight") is None
        assert "model.visual.weight" not in case.materialized
    assert case.loaded == expected
    assert case.rewriter.weights_mapper is None
    assert case.rewriter.skip_weight_prefixes == case.native.skip_weight_prefixes
    assert case.rewriter.rewrite(checkpoint[0][0]) == (
        "model.layers.0.mlp.experts.w13_weight"
    )
    assert case.rewriter.rewrite(checkpoint[1][0]) == (
        "model.layers.0.mlp.experts.w2_weight"
    )
    # An unrelated wrapper-only gate rewrite must not leak into Native's load.
    assert case.rewriter.rewrite("model.language_model.layers.0.mlp.gate.weight") == (
        "model.layers.0.mlp.gate.weight"
    )
    assert case.rewriter.rewrite("mtp.layers.0.mlp.experts.gate_up_proj") is None
    assert (
        case.rewriter.rewrite(
            "model.language_model.layers.0.mlp.shared_expert.down_proj.weight"
        )
        == "model.layers.0.mlp.shared_expert.down_proj.weight"
    )


def test_rewriter_keeps_exact_per_expert_fp8_names(loader_case):
    case = loader_case([])
    assert (
        case.rewriter.rewrite(
            "model.language_model.layers.0.mlp.experts.3.gate_proj.weight"
        )
        == "model.layers.0.mlp.experts.3.gate_proj.weight"
    )
    assert (
        case.rewriter.rewrite(
            "model.language_model.layers.0.mlp.experts.3.gate_proj.weight_scale_inv"
        )
        == "model.layers.0.mlp.experts.3.gate_proj.weight_scale"
    )


def test_prepare_quantization_keeps_prefix_mapper_and_unpacked_gdn_shards(
    wrapper_module, monkeypatch
):
    from aiter import QuantType, dtypes

    from atom.config import QuantizationConfig
    from atom.models import qwen4_exp
    from atom.quant_spec import LayerQuantConfig

    quant = QuantizationConfig()
    quant.quant_method = "compressed-tensors"
    quant.global_spec = LayerQuantConfig(
        quant_type=QuantType.per_Token, quant_dtype=dtypes.fp8
    )
    prefix = "model.language_model.layers.0.linear_attn"
    quant.exclude_layers = [
        prefix,
        prefix + ".in_proj_b",
        prefix + ".in_proj_a",
        "model.visual.weight",
        "re:^mtp.*",
    ]
    config = SimpleNamespace(
        quant_config=quant,
        hf_config=SimpleNamespace(
            model_type="qwen4_exp", split_ngram_parts=2, text_config=None
        ),
    )
    # The stacked-loader installer is process-global and unrelated to this
    # prepare-time quantization assertion; keep it scoped to this test.
    monkeypatch.setattr(
        qwen4_exp,
        "install_stacked_expert_loaders",
        qwen4_exp.install_stacked_expert_loaders,
    )
    wrapper_module.apply_prepare_qwen4_exp_adaptations(
        config, "Qwen4ExpForConditionalGeneration"
    )
    view = qwen4_exp._Qwen4ExpQuantizationConfig(quant)
    mapped = "model.layers.0.linear_attn"
    assert view.get_layer_quant_config(mapped + ".in_proj_qkv").is_quantized
    assert view.get_layer_quant_config(mapped + ".in_proj_z").is_quantized
    assert not view.get_layer_quant_config(mapped + ".in_proj_b").is_quantized
    assert not view.get_layer_quant_config(mapped + ".in_proj_a").is_quantized
    assert "visual.weight" in quant.exclude_layers
    assert not any("in_proj_qkvzba" in name for name in quant.exclude_layers)
