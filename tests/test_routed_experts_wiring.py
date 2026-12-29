# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Where routed-expert replay is plugged in: the engine, the runner, the output
and each host's model preparation reach it with the flag on, and only then.

Each constructor is the real one, stopped right after the line under test. What
the hooks do once reached is `test_routed_experts_{runner,scheduler}.py` and
`test_plugin_routed_experts.py`."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import atom_under_stubs, atom_without_aiter
from conftest import MockConfig
from test_plugin_extensions import _stub_package, _stub_sglang_modules

from atom.model_engine.routed_experts import request_routes

ENABLED = pytest.mark.parametrize("enabled", [False, True])


class _Stop(Exception):
    """Raised by a stand-in the constructor calls: it ran that far."""


def _stop(*args, **kwargs):
    raise _Stop(args, kwargs)


@pytest.fixture(scope="module")
def load():
    with atom_without_aiter() as load:
        yield load


@ENABLED
def test_the_engine_gives_its_scheduler_the_hook(monkeypatch, load, enabled):
    ec = load("atom.model_engine.engine_core")
    cls = ec.EngineCore
    monkeypatch.setattr(
        ec.threading, "Thread", lambda **_: SimpleNamespace(start=lambda: None)
    )
    monkeypatch.setattr(
        ec, "init_exit_handler", lambda core: setattr(core, "_finalizer", lambda: None)
    )
    monkeypatch.setattr(cls, "_init_data_parallel", lambda *_: None)
    monkeypatch.setattr(cls, "_post_model_load_hook", lambda *_: None)
    monkeypatch.setattr(ec.StateRuntime, "from_wire", lambda _: None)

    def call(name, *_, **__):
        if name == "get_num_blocks":
            return {"num_kvcache_blocks": 10, "state_runtime": None}
        return True

    monkeypatch.setattr(
        ec, "AsyncIOProcManager", lambda *_, **__: SimpleNamespace(call_func=call)
    )
    monkeypatch.setattr(ec, "Scheduler", _stop)
    config = MockConfig(
        parallel_config=SimpleNamespace(control_address="unused", data_parallel_size=1),
        tp_world_size=1,
        is_multinode_tp=False,
        pcp_group_size=1,
        runner_qualname="unused",
        weight_sync_runner=False,
        enforce_eager=True,
        disagg_is_decode=False,
        kv_transfer_config=None,
        enable_return_routed_experts=enabled,
    )

    with pytest.raises(_Stop) as stopped:
        cls(config, "unused", "unused")

    hooks = stopped.value.args[1]["output_hooks"]
    assert [type(hook).__name__ for hook in hooks] == (
        ["RoutedExpertsSchedulerHook"] if enabled else []
    )


@ENABLED
def test_the_runner_shares_its_hook_with_the_token_copy(monkeypatch, load, enabled):
    mr = load("atom.model_engine.model_runner")
    monkeypatch.setenv("ATOM_PP_IPC", "0")
    for name in (
        "set_current_atom_config",
        "DynamicChunkingWorker",
        "attn_family",
        "has_mla_indexer",
        "get_attn_backend",
        "init_exit_handler",
    ):
        monkeypatch.setattr(mr, name, lambda _: None)
    # Process-wide defaults the constructor sets.
    monkeypatch.setattr(torch, "set_default_dtype", lambda _: None)
    monkeypatch.setattr(torch, "set_default_device", lambda _: None)
    monkeypatch.setattr(mr, "tokenIDProcessor", _stop)
    config = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="qwen3_moe", architectures=["test"]),
        kv_cache_block_size=4,
        kv_cache_dtype="bf16",
        enforce_eager=True,
        tensor_parallel_size=1,
        tp_world_size=1,
        pipeline_parallel_size=1,
        parallel_config=SimpleNamespace(
            data_parallel_rank_local=0, data_parallel_size=1
        ),
        torch_profiler_dir=None,
        torch_dtype=torch.float32,
        speculative_config=None,
        max_num_batched_tokens=16,
        enable_dwdp=False,
        enable_return_routed_experts=enabled,
    )

    class Runner(mr.ModelRunner):
        def _setup_device_and_distributed(self, *_):
            self.device = torch.device("cpu")

    with pytest.raises(_Stop) as stopped:
        Runner(0, config)

    runner, *_, output_hooks = stopped.value.args[0]
    assert output_hooks is runner.step_hooks
    assert [type(hook).__name__ for hook in output_hooks] == (
        ["RoutedExpertsRunnerHook"] if enabled else []
    )


@pytest.mark.parametrize("routed", [False, True])
def test_a_finished_requests_routes_are_in_its_output(load, seq_factory, routed):
    llm_engine = load("atom.model_engine.llm_engine")
    processor = llm_engine.InputOutputProcessor.__new__(llm_engine.InputOutputProcessor)
    processor.tokenizer = SimpleNamespace(decode=lambda _: "text")
    processor._internal_to_external = {}
    seq = seq_factory([1, 2, 3])
    processor.requests = {seq.id: seq}
    rows = np.arange(4, dtype=np.int16).reshape(2, 1, 2)
    if routed:
        request_routes(seq).apply(0, rows)

    output = processor.postprocess([seq])[seq.id]

    if routed:
        np.testing.assert_array_equal(output["routed_experts"], rows)
    else:
        assert "routed_experts" not in output


@pytest.mark.parametrize(
    "module, name, supplies",
    [
        ("aiter_attention", "AiterAttentionMetadataBuilder", True),
        ("aiter_mla", "AiterMLAMetadataBuilder", True),
        ("gdn_attn", "GDNAttentionMetadataBuilder", True),
        ("deepseek_v4_attn", "DeepseekV4AttentionMetadataBuilder", False),
        ("deepseek_v41.backend", "DeepseekV41MetadataBuilder", False),
    ],
)
def test_which_builders_supply_a_slot_per_token(load, module, name, supplies):
    """`RoutedExpertsRunnerHook.geometry` refuses the model where this is False."""
    builder = getattr(load(f"atom.model_ops.attentions.{module}"), name)
    assert builder.supplies_token_slots is supplies


@ENABLED
@pytest.mark.parametrize("draft", [False, True])
def test_the_vllm_wrapper_holds_the_target_models_sources(monkeypatch, enabled, draft):
    """vLLM finds what it binds by walking the wrapper's modules; a draft's
    layers must not be among them."""
    _stub_package(monkeypatch, "vllm", lambda attr: type(attr, (), {}))
    moe = torch.nn.Module()
    moe.prefix, moe.top_k = "model.layers.1.mlp.experts", 2

    class Model(torch.nn.Module):
        def __init__(self, atom_config):
            super().__init__()
            self.moe = moe

    def atom_config(_):
        return SimpleNamespace(
            hf_config=SimpleNamespace(),
            quant_config=SimpleNamespace(remap_layer_name=lambda *_, **__: None),
            enable_return_routed_experts=enabled,
        )

    vllm_config = SimpleNamespace(
        cache_config=None,
        device_config=None,
        parallel_config=None,
        quant_config=None,
        kv_transfer_config=None,
        compilation_config=SimpleNamespace(model_tag="draft_model" if draft else None),
        model_config=SimpleNamespace(
            architectures=["Qwen3MoeForCausalLM"],
            hf_config=SimpleNamespace(),
            dtype=torch.float32,
            get_num_experts_per_tok=lambda: 2,
        ),
        speculative_config=(
            SimpleNamespace(
                method="mtp",
                draft_model_config=SimpleNamespace(architectures=["Glm4MoeMTPModel"]),
            )
            if draft
            else None
        ),
    )

    with atom_under_stubs() as load:
        wrapper_module = load("atom.plugin.vllm.model_wrapper")
        host = load("atom.plugin.routed_experts")
        config_module = load("atom.config")
        monkeypatch.setattr(host, "fused_moe_modules", lambda model: [model.moe])
        monkeypatch.setattr(
            config_module, "get_current_atom_config", lambda: atom_config(None)
        )
        for name, stand_in in {
            "_set_framework_backbone": lambda _: None,
            "_prepare_env": lambda atom_config: None,
            "_get_atom_model_cls": lambda _: Model,
            "generate_atom_config_for_plugin_mode": atom_config,
            "_generate_atom_config_from_vllm_config": atom_config,
            # The first call after the model and its sources are built.
            "_patch_required_act_dtype_post_load_hooks": _stop,
        }.items():
            monkeypatch.setattr(wrapper_module, name, stand_in)
        built = []

        class Wrapper(wrapper_module.ATOMModelBase):
            def __init__(self, **kwargs):
                built.append(self)
                super().__init__(**kwargs)

        with pytest.raises(_Stop):
            Wrapper(vllm_config=vllm_config)

    (wrapper,) = built
    assert wrapper.is_spec_draft_model is draft
    sources = [m for m in wrapper.modules() if hasattr(m, "capture_fn")]
    assert [source.layer_id for source in sources] == (
        [1] if enabled and not draft else []
    )


@ENABLED
def test_sglang_model_preparation_installs_the_binding(monkeypatch, enabled):
    # Imported as on a host without SGLang, before the stand-ins.
    from atom.plugin.sglang import register

    _stub_sglang_modules(monkeypatch)
    installed = []
    with atom_under_stubs() as load:
        prepare = load("atom.plugin.sglang.prepare")
        host = load("atom.plugin.routed_experts")
        plugin_config = load("atom.plugin.config")
        monkeypatch.setattr(prepare, "_set_framework_backbone", lambda _: None)
        monkeypatch.setattr(register, "_scope_sglang_compile_cache", lambda: None)
        monkeypatch.setattr(
            plugin_config,
            "generate_atom_config_for_plugin_mode",
            lambda _: SimpleNamespace(enable_return_routed_experts=enabled),
        )
        monkeypatch.setattr(
            host, "install_sglang_routed_experts", lambda: installed.append(True)
        )
        # The first call after the install, for a model with no adapter.
        monkeypatch.setattr(prepare, "_remap_quant_config_for_sglang_plugin", _stop)
        with pytest.raises(_Stop):
            prepare.prepare_model(SimpleNamespace(architectures=["Qwen3ForCausalLM"]))
    assert installed == [True] * enabled
