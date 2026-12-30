# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Where routed-expert replay is plugged in: the engine, the runner, the output
and each host's model preparation reach it with the flag on, and only then.

Each constructor is the real one, stopped right after the line under test. What
the hooks do once reached is `test_routed_experts_{runner,scheduler}.py` and
`test_plugin_routed_experts.py`."""

import sys
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch
from aiter_stub import atom_under_stubs, atom_without_aiter
from conftest import MockConfig
from test_mixed_kv_reserve import _budgeted_runner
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


def test_the_kv_budget_pays_for_the_hooks_buffer(monkeypatch, load):
    """Its rows per block join the PAGE pool's entry; its fixed bytes come off
    the budget before the blocks are counted."""
    mr = load("atom.model_engine.model_runner")
    runner, _ = _budgeted_runner(
        monkeypatch,
        mr,
        paged_state=False,
        daemon_extra_gib=0,
        keeps_request_state=False,
    )
    without = runner.get_num_blocks()["num_kvcache_blocks"]
    runner, _ = _budgeted_runner(
        monkeypatch,
        mr,
        paged_state=False,
        daemon_extra_gib=0,
        keeps_request_state=False,
    )
    hook = SimpleNamespace(
        fixed_bytes=lambda: 10 << 30, sub_pool_specs=lambda: ["routes"]
    )
    runner.step_hooks = (hook,)
    assert runner.get_num_blocks()["num_kvcache_blocks"] == without - 10

    del runner._sub_pool_specs  # the harness's stand-in
    runner.attn_metadata_builder = SimpleNamespace(sub_pool_specs=lambda: ["kv"])
    assert runner._sub_pool_specs() == ["kv", "routes"]


def test_the_hooks_buffer_is_allocated_with_the_kv_cache(monkeypatch, load):
    """Bound inside the measured allocation, whose expected size leaves out what
    the hook was charged for and did not allocate."""
    mr = load("atom.model_engine.model_runner")
    allocated = [0]
    monkeypatch.setattr(
        torch.cuda,
        "memory_stats",
        lambda: {"allocated_bytes.all.current": allocated[0]},
    )
    monkeypatch.setattr(mr, "kv_cache_bindings", lambda _: ())
    monkeypatch.setattr(mr, "set_kv_cache_data", lambda *_, **__: None)
    warning = mock.Mock()
    monkeypatch.setattr(mr.logger, "warning", warning)
    bound = []

    def bind(num_blocks):
        bound.append(num_blocks)
        allocated[0] += 600

    runner = mock.MagicMock()
    runner._back_paged_pools.return_value = torch.empty(0)
    runner.attn_metadata_builder.get_kv_transfer_tensors.return_value = None
    runner.attn_metadata_builder.owned_pool_layout.return_value = None
    runner._kv_pool_memory.return_value.shares_blocks = False
    runner.pool_plan.total_reserved_bytes = 1000
    runner.step_hooks = (
        SimpleNamespace(bind_kv_cache=bind, unallocated_bytes=lambda num_blocks: 400),
    )

    mr.ModelRunner.allocate_kv_cache(runner, 7, barrier=False)

    assert bound == [7]
    warning.assert_not_called()


def test_a_forward_gives_its_hook_the_batch_before_the_head(monkeypatch, load):
    mr = load("atom.model_engine.model_runner")
    context = SimpleNamespace(spec_decode_metadata=None)
    monkeypatch.setattr(mr, "get_forward_context", lambda: context)
    monkeypatch.setattr(mr, "prepare_token_constraints", lambda *_: None)
    monkeypatch.setattr(
        mr, "get_pp_group", lambda: SimpleNamespace(world_size=1, is_last_rank=True)
    )
    runner = mock.MagicMock()
    runner.profiler = runner.drafter = None
    runner.prepare_model.return_value = (torch.zeros(1), None, None, None, True, False)
    runner._dp_draft_lockstep_active.return_value = False
    runner.run_lm_head.side_effect = AssertionError("the head ran first")
    hook = mock.Mock()
    hook.after_forward.side_effect = _Stop
    runner.step_hooks = (hook,)
    batch = mock.MagicMock()

    with pytest.raises(_Stop):
        mr.ModelRunner.forward(runner, batch)

    runner.run_model.assert_called_once()
    hook.after_forward.assert_called_once_with(batch)


def test_every_output_with_token_ids_passes_the_hook(monkeypatch, load):
    """The step's own, and the previous step's handed back on its own."""
    mr = load("atom.model_engine.model_runner")
    seen = []
    runner = object.__new__(mr.ModelRunner)
    runner.step_hooks = (SimpleNamespace(attach_output=seen.append),)
    runner._served = runner._settle_outputs = runner.structured_output = None
    runner.sampler = lambda logits, *_, **__: logits.argmax(-1)
    runner.forward_done_event = SimpleNamespace(record=lambda *_: None)
    runner.tokenID_processor = SimpleNamespace(
        is_deferred_out=False,
        prev_batch=None,
        zero_spec_counts=torch.zeros(2, dtype=torch.int32),
        prepare_sampled_ids=lambda *_, **__: ({5: (3,)}, None),
        take_prev_output=lambda: ({4: (2,)}, None, None, None, None),
    )
    context = SimpleNamespace(spec_decode_metadata=None)
    monkeypatch.setattr(mr, "get_forward_context", lambda: context)
    monkeypatch.setattr(mr, "get_tp_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(mr, "pcp_is_enabled", lambda: False)
    monkeypatch.setattr(mr, "sp_is_enabled", lambda: False)
    batch = SimpleNamespace(
        total_seqs_num=1,
        req_ids=[5],
        any_logprobs=False,
        required_channel=None,
        structured_requests=None,
        num_spec_step=0,
    )

    stepped = runner.postprocess(
        batch,
        mr._step_sampling(batch, torch.zeros(1), None, None, True, False),
        mr.LmHeadOutput(None, torch.eye(4)[3:]),
        None,
    )
    flushed = runner._take_prev_output()

    assert [output.req_ids for output in seen] == [[5], [4]]
    assert seen[0] is stepped and seen[1] is flushed


@ENABLED
@pytest.mark.parametrize("server", ["openai", "atomesh"])
def test_a_server_refuses_to_start_with_routes(monkeypatch, capsys, server, enabled):
    flags = ["--model", "m"] + ["--enable-return-routed-experts"] * enabled
    if server == "openai":
        api_server = pytest.importorskip("atom.entrypoints.openai.api_server")
        # The first call after the arguments are checked.
        monkeypatch.setattr(api_server, "_setup_frontend", _stop)
        monkeypatch.setattr(sys, "argv", ["atom", *flags])
        start = api_server.main
    else:
        from atom.entrypoints.atomesh.server import parse_standalone_args

        def start():
            parse_standalone_args(flags)
            _stop()

    with pytest.raises(SystemExit if enabled else _Stop):
        start()

    assert ("offline-only" in capsys.readouterr().err) is enabled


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
