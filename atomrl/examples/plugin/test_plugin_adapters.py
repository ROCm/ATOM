# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from __future__ import annotations

import ast
import asyncio
import datetime
import importlib
import importlib.util
import logging
import sys
import tempfile
import threading
import types
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import pytest
import torch
import yaml

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_verl_entry_point_and_all_plugin_packages_are_declared():
    config = tomllib.loads(
        (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )
    assert config["project"]["entry-points"]["verl.plugins"] == {
        "atomrl": "atomrl.plugin.verl.register:register"
    }
    assert any(
        requirement.startswith("tomli")
        for requirement in config["project"]["optional-dependencies"]["test"]
    )

    for framework in ("verl", "vime", "miles", "slime"):
        package = PROJECT_ROOT / "atomrl" / "plugin" / framework
        assert (package / "__init__.py").is_file()
        assert (package / "lifecycle.py").is_file()


def test_plugin_examples_include_miles_without_restoring_legacy_trees():
    manifest = yaml.safe_load(
        (PROJECT_ROOT / "examples" / "plugin" / "examples.yaml").read_text(
            encoding="utf-8"
        )
    )
    ids = {example["id"] for example in manifest["examples"]}
    for framework in ("verl", "vime", "miles", "slime"):
        assert f"{framework}-plugin-dapo-qwen3moe-a3b-atom-verlref-4k-smoke" in ids
    assert not any("trl" in example_id for example_id in ids)
    assert not (PROJECT_ROOT / "lumen" / "examples" / "rl" / "trl").exists()
    assert not (PROJECT_ROOT / "lumen" / "examples" / "rl" / "verl").exists()
    vime = next(
        example for example in manifest["examples"] if example["id"].startswith("vime-")
    )
    assert "--env VIME_ROOT" not in vime["notes"]
    assert "/workspace/vime" in vime["notes"]


def test_plugin_docker_sources_require_explicit_revisions():
    dockerfile = (PROJECT_ROOT / "examples" / "plugin" / "Dockerfile.plugin").read_text(
        encoding="utf-8"
    )
    for revision in (
        "VERL_VERSION=0.10.0",
        "TransferQueue==0.1.12",
        "a29de73749b3f3a9da521b4db0789c7b73c5b735",
        "54279916cbd05d4e914fc4c2b2adde21eaae8b83",
        "MILES_MEGATRON_REF=e82afba",
        "8ec3d9edd9d19ac08e989770dad502f9e3d4db89",
        "rocm/atom-dev:atomrl-dapo-gfx950-rocm7.2.4-261125",
    ):
        assert revision in dockerfile
    assert (
        "pip install --no-build-isolation --no-deps -e /workspace/ATOM/atomrl"
        in dockerfile
    )
    for framework in ("vime", "miles", "slime"):
        assert f"install-host-requirements /workspace/{framework}/requirements.txt" in (
            dockerfile
        )
    assert 'PYTHONPATH="/workspace/ATOM/atomrl:${PYTHONPATH:-}"' in dockerfile
    assert "RUN python -m atomrl.plugin._host_import_hook" in dockerfile
    assert '"PYTHONPATH=/workspace/ATOM/atomrl:$PYTHONPATH exec' in dockerfile
    assert "pip install --no-build-isolation --no-deps -e /workspace/ATOM " not in (
        dockerfile
    )
    assert 'PYTHONPATH="/workspace/Megatron-LM:${PYTHONPATH:-}"' in dockerfile
    assert "ENV VIME_ROOT=/workspace/vime" in dockerfile
    assert "ENV MILES_ROOT=/workspace/miles" in dockerfile
    test_script = (PROJECT_ROOT / "examples" / "plugin" / "test.sh").read_text(
        encoding="utf-8"
    )
    assert "--build-arg" not in test_script


def test_megatron_host_launcher_plugs_in_actor_rollout_and_weight_sync():
    plugin_dir = PROJECT_ROOT / "examples" / "plugin"
    launcher = (plugin_dir / "megatron_dapo_atom_smoke.sh").read_text(encoding="utf-8")

    for argument in (
        "export ATOMRL_PLUGIN_ROLLOUT=atom",
        '--custom-megatron-init-path "${HOOKS}.custom_megatron_init"',
        '--custom-model-provider-path "${HOOKS}.custom_model_provider"',
        '--rollout-function-path "${HOOKS}.generate_rollout"',
        "atomrl.plugin.dapo_reward.overlong_reward_post_process",
        "dynamic_sampling_filters.check_reward_nonzero_std",
        "--update-weight-transport disk",
        "--rollout-num-gpus 0",
        "--debug-train-only",
        "--save-hf",
        "--rollout-batch-size 8",
        "--n-samples-per-prompt 16",
        "--over-sampling-batch-size 24",
        "--global-batch-size 128",
        "--rollout-max-prompt-len 2048",
        "--rollout-max-response-len 4096",
        "--eps-clip 0.2",
        "--eps-clip-high 0.28",
        "--eps-clip-c 10.0",
        "--calculate-per-token-loss",
        "--tis-clip 2.0",
        "--lr-warmup-iters 0",
        "--weight-decay 0.1",
        "--clip-grad 1.0",
        "--seed 10086",
        "Qwen3-30B-A3B-Base",
    ):
        assert argument in launcher, argument
    for obsolete in (
        "--train-micro-batch-size",
        "--num-generation",
        "--max-response-len ",
        "--loss-type grpo",
        "--save-interval ",
    ):
        assert obsolete not in launcher, obsolete
    for framework in ("vime", "miles", "slime"):
        wrapper = (plugin_dir / framework / "run.sh").read_text(encoding="utf-8")
        assert f"FRAMEWORK={framework} exec bash" in wrapper


def test_lumenrl_plugin_provenance_is_preserved():
    notice = (PROJECT_ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    assert "1e42e9238517e1675447f21c9d90c31959b4e488" in notice
    assert "Copyright (c) 2026 ZhangDanyang-AMD" in notice
    for relative in (
        "atomrl/plugin/_lifecycle.py",
        "atomrl/plugin/_megatron_hooks.py",
        "atomrl/plugin/_sglang_host_rollout.py",
        "atomrl/plugin/verl/lifecycle.py",
        "atomrl/plugin/vime/hooks.py",
        "atomrl/plugin/vime/lifecycle.py",
        "atomrl/plugin/miles/hooks.py",
        "atomrl/plugin/miles/lifecycle.py",
        "atomrl/plugin/slime/hooks.py",
        "atomrl/plugin/slime/lifecycle.py",
        "examples/plugin/Dockerfile.plugin",
        "examples/plugin/test.sh",
        "examples/plugin/verify_installed_plugin.py",
        "examples/plugin/vime/Dockerfile",
        "examples/plugin/vime/run.sh",
        "examples/plugin/miles/Dockerfile",
        "examples/plugin/miles/run.sh",
        "examples/plugin/slime/run.sh",
    ):
        header = "\n".join(
            (PROJECT_ROOT / relative).read_text(encoding="utf-8").splitlines()[:8]
        )
        assert "Copyright (c) 2026 ZhangDanyang-AMD" in header, relative


@pytest.mark.parametrize(
    "module_name",
    (
        "atomrl.plugin.vime.hooks",
        "atomrl.plugin.miles.hooks",
        "atomrl.plugin.slime.hooks",
    ),
)
def test_megatron_hook_modules_import_without_optional_framework(module_name):
    framework = module_name.split(".")[-2]
    for name in tuple(sys.modules):
        if name == framework or name.startswith(f"{framework}."):
            sys.modules.pop(name)

    module = importlib.import_module(module_name)
    assert callable(module.custom_megatron_init)
    assert callable(module.custom_model_provider)
    assert callable(module.generate_rollout)
    assert not hasattr(module, "custom_update_weight_post_write")


def test_megatron_fp8_toggle_builds_the_config_consumed_by_the_hook(monkeypatch):
    hooks = importlib.import_module("atomrl.plugin._megatron_hooks")
    monkeypatch.setattr(hooks, "_fp8_manager", None)
    created = []
    managers = []
    fp8_training = types.ModuleType("atomrl.quantization.fp8_training")

    class FakeFP8TrainingManager:
        def __init__(self, config):
            created.append(config)
            managers.append(self)

    fp8_training.FP8TrainingManager = FakeFP8TrainingManager
    monkeypatch.setitem(
        sys.modules,
        "atomrl.quantization.fp8_training",
        fp8_training,
    )
    monkeypatch.setenv("ATOMRL_PLUGIN_TRAIN_FP8", "1")

    class ImmutableArgs:
        def __setattr__(self, name, value):
            raise TypeError("immutable")

    args = ImmutableArgs()

    hooks.megatron_init(args)
    with pytest.raises(RuntimeError, match="already initialized"):
        hooks.megatron_init(args)
    assert hooks.clear_fp8_manager() is managers[0]
    hooks.megatron_init(args)

    assert len(created) == 2
    assert created[0].training.fp8 == "fp8"
    assert created[0].training.fp8_recipe == "blockwise"

    reset_models = []
    managers[-1].reset_fp8_state = reset_models.append
    model = object()
    hooks.reset_fp8_state(args, model)
    assert reset_models == [model]


def test_model_provider_preserves_megatron_architecture_options(monkeypatch):
    hooks = importlib.import_module("atomrl.plugin._megatron_hooks")
    hooks._fp8_manager = None
    captured = {}

    megatron = types.ModuleType("megatron")
    megatron.__path__ = []
    core = types.ModuleType("megatron.core")
    core.__path__ = []
    models = types.ModuleType("megatron.core.models")
    models.__path__ = []
    gpt = types.ModuleType("megatron.core.models.gpt")
    gpt.__path__ = []

    class FakeGPTModel:
        def __init__(self, **kwargs):
            captured["model"] = kwargs

    gpt.GPTModel = FakeGPTModel
    layer_specs = types.ModuleType("megatron.core.models.gpt.gpt_layer_specs")

    def local_spec(**kwargs):
        captured["spec"] = kwargs
        return "local-spec"

    layer_specs.get_gpt_layer_local_spec = local_spec
    layer_specs.get_gpt_layer_with_transformer_engine_spec = lambda **kwargs: (
        "te-spec"
    )
    layer_specs.get_gpt_decoder_block_spec = lambda *args, **kwargs: "block-spec"
    training = types.ModuleType("megatron.training")
    training.__path__ = []
    arguments = types.ModuleType("megatron.training.arguments")
    config = SimpleNamespace()
    arguments.core_transformer_config_from_args = lambda args: config
    global_vars = types.ModuleType("megatron.training.global_vars")
    args = SimpleNamespace(
        transformer_impl="local",
        num_experts=None,
        moe_grouped_gemm=True,
        qk_layernorm=True,
        multi_latent_attention=False,
        normalization="RMSNorm",
        padded_vocab_size=128,
        max_position_embeddings=4096,
        fp16_lm_cross_entropy=False,
        untie_embeddings_and_output_weights=True,
        position_embedding_type="rope",
        rotary_percent=0.5,
        rotary_base=500000,
        use_rope_scaling=True,
    )
    global_vars.get_args = lambda: args
    for name, module in (
        ("megatron", megatron),
        ("megatron.core", core),
        ("megatron.core.models", models),
        ("megatron.core.models.gpt", gpt),
        ("megatron.core.models.gpt.gpt_layer_specs", layer_specs),
        ("megatron.training", training),
        ("megatron.training.arguments", arguments),
        ("megatron.training.global_vars", global_vars),
    ):
        monkeypatch.setitem(sys.modules, name, module)

    hooks.model_provider(pre_process=True, post_process=True)

    assert captured["spec"] == {
        "moe_grouped_gemm": True,
        "qk_layernorm": True,
        "multi_latent_attention": False,
        "normalization": "RMSNorm",
    }
    assert captured["model"]["transformer_layer_spec"] == "local-spec"
    assert captured["model"]["share_embeddings_and_output_weights"] is False
    assert captured["model"]["position_embedding_type"] == "rope"
    assert captured["model"]["rotary_percent"] == 0.5
    assert captured["model"]["rotary_base"] == 500000
    assert captured["model"]["rope_scaling"] is True


class _FakeManager:
    instances: ClassVar[list] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.created = False
        self.stopped = False
        self.reloaded = []
        self.events = []
        self.num_replicas = 2
        self.servers = [object(), object()]
        self.__class__.instances.append(self)

    def create(self):
        self.created = True

    def shutdown(self):
        self.stopped = True

    def reload_weights_from_path(self, path):
        assert Path(path).exists()
        self.events.append(("reload", str(path)))
        self.reloaded.append(str(path))

    def wake_all(self, tags=None):
        self.events.append(("wake", tags))
        self.wake_tags = tags

    def sleep_all(self):
        self.slept = True


@pytest.mark.parametrize(
    "framework,tp_attr,tp_value,max_attr,max_value",
    (
        ("vime", "tensor_model_parallel_size", 2, "max_num_seqs", 64),
        ("miles", "tensor_model_parallel_size", 4, "max_num_seqs", 96),
        ("slime", "sglang_tp_size", 8, "sglang_server_concurrency", 128),
    ),
)
def test_framework_lifecycle_uses_public_atom_manager(
    monkeypatch, framework, tp_attr, tp_value, max_attr, max_value
):
    atom_server = importlib.import_module("atomrl.engine.inference.atom_ray_server")
    monkeypatch.setattr(atom_server, "ATOMReplicaManager", _FakeManager)
    _FakeManager.instances.clear()

    args = SimpleNamespace(
        hf_checkpoint="/models/qwen",
        rollout_max_prompt_len=1024,
        rollout_max_response_len=2048,
        dtype="bfloat16",
        seed=17,
        **{tp_attr: tp_value, max_attr: max_value},
    )
    lifecycle = importlib.import_module(f"atomrl.plugin.{framework}.lifecycle")
    manager = lifecycle.setup_atom_manager(args, actor_wg=SimpleNamespace())

    assert manager is args._atomrl_atom_manager
    assert manager.created
    assert manager.kwargs["model_name"] == "/models/qwen"
    assert manager.kwargs["engine_kwargs"]["tensor_parallel_size"] == tp_value
    assert manager.kwargs["engine_kwargs"]["max_num_seqs"] == max_value
    assert manager.kwargs["engine_kwargs"]["max_model_len"] == 3072

    lifecycle.teardown_atom_manager(args)
    assert manager.stopped
    assert args._atomrl_atom_manager is None


def test_framework_lifecycle_accepts_model_name_and_drops_unsupported_dtype(
    monkeypatch,
):
    atom_server = importlib.import_module("atomrl.engine.inference.atom_ray_server")
    monkeypatch.setattr(atom_server, "ATOMReplicaManager", _FakeManager)
    _FakeManager.instances.clear()

    lifecycle = importlib.import_module("atomrl.plugin.miles.lifecycle")
    manager = lifecycle.setup_atom_manager(
        SimpleNamespace(model_name="/models/qwen", dtype="bfloat16"),
        actor_wg=SimpleNamespace(),
    )

    assert manager.kwargs["model_name"] == "/models/qwen"
    assert "dtype" not in manager.kwargs["engine_kwargs"]


def test_lifecycle_only_overrides_context_when_both_bounds_are_known():
    lifecycle = importlib.import_module("atomrl.plugin._lifecycle")

    response_only = lifecycle.default_engine_kwargs(
        SimpleNamespace(rollout_max_response_len=2048),
        "miles",
    )
    assert "max_model_len" not in response_only

    bounded = lifecycle.default_engine_kwargs(
        SimpleNamespace(
            rollout_max_prompt_len=1024,
            rollout_max_response_len=2048,
        ),
        "miles",
    )
    assert bounded["max_model_len"] == 3072


def test_slime_unlimited_concurrency_uses_atom_capacity(caplog):
    lifecycle = importlib.import_module("atomrl.plugin._lifecycle")
    kwargs = lifecycle.default_engine_kwargs(
        SimpleNamespace(sglang_server_concurrency=0, max_num_seqs=64),
        "slime",
    )
    assert kwargs["max_num_seqs"] == 64
    assert "requires a finite capacity" in caplog.text


def test_lifecycle_cleans_up_when_create_or_injection_fails(monkeypatch):
    lifecycle = importlib.import_module("atomrl.plugin._lifecycle")

    class FailingCreateManager(_FakeManager):
        def create(self):
            self.created = True
            raise RuntimeError("launch failed")

    atom_server = importlib.import_module("atomrl.engine.inference.atom_ray_server")
    monkeypatch.setattr(atom_server, "ATOMReplicaManager", FailingCreateManager)
    with pytest.raises(RuntimeError, match="launch failed"):
        lifecycle.setup_args_manager(
            SimpleNamespace(hf_checkpoint="/models/qwen"),
            SimpleNamespace(),
            framework="vime",
        )
    assert FailingCreateManager.instances[-1].stopped

    monkeypatch.setattr(atom_server, "ATOMReplicaManager", _FakeManager)
    adapter = SimpleNamespace(
        set_manager=lambda manager: (_ for _ in ()).throw(RuntimeError("inject failed"))
    )
    with pytest.raises(RuntimeError, match="inject failed"):
        lifecycle.setup_adapter_manager(
            adapter,
            SimpleNamespace(),
            "/models/qwen",
            {},
        )
    assert _FakeManager.instances[-1].stopped


def test_lifecycle_teardown_clears_manager_when_shutdown_fails():
    lifecycle = importlib.import_module("atomrl.plugin._lifecycle")

    class FailingShutdownManager(_FakeManager):
        def shutdown(self):
            self.stopped = True
            raise RuntimeError("shutdown failed")

    args = SimpleNamespace(_atomrl_atom_manager=FailingShutdownManager())
    lifecycle.teardown_args_manager(args)
    assert args._atomrl_atom_manager is None

    adapter = SimpleNamespace(_manager=FailingShutdownManager())
    lifecycle.teardown_adapter_manager(adapter)
    assert adapter._manager is None


def test_checkpoint_reload_runs_on_rank_zero_only(monkeypatch):
    hooks = importlib.import_module("atomrl.plugin._megatron_hooks")
    manager = _FakeManager()
    args = SimpleNamespace(_atomrl_atom_manager=manager)

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 1)
    hooks._reload_full_checkpoint(args, "/weights/v1")
    assert manager.reloaded == []

    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(Path, "exists", lambda self: True)
    hooks._reload_full_checkpoint(args, "/weights/v1")
    assert manager.reloaded == ["/weights/v1"]
    assert manager.events == [
        ("wake", ["weights"]),
        ("reload", "/weights/v1"),
        ("wake", ["kv_cache"]),
    ]


def test_checkpoint_reload_uses_local_rank_when_distributed_is_uninitialized(
    monkeypatch,
):
    hooks = importlib.import_module("atomrl.plugin._megatron_hooks")
    manager = _FakeManager()
    args = SimpleNamespace(_atomrl_atom_manager=manager)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    monkeypatch.setenv("LOCAL_RANK", "1")

    hooks._reload_full_checkpoint(args, "/weights/v1")
    assert manager.reloaded == []

    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(Path, "exists", lambda self: True)
    hooks._reload_full_checkpoint(args, "/weights/v1")
    assert manager.reloaded == ["/weights/v1"]


def test_miles_post_save_reloads_full_hf_checkpoint(monkeypatch, tmp_path):
    hooks = importlib.import_module("atomrl.plugin.miles.hooks")
    manager = _FakeManager()
    args = SimpleNamespace(_atomrl_atom_manager=manager)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

    hooks.custom_megatron_post_save_hook(
        args,
        rollout_id=4,
        checkpoint_dir="/training/checkpoint",
        hf_checkpoint_dir=str(tmp_path),
    )

    assert manager.reloaded == [str(tmp_path)]


@pytest.mark.parametrize("framework", ("vime", "miles", "slime"))
def test_eval_rollout_generates_and_scores_framework_samples(monkeypatch, framework):
    hooks = importlib.import_module(f"atomrl.plugin.{framework}.hooks")

    class Sample:
        class Status:
            PENDING = "pending"
            COMPLETED = "completed"
            TRUNCATED = "truncated"

        def __init__(self):
            self.prompt = "question"
            self.tokens = [11]
            self.response = ""
            self.response_length = 0
            self.rollout_log_probs = None
            self.status = self.Status.PENDING
            self.rollout_id = None
            self.reward = None
            self.index = None
            self.metadata = {}

    class RemoteMethod:
        def remote(self, **kwargs):
            assert kwargs["prompt"] == [11]
            assert kwargs["num_generations"] == 1
            return [
                {
                    "token_ids": [21, 22],
                    "text": "answer",
                    "logprobs": [-0.1, -0.2],
                }
            ]

    manager = _FakeManager()
    manager.max_concurrency = 1
    manager.servers = [SimpleNamespace(generate_group=RemoteMethod())]
    result_type = type(
        f"{framework.title()}EvalOutput",
        (),
        {"__init__": lambda self, data: setattr(self, "data", data)},
    )
    base_types = types.ModuleType(f"{framework}.rollout.base_types")
    base_types.RolloutFnEvalOutput = result_type
    rollout = types.ModuleType(f"{framework}.rollout")
    rollout.base_types = base_types
    package = types.ModuleType(framework)
    package.__path__ = []
    package.rollout = rollout
    utils = types.ModuleType(f"{framework}.utils")
    utils.__path__ = []
    processing = types.ModuleType(f"{framework}.utils.processing_utils")
    processing.load_tokenizer = lambda *args, **kwargs: SimpleNamespace()
    data_module = types.ModuleType(f"{framework}.utils.data")
    data_module.Dataset = lambda **kwargs: SimpleNamespace(
        samples=[Sample(), Sample(), Sample()]
    )
    reward_module = types.ModuleType(f"{framework}.rollout.rm_hub")

    async def batched_async_rm(_args, samples):
        return [{"score": 0.75}] * len(samples)

    reward_module.batched_async_rm = batched_async_rm
    async_utils = types.ModuleType(f"{framework}.utils.async_utils")
    async_utils.run = asyncio.run
    monkeypatch.setitem(sys.modules, framework, package)
    monkeypatch.setitem(sys.modules, f"{framework}.rollout", rollout)
    monkeypatch.setitem(sys.modules, f"{framework}.rollout.base_types", base_types)
    monkeypatch.setitem(sys.modules, f"{framework}.utils", utils)
    monkeypatch.setitem(sys.modules, f"{framework}.utils.async_utils", async_utils)
    monkeypatch.setitem(sys.modules, f"{framework}.utils.data", data_module)
    monkeypatch.setitem(sys.modules, f"{framework}.utils.processing_utils", processing)
    monkeypatch.setitem(sys.modules, f"{framework}.rollout.rm_hub", reward_module)
    ray = types.ModuleType("ray")
    ray_batch_sizes = []

    def ray_get(refs):
        ray_batch_sizes.append(len(refs))
        return refs

    ray.get = ray_get
    monkeypatch.setitem(sys.modules, "ray", ray)

    dataset_cfg = SimpleNamespace(
        name="math",
        path="/data/eval.jsonl",
        input_key="prompt",
        label_key="answer",
        metadata_key="metadata",
        tool_key=None,
        multimodal_keys=None,
        apply_chat_template=False,
        apply_chat_template_kwargs={},
        n_samples_per_eval_prompt=1,
        temperature=0.2,
        top_p=0.9,
        top_k=-1,
        max_response_len=8,
        inject_metadata=lambda metadata: {**metadata, "split": "eval"},
    )
    args = SimpleNamespace(
        _atomrl_atom_manager=manager,
        hf_checkpoint="/models/qwen",
        eval_datasets=[dataset_cfg],
        eval_max_prompt_len=128,
        eval_reward_key="score",
        reward_key=None,
        group_rm=False,
    )
    output = hooks.generate_rollout(
        args,
        rollout_id=3,
        data_source=SimpleNamespace(),
        evaluation=True,
    )
    assert isinstance(output, result_type)
    assert output.data["math"]["rewards"] == [0.75, 0.75, 0.75]
    assert output.data["math"]["truncated"] == [False, False, False]
    sample = output.data["math"]["samples"][0]
    assert sample.response == "answer"
    assert sample.metadata == {"split": "eval"}
    assert manager.wake_tags == ["weights", "kv_cache"]
    assert manager.slept
    assert ray_batch_sizes == [1, 1, 1]


@pytest.mark.parametrize("framework", ("vime", "miles", "slime"))
def test_training_rollout_converts_chat_samples_and_always_sleeps(
    monkeypatch, framework
):
    hooks = importlib.import_module(f"atomrl.plugin.{framework}.hooks")

    class Sample:
        class Status:
            PENDING = "pending"
            COMPLETED = "completed"
            TRUNCATED = "truncated"

        def __init__(self, index):
            self.prompt = [{"role": "user", "content": "hello"}]
            self.tokens = []
            self.response = ""
            self.response_length = 0
            self.rollout_log_probs = None
            self.status = self.Status.PENDING
            self.rollout_id = None
            self.reward = None
            self.index = index

    class Tokenizer:
        def apply_chat_template(self, prompt, **kwargs):
            assert prompt[0]["content"] == "hello"
            return [11, 12]

        def encode(self, prompt):
            raise AssertionError("chat prompts must use apply_chat_template")

        def decode(self, tokens, **kwargs):
            return f"decoded:{tokens}"

    class RemoteMethod:
        def __init__(self, fn):
            self.fn = fn

        def remote(self, *args, **kwargs):
            return self.fn(*args, **kwargs)

    outputs = [
        {"token_ids": [21, 22, 23], "text": ""},
        {"token_ids": [31], "text": "done"},
    ]
    output_iter = iter(outputs)
    observed_sampling_params = []

    def unexpected_generate(*args, **kwargs):
        raise AssertionError("concurrent rollout must use generate_group")

    def generate_group(**kwargs):
        assert kwargs["prompt"] == [11, 12]
        sampling_params = kwargs["sampling_params"]
        observed_sampling_params.append(sampling_params)
        group = []
        for _ in range(kwargs["num_generations"]):
            output = next(output_iter)
            if sampling_params.get("logprobs") == 0:
                output["logprobs"] = [-0.25] * len(output["token_ids"])
            group.append(output)
        return group

    server = SimpleNamespace(
        generate=RemoteMethod(unexpected_generate),
        generate_group=RemoteMethod(generate_group),
    )
    manager = _FakeManager()
    manager.servers = [server]
    model_arg = (
        {"model_name": "/models/qwen"}
        if framework == "miles"
        else {"hf_checkpoint": "/models/qwen"}
    )
    args = SimpleNamespace(
        _atomrl_atom_manager=manager,
        rollout_batch_size=1,
        rollout_max_response_len=3,
        rollout_temperature=0.7,
        rollout_top_p=0.8,
        rollout_top_k=17,
        n_samples_per_prompt=2,
        group_rm=False,
        **model_arg,
    )

    package = types.ModuleType(framework)
    package.__path__ = []
    rollout = types.ModuleType(f"{framework}.rollout")
    rollout.__path__ = []
    base_types = types.ModuleType(f"{framework}.rollout.base_types")
    base_types.RolloutFnTrainOutput = lambda samples: SimpleNamespace(samples=samples)
    base_types.RolloutFnEvalOutput = lambda data: SimpleNamespace(data=data)
    utils = types.ModuleType(f"{framework}.utils")
    utils.__path__ = []
    processing = types.ModuleType(f"{framework}.utils.processing_utils")
    processing.load_tokenizer = lambda *args, **kwargs: Tokenizer()
    framework_types = types.ModuleType(f"{framework}.utils.types")
    framework_types.Sample = Sample
    reward_module = types.ModuleType(f"{framework}.rollout.rm_hub")

    async def batched_async_rm(_args, samples):
        return [1.0] * len(samples)

    reward_module.batched_async_rm = batched_async_rm
    async_utils = types.ModuleType(f"{framework}.utils.async_utils")
    async_runs = []

    def run(coro):
        async_runs.append(coro)
        return asyncio.run(coro)

    async_utils.run = run
    for name, module in (
        (framework, package),
        (f"{framework}.rollout", rollout),
        (f"{framework}.rollout.base_types", base_types),
        (f"{framework}.utils", utils),
        (f"{framework}.utils.processing_utils", processing),
        (f"{framework}.utils.async_utils", async_utils),
        (f"{framework}.utils.types", framework_types),
        (f"{framework}.rollout.rm_hub", reward_module),
    ):
        monkeypatch.setitem(sys.modules, name, module)

    ray = types.ModuleType("ray")
    ray.get = lambda value: value
    monkeypatch.setitem(sys.modules, "ray", ray)
    samples = [Sample(101), Sample(102)] if framework == "slime" else [Sample(101)]
    selectors = []

    def get_samples(selector):
        selectors.append(selector)
        return [samples]

    data_source = SimpleNamespace(get_samples=get_samples)

    result = hooks.generate_rollout(args, 7, data_source, evaluation=False)
    generated = result.samples[0]
    expected = 2 if framework == "slime" else 1
    assert len(generated) == expected
    assert generated[0].tokens == [11, 12, 21, 22, 23]
    assert generated[0].rollout_log_probs == [-0.25, -0.25, -0.25]
    assert generated[0].reward == 1.0
    assert len(async_runs) == 1
    assert generated[0].status == Sample.Status.TRUNCATED
    assert observed_sampling_params[0] == {
        "max_tokens": 3,
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 17,
        "logprobs": 0,
    }
    assert selectors == [args.rollout_batch_size]
    assert len(observed_sampling_params) == 1
    if framework == "slime":
        assert generated[1].status == Sample.Status.COMPLETED
        assert generated[0] is samples[0]
        assert generated[1] is samples[1]
    assert [item.rollout_id for item in generated] == [item.index for item in samples]
    assert manager.wake_tags == ["weights", "kv_cache"]
    assert manager.slept


def test_rollout_tokenizer_is_cached_on_manager(monkeypatch):
    rollout_adapter = importlib.import_module("atomrl.plugin._sglang_host_rollout")
    manager = SimpleNamespace()
    processing = SimpleNamespace()
    loaded = []

    def load_tokenizer(model_path, **kwargs):
        tokenizer = object()
        loaded.append((model_path, kwargs, tokenizer))
        return tokenizer

    processing.load_tokenizer = load_tokenizer

    first = rollout_adapter._get_tokenizer(manager, "miles", processing, "/models/qwen")
    second = rollout_adapter._get_tokenizer(
        manager, "miles", processing, "/models/qwen"
    )

    assert first is second
    assert loaded == [
        ("/models/qwen", {"trust_remote_code": True}, first),
    ]


def test_training_rollout_submits_a_bounded_batch_before_waiting(monkeypatch):
    hooks = importlib.import_module("atomrl.plugin.miles.hooks")
    submitted = []

    class Sample:
        class Status:
            COMPLETED = "completed"
            TRUNCATED = "truncated"

        def __init__(self, index):
            self.index = index
            self.prompt = "hello"
            self.tokens = [index]
            self.reward = 1.0

    class RemoteMethod:
        def remote(self, **kwargs):
            ref = SimpleNamespace(
                output=[
                    {
                        "token_ids": [2],
                        "text": "ok",
                        "logprobs": [-0.1],
                    }
                ]
            )
            submitted.append(ref)
            return ref

    manager = _FakeManager()
    manager.max_concurrency = 1
    manager.servers = [
        SimpleNamespace(generate_group=RemoteMethod()),
        SimpleNamespace(generate_group=RemoteMethod()),
    ]
    args = SimpleNamespace(
        _atomrl_atom_manager=manager,
        hf_checkpoint="/models/qwen",
        rollout_batch_size=2,
        rollout_max_response_len=3,
        rollout_temperature=1.0,
        rollout_top_p=1.0,
        rollout_top_k=-1,
        group_rm=False,
    )

    package = types.ModuleType("miles")
    package.__path__ = []
    rollout = types.ModuleType("miles.rollout")
    rollout.__path__ = []
    base_types = types.ModuleType("miles.rollout.base_types")
    base_types.RolloutFnTrainOutput = lambda samples: SimpleNamespace(samples=samples)
    utils = types.ModuleType("miles.utils")
    utils.__path__ = []
    processing = types.ModuleType("miles.utils.processing_utils")
    processing.load_tokenizer = lambda *args, **kwargs: SimpleNamespace(
        decode=lambda tokens, **decode_kwargs: "ok"
    )
    reward_module = types.ModuleType("miles.rollout.rm_hub")

    async def batched_async_rm(*args, **kwargs):
        return []

    reward_module.batched_async_rm = batched_async_rm
    async_utils = types.ModuleType("miles.utils.async_utils")
    async_utils.run = asyncio.run
    for name, module in (
        ("miles", package),
        ("miles.rollout", rollout),
        ("miles.rollout.base_types", base_types),
        ("miles.utils", utils),
        ("miles.utils.async_utils", async_utils),
        ("miles.utils.processing_utils", processing),
        ("miles.rollout.rm_hub", reward_module),
    ):
        monkeypatch.setitem(sys.modules, name, module)

    ray = types.ModuleType("ray")

    def ray_get(refs):
        assert isinstance(refs, list)
        assert len(submitted) >= 2
        return [ref.output for ref in refs]

    ray.get = ray_get
    monkeypatch.setitem(sys.modules, "ray", ray)

    groups = [[Sample(1)], [Sample(2)]]
    result = hooks.generate_rollout(
        args,
        rollout_id=7,
        data_source=SimpleNamespace(get_samples=lambda selector: groups),
    )

    assert [len(group) for group in result.samples] == [1, 1]


def test_group_reward_pipeline_scores_each_prompt_group(monkeypatch):
    rollout_adapter = importlib.import_module("atomrl.plugin._sglang_host_rollout")
    reward_module = types.ModuleType("miles.rollout.rm_hub")
    calls = []

    async def batched_async_rm(_args, samples):
        calls.append(list(samples))
        return [float(sample.index) for sample in samples]

    reward_module.batched_async_rm = batched_async_rm
    monkeypatch.setitem(sys.modules, "miles.rollout.rm_hub", reward_module)
    groups = [
        [SimpleNamespace(index=1, reward=None), SimpleNamespace(index=2, reward=20.0)],
        [SimpleNamespace(index=3, reward=None)],
    ]

    asyncio.run(
        rollout_adapter._score_samples(
            "miles",
            SimpleNamespace(group_rm=True),
            groups,
        )
    )

    assert [len(call) for call in calls] == [1, 1]
    assert [[sample.reward for sample in group] for group in groups] == [
        [1.0, 20.0],
        [3.0],
    ]


def test_reward_pipeline_preserves_host_reward_objects(monkeypatch):
    rollout_adapter = importlib.import_module("atomrl.plugin._sglang_host_rollout")
    reward_module = types.ModuleType("slime.rollout.rm_hub")
    reward = {"score": 1.0, "reason": "ok"}

    async def batched_async_rm(_args, samples):
        return [reward] * len(samples)

    reward_module.batched_async_rm = batched_async_rm
    monkeypatch.setitem(sys.modules, "slime.rollout.rm_hub", reward_module)
    sample = SimpleNamespace(reward=None)

    asyncio.run(
        rollout_adapter._score_samples(
            "slime",
            SimpleNamespace(group_rm=False),
            [[sample]],
        )
    )

    assert sample.reward is reward


def test_reward_pipeline_rejects_scalar_batch_result(monkeypatch):
    rollout_adapter = importlib.import_module("atomrl.plugin._sglang_host_rollout")
    reward_module = types.ModuleType("miles.rollout.rm_hub")

    async def batched_async_rm(_args, _samples):
        return 0.75

    reward_module.batched_async_rm = batched_async_rm
    monkeypatch.setitem(sys.modules, "miles.rollout.rm_hub", reward_module)

    with pytest.raises(
        TypeError,
        match="returned float, expected one reward per sample",
    ):
        asyncio.run(
            rollout_adapter._score_samples(
                "miles",
                SimpleNamespace(group_rm=False),
                [[SimpleNamespace(reward=None)]],
            )
        )


def test_rollout_sleeps_when_generation_raises(monkeypatch):
    hooks = importlib.import_module("atomrl.plugin.slime.hooks")

    class RemoteMethod:
        def remote(self, *args, **kwargs):
            raise RuntimeError("generation failed")

    manager = _FakeManager()
    manager.servers = [
        SimpleNamespace(generate=RemoteMethod(), generate_group=RemoteMethod())
    ]
    args = SimpleNamespace(
        _atomrl_atom_manager=manager,
        hf_checkpoint="/models/qwen",
        rollout_batch_size=1,
        rollout_max_response_len=3,
        n_samples_per_prompt=2,
    )
    sample = SimpleNamespace(prompt="hello", tokens=[1], index=1)
    data_source = SimpleNamespace(get_samples=lambda count: [[sample]])

    package = types.ModuleType("slime")
    package.__path__ = []
    rollout = types.ModuleType("slime.rollout")
    rollout.__path__ = []
    base_types = types.ModuleType("slime.rollout.base_types")
    base_types.RolloutFnTrainOutput = lambda samples: SimpleNamespace(samples=samples)
    utils = types.ModuleType("slime.utils")
    utils.__path__ = []
    processing = types.ModuleType("slime.utils.processing_utils")
    processing.load_tokenizer = lambda *args, **kwargs: SimpleNamespace()
    framework_types = types.ModuleType("slime.utils.types")
    framework_types.Sample = SimpleNamespace
    for name, module in (
        ("slime", package),
        ("slime.rollout", rollout),
        ("slime.rollout.base_types", base_types),
        ("slime.utils", utils),
        ("slime.utils.processing_utils", processing),
        ("slime.utils.types", framework_types),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    ray = types.ModuleType("ray")
    ray.get = lambda value: value
    monkeypatch.setitem(sys.modules, "ray", ray)

    with pytest.raises(RuntimeError, match="generation failed"):
        hooks.generate_rollout(args, 1, data_source)
    assert manager.slept


def _verl_register(monkeypatch):
    """Import the verl plugin, which registers into verl on import.

    Without verl installed, this directory's ``verl`` example folder resolves as
    a namespace package; stand in verl's registries for that case.
    """
    spec = importlib.util.find_spec("verl")
    if spec is None or spec.origin is None:

        class BaseEngine:
            def forward_backward_batch(self, *args, **kwargs):
                raise NotImplementedError

        class EngineRegistry:
            @staticmethod
            def register(**kwargs):
                return lambda cls: cls

        class RolloutReplicaRegistry:
            _registry: ClassVar[dict] = {}

            @classmethod
            def register(cls, name, loader):
                cls._registry[name] = loader

        modules = {
            "verl": {},
            "verl.workers": {},
            "verl.workers.rollout": {},
            "verl.workers.rollout.base": {"_ROLLOUT_REGISTRY": {}},
            "verl.workers.rollout.replica": {
                "RolloutReplicaRegistry": RolloutReplicaRegistry
            },
            "verl.workers.engine": {},
            "verl.workers.engine.base": {
                "BaseEngine": BaseEngine,
                "EngineRegistry": EngineRegistry,
            },
        }
        for name, attributes in modules.items():
            module = types.ModuleType(name)
            module.__path__ = []
            module.__dict__.update(attributes)
            monkeypatch.setitem(sys.modules, name, module)
    return importlib.import_module("atomrl.plugin.verl.register")


def test_verl_register_raises_when_verl_internals_are_missing(monkeypatch):
    register = _verl_register(monkeypatch)
    monkeypatch.setattr(register, "_rollout_registered", False)
    monkeypatch.setitem(sys.modules, "verl.workers.rollout.base", None)

    with pytest.raises(ImportError, match="verl.workers.rollout.base"):
        register.register()


def test_verl_weight_sync_uses_scoped_checkpoint(monkeypatch):
    register = _verl_register(monkeypatch)
    adapter = register.ATOMRolloutAdapter.__new__(register.ATOMRolloutAdapter)
    adapter._manager = _FakeManager()
    adapter._weight_version = 0
    written_paths = []

    safetensors_torch = types.ModuleType("safetensors.torch")

    def save_file(state_dict, path):
        assert set(state_dict) == {"weight"}
        Path(path).touch()
        written_paths.append(Path(path))

    safetensors_torch.save_file = save_file
    safetensors = types.ModuleType("safetensors")
    safetensors.__path__ = []
    safetensors.torch = safetensors_torch
    monkeypatch.setitem(sys.modules, "safetensors", safetensors)
    monkeypatch.setitem(sys.modules, "safetensors.torch", safetensors_torch)

    asyncio.run(
        adapter.update_weights(
            iter((("weight", torch.ones(2)),)),
            wire_format="named_tensors",
        )
    )

    assert adapter._manager.events == [
        ("wake", ["weights"]),
        ("reload", adapter._manager.reloaded[0]),
        ("wake", ["kv_cache"]),
    ]
    assert written_paths and not written_paths[0].parent.exists()


def test_verl_manager_weight_sync_drains_stream_when_staging_creation_fails(
    monkeypatch,
):
    register = _verl_register(monkeypatch)
    adapter = register.ATOMRolloutAdapter.__new__(register.ATOMRolloutAdapter)
    adapter._manager = _FakeManager()
    adapter._weight_version = 0
    drained = []

    def weights():
        yield "weight", torch.ones(2)
        drained.append("weight")

    monkeypatch.setattr(
        tempfile,
        "TemporaryDirectory",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("disk full")),
    )

    with pytest.raises(OSError, match="disk full"):
        asyncio.run(adapter.update_weights(weights(), wire_format="named_tensors"))
    assert drained == ["weight"]


def test_verl_weight_sync_rejects_delta_flush_wire_format(monkeypatch):
    register = _verl_register(monkeypatch)
    adapter = register.ATOMRolloutAdapter.__new__(register.ATOMRolloutAdapter)
    adapter._manager = _FakeManager()
    adapter._weight_version = 0

    with pytest.raises(NotImplementedError, match="delta_flush"):
        asyncio.run(
            adapter.update_weights(
                iter(()),
                wire_format="delta_flush",
            )
        )


def test_verl_weight_sync_writes_bounded_shards_while_consuming(monkeypatch):
    register = _verl_register(monkeypatch)
    adapter = register.ATOMRolloutAdapter.__new__(register.ATOMRolloutAdapter)
    adapter._manager = _FakeManager()
    adapter._weight_version = 0
    monkeypatch.setattr(register, "_WEIGHT_SHARD_MAX_BYTES", 1, raising=False)
    written = []

    safetensors_torch = types.ModuleType("safetensors.torch")

    def save_file(state_dict, path):
        written.append((set(state_dict), Path(path).name))
        Path(path).touch()

    safetensors_torch.save_file = save_file
    safetensors = types.ModuleType("safetensors")
    safetensors.__path__ = []
    safetensors.torch = safetensors_torch
    monkeypatch.setitem(sys.modules, "safetensors", safetensors)
    monkeypatch.setitem(sys.modules, "safetensors.torch", safetensors_torch)

    def weights():
        yield "first", torch.ones(2)
        assert written == [({"first"}, "model-00001.safetensors")]
        yield "second", torch.ones(2)

    asyncio.run(adapter.update_weights(weights()))

    assert written == [
        ({"first"}, "model-00001.safetensors"),
        ({"second"}, "model-00002.safetensors"),
    ]


def test_verl_weight_sync_accepts_async_named_tensor_stream(monkeypatch):
    register = _verl_register(monkeypatch)
    adapter = register.ATOMRolloutAdapter.__new__(register.ATOMRolloutAdapter)
    adapter._manager = _FakeManager()
    adapter._weight_version = 0
    written = []

    safetensors_torch = types.ModuleType("safetensors.torch")

    def save_file(state_dict, path):
        written.append(set(state_dict))
        Path(path).touch()

    safetensors_torch.save_file = save_file
    safetensors = types.ModuleType("safetensors")
    safetensors.__path__ = []
    safetensors.torch = safetensors_torch
    monkeypatch.setitem(sys.modules, "safetensors", safetensors)
    monkeypatch.setitem(sys.modules, "safetensors.torch", safetensors_torch)

    async def weights():
        yield "weight", torch.ones(2)

    asyncio.run(adapter.update_weights(weights()))

    assert written == [{"weight"}]
    assert adapter._manager.reloaded


def test_verl_weight_sync_keeps_checkpoint_until_slow_reload_finishes(monkeypatch):
    register = _verl_register(monkeypatch)
    entered = threading.Event()
    release = threading.Event()
    observed_paths = []

    class SlowManager(_FakeManager):
        def reload_weights_from_path(self, path):
            checkpoint = Path(path) / "model-00001.safetensors"
            assert checkpoint.is_file()
            observed_paths.append(checkpoint)
            entered.set()
            assert release.wait(timeout=5)
            assert checkpoint.is_file()
            super().reload_weights_from_path(path)

    adapter = register.ATOMRolloutAdapter.__new__(register.ATOMRolloutAdapter)
    adapter._manager = SlowManager()
    adapter._weight_version = 0

    safetensors_torch = types.ModuleType("safetensors.torch")
    safetensors_torch.save_file = lambda state_dict, path: Path(path).touch()
    safetensors = types.ModuleType("safetensors")
    safetensors.__path__ = []
    safetensors.torch = safetensors_torch
    monkeypatch.setitem(sys.modules, "safetensors", safetensors)
    monkeypatch.setitem(sys.modules, "safetensors.torch", safetensors_torch)

    worker = threading.Thread(
        target=lambda: asyncio.run(
            adapter.update_weights(iter((("weight", torch.ones(2)),)))
        )
    )
    worker.start()
    assert entered.wait(timeout=5)
    assert observed_paths[0].is_file()
    release.set()
    worker.join(timeout=5)

    assert not worker.is_alive()
    assert adapter._manager.reloaded
    assert not observed_paths[0].parent.exists()


def test_verl_multinode_weight_sync_requires_shared_staging(monkeypatch):
    register = _verl_register(monkeypatch)
    adapter = register.ATOMRolloutAdapter.__new__(register.ATOMRolloutAdapter)
    adapter._manager = _FakeManager()
    adapter._manager.replica_node_ids = {"node-a", "node-b"}
    adapter._weight_version = 0
    monkeypatch.delenv("ATOMRL_SHARED_WEIGHT_DIR", raising=False)

    with pytest.raises(RuntimeError, match="ATOMRL_SHARED_WEIGHT_DIR"):
        asyncio.run(adapter.update_weights(iter((("weight", torch.ones(2)),))))


def test_verl_remote_replica_weight_sync_requires_shared_staging(monkeypatch):
    register = _verl_register(monkeypatch)
    adapter = register.ATOMRolloutAdapter.__new__(register.ATOMRolloutAdapter)
    adapter._manager = _FakeManager()
    adapter._manager.driver_node_id = "node-a"
    adapter._manager.replica_node_ids = {"node-b"}
    adapter._weight_version = 0
    monkeypatch.delenv("ATOMRL_SHARED_WEIGHT_DIR", raising=False)

    with pytest.raises(RuntimeError, match="ATOMRL_SHARED_WEIGHT_DIR"):
        asyncio.run(adapter.update_weights(iter((("weight", torch.ones(2)),))))


def test_verl_multinode_weight_sync_uses_shared_staging(monkeypatch, tmp_path):
    register = _verl_register(monkeypatch)
    adapter = register.ATOMRolloutAdapter.__new__(register.ATOMRolloutAdapter)
    adapter._manager = _FakeManager()
    adapter._manager.replica_node_ids = {"node-a", "node-b"}
    adapter._weight_version = 0
    monkeypatch.setenv("ATOMRL_SHARED_WEIGHT_DIR", str(tmp_path))

    safetensors_torch = types.ModuleType("safetensors.torch")
    safetensors_torch.save_file = lambda state_dict, path: Path(path).touch()
    safetensors = types.ModuleType("safetensors")
    safetensors.__path__ = []
    safetensors.torch = safetensors_torch
    monkeypatch.setitem(sys.modules, "safetensors", safetensors)
    monkeypatch.setitem(sys.modules, "safetensors.torch", safetensors_torch)

    asyncio.run(adapter.update_weights(iter((("weight", torch.ones(2)),))))

    reloaded = Path(adapter._manager.reloaded[0])
    assert reloaded.parent == tmp_path
    assert not reloaded.exists()


def test_verl_lifecycle_injects_and_detaches_manager(monkeypatch):
    atom_server = importlib.import_module("atomrl.engine.inference.atom_ray_server")
    monkeypatch.setattr(atom_server, "ATOMReplicaManager", _FakeManager)
    lifecycle = importlib.import_module("atomrl.plugin.verl.lifecycle")
    adapter = SimpleNamespace(_manager=None, set_manager=lambda manager: None)
    injected = []
    adapter.set_manager = injected.append

    manager = lifecycle.setup_atom_manager(
        adapter,
        actor_wg=SimpleNamespace(),
        model_path="/models/qwen",
        engine_kwargs={"tensor_parallel_size": 2},
    )
    adapter._manager = manager
    assert injected == [manager]
    assert manager.created

    lifecycle.teardown_atom_manager(adapter)
    assert manager.stopped
    assert adapter._manager is None


def test_legacy_replica_abort_signature_accepts_reject_request():
    source = (
        PROJECT_ROOT / "atomrl" / "plugin" / "verl" / "atom_replica.py"
    ).read_text(encoding="utf-8")
    tree = ast.parse(source)
    method = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "abort_all_requests"
    )
    assert [arg.arg for arg in method.args.args][-1] == "reject_request"
    assert isinstance(method.args.defaults[-1], ast.Constant)
    assert method.args.defaults[-1].value is False


def _fake_safetensors(monkeypatch, written):
    safetensors_torch = types.ModuleType("safetensors.torch")

    def save_file(state_dict, path):
        written.append(Path(path))
        Path(path).touch()

    safetensors_torch.save_file = save_file
    safetensors = types.ModuleType("safetensors")
    safetensors.__path__ = []
    safetensors.torch = safetensors_torch
    monkeypatch.setitem(sys.modules, "safetensors", safetensors)
    monkeypatch.setitem(sys.modules, "safetensors.torch", safetensors_torch)


def test_verl_replica_weight_sync_writes_once_and_reloads_every_server(
    monkeypatch, tmp_path
):
    import ray

    register = _verl_register(monkeypatch)
    written = []
    _fake_safetensors(monkeypatch, written)
    reloaded = []

    class Server:
        def __init__(self, name):
            self.reload_weights_from_path = SimpleNamespace(
                remote=lambda path: _done(reloaded.append((name, path)))
            )
            self.node_id = SimpleNamespace(remote=lambda: _done("n0"))

    async def _resolved(value):
        return value

    def _done(value):
        return _resolved(value)

    lookups = []

    def replica_servers(count):
        lookups.append(count)
        return [Server(0), Server(1)]

    monkeypatch.setattr(register, "_replica_servers", replica_servers)
    monkeypatch.setattr(
        ray, "get_runtime_context", lambda: SimpleNamespace(get_node_id=lambda: "n0")
    )
    monkeypatch.setenv("ATOMRL_SHARED_WEIGHT_DIR", str(tmp_path))
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 4)

    def make_adapter():
        adapter = register.ATOMRolloutAdapter.__new__(register.ATOMRolloutAdapter)
        adapter._manager = None
        adapter._weight_version = 0
        adapter.config = SimpleNamespace(tensor_model_parallel_size=2)
        return adapter

    drained = []

    def weights():
        yield "a", torch.ones(2)
        drained.append("a")
        yield "b", torch.ones(2)
        drained.append("b")

    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 1)
    asyncio.run(make_adapter().update_weights(weights()))
    assert drained == ["a", "b"]
    assert written == [] and reloaded == []

    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    asyncio.run(make_adapter().update_weights(weights()))
    assert lookups == [2]
    version_dir = reloaded[0][1]
    assert Path(version_dir).parent == tmp_path
    assert Path(version_dir).name.startswith("weight_v000001-")
    assert reloaded == [(0, version_dir), (1, version_dir)]
    assert written and all(str(path).startswith(version_dir) for path in written)
    assert not Path(version_dir).exists()


def _replica_servers_for(register, monkeypatch, node_ids, reload):
    import ray

    async def _resolved(value):
        return value

    servers = [
        SimpleNamespace(
            node_id=SimpleNamespace(remote=lambda n=node: _resolved(n)),
            reload_weights_from_path=SimpleNamespace(
                remote=lambda path, i=i: reload(i, path)
            ),
        )
        for i, node in enumerate(node_ids)
    ]
    monkeypatch.setattr(register, "_replica_servers", lambda count: servers)
    monkeypatch.setattr(
        ray, "get_runtime_context", lambda: SimpleNamespace(get_node_id=lambda: "n0")
    )
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: len(servers))
    adapter = register.ATOMRolloutAdapter.__new__(register.ATOMRolloutAdapter)
    adapter._manager = None
    adapter._weight_version = 0
    adapter.config = SimpleNamespace(tensor_model_parallel_size=1)
    return adapter


def test_verl_replica_count_follows_the_rollout_layout(monkeypatch):
    register = _verl_register(monkeypatch)
    config = SimpleNamespace(
        tensor_model_parallel_size=2,
        data_parallel_size=1,
        pipeline_model_parallel_size=1,
    )
    assert register._expected_replicas(config, 8) == 4
    with pytest.raises(RuntimeError, match="whole ATOM replicas"):
        register._expected_replicas(config, 7)


def test_verl_replica_lookup_fails_on_a_missing_replica(monkeypatch):
    register = _verl_register(monkeypatch)
    replica = types.ModuleType("atomrl.plugin.verl.atom_replica")
    replica.SERVER_NAMESPACE = "atomrl"
    replica.server_name = lambda rank: f"job7-{rank}"
    monkeypatch.setitem(sys.modules, "atomrl.plugin.verl.atom_replica", replica)
    alive = {"job7-0", "job7-2"}
    looked_up = []

    def get_actor(name, namespace):
        looked_up.append((name, namespace))
        if name not in alive:
            raise ValueError(name)
        return name

    ray = types.ModuleType("ray")
    ray.get_actor = get_actor
    monkeypatch.setitem(sys.modules, "ray", ray)

    with pytest.raises(RuntimeError, match=r"replicas \[1\] of 3"):
        register._replica_servers(3)
    assert [name for name, _ in looked_up] == ["job7-0", "job7-1", "job7-2"]
    alive.add("job7-1")
    assert register._replica_servers(3) == ["job7-0", "job7-1", "job7-2"]


@pytest.mark.parametrize("node_ids", (["n0", "n1"], ["n1"]))
def test_verl_replica_weight_sync_off_node_requires_shared_staging(
    monkeypatch, node_ids
):
    register = _verl_register(monkeypatch)
    written = []
    _fake_safetensors(monkeypatch, written)
    monkeypatch.delenv("ATOMRL_SHARED_WEIGHT_DIR", raising=False)

    async def reload(i, path):
        raise AssertionError("no reload without shared staging")

    adapter = _replica_servers_for(register, monkeypatch, node_ids, reload)
    drained = []

    def weights():
        yield "a", torch.ones(2)
        drained.append("a")

    with pytest.raises(RuntimeError, match="ATOMRL_SHARED_WEIGHT_DIR"):
        asyncio.run(adapter.update_weights(weights()))
    assert drained == ["a"]
    assert written == []


def test_verl_replica_weight_sync_keeps_checkpoint_until_every_reload_settles(
    monkeypatch, tmp_path
):
    register = _verl_register(monkeypatch)
    _fake_safetensors(monkeypatch, [])
    monkeypatch.setenv("ATOMRL_SHARED_WEIGHT_DIR", str(tmp_path))
    seen = []

    async def reload(i, path):
        if i == 0:
            raise RuntimeError("replica 0 failed")
        await asyncio.sleep(0.05)
        seen.append(Path(path).exists())

    adapter = _replica_servers_for(register, monkeypatch, ["n0", "n0"], reload)
    with pytest.raises(RuntimeError, match="replica 0 failed"):
        asyncio.run(adapter.update_weights(iter([("a", torch.ones(2))])))
    assert seen == [True]
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("failure", ("makedirs", "temporary-directory"))
def test_verl_replica_weight_sync_drains_stream_when_staging_creation_fails(
    monkeypatch, failure
):
    register = _verl_register(monkeypatch)

    async def reload(i, path):
        raise AssertionError("no reload when staging creation fails")

    adapter = _replica_servers_for(register, monkeypatch, ["n0"], reload)
    drained = []

    def weights():
        yield "a", torch.ones(2)
        drained.append("a")

    if failure == "makedirs":
        monkeypatch.setattr(
            register.os,
            "makedirs",
            lambda *args, **kwargs: (_ for _ in ()).throw(OSError("disk full")),
        )
    else:
        monkeypatch.setattr(
            tempfile,
            "TemporaryDirectory",
            lambda *args, **kwargs: (_ for _ in ()).throw(OSError("disk full")),
        )

    with pytest.raises(OSError, match="disk full"):
        asyncio.run(adapter.update_weights(weights()))
    assert drained == ["a"]


def test_verl_replica_forwards_only_named_quantization():
    source = (
        PROJECT_ROOT / "atomrl" / "plugin" / "verl" / "atom_replica.py"
    ).read_text(encoding="utf-8")
    tree = ast.parse(source)
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_quantization_name"
    )
    namespace = {"Any": object, "Mapping": dict}
    code = compile(ast.Module(body=[function], type_ignores=[]), "q", "exec")
    exec(code, namespace)  # noqa: S102 -- the module imports verl at load time
    name = namespace["_quantization_name"]

    assert name(None) is None
    assert name("") is None
    assert name("fp8") == "fp8"
    assert name({"method": "fp8"}) == "fp8"
    assert name(SimpleNamespace(method=None, name=None, quant_method=None)) is None
    assert name(SimpleNamespace(method="ptpc_fp8")) == "ptpc_fp8"


def _install_rollout_host(monkeypatch, framework, filter_module=None):
    package = types.ModuleType(framework)
    package.__path__ = []
    rollout = types.ModuleType(f"{framework}.rollout")
    rollout.__path__ = []
    base_types = types.ModuleType(f"{framework}.rollout.base_types")
    base_types.RolloutFnTrainOutput = lambda samples: SimpleNamespace(samples=samples)
    utils = types.ModuleType(f"{framework}.utils")
    utils.__path__ = []
    processing = types.ModuleType(f"{framework}.utils.processing_utils")
    processing.load_tokenizer = lambda *args, **kwargs: SimpleNamespace(
        decode=lambda tokens, **decode_kwargs: "ok"
    )
    reward_module = types.ModuleType(f"{framework}.rollout.rm_hub")

    async def batched_async_rm(_args, samples):
        return [float(sample.index % 2) for sample in samples]

    reward_module.batched_async_rm = batched_async_rm
    async_utils = types.ModuleType(f"{framework}.utils.async_utils")
    async_utils.run = asyncio.run
    modules = [
        (framework, package),
        (f"{framework}.rollout", rollout),
        (f"{framework}.rollout.base_types", base_types),
        (f"{framework}.utils", utils),
        (f"{framework}.utils.processing_utils", processing),
        (f"{framework}.utils.async_utils", async_utils),
        (f"{framework}.rollout.rm_hub", reward_module),
    ]
    if filter_module is not None:
        modules.append(("atomrl_test_filters", filter_module))
    for name, module in modules:
        monkeypatch.setitem(sys.modules, name, module)
    ray = types.ModuleType("ray")
    ray.get = lambda refs: refs
    monkeypatch.setitem(sys.modules, "ray", ray)


class _HostSample:
    class Status:
        COMPLETED = "completed"
        TRUNCATED = "truncated"

    def __init__(self, index):
        self.index = index
        self.prompt = "q"
        self.tokens = [index]
        self.reward = None


def test_dynamic_sampling_oversamples_until_the_batch_is_full(monkeypatch):
    filters = types.ModuleType("atomrl_test_filters")
    filter_calls = []

    def keep_mixed(args, group):
        filter_calls.append([sample.index for sample in group])
        rewards = {sample.reward for sample in group}
        return SimpleNamespace(keep=len(rewards) > 1)

    filters.keep_mixed = keep_mixed
    _install_rollout_host(monkeypatch, "slime", filters)
    hooks = importlib.import_module("atomrl.plugin.slime.hooks")

    def generate_group(**kwargs):
        return [
            {"token_ids": [7], "text": "ok", "logprobs": [-0.1]}
            for _ in range(kwargs["num_generations"])
        ]

    manager = _FakeManager()
    manager.servers = [
        SimpleNamespace(generate_group=SimpleNamespace(remote=generate_group))
    ]
    rounds = iter(
        [
            # One mixed group per round: rewards are index % 2.
            [[_HostSample(2), _HostSample(4)], [_HostSample(1), _HostSample(2)]],
            [[_HostSample(3), _HostSample(4)], [_HostSample(5), _HostSample(7)]],
        ]
    )
    requested = []

    def get_samples(count):
        requested.append(count)
        return next(rounds)

    args = SimpleNamespace(
        _atomrl_atom_manager=manager,
        hf_checkpoint="/models/qwen",
        rollout_batch_size=2,
        over_sampling_batch_size=2,
        rollout_max_response_len=8,
        dynamic_sampling_filter_path=SimpleNamespace(
            path="atomrl_test_filters.keep_mixed"
        ),
        group_rm=False,
    )
    result = hooks.generate_rollout(
        args, 1, SimpleNamespace(get_samples=get_samples), evaluation=False
    )

    assert requested == [2, 2]
    assert [[s.index for s in group] for group in result.samples] == [[1, 2], [3, 4]]
    assert filter_calls == [[2, 4], [1, 2], [3, 4]]


def test_dynamic_sampling_fails_loudly_when_rounds_run_out(monkeypatch):
    filters = types.ModuleType("atomrl_test_filters")
    filters.reject = lambda args, group: SimpleNamespace(keep=False)
    _install_rollout_host(monkeypatch, "slime", filters)
    monkeypatch.setenv("ATOMRL_PLUGIN_MAX_SAMPLING_ROUNDS", "2")
    hooks = importlib.import_module("atomrl.plugin.slime.hooks")
    manager = _FakeManager()
    manager.servers = [
        SimpleNamespace(
            generate_group=SimpleNamespace(
                remote=lambda **kwargs: [{"token_ids": [7]}] * kwargs["num_generations"]
            )
        )
    ]
    args = SimpleNamespace(
        _atomrl_atom_manager=manager,
        hf_checkpoint="/models/qwen",
        rollout_batch_size=1,
        rollout_max_response_len=8,
        dynamic_sampling_filter_path="atomrl_test_filters.reject",
        group_rm=False,
    )
    with pytest.raises(RuntimeError, match="kept 0 of 1 groups after 2 rounds"):
        hooks.generate_rollout(
            args,
            1,
            SimpleNamespace(get_samples=lambda count: [[_HostSample(1)]]),
            evaluation=False,
        )
    assert manager.slept


def test_dapo_overlong_penalty_shapes_then_normalizes_per_group():
    dapo_reward = importlib.import_module("atomrl.plugin.dapo_reward")

    class Sample:
        def __init__(self, reward, response_length, group_index=None):
            self.reward = {"score": reward}
            self.response_length = response_length
            self.group_index = group_index

        def get_reward_value(self, args):
            return self.reward[args.reward_key]

    args = SimpleNamespace(
        reward_key="score", rollout_max_response_len=4096, n_samples_per_prompt=2
    )
    assert dapo_reward.overlong_penalty(3584, 4096) == 0.0
    assert dapo_reward.overlong_penalty(3840, 4096) == -0.5
    assert dapo_reward.overlong_penalty(4096, 4096) == -1.0

    samples = [Sample(1.0, 100), Sample(1.0, 4096), Sample(-1.0, 10), Sample(-1.0, 10)]
    raw, rewards = dapo_reward.overlong_reward_post_process(args, samples)

    assert raw == [1.0, 1.0, -1.0, -1.0]
    # Group one becomes [1.0, 0.0] before centering; group two has no spread.
    assert rewards[0] == pytest.approx(0.5 / (2**0.5 / 2 + 1e-6))
    assert rewards[1] == pytest.approx(-rewards[0])
    assert rewards[2:] == [0.0, 0.0]


def test_megatron_init_starts_atom_rollout_for_its_framework(monkeypatch):
    hooks = importlib.import_module("atomrl.plugin._megatron_hooks")
    weight_sync = importlib.import_module("atomrl.plugin._weight_sync")
    atom_service = importlib.import_module("atomrl.plugin._atom_service")
    monkeypatch.setattr(hooks, "_fp8_manager", None)
    monkeypatch.delenv("ATOMRL_PLUGIN_TRAIN_FP8", raising=False)
    calls = []
    monkeypatch.setattr(
        weight_sync, "install", lambda framework: calls.append(framework)
    )
    monkeypatch.setattr(
        atom_service,
        "start_from_trainer",
        lambda model, kwargs, **options: calls.append((model, kwargs, options)),
    )
    args = SimpleNamespace(
        hf_checkpoint="/models/a3b",
        seed=10086,
        rollout_max_prompt_len=2048,
        rollout_max_response_len=4096,
        rollout_num_gpus_per_engine=1,
    )

    monkeypatch.delenv("ATOMRL_PLUGIN_ROLLOUT", raising=False)
    hooks.megatron_init(args, "vime")
    assert calls == []

    monkeypatch.setenv("ATOMRL_PLUGIN_ROLLOUT", "atom")
    monkeypatch.setenv("ATOMRL_PLUGIN_ATOM_GPU_MEMORY_UTILIZATION", "0.3")
    hooks.megatron_init(args, "vime")
    framework, (model, engine_kwargs, options) = calls
    assert framework == "vime"
    assert model == "/models/a3b"
    assert engine_kwargs["max_model_len"] == 6144
    assert engine_kwargs["gpu_memory_utilization"] == 0.3
    assert engine_kwargs["tensor_parallel_size"] == 1
    assert options == {"max_concurrency": 64, "base_seed": 10086}


def _install_fake_actor(monkeypatch, framework, actor_cls, extra_modules=()):
    package = types.ModuleType(framework)
    package.__path__ = []
    actor_module = types.ModuleType(f"{framework}.backends.megatron_utils.actor")
    events = []
    actor_module.MegatronTrainRayActor = actor_cls
    actor_module.reload_process_groups = lambda: events.append("reload_groups")
    actor_module.destroy_process_groups = lambda: events.append("destroy_groups")
    monkeypatch.setitem(sys.modules, framework, package)
    monkeypatch.setitem(
        sys.modules, f"{framework}.backends.megatron_utils.actor", actor_module
    )
    for name, module in extra_modules:
        monkeypatch.setitem(sys.modules, name, module)
    return events


@pytest.mark.parametrize("post_write", (None, "host.publish_to_object_store"))
@pytest.mark.parametrize("framework", ("slime", "vime"))
def test_disk_weight_sync_reloads_atom_after_the_host_export(
    monkeypatch, framework, post_write
):
    weight_sync = importlib.import_module("atomrl.plugin._weight_sync")
    atom_service = importlib.import_module("atomrl.plugin._atom_service")

    class Updater:
        weight_version = 0

        def update_weights(self):
            self.weight_version += 1
            events.append(("export", self.weight_version))

    class Actor:
        def update_weights(self):
            raise AssertionError("the host's engine hand-off must be replaced")

    events = _install_fake_actor(monkeypatch, framework, Actor)
    monkeypatch.setattr(
        atom_service,
        "reload_on_rank_zero",
        lambda path: events.append(("reload", path)),
    )
    monkeypatch.setattr(
        weight_sync,
        "_wait_for_reload",
        lambda error=None: events.append("barrier"),
    )
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(
        weight_sync.shutil,
        "rmtree",
        lambda path, ignore_errors=False: events.append(("remove", str(path))),
    )
    weight_sync.install(framework)
    weight_sync.install(framework)

    actor = Actor()
    actor.args = SimpleNamespace(
        debug_train_only=False,
        debug_rollout_only=False,
        update_weight_transport="disk",
        update_weight_disk_dir="/dev/shm/w",
        custom_update_weight_post_write_path=post_write,
        offload_train=False,
    )
    actor.weight_updater = Updater()
    actor.update_weights()

    version_dir = str(Path("/dev/shm/w") / "weight_v000001")
    assert events == [
        ("export", 1),
        ("reload", version_dir),
        "barrier",
        ("remove", version_dir),
    ]

    actor.args.update_weight_mode = "delta"
    with pytest.raises(RuntimeError, match="disk-delta"):
        actor.update_weights()
    del actor.args.update_weight_mode

    actor.args.update_weight_transport = "nccl"
    with pytest.raises(RuntimeError, match="update-weight-transport disk"):
        actor.update_weights()


def test_reload_wait_outlasts_the_host_distributed_timeout(monkeypatch):
    weight_sync = importlib.import_module("atomrl.plugin._weight_sync")
    events = []
    monkeypatch.setattr(
        torch.distributed,
        "new_group",
        lambda **kw: events.append(("new", kw["backend"], kw["timeout"])) or "g",
    )
    monkeypatch.setattr(
        torch.distributed,
        "barrier",
        lambda group=None: events.append(("barrier", group)),
    )
    monkeypatch.setattr(
        torch.distributed,
        "broadcast_object_list",
        lambda objects, src, group=None: events.append(
            ("broadcast", list(objects), src, group)
        ),
    )
    monkeypatch.setattr(
        torch.distributed,
        "destroy_process_group",
        lambda group=None: events.append(("destroy", group)),
    )
    monkeypatch.setenv("ATOMRL_PLUGIN_RELOAD_TIMEOUT_S", "3600")

    weight_sync._wait_for_reload()

    assert events == [
        ("new", "gloo", datetime.timedelta(hours=1)),
        ("broadcast", [None], 0, "g"),
        ("barrier", "g"),
        ("destroy", "g"),
    ]


@pytest.mark.parametrize("rank", (0, 1))
def test_reload_failure_reaches_every_rank(monkeypatch, rank):
    weight_sync = importlib.import_module("atomrl.plugin._weight_sync")
    atom_service = importlib.import_module("atomrl.plugin._atom_service")
    seen = []

    def reload(path):
        if rank == 0:
            raise OSError("reload failed")

    monkeypatch.setattr(atom_service, "reload_on_rank_zero", reload)
    monkeypatch.setattr(
        weight_sync,
        "_wait_for_reload",
        lambda error=None: seen.append(error) or "OSError: reload failed",
    )
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: rank)

    with pytest.raises(
        RuntimeError, match="ATOM reload failed.*OSError: reload failed"
    ):
        weight_sync._reload_and_remove("/weights/v1")
    assert seen == ["OSError: reload failed" if rank == 0 else None]


def _write_fake_host_package(root, framework):
    package = root / framework / "backends" / "megatron_utils"
    package.mkdir(parents=True)
    for directory in (root / framework, root / framework / "backends", package):
        (directory / "__init__.py").write_text("", encoding="utf-8")
    (package / "actor.py").write_text(
        "class MegatronTrainRayActor:\n"
        "    def update_weights(self):\n"
        "        return 'host'\n",
        encoding="utf-8",
    )


@pytest.mark.parametrize("enabled", [True, False])
def test_host_import_hook_patches_the_actor_before_ray_loads_it(
    monkeypatch, tmp_path, enabled
):
    import_hook = importlib.import_module("atomrl.plugin._host_import_hook")
    weight_sync = importlib.import_module("atomrl.plugin._weight_sync")
    _write_fake_host_package(tmp_path, "vime")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    for name in [m for m in sys.modules if m == "vime" or m.startswith("vime.")]:
        monkeypatch.delitem(sys.modules, name)
    installed = []

    def install(framework):
        actor_module = sys.modules[f"{framework}.backends.megatron_utils.actor"]
        actor_module.MegatronTrainRayActor.update_weights = lambda self: "atom"
        installed.append(framework)

    monkeypatch.setattr(weight_sync, "install", install)
    if enabled:
        monkeypatch.setenv("ATOMRL_PLUGIN_ROLLOUT", "atom")
    else:
        monkeypatch.delenv("ATOMRL_PLUGIN_ROLLOUT", raising=False)

    import_hook.install()
    import_hook.install()
    actor_module = importlib.import_module("vime.backends.megatron_utils.actor")

    hooks = [f for f in sys.meta_path if isinstance(f, import_hook.HostActorFinder)]
    assert len(hooks) == (1 if enabled else 0)
    assert installed == (["vime"] if enabled else [])
    assert actor_module.MegatronTrainRayActor().update_weights() == (
        "atom" if enabled else "host"
    )


def test_host_import_hook_pth_installs_the_hook_at_startup(tmp_path):
    import_hook = importlib.import_module("atomrl.plugin._host_import_hook")

    path = import_hook.write_pth(str(tmp_path))

    assert path.name == import_hook.PTH_NAME
    assert path.read_text(encoding="utf-8") == (
        "import atomrl.plugin._host_import_hook as _h; _h.install()\n"
    )


def test_miles_weight_sync_exports_hf_and_reloads_atom(monkeypatch, tmp_path):
    weight_sync = importlib.import_module("atomrl.plugin._weight_sync")
    atom_service = importlib.import_module("atomrl.plugin._atom_service")
    train_actor = types.ModuleType("miles.ray.train_actor")

    class WeightUpdateOutput:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    train_actor.WeightUpdateOutput = WeightUpdateOutput

    class Actor:
        def update_weights(
            self, info, debug_weight_update_id, rollout_id, export_dir=None
        ):
            raise AssertionError("the host's engine hand-off must be replaced")

        def export_hf(self, rollout_id, path):
            Path(path).mkdir(parents=True, exist_ok=True)
            events.append(("export", rollout_id, path))

    events = _install_fake_actor(
        monkeypatch, "miles", Actor, [("miles.ray.train_actor", train_actor)]
    )
    monkeypatch.setattr(
        atom_service,
        "reload_on_rank_zero",
        lambda path: events.append(("reload", path)),
    )
    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)
    monkeypatch.setattr(
        torch.distributed, "broadcast_object_list", lambda objects, src: None
    )
    monkeypatch.setattr(
        weight_sync,
        "_wait_for_reload",
        lambda error=None: events.append("barrier"),
    )
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(atom_service, "_trainer_node_ids", frozenset({"n0", "n1"}))
    monkeypatch.delenv("ATOMRL_PLUGIN_WEIGHT_DIR", raising=False)
    weight_sync.install("miles")

    actor = Actor()
    actor.args = SimpleNamespace(offload_train=False)
    actor._asleep = False
    actor._heartbeat = SimpleNamespace(bump=lambda: None)
    with pytest.raises(RuntimeError, match="ATOMRL_PLUGIN_WEIGHT_DIR"):
        actor.update_weights(info=None, debug_weight_update_id="u0", rollout_id=3)
    assert events == []

    monkeypatch.setenv("ATOMRL_PLUGIN_WEIGHT_DIR", str(tmp_path))
    output = actor.update_weights(info=None, debug_weight_update_id="u1", rollout_id=4)

    path = events[0][2]
    assert Path(path).parent == tmp_path
    assert Path(path).name.startswith("weight_v000001-")
    assert events == [("export", 4, path), ("reload", path), "barrier"]
    assert not Path(path).exists()
    assert output.weight_version is None
    assert output.debug_weight_update_id == "u1"
    with pytest.raises(NotImplementedError, match="engine-weights export"):
        actor.update_weights(None, "u2", 5, export_dir="/ckpt")


def test_atom_service_reloads_and_keeps_atom_resident_by_default(monkeypatch, tmp_path):
    atom_service = importlib.import_module("atomrl.plugin._atom_service")
    manager = _FakeManager()
    manager.max_concurrency = 64
    service = atom_service.ATOMRolloutService()
    service._manager = manager

    assert service.reload(str(tmp_path)) == 1
    assert manager.events == [
        ("wake", ["weights"]),
        ("reload", str(tmp_path)),
        ("wake", ["kv_cache"]),
    ]

    class Remote:
        def __init__(self, fn):
            self.remote = fn

    calls = []
    handle = SimpleNamespace(
        servers=Remote(lambda: ["s0", "s1"]),
        max_concurrency=Remote(lambda: 64),
        wake=Remote(lambda tags: calls.append(("wake", tags))),
        sleep=Remote(lambda level: calls.append(("sleep", level))),
    )
    ray = types.ModuleType("ray")
    ray.get = lambda value: value
    monkeypatch.setitem(sys.modules, "ray", ray)

    monkeypatch.delenv("ATOMRL_PLUGIN_ATOM_SLEEP", raising=False)
    view = atom_service.ServiceManager(handle)
    assert view.servers == ["s0", "s1"] and view.max_concurrency == 64
    view.wake_all(tags=["weights", "kv_cache"])
    view.sleep_all()
    assert calls == []

    monkeypatch.setenv("ATOMRL_PLUGIN_ATOM_SLEEP", "1")
    view = atom_service.ServiceManager(handle)
    view.wake_all(tags=["weights"])
    view.sleep_all()
    assert calls == [("wake", ["weights"]), ("sleep", 2)]


def test_atom_service_is_scoped_to_the_training_job(monkeypatch):
    atom_service = importlib.import_module("atomrl.plugin._atom_service")
    ray = types.ModuleType("ray")
    ray.get_runtime_context = lambda: SimpleNamespace(get_job_id=lambda: "05000000")
    monkeypatch.setitem(sys.modules, "ray", ray)

    assert atom_service.service_name() == "atomrl-atom-rollout-05000000"


def test_atom_service_rejects_a_second_start_with_another_launch(monkeypatch):
    atom_service = importlib.import_module("atomrl.plugin._atom_service")
    lifecycle = importlib.import_module("atomrl.plugin._lifecycle")
    created = []

    def create(group, model_path, engine_kwargs, **kwargs):
        created.append(model_path)
        return SimpleNamespace(num_replicas=group.num_workers)

    monkeypatch.setattr(lifecycle, "create_atom_manager", create)
    layout = [{"rank": r, "node_id": "n0", "gpu_ids": [str(r)]} for r in range(2)]
    service = atom_service.ATOMRolloutService()

    assert service.start("/models/a", {}, layout) == 2
    assert service.start("/models/a", {}, [dict(i) for i in layout]) == 2
    with pytest.raises(RuntimeError, match="already runs /models/a"):
        service.start("/models/b", {}, layout)
    moved = [dict(layout[0], gpu_ids=["4"]), layout[1]]
    with pytest.raises(RuntimeError, match="refusing /models/a"):
        service.start("/models/a", {}, moved)
    assert created == ["/models/a"]


def test_colocation_group_serves_the_manager_contract():
    atom_service = importlib.import_module("atomrl.plugin._atom_service")
    infos = [{"rank": r, "node_id": "n", "gpu_ids": [str(r)]} for r in range(2)]
    group = atom_service.ColocationWorkerGroup(infos)

    assert group.num_workers == 2
    assert group.execute_all_sync("get_colocation_info") == infos
    with pytest.raises(NotImplementedError):
        group.execute_all_sync("init_model")
    with pytest.raises(ValueError):
        atom_service.ColocationWorkerGroup([])


def _verl_engine_function(name):
    source = (PROJECT_ROOT / "atomrl" / "plugin" / "verl" / "register.py").read_text(
        encoding="utf-8"
    )
    functions = {
        node.name: node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.FunctionDef)
        and node.name in (name, "_left_aligned_mask")
    }
    for function in functions.values():
        function.decorator_list = []
    namespace = {"logger": logging.getLogger("t"), "Any": object}
    body = list(functions.values())
    code = compile(ast.Module(body=body, type_ignores=[]), "s", "exec")
    exec(code, namespace)  # noqa: S102 -- the module imports verl at load time
    return namespace[name]


def _verl_sanitizer():
    return _verl_engine_function("_sanitize_verl_data")


def test_verl_engine_left_pads_jagged_inputs_for_the_packed_forward():
    import torch

    ids = torch.nested.nested_tensor(
        [torch.tensor([5, 6, 7, 4]), torch.tensor([8, 9])], layout=torch.jagged
    )
    plain = _verl_sanitizer()({"input_ids": ids, "use_dynamic_bsz": False})

    assert plain["input_ids"].tolist() == [[5, 6, 7, 4], [0, 0, 8, 9]]
    assert plain["attention_mask"].tolist() == [[1, 1, 1, 1], [0, 0, 1, 1]]
    assert plain["position_ids"].tolist() == [[0, 1, 2, 3], [0, 0, 0, 1]]
    assert plain["use_packed_forward"] is True
    assert plain["_row_index"].tolist() == [0, 1]


def test_verl_engine_returns_outputs_in_verl_jagged_layout():
    import torch

    to_nested = _verl_engine_function("_padded_to_nested")
    # Left-padded [B, S-1] scores for sequences of length 4 and 2 (S=4).
    log_probs = torch.tensor([[0.1, 0.2, 0.3], [0.0, 0.0, 0.5]])

    nested = to_nested({"log_probs": log_probs, "aux": 1.0}, torch.tensor([4, 2]))

    assert nested["aux"] == 1.0
    assert nested["log_probs"].offsets().tolist() == [0, 4, 6]
    assert nested["log_probs"].values().tolist() == pytest.approx(
        [0.1, 0.2, 0.3, 0.0, 0.5, 0.0]
    )
    with pytest.raises(RuntimeError, match="3 rows"):
        to_nested({"log_probs": torch.zeros(3, 3)}, torch.tensor([3, 2]))


def _fake_verl_metric_module(monkeypatch):
    import enum
    import types

    class AggregationType(enum.Enum):
        MEAN = "mean"
        SUM = "sum"

    class Metric:
        def __init__(self, aggregation, value=None):
            self.aggregation = aggregation
            self.values = []
            if value is not None:
                self.append(value)

        def append(self, value):
            if isinstance(value, Metric):
                self.values.extend(value.values)
            elif isinstance(value, list):
                self.values.extend(value)
            else:
                self.values.append(value)

        def init_list(self):
            return Metric(self.aggregation)

    module = types.ModuleType("verl.utils.metric.utils")
    module.AggregationType = AggregationType
    module.Metric = Metric
    monkeypatch.setitem(sys.modules, "verl.utils.metric.utils", module)
    return module


def test_verl_engine_keeps_loss_metrics_as_per_micro_batch_metrics(monkeypatch):
    verl_metric = _fake_verl_metric_module(monkeypatch)
    Metric, Agg = verl_metric.Metric, verl_metric.AggregationType
    sanitize = _verl_engine_function("_sanitize_metrics")
    zero_summed = _verl_engine_function("_zero_summed_metrics")

    padding = zero_summed(
        {
            "actor/pg_loss": Metric(Agg.SUM, 0.5),
            "actor/pg_clipfrac": Metric(Agg.MEAN, 0.2),
        }
    )
    output = sanitize(
        {
            "loss": [0.3, 0.0],
            "metrics": {
                "actor/pg_loss": [Metric(Agg.SUM, 0.3), padding["actor/pg_loss"]],
                "actor/pg_clipfrac": [
                    Metric(Agg.MEAN, 0.1),
                    padding["actor/pg_clipfrac"],
                ],
                "grad_norm": [0.4],
            },
        }
    )

    pg_loss = output["metrics"]["actor/pg_loss"]
    assert isinstance(pg_loss, Metric) and pg_loss.aggregation is Agg.SUM
    assert pg_loss.values == [0.3, 0.0]
    assert output["metrics"]["actor/pg_clipfrac"].values == [0.1, 0.2]
    assert output["metrics"]["grad_norm"] == [[0.4]]
    assert output["loss"] == [[0.3], [0.0]]


@pytest.mark.parametrize("dynamic", [True, False])
def test_verl_engine_honors_use_dynamic_bsz(dynamic):
    import torch

    sanitize = _verl_sanitizer()
    plain = sanitize(
        {
            "input_ids": torch.ones(2, 3, dtype=torch.long),
            "use_dynamic_bsz": dynamic,
            "max_token_len_per_gpu": 6144,
            "micro_batch_size_per_gpu": 1,
        }
    )

    if dynamic:
        assert plain["max_token_len_per_gpu"] == 6144
        assert "micro_batch_size" not in plain
    else:
        assert "max_token_len_per_gpu" not in plain
        assert "max_token_len_per_gpu" not in plain["meta"]
        assert plain["micro_batch_size"] == 1


def test_fsdp_padding_micro_batches_add_no_output_rows():
    import torch
    from atomrl.engine.training.fsdp_engine import FSDP2Engine

    engine = object.__new__(FSDP2Engine)
    real = {"input_ids": torch.ones(2, 3)}
    engine._prepare_micro_batches = lambda data: [
        real,
        dict(real, _padding_micro_batch=True),
    ]
    engine.forward_step = lambda mb, loss_function, forward_only: (
        torch.tensor(0.0),
        {"model_output": {"log_probs": torch.zeros(2, 2)}, "loss": 0.0},
    )

    output = engine.forward_backward_batch({}, None, forward_only=True)

    assert output["model_output"]["log_probs"].shape == (2, 2)
    assert output["loss"] == [0.0, 0.0]
