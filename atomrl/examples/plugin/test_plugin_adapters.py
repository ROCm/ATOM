# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from __future__ import annotations

import ast
import asyncio
import importlib
import sys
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
    assert "miles-plugin-qwen3-8b" in ids
    assert "slime-plugin-contract" in ids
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
        "0.9.1",
        "8707a5a7156223ce1d92c65279e2eed748addb82",
        "fe7037f561910f26ac4eccf9082bc5f4410488f8",
        "8e43d38528aac22fef29d30db7a709041bf257cc",
        "79aa41a884ab0bf65222c94418f6357d3c31192b",
        "rocm/atom-dev:sglang-latest",
    ):
        assert revision in dockerfile
    assert (
        "pip install --no-build-isolation --no-deps -e /workspace/ATOM/atomrl"
        in dockerfile
    )
    assert dockerfile.count(':/workspace/ATOM/atomrl:${PYTHONPATH:-}"') == 3
    assert (
        'PYTHONPATH="/workspace/Megatron-LM:/workspace/ATOM:'
        '/workspace/ATOM/atomrl:${PYTHONPATH:-}"'
    ) in dockerfile
    assert "ENV VIME_ROOT=/workspace/vime" in dockerfile
    assert "ENV MILES_ROOT=/workspace/miles" in dockerfile
    test_script = (PROJECT_ROOT / "examples" / "plugin" / "test.sh").read_text(
        encoding="utf-8"
    )
    assert "--build-arg" not in test_script


def test_miles_launcher_uses_pinned_cli_and_full_checkpoint_sync():
    launcher = (PROJECT_ROOT / "examples" / "plugin" / "miles" / "run.sh").read_text(
        encoding="utf-8"
    )

    for argument in (
        "--rollout-batch-size 128",
        "--micro-batch-size 1",
        "--n-samples-per-prompt 16",
        "--rollout-max-response-len 2048",
        "--advantage-estimator grpo",
        "--save-interval 1",
        "--save-hf",
    ):
        assert argument in launcher
    for obsolete in (
        "--train-micro-batch-size",
        "--num-generation",
        "--max-response-len",
        "--loss-type grpo",
        "--custom-update-weight-post-write-path",
    ):
        assert obsolete not in launcher
    assert "ATOMRL_PLUGIN_TRAIN_FP8=1" in launcher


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
    assert callable(module.custom_update_weight_post_write)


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


@pytest.mark.parametrize("framework", ("vime", "miles", "slime"))
def test_checkpoint_reload_runs_on_rank_zero_only(monkeypatch, framework):
    hooks = importlib.import_module(f"atomrl.plugin.{framework}.hooks")
    manager = _FakeManager()
    args = SimpleNamespace(_atomrl_atom_manager=manager)

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 1)
    hooks.custom_update_weight_post_write(args, "/weights/v1", [])
    assert manager.reloaded == []

    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(Path, "exists", lambda self: True)
    hooks.custom_update_weight_post_write(args, "/weights/v1", [])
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

    hooks.update_weight_post_write(args, "/weights/v1", [])
    assert manager.reloaded == []

    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(Path, "exists", lambda self: True)
    hooks.update_weight_post_write(args, "/weights/v1", [])
    assert manager.reloaded == ["/weights/v1"]


def test_miles_disk_delta_reload_is_rejected(monkeypatch):
    hooks = importlib.import_module("atomrl.plugin.miles.hooks")
    manager = _FakeManager()
    args = SimpleNamespace(
        _atomrl_atom_manager=manager,
        update_weight_transfer_mode="disk-delta",
    )
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

    with pytest.raises(RuntimeError, match="disk-delta"):
        hooks.custom_update_weight_post_write(args, "/weights/v1", [])
    assert manager.reloaded == []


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
        assert kwargs["num_generations"] == 1
        sampling_params = kwargs["sampling_params"]
        observed_sampling_params.append(sampling_params)
        output = next(output_iter)
        if sampling_params.get("logprobs") == 0:
            output["logprobs"] = [-0.25] * len(output["token_ids"])
        return [output]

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
    if framework == "slime":
        assert generated[1].status == Sample.Status.COMPLETED
        assert generated[0] is samples[0]
        assert generated[1] is samples[1]
    if framework in {"miles", "slime"}:
        assert [item.rollout_id for item in generated] == [
            item.index for item in samples
        ]
    else:
        assert generated[0].rollout_id == 7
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

    samples = [Sample(1), Sample(2)]
    result = hooks.generate_rollout(
        args,
        rollout_id=7,
        data_source=SimpleNamespace(get_samples=lambda selector: [samples]),
    )

    assert len(result.samples[0]) == 2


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


def test_verl_weight_sync_uses_scoped_checkpoint(monkeypatch):
    register = importlib.import_module("atomrl.plugin.verl.register")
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


def test_verl_weight_sync_rejects_delta_flush_wire_format():
    register = importlib.import_module("atomrl.plugin.verl.register")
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
    register = importlib.import_module("atomrl.plugin.verl.register")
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
    register = importlib.import_module("atomrl.plugin.verl.register")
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
    register = importlib.import_module("atomrl.plugin.verl.register")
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
    register = importlib.import_module("atomrl.plugin.verl.register")
    adapter = register.ATOMRolloutAdapter.__new__(register.ATOMRolloutAdapter)
    adapter._manager = _FakeManager()
    adapter._manager.replica_node_ids = {"node-a", "node-b"}
    adapter._weight_version = 0
    monkeypatch.delenv("ATOMRL_SHARED_WEIGHT_DIR", raising=False)

    with pytest.raises(RuntimeError, match="ATOMRL_SHARED_WEIGHT_DIR"):
        asyncio.run(adapter.update_weights(iter((("weight", torch.ones(2)),))))


def test_verl_remote_replica_weight_sync_requires_shared_staging(monkeypatch):
    register = importlib.import_module("atomrl.plugin.verl.register")
    adapter = register.ATOMRolloutAdapter.__new__(register.ATOMRolloutAdapter)
    adapter._manager = _FakeManager()
    adapter._manager.driver_node_id = "node-a"
    adapter._manager.replica_node_ids = {"node-b"}
    adapter._weight_version = 0
    monkeypatch.delenv("ATOMRL_SHARED_WEIGHT_DIR", raising=False)

    with pytest.raises(RuntimeError, match="ATOMRL_SHARED_WEIGHT_DIR"):
        asyncio.run(adapter.update_weights(iter((("weight", torch.ones(2)),))))


def test_verl_multinode_weight_sync_uses_shared_staging(monkeypatch, tmp_path):
    register = importlib.import_module("atomrl.plugin.verl.register")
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
