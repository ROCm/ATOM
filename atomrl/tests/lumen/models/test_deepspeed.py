# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU contracts for the optional DeepSpeed integration."""

import argparse
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from atomrl.lumen.config import LumenConfig
from torch import nn


def _ds_config(stage=2, **zero_kwargs):
    return {
        "bf16": {"enabled": True},
        "zero_optimization": {"stage": stage, **zero_kwargs},
    }


def _args(**overrides):
    values = {
        "micro_batch_size": 2,
        "gradient_accumulation_steps": 4,
        "zero_stage": 2,
        "max_grad_norm": 1.0,
        "log_interval": 5,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.mark.parametrize("stage", [1, 2, 3])
def test_validate_accepts_supported_zero_stages(stage):
    from atomrl.lumen.models.deepspeed import validate_deepspeed_quant_config

    validate_deepspeed_quant_config(
        LumenConfig(
            format="fp8_e4m3",
            scaling="none" if stage == 3 else "dynamic",
        ),
        _ds_config(stage),
    )


@pytest.mark.parametrize(
    "config",
    [
        {},
        {"zero_optimization": {}},
        {"zero_optimization": {"stage": 0}},
        {"zero_optimization": {"stage": 4}},
    ],
)
def test_get_zero_stage_rejects_missing_or_unsupported_stage(config):
    from atomrl.lumen.models.deepspeed import get_zero_stage

    with pytest.raises(ValueError, match="ZeRO stages 1, 2, and 3"):
        get_zero_stage(config)


@pytest.mark.parametrize("stage", [0, 4])
def test_validate_rejects_unvalidated_zero_stages(stage):
    from atomrl.lumen.models.deepspeed import validate_deepspeed_quant_config

    with pytest.raises(ValueError, match="ZeRO stages 1, 2, and 3"):
        validate_deepspeed_quant_config(
            LumenConfig(format="fp8_e4m3", scaling="dynamic"),
            _ds_config(stage),
        )


def test_validate_rejects_offload_and_zero3_fp8():
    from atomrl.lumen.models.deepspeed import validate_deepspeed_quant_config

    with pytest.raises(ValueError, match="offload"):
        validate_deepspeed_quant_config(
            LumenConfig(scaling="dynamic"),
            _ds_config(2, offload_optimizer={"device": "cpu"}),
        )

    with pytest.raises(ValueError, match="ZeRO-3.*BF16 only"):
        validate_deepspeed_quant_config(
            LumenConfig(format="fp8_e4m3", scaling="dynamic"),
            _ds_config(3),
        )


def test_prepare_preserves_model_and_parameter_identity():
    from atomrl.lumen.models.deepspeed import prepare_deepspeed_model

    model = nn.Sequential(nn.Linear(4, 4))
    parameter_ids = {name: id(param) for name, param in model.named_parameters()}
    config = LumenConfig(scaling="none")
    with patch.object(config, "enable", return_value=(None, model)):
        manager, prepared = prepare_deepspeed_model(model, config, _ds_config())

    assert manager is None
    assert prepared is model
    assert {
        name: id(param) for name, param in model.named_parameters()
    } == parameter_ids


def test_prepare_rejects_parameter_replacement():
    from atomrl.lumen.models.deepspeed import prepare_deepspeed_model

    model = nn.Linear(4, 4)
    config = LumenConfig(scaling="none")

    def replace_parameter(module, **kwargs):
        module.weight = nn.Parameter(module.weight.detach().clone())
        return None, module

    with (
        patch.object(config, "enable", side_effect=replace_parameter),
        pytest.raises(RuntimeError, match="Parameter identity"),
    ):
        prepare_deepspeed_model(model, config, _ds_config())


def test_model_provider_uses_zero_init_for_stage3():
    from atomrl.lumen.models.deepspeed import make_lumen_deepspeed_model_provider

    entered = []
    active = []

    class ZeroInit:
        def __init__(self, **kwargs):
            entered.append(kwargs)

        def __enter__(self):
            active.append(True)
            return self

        def __exit__(self, *args):
            active.pop()
            return False

    fake_deepspeed = types.ModuleType("deepspeed")
    fake_deepspeed.zero = SimpleNamespace(Init=ZeroInit)
    model = nn.Linear(4, 4)
    config = LumenConfig(scaling="none")

    def enable(candidate, **kwargs):
        assert active, "model patching must remain inside deepspeed.zero.Init"
        return None, candidate

    with (
        patch.dict(sys.modules, {"deepspeed": fake_deepspeed}),
        patch.object(config, "enable", side_effect=enable),
    ):
        provider = make_lumen_deepspeed_model_provider(
            lambda: model,
            config,
            _ds_config(3),
        )
        _, prepared = provider()

    assert prepared is model
    assert entered[0]["config_dict_or_path"]["zero_optimization"]["stage"] == 3


def test_common_deepspeed_args_own_runtime_options():
    from atomrl.lumen.models.deepspeed import add_common_deepspeed_args

    parser = argparse.ArgumentParser()
    add_common_deepspeed_args(parser)
    defaults = parser.parse_args([])
    args = parser.parse_args(
        [
            "--eval-interval",
            "7",
            "--lr-warmup-steps",
            "3",
            "--no-gradient-checkpointing",
        ]
    )

    assert defaults.gradient_checkpointing is True
    assert args.eval_interval == 7
    assert args.lr_warmup_steps == 3
    assert args.linear_backend == "auto"
    assert args.gradient_checkpointing is False


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash is required")
@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("NPROC_PER_NODE", "0"),
        ("NPROC_PER_NODE", "08"),
        ("MBS", "0"),
        ("GBS", "invalid"),
    ],
)
def test_deepspeed_launcher_rejects_invalid_batch_arithmetic(name, value):
    launcher = (
        Path(__file__).parents[3]
        / "lumen"
        / "examples"
        / "llama2"
        / "run_deepspeed_pretrain_llama2_7b.sh"
    )
    env = {**os.environ, name: value}

    result = subprocess.run(
        ["bash", str(launcher)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 2
    assert f"{name} must be a positive base-10 integer" in result.stderr


def test_zero3_pretrained_provider_avoids_nested_zero_init():
    from atomrl.lumen.models.deepspeed import make_lumen_deepspeed_model_provider

    entered = []

    class ZeroInit:
        def __init__(self, **kwargs):
            entered.append(kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    fake_deepspeed = types.ModuleType("deepspeed")
    fake_deepspeed.zero = SimpleNamespace(Init=ZeroInit)
    model = nn.Linear(4, 4)
    config = LumenConfig(scaling="none")
    args = SimpleNamespace(model_name_or_path="/models/llama")
    with (
        patch.dict(sys.modules, {"deepspeed": fake_deepspeed}),
        patch.object(config, "enable", return_value=(None, model)),
    ):
        provider = make_lumen_deepspeed_model_provider(
            lambda _args: model,
            config,
            _ds_config(3),
        )
        _, prepared = provider(args)

    assert prepared is model
    assert entered == []


def test_model_provider_defers_dp_group_selection_to_deepspeed():
    from atomrl.lumen.models.deepspeed import make_lumen_deepspeed_model_provider

    model = nn.Linear(4, 4)
    config = LumenConfig(scaling="dynamic", reduce_amax=True)
    observed = []

    def enable(candidate, *, dp_group, **kwargs):
        observed.append(dp_group)
        manager = SimpleNamespace(config=config, _dp_group=dp_group)
        return manager, candidate

    with patch.object(config, "enable", side_effect=enable):
        provider = make_lumen_deepspeed_model_provider(
            lambda: model,
            config,
            _ds_config(2),
        )
        manager, _ = provider()

    assert observed == [None]
    assert manager._dp_group is None


def test_build_config_calculates_global_batch_and_bf16():
    from atomrl.lumen.models.deepspeed import build_deepspeed_config

    config = build_deepspeed_config(_args(), world_size=8)

    assert config["train_batch_size"] == 64
    assert config["train_micro_batch_size_per_gpu"] == 2
    assert config["gradient_accumulation_steps"] == 4
    assert config["zero_optimization"]["stage"] == 2
    assert config["bf16"]["enabled"] is True
    assert config["fp16"]["enabled"] is False


def test_initialize_passes_optimizer_scheduler_and_registers_hooks():
    from atomrl.lumen.models.deepspeed import initialize_deepspeed

    model = nn.Linear(4, 4)
    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = MagicMock()
    engine = SimpleNamespace(
        data_parallel_group=None, optimizer=optimizer, module=model
    )
    initialize = MagicMock(return_value=(engine, optimizer, None, scheduler))
    fake_deepspeed = types.ModuleType("deepspeed")
    fake_deepspeed.initialize = initialize
    manager = MagicMock()
    manager.config.reduce_amax = False
    manager.needs_optimizer_step_hook = True

    with (
        patch.dict(sys.modules, {"deepspeed": fake_deepspeed}),
        patch(
            "atomrl.lumen.models.deepspeed.dist.is_initialized",
            return_value=False,
        ),
    ):
        result = initialize_deepspeed(
            model,
            _args(),
            optimizer=optimizer,
            scheduler=scheduler,
            manager=manager,
        )

    assert result == (engine, optimizer, scheduler)
    assert initialize.call_args.kwargs["optimizer"] is optimizer
    assert initialize.call_args.kwargs["lr_scheduler"] is scheduler
    manager.register_fp8_optimizer_hook.assert_called_once_with(optimizer)


def test_quant_hooks_reject_missing_dp_group_for_distributed_amax():
    from atomrl.lumen.models.deepspeed import register_deepspeed_quant_hooks

    manager = MagicMock()
    manager.config.reduce_amax = True
    manager._dp_group = None
    engine = SimpleNamespace(
        data_parallel_group=None,
        optimizer=SimpleNamespace(dp_process_group=None),
    )
    with (
        patch("atomrl.lumen.models.deepspeed.dist.is_initialized", return_value=True),
        patch("atomrl.lumen.models.deepspeed.dist.get_world_size", return_value=2),
        pytest.raises(RuntimeError, match="data-parallel process group"),
    ):
        register_deepspeed_quant_hooks(engine, manager)


def test_hf_mlp_patch_preserves_parameters_and_matches_reference():
    class LlamaMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(4, 8, bias=False)
            self.up_proj = nn.Linear(4, 8, bias=False)
            self.down_proj = nn.Linear(8, 4, bias=False)
            self.act_fn = torch.nn.functional.silu

        def forward(self, hidden_states):
            return self.down_proj(
                self.act_fn(self.gate_proj(hidden_states)) * self.up_proj(hidden_states)
            )

    model = LlamaMLP()
    inputs = torch.randn(2, 3, 4)
    expected = model(inputs)
    parameter_ids = [id(param) for param in model.parameters()]

    activation = types.ModuleType("aiter.ops.triton.fusions.activation")
    activation.fused_silu_mul = MagicMock()
    activation.silu_and_mul_backward = MagicMock()
    with patch.dict(
        sys.modules,
        {"aiter.ops.triton.fusions.activation": activation},
    ):
        LumenConfig._patch_hf_mlp(model)
        patched_forward = model.forward
        LumenConfig._patch_hf_mlp(model)
    actual = model(inputs)

    torch.testing.assert_close(actual, expected)
    assert [id(param) for param in model.parameters()] == parameter_ids
    assert model._lumen_fused_mlp_patched is True
    assert model.forward is patched_forward


def test_bf16_linear_patch_does_not_use_fp8_output_layer_gate(monkeypatch):
    linear_module = types.ModuleType("atomrl.lumen.ops.quantize.linear")
    linear_module.dispatch_gemm = (
        lambda inputs, weight, scaling_type, bias: torch.nn.functional.linear(
            inputs,
            weight,
            bias,
        )
    )
    monkeypatch.setitem(
        sys.modules,
        "atomrl.lumen.ops.quantize.linear",
        linear_module,
    )
    model = nn.Module()
    model.proj = nn.Linear(4, 4)
    model.lm_head = nn.Linear(4, 4)
    model.output_layer = nn.Linear(4, 4)

    LumenConfig(
        scaling="none",
        lumen_linear=True,
        quantize_output_layer=False,
    )._patch_linear(model)

    assert model.proj._lumen_linear_patched is True
    assert model.lm_head._lumen_linear_patched is True
    assert model.output_layer._lumen_linear_patched is True


def test_runtime_patch_verification_requires_calls_after_baseline():
    from atomrl.lumen.models.deepspeed_trainer import DeepSpeedTrainer

    trainer = DeepSpeedTrainer.__new__(DeepSpeedTrainer)
    trainer.args = SimpleNamespace(
        hf_attn_patch=True,
        lumen_fused_rope=False,
        lumen_fused_mlp=False,
        lumen_norm=False,
        lumen_linear=False,
        linear_fp8=False,
    )
    trainer.engine = SimpleNamespace(module=nn.Linear(2, 2))
    trainer.rank = 0
    attention_package = types.ModuleType("atomrl.lumen.ops.attention")
    attention_package.__path__ = []
    hf_patch = types.ModuleType("atomrl.lumen.ops.attention.hf_patch")
    hf_patch.get_sdpa_patch_calls = lambda: 5
    with patch.dict(
        sys.modules,
        {
            "atomrl.lumen.ops.attention": attention_package,
            "atomrl.lumen.ops.attention.hf_patch": hf_patch,
        },
    ):
        trainer._capture_patch_call_baseline(trainer.engine.module)
        with pytest.raises(RuntimeError, match="no training call reached"):
            trainer._verify_runtime_patch_calls()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_deepspeed_lumen_norm_patch_preserves_parameter_identity():
    pytest.importorskip("deepspeed")
    from atomrl.lumen.models.deepspeed import prepare_deepspeed_model

    class LlamaRMSNorm(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(4))
            self.variance_epsilon = 1e-5

        def forward(self, hidden_states):
            variance = hidden_states.float().pow(2).mean(-1, keepdim=True)
            return (hidden_states * torch.rsqrt(variance + self.variance_epsilon)).to(
                hidden_states.dtype
            ) * self.weight

    model = nn.Sequential(LlamaRMSNorm()).cuda().to(torch.bfloat16)
    weight_id = id(model[0].weight)
    prepare_deepspeed_model(
        model,
        LumenConfig(scaling="none", lumen_norm=True),
        _ds_config(),
    )

    assert id(model[0].weight) == weight_id
    model(torch.randn(2, 3, 4, device="cuda", dtype=torch.bfloat16))


def test_training_loader_exhaustion_requires_repeat_corpus():
    from atomrl.lumen.models.deepspeed_trainer import DeepSpeedTrainer

    trainer = DeepSpeedTrainer.__new__(DeepSpeedTrainer)
    trainer.args = SimpleNamespace(repeat_corpus=False)
    trainer.train_loader = []

    with pytest.raises(RuntimeError, match="Training corpus exhausted"):
        trainer._next_batch(iter(()))


def test_train_budget_uses_common_rank_minimum():
    from atomrl.lumen.models.deepspeed_trainer import DeepSpeedTrainer

    trainer = DeepSpeedTrainer.__new__(DeepSpeedTrainer)
    trainer.train_loader = [object()] * 3
    trainer.engine = SimpleNamespace(device=torch.device("cpu"))
    trainer.args = SimpleNamespace(
        repeat_corpus=False,
        max_steps=2,
        gradient_accumulation_steps=2,
    )
    trainer.global_step = 0
    with (
        patch("atomrl.lumen.models.deepspeed_trainer.dist.all_reduce"),
        pytest.raises(ValueError, match="3 common batches available, 4 required"),
    ):
        trainer._validate_train_batch_budget()


def test_resumed_train_budget_subtracts_consumed_batches():
    from atomrl.lumen.models.deepspeed_trainer import DeepSpeedTrainer

    trainer = DeepSpeedTrainer.__new__(DeepSpeedTrainer)
    trainer.train_loader = [object()] * 5
    trainer.engine = SimpleNamespace(device=torch.device("cpu"))
    trainer.args = SimpleNamespace(
        repeat_corpus=False,
        max_steps=2,
        gradient_accumulation_steps=2,
    )
    trainer.global_step = 0
    trainer._resume_batches_in_epoch = 3
    with (
        patch("atomrl.lumen.models.deepspeed_trainer.dist.all_reduce"),
        pytest.raises(ValueError, match="2 common batches available, 4 required"),
    ):
        trainer._validate_train_batch_budget()


def test_repeat_corpus_resume_at_epoch_boundary_starts_next_epoch(tmp_path):
    from atomrl.lumen.models.deepspeed_trainer import DeepSpeedTrainer

    source = DeepSpeedTrainer.__new__(DeepSpeedTrainer)
    source.args = SimpleNamespace(save_dir=str(tmp_path))
    source.global_step = 2
    source.world_size = 1
    source.train_batches_in_epoch = 2
    source._train_epoch_generator_state = None
    source.manager = None
    source.engine = MagicMock()

    def all_gather_object(output, local_state):
        output[0] = local_state

    with patch(
        "atomrl.lumen.models.deepspeed_trainer.dist.all_gather_object",
        side_effect=all_gather_object,
    ):
        source.save_checkpoint()
    client_state = source.engine.save_checkpoint.call_args.kwargs["client_state"]

    trainer = DeepSpeedTrainer.__new__(DeepSpeedTrainer)
    trainer.train_loader = [{"batch": 0}, {"batch": 1}]
    trainer.train_generator = torch.Generator().manual_seed(17)
    trainer.args = SimpleNamespace(
        resume_from_checkpoint="/checkpoint",
        repeat_corpus=True,
        max_steps=3,
        gradient_accumulation_steps=1,
    )
    trainer.rank = 0
    trainer.world_size = 1
    trainer.manager = None
    trainer.engine = MagicMock(device=torch.device("cpu"))
    trainer.engine.load_checkpoint.return_value = (
        "/checkpoint/global_step2",
        client_state,
    )
    trainer._restore_checkpoint()

    with patch("atomrl.lumen.models.deepspeed_trainer.dist.all_reduce"):
        trainer._validate_train_batch_budget()

    data_iter = trainer._new_train_iterator(resume=True)
    batch, _ = trainer._next_batch(data_iter)

    assert batch == {"batch": 0}
    assert trainer.train_batches_in_epoch == 1


def test_failed_checkpoint_restore_raises():
    from atomrl.lumen.models.deepspeed_trainer import DeepSpeedTrainer

    trainer = DeepSpeedTrainer.__new__(DeepSpeedTrainer)
    trainer.args = SimpleNamespace(resume_from_checkpoint="/missing/checkpoint")
    trainer.engine = MagicMock()
    trainer.engine.load_checkpoint.return_value = (None, None)
    trainer.manager = None
    trainer.rank = 0

    with pytest.raises(RuntimeError, match="Failed to load DeepSpeed checkpoint"):
        trainer._restore_checkpoint()


def test_llama31_deepspeed_parser_uses_8b_defaults():
    from atomrl.lumen.models.llama31.deepspeed.pretrain import get_args

    argv = [
        "pretrain_llama31.py",
        "--tokenizer-name-or-path",
        "/tmp/tokenizer",
        "--train-data-path",
        "/tmp/train.jsonl",
    ]
    with patch.object(sys, "argv", argv):
        args = get_args()

    assert args.model_label == "LLaMA3.1"
    assert args.hidden_size == 4096
    assert args.intermediate_size == 14336
    assert args.num_layers == 32
    assert args.num_attention_heads == 32
    assert args.num_key_value_heads == 8
    assert args.vocab_size == 128256
    assert args.seq_length == 8192
    assert args.max_position_embeddings == 131072
    assert args.rope_theta == 500000.0
    assert args.zero_stage == 2


def test_model_entrypoints_reexport_the_shared_deepspeed_trainer():
    from atomrl.lumen.models.deepspeed_trainer import DeepSpeedTrainer as SharedTrainer
    from atomrl.lumen.models.llama2.deepspeed.pretrain import (
        DeepSpeedTrainer as Llama2Trainer,
    )
    from atomrl.lumen.models.llama31.deepspeed.pretrain import (
        DeepSpeedTrainer as Llama31Trainer,
    )

    assert Llama2Trainer is SharedTrainer
    assert Llama31Trainer is SharedTrainer


def test_zero3_pretrained_model_activates_hf_deepspeed_before_loading(monkeypatch):
    from atomrl.lumen.models.llama2.deepspeed.pretrain import build_model

    events = []

    class HfDeepSpeedConfig:
        def __init__(self, config):
            events.append(("hf_deepspeed", config["zero_optimization"]["stage"]))

    class LlamaForCausalLM:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            events.append(("from_pretrained", path))
            model = MagicMock()
            model.config.use_cache = True
            return model

    transformers = types.ModuleType("transformers")
    transformers.LlamaConfig = MagicMock()
    transformers.LlamaForCausalLM = LlamaForCausalLM
    integrations = types.ModuleType("transformers.integrations")
    integrations.HfDeepSpeedConfig = HfDeepSpeedConfig
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "transformers.integrations", integrations)
    args = SimpleNamespace(
        model_name_or_path="/models/llama",
        zero_stage=3,
        _deepspeed_config=_ds_config(3),
        gradient_checkpointing=False,
    )

    build_model(args)

    assert events == [
        ("hf_deepspeed", 3),
        ("from_pretrained", "/models/llama"),
    ]
    assert isinstance(args._hf_deepspeed_config, HfDeepSpeedConfig)


def test_checkpoint_client_state_includes_scaling_and_data_position(tmp_path):
    from atomrl.lumen.models.deepspeed_trainer import DeepSpeedTrainer

    trainer = DeepSpeedTrainer.__new__(DeepSpeedTrainer)
    trainer.args = SimpleNamespace(save_dir=str(tmp_path))
    trainer.global_step = 7
    trainer.world_size = 1
    trainer.train_batches_in_epoch = 3
    trainer._train_epoch_generator_state = torch.tensor([1, 2, 3])
    trainer.manager = MagicMock()
    trainer.manager.state_dict.return_value = {"amax_history": {"x": [1.0]}}
    trainer.engine = MagicMock()

    def all_gather_object(output, local_state):
        output[0] = local_state

    with patch(
        "atomrl.lumen.models.deepspeed_trainer.dist.all_gather_object",
        side_effect=all_gather_object,
    ):
        trainer.save_checkpoint()

    client_state = trainer.engine.save_checkpoint.call_args.kwargs["client_state"]
    assert client_state["global_step"] == 7
    assert client_state["world_size"] == 1
    rank_state = client_state["rank_states"][0]
    assert rank_state["batches_in_epoch"] == 3
    assert rank_state["scaling_manager"]["amax_history"]["x"] == [1.0]


def test_checkpoint_restore_rejects_world_size_change():
    from atomrl.lumen.models.deepspeed_trainer import DeepSpeedTrainer

    trainer = DeepSpeedTrainer.__new__(DeepSpeedTrainer)
    trainer.args = SimpleNamespace(resume_from_checkpoint="/checkpoint")
    trainer.world_size = 2
    trainer.rank = 0
    trainer.manager = None
    trainer.engine = MagicMock()
    trainer.engine.load_checkpoint.return_value = (
        "/checkpoint/global_step7",
        {
            "global_step": 7,
            "world_size": 4,
            "rank_states": {0: {}},
        },
    )

    with pytest.raises(RuntimeError, match="world size 4.*world size is 2"):
        trainer._restore_checkpoint()


def test_checkpoint_restore_checks_world_size_before_empty_rank_state():
    from atomrl.lumen.models.deepspeed_trainer import DeepSpeedTrainer

    trainer = DeepSpeedTrainer.__new__(DeepSpeedTrainer)
    trainer.args = SimpleNamespace(resume_from_checkpoint="/checkpoint")
    trainer.world_size = 2
    trainer.rank = 0
    trainer.manager = None
    trainer.engine = MagicMock()
    trainer.engine.load_checkpoint.return_value = (
        "/checkpoint/global_step7",
        {
            "global_step": 7,
            "world_size": 4,
            "rank_states": {},
        },
    )

    with pytest.raises(RuntimeError, match="world size 4.*world size is 2"):
        trainer._restore_checkpoint()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="ROCm GPU required")
def test_real_deepspeed_bf16_smoke(monkeypatch):
    deepspeed = pytest.importorskip("deepspeed")
    from atomrl.lumen.models.deepspeed import initialize_deepspeed

    zero_stage = int(os.environ.get("ATOMRL_DEEPSPEED_SMOKE_STAGE", "2"))
    for key, value in {
        "RANK": "0",
        "LOCAL_RANK": "0",
        "WORLD_SIZE": "1",
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": "29672",
    }.items():
        monkeypatch.setenv(key, value)

    created_group = not torch.distributed.is_initialized()
    if created_group:
        deepspeed.init_distributed(dist_backend="nccl")
    try:
        torch.cuda.set_device(0)
        model = torch.nn.Linear(4, 4).cuda().to(torch.bfloat16)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        engine, _, _ = initialize_deepspeed(
            model,
            _args(
                micro_batch_size=2,
                gradient_accumulation_steps=1,
                zero_stage=zero_stage,
                deepspeed_fp8_weight_cache=False,
            ),
            optimizer=optimizer,
        )
        inputs = torch.randn(2, 4, device="cuda", dtype=torch.bfloat16)
        loss = engine(inputs).float().square().mean()
        engine.backward(loss)
        engine.step()
        assert torch.isfinite(loss)
    finally:
        if created_group and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="ROCm GPU required",
)
def test_real_deepspeed_zero2_fp8_smoke(monkeypatch):
    deepspeed = pytest.importorskip("deepspeed")
    from atomrl.lumen.models.deepspeed import (
        build_deepspeed_config,
        initialize_deepspeed,
        make_lumen_deepspeed_model_provider,
    )

    for key, value in {
        "RANK": "0",
        "LOCAL_RANK": "0",
        "WORLD_SIZE": "1",
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": "29673",
    }.items():
        monkeypatch.setenv(key, value)

    deepspeed.init_distributed(dist_backend="nccl")
    try:
        torch.cuda.set_device(0)
        args = _args(
            micro_batch_size=2,
            gradient_accumulation_steps=1,
            zero_stage=2,
            deepspeed_fp8_weight_cache=False,
        )
        ds_config = build_deepspeed_config(args, world_size=1)
        provider = make_lumen_deepspeed_model_provider(
            lambda: torch.nn.Linear(128, 128).cuda().to(torch.bfloat16),
            LumenConfig(format="fp8_e4m3", scaling="dynamic"),
            ds_config,
        )
        manager, model = provider()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        engine, _, _ = initialize_deepspeed(
            model,
            args,
            optimizer=optimizer,
            manager=manager,
        )
        inputs = torch.randn(2, 128, device="cuda", dtype=torch.bfloat16)
        loss = engine(inputs).float().square().mean()
        engine.backward(loss)
        engine.step()
        assert torch.isfinite(loss)
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


@pytest.mark.skipif(
    os.environ.get("ATOMRL_DEEPSPEED_DISTRIBUTED_SMOKE") != "1",
    reason="explicit distributed DeepSpeed smoke opt-in required",
)
def test_real_world2_checkpoint_resume_and_dp_amax():
    deepspeed = pytest.importorskip("deepspeed")
    from atomrl.lumen.models.deepspeed import (
        build_deepspeed_config,
        initialize_deepspeed,
        make_lumen_deepspeed_model_provider,
    )

    deepspeed.init_distributed(dist_backend="nccl")
    rank = torch.distributed.get_rank()
    world_size = torch.distributed.get_world_size()
    assert world_size == 2
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    checkpoint_dir = os.environ["ATOMRL_DEEPSPEED_SMOKE_DIR"]
    if rank == 0:
        shutil.rmtree(checkpoint_dir, ignore_errors=True)
    torch.distributed.barrier()

    args = _args(
        micro_batch_size=2,
        gradient_accumulation_steps=1,
        zero_stage=2,
        deepspeed_fp8_weight_cache=False,
    )
    ds_config = build_deepspeed_config(args, world_size=world_size)

    def create_engine():
        config = LumenConfig(
            format="fp8_e4m3",
            scaling="dynamic",
            reduce_amax=True,
        )
        provider = make_lumen_deepspeed_model_provider(
            lambda: torch.nn.Linear(128, 128).cuda().to(torch.bfloat16),
            config,
            ds_config,
        )
        manager, model = provider()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        engine, _, _ = initialize_deepspeed(
            model,
            args,
            optimizer=optimizer,
            manager=manager,
        )
        return engine, manager

    engine, manager = create_engine()
    assert manager._dp_group is not None
    inputs = torch.randn(2, 128, device="cuda", dtype=torch.bfloat16)
    loss = engine(inputs).float().square().mean()
    engine.backward(loss)
    engine.step()
    manager.register_fp8_param("smoke", next(engine.module.parameters()))
    manager.update_amax_value(
        "smoke",
        torch.tensor(float(rank + 1), device="cuda"),
    )
    manager._reduce_fp8_amax_dist()
    assert manager.amax_history["smoke"][-1] == float(world_size)

    local_state = {"scaling_manager": manager.state_dict()}
    gathered_states = [None] * world_size
    torch.distributed.all_gather_object(gathered_states, local_state)
    rank_states = dict(enumerate(gathered_states))
    engine.save_checkpoint(
        checkpoint_dir,
        tag="global_step1",
        client_state={
            "global_step": 1,
            "world_size": world_size,
            "rank_states": rank_states,
        },
    )
    torch.distributed.barrier()

    restored_engine, restored_manager = create_engine()
    load_path, client_state = restored_engine.load_checkpoint(
        checkpoint_dir,
        tag="global_step1",
    )
    assert load_path is not None
    restored_manager.load_state_dict(
        client_state["rank_states"][rank]["scaling_manager"]
    )
    assert restored_manager.amax_history["smoke"][-1] == float(world_size)
    torch.distributed.barrier()
    if rank == 0:
        shutil.rmtree(checkpoint_dir, ignore_errors=True)


@pytest.mark.skipif(
    os.environ.get("ATOMRL_DEEPSPEED_DISTRIBUTED_SMOKE") != "1",
    reason="explicit distributed DeepSpeed smoke opt-in required",
)
def test_real_world2_zero3_pretrained_loading():
    deepspeed = pytest.importorskip("deepspeed")
    from atomrl.lumen.models.deepspeed import (
        build_deepspeed_config,
        initialize_deepspeed,
        make_lumen_deepspeed_model_provider,
    )
    from atomrl.lumen.models.llama2.deepspeed.pretrain import build_model
    from transformers import LlamaConfig, LlamaForCausalLM

    deepspeed.init_distributed(dist_backend="nccl")
    rank = torch.distributed.get_rank()
    world_size = torch.distributed.get_world_size()
    assert world_size == 2
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    model_dir = os.path.join(
        os.environ["ATOMRL_DEEPSPEED_SMOKE_DIR"],
        "tiny-llama",
    )
    if rank == 0:
        shutil.rmtree(model_dir, ignore_errors=True)
        LlamaForCausalLM(
            LlamaConfig(
                hidden_size=128,
                intermediate_size=256,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=4,
                vocab_size=128,
                max_position_embeddings=32,
            )
        ).save_pretrained(model_dir)
    torch.distributed.barrier()

    args = _args(
        model_name_or_path=model_dir,
        gradient_checkpointing=False,
        zero_stage=3,
        deepspeed_fp8_weight_cache=False,
    )
    args._deepspeed_config = build_deepspeed_config(
        args,
        world_size=world_size,
    )
    provider = make_lumen_deepspeed_model_provider(
        build_model,
        LumenConfig(scaling="none"),
        args._deepspeed_config,
    )
    manager, model = provider(args)
    assert manager is None
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    engine, _, _ = initialize_deepspeed(
        model,
        args,
        optimizer=optimizer,
    )
    input_ids = torch.randint(0, 128, (2, 16), device="cuda")
    loss = engine(input_ids=input_ids, labels=input_ids).loss
    engine.backward(loss)
    engine.step()
    assert torch.isfinite(loss)
    torch.distributed.barrier()
    if rank == 0:
        shutil.rmtree(model_dir, ignore_errors=True)
