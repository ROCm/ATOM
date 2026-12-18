# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Every trainer checks one setup entry, ``option_paths.check_setup``, before a
model loads; RLTrainer's, AsyncRLTrainer's and OPDTrainer's refusals are in
their own tests, SpecDistillTrainer's here."""

from __future__ import annotations

from pathlib import Path

import pytest
from atomrl.core.config import AtomRLConfig
from atomrl.trainer.option_paths import TrainerPath, check_setup
from atomrl.trainer.spec_distill_trainer import SpecDistillTrainer
from atomrl.workers.actor_worker import AtomActorWorker

_SDDD = Path(__file__).resolve().parents[2] / "examples" / "SDDD"
_SPEC_DISTILL_CONFIGS = sorted(
    p for p in _SDDD.rglob("*.yaml") if "name: spec_distill" in p.read_text()
)


@pytest.mark.parametrize(
    ("algorithm", "coeff"),
    [
        ("grpo", 0.01),
        ("dapo", 0.02),
        ("ppo", 0.03),
        ("opd", 0.0),
        ("spec_distill", 0.0),
    ],
)
def test_the_reference_kl_coeff_is_the_configured_algorithms_own(
    algorithm, coeff
) -> None:
    cfg = AtomRLConfig()
    cfg.algorithm.grpo.kl_coeff = 0.01
    cfg.algorithm.dapo.kl_coeff = 0.02
    cfg.algorithm.ppo.kl_coeff = 0.03
    cfg.algorithm.name = algorithm
    assert cfg.algorithm.reference_kl_coeff == coeff


def test_an_unknown_algorithm_has_no_reference_kl_coeff_to_default_to() -> None:
    """A misspelled algorithm name used to read as a KL weight of 0."""
    cfg = AtomRLConfig()
    cfg.algorithm.name = "gpro"
    with pytest.raises(ValueError, match="algorithm.name"):
        _ = cfg.algorithm.reference_kl_coeff


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("policy.max_prompt_length", 512),
        ("algorithm.force_on_policy_ratio", True),
        ("policy.lr_warmup_init", 3e-8),
        ("policy.training.megatron_cfg.freeze_moe_router", True),
    ],
)
def test_spec_distill_refuses_an_option_it_would_ignore(option, value) -> None:
    """SpecDistillTrainer reads none of these; it used to run without them and
    say nothing."""
    cfg = AtomRLConfig()
    cfg.algorithm.name = "spec_distill"
    *path, field = option.split(".")
    target = cfg
    for part in path:
        target = getattr(target, part)
    setattr(target, field, value)
    with pytest.raises(ValueError, match=option):
        SpecDistillTrainer(cfg)


def test_the_spec_distill_cases_are_found() -> None:
    assert _SPEC_DISTILL_CONFIGS, _SDDD


@pytest.mark.parametrize("backend", ["atom", "ATOM"])
def test_atom_tp_override_is_refused_before_workers_start(backend) -> None:
    cfg = AtomRLConfig()
    cfg.policy.generation_backend = backend
    atom = cfg.policy.generation.atom_cfg
    path = TrainerPath("rl", rollout="ray_http")
    atom.engine_kwargs["tensor_parallel_size"] = 8
    with pytest.raises(ValueError, match="atom_cfg.engine_kwargs.tensor_parallel_size"):
        check_setup(cfg, path)
    atom.tensor_parallel_size = 8
    check_setup(cfg, path)
    atom.engine_kwargs.clear()
    atom.tensor_parallel_size = 0
    with pytest.raises(ValueError, match="tensor_parallel_size must be positive"):
        check_setup(cfg, path)


@pytest.mark.parametrize(
    "backend", ["megatron", "megatron_native", "megatron-native", "megatron_lumen_dsv4"]
)
def test_megatron_replay_requires_the_switch_the_actor_reads(backend) -> None:
    cfg = AtomRLConfig()
    cfg.policy.training_backend = backend
    path = TrainerPath("rl", rollout="ray_http")
    cfg.moe.r3.rollout_replay = True
    with pytest.raises(ValueError, match="moe.r3.enabled=true"):
        check_setup(cfg, path)
    cfg.moe.r3.rollout_replay = False
    cfg.policy.training.megatron_cfg.moe_enable_routing_replay = True
    with pytest.raises(ValueError, match="moe.r3.enabled=true"):
        check_setup(cfg, path)
    cfg.moe.r3.enabled = True
    check_setup(cfg, path)


def test_megatron_param_offload_needs_an_engine_with_ddp_buffers() -> None:
    cfg = AtomRLConfig()
    meg = cfg.policy.training.megatron_cfg
    meg.param_offload = True
    meg.use_distributed_optimizer = True
    cfg.policy.training_backend = "megatron_native"
    with pytest.raises(ValueError, match="megatron_cfg.param_offload"):
        check_setup(cfg, TrainerPath("rl", megatron_native=True, rollout="ray_http"))
    path = TrainerPath("rl", rollout="ray_http")
    for backend in ("megatron", "megatron_lumen_dsv4"):
        cfg.policy.training_backend = backend
        check_setup(cfg, path)
    meg.use_distributed_optimizer = False
    with pytest.raises(ValueError, match="use_distributed_optimizer=true"):
        check_setup(cfg, path)


@pytest.mark.parametrize("path", _SPEC_DISTILL_CONFIGS, ids=lambda p: p.name)
def test_a_shipped_spec_distill_case_passes_the_setup_checks(
    path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The Kimi K3 configs resolve these through ${oc.env:...}.
    monkeypatch.setenv("MODEL_PATH", "/models/Kimi-K3")
    monkeypatch.setenv("DATASET_PATH", "/data/train.jsonl")
    monkeypatch.setenv("EVAL_FIXED_PATH", "/data/eval_fixed_128.pt")
    monkeypatch.setenv("NUM_STEPS", "1000")
    check_setup(AtomRLConfig.from_yaml(path), TrainerPath("spec_distill"))


def test_the_in_actor_reference_is_refused_with_routing_replay() -> None:
    """R3 replays rollout expert routing on every Megatron forward, and the
    rollout records none for the reference policy, so the in-actor reference
    forward raised at the first step instead of before a model loads. The key
    refused is the one the actor turns into the engine's replay switch."""
    worker = object.__new__(AtomActorWorker)
    worker.config = {
        "moe": {"r3": {"enabled": True}},
        "policy": {"generation_backend": "vllm"},
    }
    engine_config = worker._build_engine_config("megatron_native", {}, {})
    assert engine_config["moe_enable_routing_replay"] is True
    cfg = AtomRLConfig()
    cfg.policy.generation_backend = "vllm"
    cfg.algorithm.name = "grpo"
    cfg.algorithm.grpo.kl_coeff = 0.01
    cfg.controller.ray.ref_in_actor = True
    cfg.moe.r3.enabled = True
    on_ray = TrainerPath("rl", megatron_native=True, rollout="ray_http")
    with pytest.raises(ValueError, match="controller.ray.ref_in_actor"):
        check_setup(cfg, on_ray)
    check_setup(cfg, TrainerPath("rl", megatron_native=True, rollout="engine"))
    cfg.algorithm.grpo.kl_coeff = 0.0
    check_setup(cfg, on_ray)
    cfg.algorithm.grpo.kl_coeff = 0.01
    cfg.moe.r3.enabled = False
    check_setup(cfg, on_ray)


@pytest.mark.parametrize("switch", ["enabled", "rollout_replay"])
def test_routing_replay_needs_room_below_the_sequence_length(switch) -> None:
    """A prompt that fills max_total_sequence_length gets an empty response,
    which has no rollout routing to replay."""
    cfg = AtomRLConfig()
    cfg.policy.max_total_sequence_length = 4096
    cfg.policy.max_prompt_length = 4096
    setattr(cfg.moe.r3, switch, True)
    on_ray = TrainerPath("rl", megatron_native=True, rollout="ray_http")
    with pytest.raises(ValueError, match="moe.r3 with policy.max_prompt_length"):
        check_setup(cfg, on_ray)
    cfg.policy.max_prompt_length = 4095
    check_setup(cfg, on_ray)


@pytest.mark.parametrize(
    "path",
    [TrainerPath("rl", rollout="fifo"), TrainerPath("rl", rollout="engine")],
    ids=["fifo", "engine"],
)
def test_only_the_ray_http_atom_rollout_takes_r3_or_a_dsv4_fp8_actor(path) -> None:
    """The ATOM Ray servers return the routed experts and run the FP8 formats
    the DSV4 actor's fake quant follows; the in-process AtomEngine does neither."""
    on_ray = TrainerPath("rl", rollout="ray_http")
    cfg = AtomRLConfig()
    cfg.policy.generation_backend = "atom"
    cfg.moe.r3.enabled = True
    with pytest.raises(ValueError, match="moe.r3 with policy.generation_backend"):
        check_setup(cfg, path)
    check_setup(cfg, on_ray)
    cfg.moe.r3.enabled = False
    cfg.policy.training_backend = "megatron_lumen_dsv4"
    cfg.quantization.training.fp8 = "e4m3"
    with pytest.raises(ValueError, match="quantization.training.fp8 on megatron_lumen"):
        check_setup(cfg, path)
    check_setup(cfg, on_ray)
