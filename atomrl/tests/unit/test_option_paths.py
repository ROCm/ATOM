# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Every trainer checks one setup entry, ``option_paths.check_setup``, before a
model loads; RLTrainer's, AsyncRLTrainer's and OPDTrainer's refusals are in
their own tests, SpecDistillTrainer's here."""

from __future__ import annotations

import re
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
    # Only RLTrainer's actors offload.
    with pytest.raises(ValueError, match="megatron_cfg.param_offload"):
        check_setup(cfg, TrainerPath("async"))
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


def _dsv4_fp8_actor(
    fp8="e4m3", generation_backend="atom", location="trainer", recipe="blockwise"
):
    cfg = AtomRLConfig()
    cfg.policy.training_backend = "megatron_lumen_dsv4"
    cfg.policy.generation_backend = generation_backend
    cfg.quantization.training.fp8 = fp8
    cfg.quantization.training.fp8_recipe = recipe
    cfg.weight_sync.fp8_quantization_location = location
    return cfg


ON_RAY = TrainerPath("rl", rollout="ray_http")


def test_a_dsv4_fp8_actor_runs_on_the_ray_atom_rollout_with_trainer_fp8() -> None:
    check_setup(_dsv4_fp8_actor(), ON_RAY)


@pytest.mark.parametrize(
    ("cfg", "path"),
    [
        (_dsv4_fp8_actor(), TrainerPath("rl", rollout="fifo")),
        (_dsv4_fp8_actor(), TrainerPath("rl", rollout="engine")),
        (_dsv4_fp8_actor(location=None), ON_RAY),
        (_dsv4_fp8_actor(generation_backend="vllm"), ON_RAY),
        # FP8 to FP8Config, as the DSV4 engine reads it.
        (_dsv4_fp8_actor(fp8="fp8_e4m3", location=None), ON_RAY),
    ],
    ids=["fifo", "engine", "bf16_sync", "vllm", "fp8_e4m3"],
)
def test_a_dsv4_fp8_actor_without_the_checkpoint_format_sync_is_refused(
    cfg, path
) -> None:
    """The ATOM Ray servers run the FP8 formats the DSV4 actor's fake quant
    follows, which the in-process AtomEngine does not set, and take the
    trainer's FP8 weights only in the checkpoint's format."""
    with pytest.raises(ValueError, match="quantization.training.fp8 on megatron_lumen"):
        check_setup(cfg, path)


@pytest.mark.parametrize("fp8", [None, "bf16", "hybrid"])
def test_a_dsv4_actor_that_fp8config_reads_as_bf16_needs_no_fp8_sync(fp8) -> None:
    check_setup(
        _dsv4_fp8_actor(fp8=fp8, location=None), TrainerPath("rl", rollout="engine")
    )


def _rollout_bf16_keep_out(cfg, end):
    setattr(cfg.quantization.rollout, f"num_{end}_layers_in_bf16", 2)
    return cfg


def _training_bf16_keep_out(cfg, end):
    setattr(cfg.quantization.training, f"num_{end}_layers_in_bf16", 2)
    return cfg


@pytest.mark.parametrize(
    "cfg",
    [
        _dsv4_fp8_actor(fp8="e5m2"),
        _dsv4_fp8_actor(fp8="hybrid_fp8"),
        _dsv4_fp8_actor(fp8="e4m3", recipe="tensorwise"),
        _training_bf16_keep_out(_dsv4_fp8_actor(), "first"),
        _training_bf16_keep_out(_dsv4_fp8_actor(), "last"),
        _rollout_bf16_keep_out(_dsv4_fp8_actor(), "first"),
    ],
    ids=[
        "e5m2",
        "hybrid_fp8",
        "tensorwise",
        "first_layers_bf16",
        "last_layers_bf16",
        "rollout_first_layers_bf16",
    ],
)
def test_a_dsv4_fp8_actor_off_the_checkpoints_recipe_is_refused(cfg) -> None:
    """DSV4 trains e4m3 with blockwise scales and every layer in FP8, as its
    rollout checkpoint stores the weights; a BF16 keep-out (2 layers here) is
    refused by the keep-out check alone, since the recipe comparison is made
    without keep-outs."""
    with pytest.raises(ValueError, match="DSV4 FP8 training is e4m3 with blockwise"):
        check_setup(cfg, ON_RAY)


def test_a_dsv4_fp8_actors_training_keep_out_overrides_the_rollouts() -> None:
    cfg = _rollout_bf16_keep_out(_dsv4_fp8_actor(fp8="fp8"), "first")
    cfg.quantization.training.num_first_layers_in_bf16 = 0
    check_setup(cfg, ON_RAY)


def _checkpoint_format_sync(**changes):
    """A Megatron actor's BF16 training with a checkpoint-format sync."""
    cfg = AtomRLConfig()
    cfg.policy.model_name = "/ckpt/fp8"
    cfg.policy.generation_backend = "atom"
    cfg.weight_sync.fp8_quantization_location = "trainer"
    for name, value in changes.items():
        *path, field = name.split(".")
        target = cfg
        for part in path:
            target = getattr(target, part)
        setattr(target, field, value)
    return cfg


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"policy.draft.enabled": True}, "set policy.draft.enabled=false"),
        ({"weight_sync.backend": "rdma"}, "weight_sync.backend='auto'; got 'rdma'"),
        ({"controller.ray.rollout.num_workers": 8}, "runs the rollout on separate"),
        ({"policy.generation.vllm_cfg.use_shm": True}, "set vllm_cfg.use_shm=false"),
        (
            {"policy.generation.atom_cfg.engine_kwargs": {"model": "/ckpt/bf16"}},
            "not of the atom_cfg.engine_kwargs model ('/ckpt/bf16')",
        ),
    ],
    ids=["draft", "rdma", "separated", "shm", "model_override"],
)
def test_a_checkpoint_format_sync_the_config_cannot_carry_is_refused(
    changes, match
) -> None:
    with pytest.raises(ValueError, match=re.escape(match)):
        check_setup(_checkpoint_format_sync(**changes), ON_RAY)


def test_a_checkpoint_format_sync_the_config_can_carry_is_accepted() -> None:
    check_setup(
        _checkpoint_format_sync(
            **{"policy.generation.atom_cfg.engine_kwargs": {"model": "/ckpt/fp8"}}
        ),
        ON_RAY,
    )


@pytest.mark.parametrize(
    "changes",
    [{"weight_sync.fp8_quantization_location": None}, {"weight_sync.enabled": False}],
    ids=["bf16_sync", "no_weight_sync"],
)
def test_only_a_trainer_quantized_sync_is_checked_so(changes) -> None:
    """A BF16 sync, or no weight sync, takes any backend, separated workers,
    shared memory and an engine_kwargs model."""
    cfg = _checkpoint_format_sync(
        **{
            "weight_sync.backend": "shared_folder",
            "controller.ray.rollout.num_workers": 8,
            "policy.generation.vllm_cfg.use_shm": True,
            "policy.generation.atom_cfg.engine_kwargs": {"model": "/ckpt/bf16"},
            "policy.generation.vllm_cfg.sleep_level": 1,
            **changes,
        }
    )
    check_setup(cfg, ON_RAY)


def test_a_trainer_quantized_atom_sync_off_the_ray_http_rollout_is_refused() -> None:
    with pytest.raises(ValueError, match="only on RLTrainer's Ray HTTP rollout"):
        check_setup(_checkpoint_format_sync(), TrainerPath("rl", rollout="engine"))
