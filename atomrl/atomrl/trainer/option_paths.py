# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Which training paths honour the NeMo-RL GRPO options, in one table.

Every trainer (RLTrainer, AsyncRLTrainer, OPDTrainer, SpecDistillTrainer)
calls ``check_setup`` before any model loads: an option set on a path that
would ignore it, or apply it wrongly, is refused, and so is a reference-KL
estimator the loss cannot form.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from atomrl.core.config import MEGATRON_NATIVE_ONLY_OPTIONS, AtomRLConfig


@dataclass(frozen=True)
class TrainerPath:
    """Where a run trains and rolls out.

    ``rollout`` is RLTrainer's: ``ray_http`` or ``fifo`` on the Ray controller,
    ``engine`` for the non-Ray vLLM / ATOM rollouts (which generate from the
    prompt string), ``hf`` for the HF rollout; empty for the other trainers.
    """

    trainer: str
    megatron_native: bool = False
    rollout: str = ""

    @property
    def on_ray(self) -> bool:
        return self.rollout in ("ray_http", "fifo")


@dataclass(frozen=True)
class Option:
    is_set: Callable[[AtomRLConfig], bool]
    honoured: Callable[[AtomRLConfig, TrainerPath], bool]
    needs: str


def _megatron_native(_cfg: AtomRLConfig, path: TrainerPath) -> bool:
    return path.trainer == "rl" and path.megatron_native


def _capped_prompts(cfg: AtomRLConfig, path: TrainerPath) -> bool:
    policy = cfg.policy
    if path.trainer != "rl":
        return False
    if path.rollout == "hf":
        return policy.max_prompt_length < policy.max_total_sequence_length
    return path.rollout == "ray_http"


def _with_force_on_policy_ratio(
    is_set: Callable[[AtomRLConfig], bool],
) -> Callable[[AtomRLConfig], bool]:
    return lambda cfg: bool(cfg.algorithm.force_on_policy_ratio and is_set(cfg))


def _never(_cfg: AtomRLConfig, _path: TrainerPath) -> bool:
    return False


def _ray_http(_cfg: AtomRLConfig, path: TrainerPath) -> bool:
    return path.rollout == "ray_http"


def _atom_rollout(cfg: AtomRLConfig) -> bool:
    return str(cfg.policy.generation_backend).lower() == "atom"


def _megatron_replay_requested(cfg: AtomRLConfig) -> bool:
    backend = str(cfg.policy.training_backend).lower().replace("-", "_")
    if backend not in ("megatron", "megatron_native", "megatron_lumen_dsv4"):
        return False
    return (
        cfg.moe.r3.rollout_replay
        or cfg.policy.training.megatron_cfg.moe_enable_routing_replay
    )


def _megatron_param_offload(cfg: AtomRLConfig, path: TrainerPath) -> bool:
    backend = str(cfg.policy.training_backend).lower()
    return (
        path.trainer == "rl"
        and backend in ("megatron", "megatron_lumen_dsv4")
        and cfg.policy.training.megatron_cfg.use_distributed_optimizer
    )


def lumen_dsv4_fp8_actor(cfg: AtomRLConfig) -> bool:
    """Whether the actor is Lumen's DSV4 engine training in FP8, whose fake quant
    follows the rollout's FP8 formats."""
    policy = getattr(cfg, "policy", None)
    if str(getattr(policy, "training_backend", "")).lower() != "megatron_lumen_dsv4":
        return False
    quant = getattr(getattr(cfg, "quantization", None), "training", None)
    fp8 = str(getattr(quant, "fp8", None) or "").strip().lower()
    return fp8 not in ("", "bf16")


def _rollout_log_probs(cfg: AtomRLConfig, path: TrainerPath) -> bool:
    return (
        path.trainer == "rl"
        and path.rollout == "ray_http"
        and cfg.policy.generation.vllm_cfg.calculate_log_probs
        and str(cfg.algorithm.name).lower() in ("grpo", "dapo")
    )


# force_on_policy_ratio takes the old log-probs from the training forward, so
# nothing may read them before it.
_BEFORE_THE_FORWARD = (
    "the old log-probs before the training forward, which "
    "algorithm.force_on_policy_ratio takes them from"
)

OPTIONS: dict[str, Option] = {
    **{
        f"policy.training.megatron_cfg.{field}": Option(
            lambda cfg, name=field: bool(
                getattr(cfg.policy.training.megatron_cfg, name)
            ),
            lambda cfg, path: _megatron_native(cfg, path) and path.on_ray,
            "RLTrainer with Ray and policy.training_backend='megatron_native'",
        )
        for field in MEGATRON_NATIVE_ONLY_OPTIONS
    },
    "policy.training.megatron_cfg.reference_weights_on_cpu with reference KL": Option(
        lambda cfg: cfg.policy.training.megatron_cfg.reference_weights_on_cpu
        and cfg.algorithm.reference_kl_coeff > 0.0,
        lambda cfg, path: cfg.controller.ray.ref_in_actor,
        "controller.ray.ref_in_actor=true to hold the actor's reference snapshot on the host",
    ),
    "policy.training.megatron_cfg.mask_nonfinite_rollout_logprobs with score centering": Option(
        lambda cfg: cfg.policy.training.megatron_cfg.mask_nonfinite_rollout_logprobs
        and cfg.algorithm.score_centering.enabled,
        _never,
        "algorithm.score_centering.enabled=false: the mask drops a token but keeps "
        "its sampler head, which score centering still reads",
    ),
    "policy.training.megatron_cfg.mask_nonfinite_rollout_logprobs without rollout log-probs": Option(
        lambda cfg: cfg.policy.training.megatron_cfg.mask_nonfinite_rollout_logprobs,
        lambda cfg, path: path.rollout == "ray_http"
        and cfg.policy.generation.vllm_cfg.calculate_log_probs,
        "the rollout log-probs, which only the Ray rollout with "
        "transport=ray_http returns, and only with "
        "policy.generation.vllm_cfg.calculate_log_probs=true; without them the "
        "option would mask nothing",
    ),
    "policy.training.megatron_cfg.ddp_bucket_size without overlap_grad_reduce": Option(
        lambda cfg: bool(cfg.policy.training.megatron_cfg.ddp_bucket_size)
        and not cfg.policy.training.megatron_cfg.overlap_grad_reduce,
        _never,
        "policy.training.megatron_cfg.overlap_grad_reduce=true: megatron-core's "
        "DistributedDataParallel drops bucket_size when gradient reduction does "
        "not overlap",
    ),
    "policy.lr_warmup_init": Option(
        lambda cfg: cfg.policy.lr_warmup_init != 0.0,
        _megatron_native,
        "RLTrainer with policy.training_backend='megatron_native'",
    ),
    "policy.training.megatron_cfg.freeze_moe_router": Option(
        lambda cfg: cfg.policy.training.megatron_cfg.freeze_moe_router,
        _megatron_native,
        "RLTrainer with policy.training_backend='megatron_native'",
    ),
    "policy.training.megatron_cfg.param_offload": Option(
        lambda cfg: cfg.policy.training.megatron_cfg.param_offload,
        _megatron_param_offload,
        "RLTrainer with megatron or megatron_lumen_dsv4 and "
        "use_distributed_optimizer=true; megatron_native does not offload parameters",
    ),
    "moe.r3.rollout_replay or megatron_cfg.moe_enable_routing_replay": Option(
        _megatron_replay_requested,
        lambda cfg, _path: cfg.moe.r3.enabled,
        "moe.r3.enabled=true to replay rollout routes on Megatron",
    ),
    "policy.max_prompt_length": Option(
        lambda cfg: cfg.policy.max_prompt_length > 0,
        _capped_prompts,
        "RLTrainer's Ray rollout with policy.generation.<engine>_cfg."
        "transport=ray_http, which sends capped prompt token ids, or its HF "
        "rollout below policy.max_total_sequence_length; the others generate "
        "from the prompt string",
    ),
    "algorithm.force_on_policy_ratio": Option(
        lambda cfg: cfg.algorithm.force_on_policy_ratio,
        lambda cfg, path: _megatron_native(cfg, path) and path.on_ray,
        "RLTrainer's Ray controller path (controller.ray.enabled) with "
        "policy.training_backend='megatron_native', whose training forward "
        "gives the old log-probs",
    ),
    "rollout_correction.rollout_is_batch_normalize with "
    "algorithm.force_on_policy_ratio": Option(
        _with_force_on_policy_ratio(
            lambda cfg: bool(
                cfg.quantization.rollout_correction.rollout_is
                and cfg.quantization.rollout_correction.rollout_is_batch_normalize
            )
        ),
        _never,
        "the whole batch's IS weights, and so " + _BEFORE_THE_FORWARD,
    ),
    "rollout_correction.rollout_rs with algorithm.force_on_policy_ratio": Option(
        _with_force_on_policy_ratio(
            lambda cfg: bool(cfg.quantization.rollout_correction.rollout_rs)
        ),
        _never,
        _BEFORE_THE_FORWARD,
    ),
    "rollout_correction.bypass_mode with algorithm.force_on_policy_ratio": Option(
        _with_force_on_policy_ratio(
            lambda cfg: cfg.quantization.rollout_correction.bypass_mode
        ),
        _never,
        _BEFORE_THE_FORWARD,
    ),
    "rollout_correction.enabled with algorithm.force_on_policy_ratio": Option(
        _with_force_on_policy_ratio(
            lambda cfg: cfg.quantization.rollout_correction.enabled
        ),
        _never,
        _BEFORE_THE_FORWARD,
    ),
    "rollout_correction.rollout_is with algorithm.force_on_policy_ratio": Option(
        _with_force_on_policy_ratio(
            lambda cfg: bool(cfg.quantization.rollout_correction.rollout_is)
        ),
        _rollout_log_probs,
        "the rollout log-probs, which only the Ray rollout with "
        "transport=ray_http returns, and only with "
        "policy.generation.vllm_cfg.calculate_log_probs; without them the "
        "loss would run uncorrected. And GRPO or DAPO, the losses that weight "
        "a token by them",
    ),
    "controller.ray.ref_in_actor with moe.r3.enabled": Option(
        lambda cfg: bool(
            cfg.controller.ray.ref_in_actor
            and cfg.algorithm.reference_kl_coeff > 0.0
            and cfg.moe.r3.enabled
        ),
        lambda cfg, path: not (path.trainer == "rl" and path.on_ray),
        "expert routing for the reference policy's own forward, which R3 "
        "would replay there; the rollout records only the policy's",
    ),
    "moe.r3 with policy.max_prompt_length at policy.max_total_sequence_length": Option(
        lambda cfg: bool(
            (cfg.moe.r3.enabled or cfg.moe.r3.rollout_replay)
            and 0 < cfg.policy.max_total_sequence_length <= cfg.policy.max_prompt_length
        ),
        _never,
        "rollout routing for every row, which a prompt that fills "
        "policy.max_total_sequence_length, answered with an empty response, "
        "does not have; set max_prompt_length below it",
    ),
    "moe.r3 with policy.generation_backend='atom'": Option(
        lambda cfg: bool(cfg.moe.r3.enabled or cfg.moe.r3.rollout_replay)
        and _atom_rollout(cfg),
        _ray_http,
        "RLTrainer's Ray rollout with policy.generation.atom_cfg.transport="
        "ray_http, whose ATOM servers return the routed experts; the "
        "in-process AtomEngine does not",
    ),
    "quantization.training.fp8 on megatron_lumen_dsv4 with "
    "policy.generation_backend='atom'": Option(
        lambda cfg: lumen_dsv4_fp8_actor(cfg) and _atom_rollout(cfg),
        _ray_http,
        "RLTrainer's Ray rollout with policy.generation.atom_cfg.transport="
        "ray_http, whose ATOM servers run in the FP8 formats the actor's fake "
        "quant follows; the in-process AtomEngine does not",
    ),
}


def refuse_unhonoured(cfg: AtomRLConfig, path: TrainerPath) -> None:
    """Raise for every option set in ``cfg`` that ``path`` does not honour."""
    refused = [
        f"{name} needs {option.needs}"
        for name, option in OPTIONS.items()
        if option.is_set(cfg) and not option.honoured(cfg, path)
    ]
    if refused:
        raise ValueError(
            "this run would ignore or misapply: " + "; ".join(refused) + "."
        )


def check_setup(cfg: AtomRLConfig, path: TrainerPath) -> None:
    """What every trainer refuses before a model loads: an option ``path``
    does not honour (``OPTIONS``), and, where the algorithm adds the reference
    KL to its loss (``kl_coeff`` above 0), a ``kl_penalty`` that loss cannot
    form."""
    refuse_unhonoured(cfg, path)
    if _atom_rollout(cfg) and _ray_http(cfg, path):
        atom = cfg.policy.generation.atom_cfg
        # Workers bind their IPC endpoints using the typed field, while
        # servers see the merged engine_kwargs.
        tp = atom.tensor_parallel_size
        override = atom.engine_kwargs.get("tensor_parallel_size", tp)
        if tp < 1 or override != tp:
            raise ValueError(
                "atom_cfg.tensor_parallel_size must be positive and cannot be "
                "overridden by atom_cfg.engine_kwargs.tensor_parallel_size "
                f"(got {tp} and {override!r})"
            )
    if cfg.algorithm.reference_kl_coeff > 0.0:
        from atomrl.algorithms.loss_functions import reference_kl_kind

        reference_kl_kind(cfg.algorithm.kl_penalty)
