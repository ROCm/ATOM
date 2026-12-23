# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Which training paths honour the NeMo-RL GRPO options, in one table.

Every trainer (RLTrainer, AsyncRLTrainer, OPDTrainer, SpecDistillTrainer)
calls ``check_setup`` before any model loads: an option set on a path that
would ignore it, or apply it wrongly, is refused, and so is a reference-KL
estimator the loss cannot form. So are an option the configured actor class
does not declare it serves (``ACTOR_NEEDS``), and a run a generic weight-sync
backend cannot serve.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from atomrl.core.config import MEGATRON_NATIVE_ONLY_OPTIONS, AtomRLConfig
from atomrl.core.types import TrainingBackend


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
    # What the configured actor class declares it serves (its ``capabilities``),
    # or None for the built-in torch actor, whose options OPTIONS keys on the
    # training backend.
    actor_capabilities: frozenset[str] | None = None
    actor: str = ""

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


def _actor_serves(capability: str) -> Callable[[AtomRLConfig, TrainerPath], bool]:
    """Honoured by RLTrainer's built-in actor under megatron_native, or by an
    actor class that declares ``capability``."""

    def honoured(cfg: AtomRLConfig, path: TrainerPath) -> bool:
        if path.actor_capabilities is None:
            return _megatron_native(cfg, path)
        return path.trainer == "rl" and capability in path.actor_capabilities

    return honoured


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
        _actor_serves("lr_warmup_init"),
        "RLTrainer with policy.training_backend='megatron_native', or an actor "
        "class that declares lr_warmup_init",
    ),
    "policy.training.megatron_cfg.freeze_moe_router": Option(
        lambda cfg: cfg.policy.training.megatron_cfg.freeze_moe_router,
        _actor_serves("freeze_moe_router"),
        "RLTrainer with policy.training_backend='megatron_native', or an actor "
        "class that declares freeze_moe_router",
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
        lambda cfg, path: _actor_serves("force_on_policy_ratio")(cfg, path)
        and path.on_ray,
        "RLTrainer's Ray controller path (controller.ray.enabled) with "
        "policy.training_backend='megatron_native', whose training forward "
        "gives the old log-probs, or an actor class that declares "
        "force_on_policy_ratio",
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
    "assembly.role_impl_keys.actor": Option(
        lambda cfg: _actor_key(cfg) != "actor.default",
        lambda cfg, path: path.trainer == "rl" and path.on_ray,
        "RLTrainer's Ray controller path (controller.ray.enabled), which builds "
        "its actor group from the registry",
    ),
}


def _actor_key(cfg: AtomRLConfig) -> str:
    keys = getattr(getattr(cfg, "assembly", None), "role_impl_keys", None) or {}
    return str(keys.get("actor", "actor.default"))


def _reference_kl(cfg: AtomRLConfig) -> bool:
    return cfg.algorithm.reference_kl_coeff > 0.0


# For an actor class that declares its capabilities: what each option needs it
# to declare, besides those OPTIONS keys on a capability (``_actor_serves``).
# Its loss family (``loss:<algorithm.name>``) and its weight-sync sender are
# checked as well, and policy.training_backend, which only the built-in actor
# reads, is refused unless left at its default.
ACTOR_NEEDS: dict[str, tuple[Callable[[AtomRLConfig], bool], str]] = {
    "controller.ray.ref_in_actor": (
        lambda cfg: bool(cfg.controller.ray.ref_in_actor and _reference_kl(cfg)),
        "ref_in_actor",
    ),
    "controller.ray.fuse_actor_ref": (
        lambda cfg: bool(cfg.controller.ray.fuse_actor_ref and _reference_kl(cfg)),
        "fuse_actor_ref",
    ),
    "moe.r3": (
        lambda cfg: bool(cfg.moe.r3.enabled or cfg.moe.r3.rollout_replay),
        "r3",
    ),
    "algorithm.score_centering.enabled": (
        lambda cfg: bool(cfg.algorithm.score_centering.enabled),
        "score_centering",
    ),
    "quantization.training.fp8": (
        lambda cfg: bool(cfg.quantization.training.fp8),
        "fp8_training",
    ),
}


def _weight_sync_senders(cfg: AtomRLConfig) -> set[str]:
    """The actor capabilities, any one of which serves ``weight_sync.backend``."""
    backend = str(cfg.weight_sync.backend)
    if backend == "auto":
        # CUDA IPC to a replica on each actor's GPU, or else files.
        return {"weight_sync:ipc", "weight_sync:shared_folder"}
    from atomrl.architecture.abc.weight_sync import resolve_weight_sync

    return {resolve_weight_sync(backend).actor_capability}


def refuse_actor_gaps(cfg: AtomRLConfig, path: TrainerPath) -> None:
    """Raise for every option set in ``cfg`` that the actor class of ``path``
    does not declare it serves; a no-op for the built-in torch actor."""
    capabilities = path.actor_capabilities
    if capabilities is None:
        return
    gaps = [
        f"{name} needs {capability!r}"
        for name, (is_set, capability) in ACTOR_NEEDS.items()
        if is_set(cfg) and capability not in capabilities
    ]
    loss = f"loss:{str(cfg.algorithm.name).lower()}"
    if loss not in capabilities:
        gaps.append(f"algorithm.name={cfg.algorithm.name!r} needs {loss!r}")
    backend = str(cfg.policy.training_backend)
    if backend != TrainingBackend.FSDP2.value:
        gaps.append(
            f"policy.training_backend={backend!r} picks the built-in actor's "
            "engine, which this actor class replaces; leave it unset"
        )
    if path.on_ray:
        senders = _weight_sync_senders(cfg)
        if not senders & capabilities:
            gaps.append(
                f"weight_sync.backend={cfg.weight_sync.backend!r} needs one of "
                f"{sorted(senders)}"
            )
    if gaps:
        raise ValueError(
            f"the actor class {path.actor or '(configured)'} does not serve this "
            "run: " + "; ".join(gaps) + f". It declares {sorted(capabilities)}."
        )


def refuse_weight_sync_gaps(cfg: AtomRLConfig, path: TrainerPath) -> None:
    """Raise when ``weight_sync.backend`` names a generic backend that cannot
    serve this run, from what the backend declares."""
    backend = str(cfg.weight_sync.backend)
    if backend in ("auto", "shared_folder", "rdma"):
        return
    from atomrl.architecture.abc import weight_sync

    spec = weight_sync.resolve_weight_sync(backend)
    if not spec.generic:
        return
    engine = str(cfg.policy.generation_backend).lower()
    separated = cfg.controller.ray.rollout.num_workers > 0
    gaps = []
    if path.trainer != "rl" or path.rollout != "ray_http":
        gaps.append(
            "RLTrainer's Ray rollout with policy.generation.<engine>_cfg."
            "transport=ray_http, where the generic weight-sync entry runs"
        )
    if engine not in spec.engines:
        gaps.append(
            f"a rollout engine it receives on, {sorted(spec.engines)}; "
            f"policy.generation_backend={engine!r}"
        )
    placement = weight_sync.SEPARATED if separated else weight_sync.COLOCATED
    if placement not in spec.capabilities:
        gaps.append(
            f"the {placement} placement (controller.ray.rollout.num_workers="
            f"{cfg.controller.ray.rollout.num_workers})"
        )
    if (
        cfg.controller.ray.fully_async.partial_rollout
        and weight_sync.PAUSED_SYNC not in spec.capabilities
    ):
        gaps.append(
            "a sync into a paused engine (controller.ray.fully_async.partial_rollout)"
        )
    fp8 = cfg.weight_sync.resolve_fp8_quantize() or bool(
        cfg.policy.generation.vllm_cfg.quantization
    )
    if fp8 and weight_sync.FP8_ROLLOUT not in spec.capabilities:
        gaps.append(
            "an FP8 rollout (weight_sync.fp8_quantize or vllm_cfg.quantization)"
        )
    if path.actor_capabilities is None:
        gaps.append("an actor with its sender, which the built-in torch actor is not")
    if gaps:
        raise ValueError(
            f"weight_sync.backend={backend!r} cannot serve this run; it would need "
            + "; ".join(gaps)
            + f". It serves {sorted(spec.capabilities)}."
        )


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
    does not honour (``OPTIONS``), one its actor class does not declare it
    serves (``ACTOR_NEEDS``), a run its generic weight-sync backend cannot
    serve, and, where the algorithm adds the reference KL to its loss
    (``kl_coeff`` above 0), a ``kl_penalty`` that loss cannot form."""
    refuse_unhonoured(cfg, path)
    refuse_actor_gaps(cfg, path)
    refuse_weight_sync_gaps(cfg, path)
    if cfg.algorithm.reference_kl_coeff > 0.0:
        from atomrl.algorithms.loss_functions import reference_kl_kind

        reference_kl_kind(cfg.algorithm.kl_penalty)
