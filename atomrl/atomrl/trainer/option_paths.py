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

from atomrl.core.config import (
    MEGATRON_NATIVE_ONLY_OPTIONS,
    AtomRLConfig,
    is_checkpoint_format_sync,
)
from atomrl.core.types import GenerationBackend
from atomrl.quantization.fp8_config import FP8Config, megatron_fp8_kwargs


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
    return cfg.policy.generation_backend.lower() == GenerationBackend.ATOM.value


def _megatron_param_offload(cfg: AtomRLConfig, path: TrainerPath) -> bool:
    return (
        path.trainer == "rl"
        and cfg.policy.training_backend in ("megatron", "megatron_lumen_dsv4")
        and cfg.policy.training.megatron_cfg.use_distributed_optimizer
    )


def _ray_http_checkpoint_format_sync(cfg: AtomRLConfig, path: TrainerPath) -> bool:
    return _ray_http(cfg, path) and is_checkpoint_format_sync(
        cfg.policy.generation_backend, cfg.weight_sync.resolve_fp8_quantize()
    )


def _checkpoint_format_sync_config_refusal(cfg: AtomRLConfig) -> str | None:
    """Why the configuration cannot carry a checkpoint-format sync to RLTrainer's
    Ray ATOM rollout, or None if it can.

    Checked in this order: it carries the policy's weights alone, so draft
    co-training (``policy.draft.enabled``) is off; the sync goes over colocated
    CUDA IPC, so ``weight_sync.backend`` is ``auto``, the rollout runs on the
    actors' GPUs (``controller.ray.rollout.num_workers`` is 0) and not over
    shared memory (``vllm_cfg.use_shm``); and the actors read the tensor table
    of ``policy.model_name``, so ``atom_cfg.engine_kwargs`` does not load
    another ``model``.
    """
    if cfg.policy.draft.enabled:
        return (
            "it carries the policy's weights alone, without the draft half of a "
            "joint version; set policy.draft.enabled=false"
        )
    backend = cfg.weight_sync.backend
    if backend != "auto":
        return (
            "it goes over colocated CUDA IPC, weight_sync.backend='auto'; "
            f"got {backend!r}"
        )
    if cfg.controller.ray.rollout.num_workers > 0:
        return (
            "it goes over colocated CUDA IPC; controller.ray.rollout.num_workers > 0 "
            "runs the rollout on separate workers"
        )
    if cfg.policy.generation.vllm_cfg.use_shm:
        return "it goes over CUDA IPC, not shared memory; set vllm_cfg.use_shm=false"
    model = cfg.policy.model_name
    override = cfg.policy.generation.atom_cfg.engine_kwargs.get("model", model)
    if override != model:
        return (
            "the actors send the tensors of policy.model_name "
            f"({model!r}), not of the atom_cfg.engine_kwargs model ({override!r})"
        )
    return None


# The one FP8 recipe DSV4 trains in, the rollout checkpoint's: e4m3 linears
# with 128x128 blockwise scales, every layer in FP8. The Megatron FP8 fields
# ``megatron_fp8_kwargs`` maps it to.
_DSV4_FP8_KWARGS = {"fp8": "e4m3", "fp8_recipe": "blockwise"}


def _dsv4_fp8_training_refusal(cfg: AtomRLConfig) -> str | None:
    """Why a Lumen DSV4 FP8 actor's request is not ``_DSV4_FP8_KWARGS``, or
    None if it is.

    The request is what the actor passes its engine: ``quantization.training``
    ``fp8`` and ``fp8_recipe``, with the BF16 keep-outs of
    ``quantization.training``, else of ``quantization.rollout``
    (``FP8Config.from_config`` resolves them the same way). Refused: a keep-out
    at either end (DSV4 trains every layer in FP8), or Megatron FP8 fields
    other than ``_DSV4_FP8_KWARGS`` from ``megatron_fp8_kwargs`` (a precision
    naming e5m2 or hybrid maps to ``"hybrid"``, and a recipe other than
    ``blockwise`` differs).
    """
    training = cfg.quantization.training
    keep_outs = FP8Config.from_config(cfg.quantization)
    fp8 = FP8Config(precision=str(training.fp8 or ""), recipe=training.fp8_recipe)
    first = int(keep_outs.num_first_layers_in_bf16 or 0)
    last = int(keep_outs.num_last_layers_in_bf16 or 0)
    # With no keep-out, megatron_fp8_kwargs does not read num_layers.
    if first or last or megatron_fp8_kwargs(fp8, num_layers=1) != _DSV4_FP8_KWARGS:
        request = {
            "fp8": training.fp8,
            "fp8_recipe": training.fp8_recipe,
            "num_first_layers_in_bf16": first,
            "num_last_layers_in_bf16": last,
        }
        return (
            "DSV4 FP8 training is e4m3 with blockwise scales and every layer in "
            f"FP8 ({_DSV4_FP8_KWARGS}); quantization asks for {request}"
        )
    return None


def is_lumen_dsv4_fp8_actor(cfg: AtomRLConfig) -> bool:
    """Whether the actor is Lumen's DSV4 engine (``megatron_lumen_dsv4``) with
    ``quantization.training.fp8`` set to a precision ``FP8Config`` counts as FP8,
    the request the engine reads the same way; its fake quant follows the ATOM
    rollout's FP8 formats."""
    if cfg.policy.training_backend != "megatron_lumen_dsv4":
        return False
    precision = str(cfg.quantization.training.fp8 or "")
    return FP8Config(precision=precision).is_fp8_enabled()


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
    "rollout_correction.rollout_is": Option(
        lambda cfg: bool(cfg.quantization.rollout_correction.rollout_is),
        _rollout_log_probs,
        "the rollout log-probs, which only the Ray rollout with "
        "transport=ray_http returns, and only with "
        "policy.generation.vllm_cfg.calculate_log_probs; without them the "
        "loss would run uncorrected. And GRPO or DAPO, the losses that weight "
        "a token by them",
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
    "quantization.training.fp8 on megatron_lumen_dsv4": Option(
        is_lumen_dsv4_fp8_actor,
        _ray_http_checkpoint_format_sync,
        "RLTrainer's Ray rollout on ATOM (policy.generation_backend='atom', "
        "atom_cfg.transport='ray_http') with the weight-sync copies quantized on "
        "the trainer (weight_sync.fp8_quantization_location='trainer' or the "
        "legacy fp8_quantize=true): the actor's fake quant follows the FP8 "
        "formats those ATOM servers run in, which the in-process AtomEngine does "
        "not set, and ATOM takes the trainer's FP8 weights only in its "
        "checkpoint's format",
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
    """What every trainer refuses before a model loads, in this order: an
    option ``path`` does not honour (``OPTIONS``); a Lumen DSV4 FP8 actor
    whose FP8 request is not DSV4's recipe (``_dsv4_fp8_training_refusal``);
    for RLTrainer on ATOM with an enabled weight sync quantized on the trainer,
    any rollout other than the Ray HTTP one, and on that one a
    checkpoint-format sync the configuration cannot carry
    (``_checkpoint_format_sync_config_refusal``); on RLTrainer's Ray HTTP ATOM
    rollout without weight sync, sleep mode on with a sleep level of 2 or more;
    and, where the algorithm adds the reference KL to its loss (``kl_coeff``
    above 0), a ``kl_penalty`` that loss cannot form."""
    refuse_unhonoured(cfg, path)
    if is_lumen_dsv4_fp8_actor(cfg):
        refusal = _dsv4_fp8_training_refusal(cfg)
        if refusal is not None:
            raise ValueError(refusal)
    is_atom_rl = path.trainer == "rl" and _atom_rollout(cfg)
    # The one check: RLTrainer.setup runs this before any weight sync.
    if (
        is_atom_rl
        and cfg.weight_sync.enabled
        and cfg.weight_sync.resolve_fp8_quantize()
    ):
        if not _ray_http(cfg, path):
            raise ValueError(
                "ATOM weight sync takes trainer-side FP8 quantization only on "
                "RLTrainer's Ray HTTP rollout, in the format of the block-FP8 "
                "checkpoint it loads. Use inference-side quantization or a "
                "supported vLLM FP8 rollout."
            )
        refusal = _checkpoint_format_sync_config_refusal(cfg)
        if refusal is not None:
            raise ValueError(
                "an ATOM rollout takes FP8 weights quantized on the trainer "
                "(weight_sync.fp8_quantization_location='trainer' or the legacy "
                f"fp8_quantize=true) in its checkpoint's format only: {refusal}"
            )
    if is_atom_rl and path.rollout == "ray_http" and not cfg.weight_sync.enabled:
        sleep = cfg.policy.generation.vllm_cfg
        if sleep.enable_sleep_mode and int(sleep.sleep_level) >= 2:
            raise ValueError(
                "Ray ATOM cannot discard weights with weight_sync.enabled=false. "
                "Use policy.generation.vllm_cfg.sleep_level=1 for KV-only sleep "
                "or disable sleep mode."
            )
    if cfg.algorithm.reference_kl_coeff > 0.0:
        from atomrl.algorithms.loss_functions import reference_kl_kind

        reference_kl_kind(cfg.algorithm.kl_penalty)
