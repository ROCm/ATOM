# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Policy (actor) worker: training backends and log-prob computation."""

from __future__ import annotations

import functools
import gc
import logging
import os
import re
import resource
import shutil
import sys
import time
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import fields
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from atomrl.algorithms.advantage_estimators import aligned_response_mask
from atomrl.algorithms.loss_functions import (
    asymmetric_clip_loss,
    policy_gradient_loss,
    reduce_reported_loss,
    reference_kl_penalty,
    sft_loss,
)
from atomrl.algorithms.score_centering import NO_SCORE_CENTERING, ScoreCentering
from atomrl.core.config import (
    MEGATRON_NATIVE_ONLY_OPTIONS,
    MegatronConfig,
    WeightSyncConfig,
    is_checkpoint_format_sync,
)
from atomrl.core.protocol import DataProto
from atomrl.core.types import AlgorithmName, GenerationBackend, TrainingBackend
from atomrl.engine.inference.checkpoint_fp8_export import (
    CheckpointLayout,
    export_like_checkpoint,
)
from atomrl.engine.training.base_engine import BaseEngine, EngineRegistry
from atomrl.insight.api.markers import stage_marker
from atomrl.insight.api.stages import (
    STAGE_OLD_LOG_PROB,
    STAGE_REF,
    STAGE_UPDATE_ACTOR,
    STAGE_UPDATE_WEIGHTS,
)
from atomrl.lumen.models.utils import sha256_file
from atomrl.moe.r3_scope import assert_supported_r3, r3_fields_from_config
from atomrl.utils.checkpoint import (
    checkpoint_rank_phases,
    create_checkpoint_control_group,
    run_checkpoint_phase,
)

# base_worker must be imported before torch so that HIP_VISIBLE_DEVICES
# is set before HIP initialization (see base_worker.py module-level code).
from atomrl.workers.base_worker import BaseWorker, get_nested_config
from atomrl.workers.numa_affinity import (
    bind_current_process_to_gpu_numa,
    current_physical_gpu_id,
)

logger = logging.getLogger(__name__)

# Defaults of the megatron_native-only options, for an engine config built from
# a partial megatron_cfg.
_NATIVE_ONLY_DEFAULTS = {
    f.name: f.default
    for f in fields(MegatronConfig)
    if f.name in MEGATRON_NATIVE_ONLY_OPTIONS
}


def _atom_policy_weight_name(name: str, model_type: str) -> str:
    """Restore the checkpoint namespace consumed by ATOM's online loader."""
    if model_type == "qwen3_5_text" and name.startswith("model."):
        return f"model.language_model.{name.removeprefix('model.')}"
    return name


def apply_memory_cap(training_cfg: Mapping[str, Any]) -> None:
    """Apply ``policy.training.max_memory_fraction`` to this process's allocator.

    At the cap PyTorch frees its cached blocks and retries before raising, so the
    trainer keeps working memory while leaving the rest of the device to the
    colocated rollout engine and RCCL. ``TrainingConfig`` validates the range.
    """
    frac = training_cfg.get("max_memory_fraction")
    if frac is None or not torch.cuda.is_available():
        return
    frac = float(frac)
    torch.cuda.set_per_process_memory_fraction(frac, device=torch.cuda.current_device())
    logger.info("Actor allocator capped at %.2f of device memory.", frac)


def _normalize_streamed_optimizer_chunk_size_mib(value: Any) -> int:
    if isinstance(value, bool):
        raise TypeError(
            "streamed_optimizer_chunk_size_mib must be an integer or "
            "canonical positive integer string"
        )
    if isinstance(value, int):
        return value
    if isinstance(value, str) and re.fullmatch(r"[1-9]\d*", value):
        return int(value)
    raise ValueError(
        "streamed_optimizer_chunk_size_mib must be an integer or "
        "canonical positive integer string"
    )


def _layers_in_bf16(config: dict[str, Any], key: str) -> int:
    """Resolve an FP8 BF16 keep-out: training wins, rollout is the fallback.

    Rollout stays the fallback because that is where every config sets them.
    """
    for section in ("training", "rollout"):
        value = get_nested_config(config, "quantization", section, key, default=None)
        if value is not None:
            return int(value)
    return 0


def _resolve_draft_parameter_dtype(
    policy_module: torch.nn.Module, explicit_param_dtype: Any
) -> torch.dtype:
    if explicit_param_dtype is not None:
        if isinstance(explicit_param_dtype, torch.dtype):
            return explicit_param_dtype
        aliases = {
            "bf16": torch.bfloat16,
            "bfloat16": torch.bfloat16,
            "fp16": torch.float16,
            "float16": torch.float16,
            "fp32": torch.float32,
            "float32": torch.float32,
        }
        try:
            return aliases[str(explicit_param_dtype).lower()]
        except KeyError as exc:
            raise ValueError(
                f"Unsupported FSDP parameter dtype: {explicit_param_dtype!r}"
            ) from exc
    for parameter in policy_module.parameters():
        if parameter.is_floating_point():
            return parameter.dtype
    raise ValueError("policy module has no floating-point parameter dtype")


def _build_draft_fsdp_config(
    engine: BaseEngine, training_config: dict[str, Any]
) -> dict[str, Any]:
    del training_config
    valid_keys = {
        "param_dtype",
        "reduce_dtype",
        "reshard_after_forward",
        "param_offload",
    }
    draft_config = {
        key: value
        for key, value in engine._make_fsdp_config().items()
        if key in valid_keys
    }
    draft_config.update(enabled=True, strategy="full_shard")
    return draft_config


def _is_checkpoint_format_sync(config: dict[str, Any]) -> bool:
    """``is_checkpoint_format_sync`` for this run, read off the actor's config.

    The weight-sync FP8 location is resolved by ``WeightSyncConfig`` itself,
    as the trainer resolves the ``fp8_quantize`` it sends with each sync.
    """
    weight_sync = WeightSyncConfig(
        fp8_quantize=bool(
            get_nested_config(config, "weight_sync", "fp8_quantize", default=False)
        ),
        fp8_quantization_location=get_nested_config(
            config, "weight_sync", "fp8_quantization_location", default=None
        ),
    )
    return is_checkpoint_format_sync(
        str(get_nested_config(config, "policy", "generation_backend", default="")),
        weight_sync.resolve_fp8_quantize(),
    )


def _whole_tensors(params):
    """Each parameter whole, gathered on every rank in the same order.

    FSDP2 yields DTensor shards, and ``full_tensor()`` is a collective: a rank
    that skips one leaves its peers in that all-gather. So every rank consumes
    this, and only the writer keeps what it yields. Megatron's tensors are
    already whole and pass through.
    """
    from torch.distributed.tensor import DTensor

    for name, param in params:
        yield name, param.full_tensor() if isinstance(param, DTensor) else param


@functools.lru_cache(maxsize=1)
def _warn_vram_fallback() -> None:
    logger.warning(
        "Cannot read driver VRAM usage. Falling back to mem_get_info, which "
        "can report memory as free before the driver has cleared it."
    )


# How far a release may still be from cleared when the waits below stop. The
# driver's used count also moves with anything else allocating on the device,
# so it gets more slack than the gap between the driver's and the runtime's
# counts, where those allocations cancel out.
_DRIVER_USED_SLACK_BYTES = 2 << 30
_DRIVER_GAP_SLACK_BYTES = 1 << 30
_RUNTIME_FREE_SLACK_BYTES = 1 << 30


def _poll(
    pred: Callable[[], bool], timeout_s: float, interval_s: float
) -> tuple[float, bool]:
    """Check ``pred`` every ``interval_s`` until it holds or ``timeout_s`` has
    passed; return the seconds waited and whether it timed out."""
    start = time.monotonic()
    while not pred():
        elapsed = time.monotonic() - start
        if elapsed >= timeout_s:
            return elapsed, True
        time.sleep(interval_s)
    return time.monotonic() - start, False


def _runtime_freed(
    free_before: float, released: float, need_free_bytes: float | None = None
) -> bool:
    """Without the driver's count: does the runtime count the ``released``
    bytes free again, or, given ``need_free_bytes``, that much free?"""
    _warn_vram_fallback()
    free, total = torch.cuda.mem_get_info()
    target = min(total, free_before + released - _RUNTIME_FREE_SLACK_BYTES)
    if need_free_bytes is not None:
        target = min(target, need_free_bytes)
    return free >= target


class AtomActorWorker(BaseWorker):
    """Trainable policy worker using the Engine abstraction layer.

    Delegates model construction, optimizer, LR scheduling, and offload
    management to the Engine layer (FSDP2 or Megatron).
    """

    # The current update's score centering (update_policy resolves it).
    _sc: ScoreCentering = NO_SCORE_CENTERING

    def __init__(
        self, rank: int, world_size: int, config: dict[str, Any] | None = None
    ) -> None:
        super().__init__(rank, world_size, config)
        self._engine: BaseEngine | None = None
        self._draft_trainer = None
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._peak_carry_alloc = 0.0
        self._peak_carry_reserved = 0.0
        # The driver's used count minus the runtime's, before the last release
        # (free_cached_memory); None until one is measured.
        self._vram_count_offset: float | None = None

    @staticmethod
    def _build_draft_optimizer_policy(policy: Mapping[str, Any]):
        from types import SimpleNamespace

        values = dict(policy)
        values["optimizer"] = str(
            values.get("optimizer") or values.get("optimizer_type") or "adamw"
        )
        return SimpleNamespace(**values)

    def init_model(self, forward_only: bool = False) -> None:
        """Build policy network via EngineRegistry."""
        if forward_only:
            os.environ["ATOMRL_FORWARD_ONLY_INIT"] = "1"
            os.environ["MHC_BACKEND"] = "triton"
            os.environ["TILEKERNELS_DIR"] = "/workspace/TileKernels"
            for source_root in (
                "/workspace/Megatron-LM",
                "/workspace/aiter",
                "/workspace/TileKernels",
            ):
                if Path(source_root).is_dir() and source_root not in sys.path:
                    sys.path.insert(0, source_root)
        policy = get_nested_config(self.config, "policy", default={}) or {}
        backend_raw = str(
            policy.get("training_backend", TrainingBackend.FSDP2.value)
        ).lower()

        if backend_raw in ("fsdp", "fsdp2"):
            backend_key = "fsdp2"
        elif backend_raw in ("megatron_native", "megatron-native"):
            backend_key = "megatron_native"
        elif backend_raw in ("megatron",):
            backend_key = "megatron"
        elif backend_raw in ("megatron_lumen_dsv4",):
            backend_key = "megatron_lumen_dsv4"
        else:
            raise ValueError(f"Unknown policy.training_backend: {backend_raw}")

        model_name = str(policy.get("model_name", ""))
        training_cfg = policy.get("training", {}) or {}
        apply_memory_cap(training_cfg)
        quant = (
            get_nested_config(self.config, "quantization", "training", default={}) or {}
        )

        megatron_cfg = training_cfg.get("megatron_cfg", {}) or {}
        if bool(megatron_cfg.get("numa_affinity", False)):
            try:
                physical_gpu_id = current_physical_gpu_id()
            except (OSError, RuntimeError, ValueError) as exc:
                self._log.warning(
                    "NUMA affinity GPU detection failed; continuing unbound: %s",
                    exc,
                )
            else:
                bind_current_process_to_gpu_numa(
                    physical_gpu_id,
                    logger=self._log,
                )

        engine_config = self._build_engine_config(backend_key, training_cfg, policy)
        optimizer_config = self._build_optimizer_config(policy)
        model_config = self._build_model_config(policy)

        engine_cls = EngineRegistry.get_engine_cls(
            model_type="language_model",
            backend=backend_key,
        )

        if backend_key in ("fsdp", "fsdp2"):
            self._engine = engine_cls(
                model_config=model_config,
                engine_config=engine_config,
                optimizer_config=optimizer_config,
                model_name=model_name,
                quant_config=quant,
            )
        else:
            self._engine = engine_cls(
                model_config=model_config,
                engine_config=engine_config,
                optimizer_config=optimizer_config,
                model_name=model_name,
            )

        self._engine.initialize()

        draft_cfg = policy.get("draft", {}) or {}
        if backend_key in ("fsdp", "fsdp2") and bool(draft_cfg.get("enabled", False)):
            from transformers import AutoConfig

            from atomrl.core.config import PolicyDraftConfig
            from atomrl.draft_capture import DraftCaptureService
            from atomrl.draft_trainer import build_qwen3_dspark_trainer

            draft_config = PolicyDraftConfig(**draft_cfg)
            optimizer_policy = self._build_draft_optimizer_policy(policy)
            draft_fsdp_config = _build_draft_fsdp_config(self._engine, training_cfg)
            dtype = _resolve_draft_parameter_dtype(
                self._engine.module, draft_fsdp_config.get("param_dtype")
            )
            policy_hf_config = AutoConfig.from_pretrained(
                model_name, trust_remote_code=True
            )
            self._draft_trainer = build_qwen3_dspark_trainer(
                self._engine.module,
                policy_hf_config,
                draft_config,
                total_steps=int(self.config.get("num_training_steps", 1000)),
                device=self._device,
                dtype=dtype,
                max_grad_norm=float(policy.get("max_grad_norm", 1.0)),
                optimizer_policy=optimizer_policy,
                fsdp_config=draft_fsdp_config,
                world_size=self.world_size,
                actor_rank=self.rank,
                anchor_seed=int(self.config.get("seed", 0)),
            )
            self._engine.draft_capture_service = DraftCaptureService(
                self._engine.module,
                target_layer_ids=self._draft_trainer.target_layer_ids,
                mask_token_id=self._draft_trainer.mask_token_id,
            )
            self._engine.draft_trainer = self._draft_trainer

        self._dispatch_dp_rank = self._engine.get_data_parallel_rank()
        self._is_collect = self._engine.is_mp_src_rank_with_outputs()
        self._log.info(
            "AtomActorWorker: initialized %s engine (dp_rank=%d, is_collect=%s).",
            backend_key,
            self._dispatch_dp_rank,
            self._is_collect,
        )

    def get_dp_rank(self) -> int:
        return getattr(self, "_dispatch_dp_rank", self.rank)

    def get_is_collect(self) -> bool:
        return getattr(self, "_is_collect", True)

    def _probe_forward_entropy(self, model_name: str) -> None:
        """One-time sanity probe: entropy of the FSDP forward on a fixed clean
        sequence. A correct base-model forward gives ~1-1.5; ~4+ indicates the
        sharded forward is degenerate."""
        try:
            from transformers import AutoTokenizer

            tk = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            base = tk(
                "Question: What is 12*13? Answer: 12*13 = 156.",
                add_special_tokens=False,
            )["input_ids"]

            def _probe(ids, npad, tag):
                real = list(ids)
                seq = torch.tensor([[0] * npad + real], device=self._device)
                am = torch.tensor([[0] * npad + [1] * len(real)], device=self._device)
                data = {
                    "input_ids": seq,
                    "attention_mask": am,
                    "position_ids": (am.long().cumsum(-1) - 1).clamp(min=0),
                    "meta": {"calculate_entropy": True},
                }
                with self._engine.eval_mode():
                    out = self._engine.infer_batch(data)
                em = am[:, 1:].float()
                e = out["model_output"]["entropy"].float()
                ent = float((e * em).sum() / em.sum().clamp(min=1))
                self._log.info(
                    "PROBE_FWD %s entropy=%.3f (len=%d pad=%d)",
                    tag,
                    ent,
                    len(real),
                    npad,
                )

            _probe(base, 0, "short_nopad")
            _probe(base, 512, "short_pad512")
            _probe(base * 40, 512, "long_pad512")
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            self._log.warning("PROBE_FWD failed: %s", exc)

    def get_mp_info(self) -> dict[str, Any]:
        """Report this actor's Megatron model-parallel coordinates.

        Used by the controller to build the DP x (TP,PP,CP) data ``mesh_mapping`` and
        the loss-normalizing DP size. Falls back to pure-DP (rank/world) when
        Megatron model-parallel state is not initialized (for example FSDP2).
        """
        try:
            from megatron.core import parallel_state as mpu

            if mpu.is_initialized():
                return {
                    # Exclude CP: all CP ranks holding different token chunks of
                    # one sequence must receive the same controller data shard.
                    "dp_rank": int(
                        mpu.get_data_parallel_rank(with_context_parallel=False)
                    ),
                    "dp_size": int(
                        mpu.get_data_parallel_world_size(with_context_parallel=False)
                    ),
                    "tp_rank": int(mpu.get_tensor_model_parallel_rank()),
                    "pp_rank": int(mpu.get_pipeline_model_parallel_rank()),
                    "cp_rank": int(mpu.get_context_parallel_rank()),
                    "cp_size": int(mpu.get_context_parallel_world_size()),
                    "is_last_stage": bool(mpu.is_pipeline_last_stage()),
                }
        except (AssertionError, RuntimeError):
            pass
        return {
            "dp_rank": int(self.rank),
            "dp_size": int(self.world_size),
            "tp_rank": 0,
            "pp_rank": 0,
            "cp_rank": 0,
            "cp_size": 1,
            "is_last_stage": True,
        }

    def _build_engine_config(
        self,
        backend: str,
        training_cfg: dict,
        policy: dict,
    ) -> dict[str, Any]:
        if backend in ("fsdp", "fsdp2"):
            fsdp_cfg = training_cfg.get("fsdp_cfg") or {}
            if not isinstance(fsdp_cfg, dict):
                from dataclasses import asdict, is_dataclass

                fsdp_cfg = (
                    asdict(fsdp_cfg) if is_dataclass(fsdp_cfg) else dict(vars(fsdp_cfg))
                )
            # Mixed-precision (verl-aligned): keep FP32 master weights so small
            # Adam updates (lr ~1e-6 ~= 5e-7/step) accumulate. Storing the master
            # in bf16 (eps ~8e-3) silently rounds these updates away -> the policy
            # never changes (grad_norm looks normal but entropy/reward stay flat).
            # Compute/all-gather in bf16 via FSDP2 MixedPrecisionPolicy.
            compute_dtype = training_cfg.get("optimizer_dtype", "bf16")
            return {
                "dcp_path": fsdp_cfg.get("dcp_path"),
                "param_offload": fsdp_cfg.get("param_offload", False),
                "optimizer_offload": fsdp_cfg.get("optimizer_offload", False),
                "grad_offload": fsdp_cfg.get("grad_offload", False),
                "reshard_after_forward": fsdp_cfg.get("reshard_after_forward", True),
                "model_dtype": "fp32",
                "mixed_precision": {
                    "param_dtype": compute_dtype,
                    "reduce_dtype": "fp32",
                },
                "seed": int(policy.get("seed", 42)),
                "tiny_lm": training_cfg.get("tiny_lm") or None,
            }
        elif backend in (
            "megatron_native",
            "megatron-native",
            "megatron",
            "megatron_lumen_dsv4",
        ):
            meg_cfg = (
                training_cfg.get("megatron_cfg") or policy.get("megatron_cfg") or {}
            )
            if not isinstance(meg_cfg, dict):
                from dataclasses import asdict, is_dataclass

                if isinstance(meg_cfg, Mapping):
                    meg_cfg = dict(meg_cfg)
                else:
                    meg_cfg = (
                        asdict(meg_cfg)
                        if is_dataclass(meg_cfg)
                        else dict(vars(meg_cfg))
                    )
            native = backend in ("megatron_native", "megatron-native")
            if not native:
                # overlap_grad_reduce has its own warning below.
                ignored = [
                    name
                    for name in MEGATRON_NATIVE_ONLY_OPTIONS
                    if name != "overlap_grad_reduce" and meg_cfg.get(name)
                ]
                if ignored:
                    logger.warning(
                        "Ignoring %s for %s. These settings require megatron_native.",
                        ", ".join(ignored),
                        backend,
                    )
            overlap = meg_cfg.get("overlap_grad_reduce", False)
            # Only native defers DDP synchronization until the last backward.
            # Other loops can start reduction before all microbatches contribute.
            if overlap and not native:
                logger.warning(
                    "Ignoring overlap_grad_reduce for %s: only megatron_native "
                    "synchronizes on the last backward.",
                    backend,
                )
                overlap = False
            r3_cfg = get_nested_config(self.config, "moe", "r3", default={}) or {}
            if not isinstance(r3_cfg, dict):
                from dataclasses import asdict, is_dataclass

                r3_cfg = asdict(r3_cfg) if is_dataclass(r3_cfg) else dict(vars(r3_cfg))
            r3_enabled = bool(
                r3_cfg.get("enabled", False) or meg_cfg.get("r3_enabled", False)
            )
            r3_en, r3_mode, r3_gen = r3_fields_from_config(self.config)
            if r3_enabled or r3_en:
                assert_supported_r3(
                    replay_mode=r3_mode,
                    generation_backend=r3_gen
                    or str(
                        get_nested_config(
                            self.config, "policy", "generation_backend", default=""
                        )
                        or ""
                    ),
                )
            return {
                "tensor_model_parallel_size": meg_cfg.get("tensor_model_parallel_size")
                or meg_cfg.get("tensor_parallel_size", 1),
                "pipeline_model_parallel_size": meg_cfg.get(
                    "pipeline_model_parallel_size"
                )
                or meg_cfg.get("pipeline_parallel_size", 1),
                "context_parallel_size": meg_cfg.get("context_parallel_size", 1),
                "expert_model_parallel_size": meg_cfg.get("expert_model_parallel_size")
                or meg_cfg.get("expert_parallel_size", 1),
                "sequence_parallel": meg_cfg.get("sequence_parallel", False),
                "num_experts": meg_cfg.get("num_experts", None),
                "moe_grouped_gemm": meg_cfg.get("moe_grouped_gemm", True),
                "expert_tensor_parallel_size": meg_cfg.get(
                    "expert_tensor_parallel_size", None
                ),
                "moe_router_topk": meg_cfg.get("moe_router_topk", None),
                "moe_router_load_balancing_type": meg_cfg.get(
                    "moe_router_load_balancing_type", "aux_loss"
                ),
                "moe_router_pre_softmax": meg_cfg.get("moe_router_pre_softmax", None),
                "moe_router_score_function": meg_cfg.get(
                    "moe_router_score_function", None
                ),
                "moe_router_dtype": meg_cfg.get("moe_router_dtype", "fp32"),
                "moe_router_topk_scaling_factor": meg_cfg.get(
                    "moe_router_topk_scaling_factor", None
                ),
                "moe_shared_expert_intermediate_size": meg_cfg.get(
                    "moe_shared_expert_intermediate_size", None
                ),
                "moe_aux_loss_coeff": meg_cfg.get("moe_aux_loss_coeff", 0.0),
                "moe_router_bias_update_rate": meg_cfg.get(
                    "moe_router_bias_update_rate", None
                ),
                "freeze_moe_router": meg_cfg.get("freeze_moe_router", False),
                "moe_expert_probs_dtype": meg_cfg.get("moe_expert_probs_dtype", None),
                "moe_expert_load_dump": meg_cfg.get("moe_expert_load_dump", None),
                "moe_expert_placement": meg_cfg.get("moe_expert_placement", None),
                "moe_router_sorted_topk": meg_cfg.get("moe_router_sorted_topk", False),
                "moe_token_dispatcher_type": meg_cfg.get(
                    "moe_token_dispatcher_type", "alltoall"
                ),
                "moe_flex_dispatcher_backend": meg_cfg.get(
                    "moe_flex_dispatcher_backend"
                ),
                "moe_mori_max_tokens_per_rank": meg_cfg.get(
                    "moe_mori_max_tokens_per_rank"
                ),
                "moe_mori_kernel_type": meg_cfg.get("moe_mori_kernel_type"),
                "moe_permute_fusion": meg_cfg.get("moe_permute_fusion", False),
                "te_attention_backend": meg_cfg.get("te_attention_backend"),
                # One key: the Megatron TransformerConfig field name, which is
                # what all three engines read. ``r3_enabled`` was an alias.
                "moe_enable_routing_replay": r3_enabled,
                # FP8 training. Carried as the resolved FP8Config fields rather
                # than raw strings so the engine never parses a recipe name, and
                # so one place decides what an "AMD FP8 recipe" means -- see
                # quantization/fp8_config.megatron_fp8_kwargs. Absent/bf16 leaves
                # every fp8 field unset and the BF16 path byte-identical.
                "fp8_precision": str(
                    get_nested_config(
                        self.config, "quantization", "training", "fp8", default=None
                    )
                    or ""
                ),
                "fp8_recipe": str(
                    get_nested_config(
                        self.config,
                        "quantization",
                        "training",
                        "fp8_recipe",
                        default="blockwise",
                    )
                ),
                "fp8_num_first_layers_in_bf16": _layers_in_bf16(
                    self.config, "num_first_layers_in_bf16"
                ),
                "fp8_num_last_layers_in_bf16": _layers_in_bf16(
                    self.config, "num_last_layers_in_bf16"
                ),
                # Whether the weight sync sends the rollout checkpoint's own
                # tensors: the DSV4 engine's export then includes the router
                # buffers (check_setup refuses DSV4 FP8 training without it).
                "is_checkpoint_format_sync": _is_checkpoint_format_sync(self.config),
                "param_offload": meg_cfg.get("param_offload", False),
                "optimizer_cpu_offload": meg_cfg.get(
                    "optimizer_cpu_offload", meg_cfg.get("optimizer_offload", False)
                ),
                "optimizer_offload_fraction": meg_cfg.get(
                    "optimizer_offload_fraction", 1.0
                ),
                "use_precision_aware_optimizer": meg_cfg.get(
                    "use_precision_aware_optimizer", False
                ),
                "streamed_optimizer_mode": str(
                    meg_cfg.get("streamed_optimizer_mode", "off")
                ).lower(),
                "streamed_optimizer_chunk_size_mib": (
                    _normalize_streamed_optimizer_chunk_size_mib(
                        meg_cfg.get("streamed_optimizer_chunk_size_mib", 256)
                    )
                ),
                "streamed_optimizer_moment_dtype": meg_cfg.get(
                    "streamed_optimizer_moment_dtype",
                    "fp32",
                ),
                "grad_offload": meg_cfg.get("grad_offload", False),
                "seed": int(policy.get("seed", 42)),
                "dtype": meg_cfg.get("dtype", "bf16"),
                "use_distributed_optimizer": meg_cfg.get(
                    "use_distributed_optimizer", False
                ),
                # Native has always reduced in FP32, even for a partial config.
                "grad_reduce_in_fp32": meg_cfg.get("grad_reduce_in_fp32", native),
                **{
                    name: meg_cfg.get(name, default)
                    for name, default in _NATIVE_ONLY_DEFAULTS.items()
                },
                "overlap_grad_reduce": overlap,
                "attention_softmax_in_fp32": meg_cfg.get(
                    "attention_softmax_in_fp32", False
                ),
                "recompute_granularity": meg_cfg.get("recompute_granularity", None),
                "recompute_method": meg_cfg.get("recompute_method", None),
                "recompute_num_layers": meg_cfg.get("recompute_num_layers", None),
                "attention_backend": meg_cfg.get("attention_backend", "unfused"),
                "use_packed_sequences": meg_cfg.get("use_packed_sequences", True),
                "log_probs_chunk_size": meg_cfg.get("log_probs_chunk_size", 0),
                "enable_dynamic_batch": meg_cfg.get("enable_dynamic_batch", False),
                "max_tokens_per_gpu": meg_cfg.get("max_tokens_per_gpu", 0),
                "v4_indexer_block_n": meg_cfg.get("v4_indexer_block_n"),
                "v4_indexer_num_stages": meg_cfg.get("v4_indexer_num_stages"),
                "num_layers_in_first_pipeline_stage": meg_cfg.get(
                    "num_layers_in_first_pipeline_stage"
                ),
                "num_layers_in_last_pipeline_stage": meg_cfg.get(
                    "num_layers_in_last_pipeline_stage"
                ),
                # Initial weights from an offline-converted Megatron
                # dist-checkpoint rather than HF safetensors.
                "dist_checkpoint_path": meg_cfg.get("dist_checkpoint_path", None),
                "deterministic_mode": meg_cfg.get("deterministic_mode", None),
                "build_optimizer": meg_cfg.get("build_optimizer", True),
                # Adam step for the offloaded fraction runs on the CPU; see
                # optimizer_cpu_offload above.
                "overlap_cpu_optimizer_d2h_h2d": meg_cfg.get(
                    "overlap_cpu_optimizer_d2h_h2d", True
                ),
            }
        return {}

    def _build_optimizer_config(self, policy: dict) -> dict[str, Any]:
        lr = float(policy.get("learning_rate", policy.get("lr", 1e-6)))
        cfg = {
            # `optimizer_type` is the name this dict is read under everywhere:
            # PolicyConfig sets it, OptimizerConfig declares it, and the FSDP2
            # engine selects on `cfg.optimizer_type`. Megatron's own
            # OptimizerConfig spells it `optimizer`, which is a translation the
            # Megatron adapters do at their own boundary.
            "optimizer_type": str(policy.get("optimizer_type", "adamw")).lower(),
            "lr": lr,
            "weight_decay": float(policy.get("weight_decay", 0.01)),
            "clip_grad": float(policy.get("max_grad_norm", 1.0)),
            "lr_warmup_steps": int(policy.get("lr_warmup_steps", 10)),
            "lr_warmup_init": float(policy.get("lr_warmup_init", 0.0)),
            "lr_warmup_steps_ratio": float(policy.get("warmup_ratio", 0.0)),
        }
        for key in ("adam_beta1", "adam_beta2", "adam_eps"):
            if key in policy:
                cfg[key] = float(policy[key])
        if "sgd_momentum" in policy:
            cfg["sgd_momentum"] = float(policy["sgd_momentum"])
        return cfg

    def _build_model_config(self, policy: dict) -> dict[str, Any]:
        return {
            "local_path": str(policy.get("model_name", "")),
            "trust_remote_code": True,
        }

    def _pack_routing_chunk(self, rows, packed):
        """Lay one chunk's R3 rollout routing out in packed token order."""
        if not rows:
            return None, None
        from atomrl.moe.rollout_routing import pack_rollout_routing

        sample = next((r for r in rows if r is not None), None)
        if sample is None:
            return None, None
        return pack_rollout_routing(
            rows,
            packed.seq_lens,
            int(sample.shape[1]),
            int(sample.shape[2]),
            self._device,
        )

    def snapshot_reference_weights(self) -> None:
        """Keep the current (initial) weights as the reference policy that
        ``compute_ref_log_probs`` runs under (megatron_native only;
        ``RLTrainer._megatron_native`` refuses the rest)."""
        self._engine.snapshot_reference_weights()

    @stage_marker(STAGE_OLD_LOG_PROB)
    def compute_log_probs(self, batch: DataProto) -> DataProto:
        """Return per-token log-probs (and optionally entropy) for the policy."""
        return self._log_probs(batch, reference=False)

    @stage_marker(STAGE_REF)
    def compute_ref_log_probs(self, batch: DataProto) -> DataProto:
        """Return the reference policy's per-token log-probs, under the weights
        ``snapshot_reference_weights`` kept (``controller.ray.ref_in_actor``)."""
        return self._log_probs(batch, reference=True)

    def _log_probs(self, batch: DataProto, *, reference: bool) -> DataProto:
        """The forward behind ``compute_log_probs`` and ``compute_ref_log_probs``.

        Uses the SAME packed-varlen forward as the training step and as
        ``RLTrainer._compute_log_probs_for_model`` (remove-padding + AITER
        ``flash_attn_varlen_func``), which is the path validated to match verl
        (``use_remove_padding=True``) to 1e-4 on entropy / log-prob / loss.

        The earlier padded left-pad + SDPA forward here produced ~7x inflated
        entropy: left-pad tokens were fed to attention with plain arange
        positions, flattening the logit distribution. Packing removes all pad
        tokens and gives every real token its exact varlen position.
        """
        if self._engine is None:
            raise RuntimeError(
                "init_model() must be called before compute_log_probs()."
            )
        if "input_ids" not in batch.tensors:
            raise KeyError("batch must contain 'input_ids'")

        # Megatron backend owns its own (GPTModel) forward + logprob path.
        if hasattr(self._engine, "engine_compute_log_probs"):
            with (
                self._engine.eval_mode(),
                self._engine.reference_weights() if reference else nullcontext(),
            ):
                out = self._engine.engine_compute_log_probs(batch)
            src = getattr(self._engine, "is_mp_src_rank_with_outputs", None)
            if src is not None and not src():
                return DataProto(meta=dict(batch.meta))
            return out

        from atomrl.engine.training.packing import (
            PackingContext,
            pack_sequences,
            packed_token_entropy,
            packed_token_log_probs,
            unpack_log_probs,
        )
        from atomrl.moe.rollout_routing import RoutingReplayContext

        sequences = batch["input_ids"].to(self._device)
        B, S = sequences.shape
        am = batch.tensors.get("attention_mask")
        if am is not None:
            am = am.to(self._device)
        else:
            # No mask supplied -> treat every token as real. Only safe for
            # already-unpadded input; the Ray controller always sends the mask.
            am = torch.ones_like(sequences)

        want_entropy = bool(batch.meta.get("calculate_entropy", False))
        # verl divides logits by the sampling temperature before log_prob/entropy
        # (logits.div_(temperature)); apply the same so old/train/ref stay unbiased.
        temperature = float(batch.meta.get("temperature", 1.0) or 1.0)

        # Pack as many sequences per forward as the token budget allows. This
        # relies on the varlen packing attention wrapper for cross-sequence
        # isolation, which is now installed unconditionally (see
        # fsdp_backend._install_packing_attention); one row per forward was the
        # fallback for when that wrapper was missing.
        import torch.distributed as dist

        max_tok = self._max_token_len_per_gpu()
        row_lens = am.sum(dim=1).long().tolist()
        chunks: list[tuple[int, int]] = []
        if max_tok > 0:
            start = 0
            while start < B:
                tok, end = 0, start
                while end < B:
                    sl = int(row_lens[end])
                    if tok + sl > max_tok and end > start:
                        break
                    tok += sl
                    end += 1
                chunks.append((start, end))
                start = end
        else:
            chunks = [(r, r + 1) for r in range(B)]

        n_rows = len(chunks)
        if dist.is_initialized() and dist.get_world_size() > 1:
            # FSDP2 all-gathers per forward must run in lockstep across ranks;
            # equalize the number of forwards (pad by repeating the last chunk).
            cnt = torch.tensor([n_rows], device=self._device)
            dist.all_reduce(cnt, op=dist.ReduceOp.MAX)
            n_iters = int(cnt.item())
        else:
            n_iters = n_rows

        lp_parts: list[torch.Tensor] = []
        ent_parts: list[torch.Tensor] = []
        module = self._engine.module
        # R3: old_log_probs must be produced under the SAME routing as the
        # training forward, or the PPO ratio compares two different policies and
        # ppo_kl picks up routing noise instead of the optimizer step.
        routing_rows = batch.ragged.get("rollout_routing")

        with self._engine.eval_mode(), torch.no_grad():
            for i in range(n_iters):
                lo, hi = chunks[min(i, n_rows - 1)]
                ids_row = sequences[lo:hi]
                mask_row = am[lo:hi]
                # FSDP2 shards parameters, not the token-packing dimension.
                _tp = 1
                packed = pack_sequences(ids_row, mask_row, tp_align=_tp)
                r3_idx, r3_valid = self._pack_routing_chunk(
                    routing_rows[lo:hi] if routing_rows else None,
                    packed,
                )
                with (
                    PackingContext(packed.cu_seqlens, packed.max_seqlen),
                    RoutingReplayContext(r3_idx, r3_valid),
                ):
                    outputs = module(
                        input_ids=packed.input_ids,
                        position_ids=packed.position_ids,
                        attention_mask=None,
                        use_cache=False,
                    )
                    logits = outputs.logits if hasattr(outputs, "logits") else outputs
                    logits = logits.squeeze(0)
                    flat_lp = packed_token_log_probs(
                        logits,
                        packed.input_ids.squeeze(0),
                        packed.cu_seqlens,
                        temperature=temperature,
                        consume_logits=not want_entropy,  # the entropy reads them too
                    )
                    token_lp = unpack_log_probs(
                        flat_lp,
                        packed.cu_seqlens,
                        packed.seq_lens,
                        S,
                    )
                    if want_entropy:
                        flat_ent = packed_token_entropy(
                            logits,
                            packed.cu_seqlens,
                            temperature=temperature,
                            upcast=True,
                        )
                        token_ent = unpack_log_probs(
                            flat_ent,
                            packed.cu_seqlens,
                            packed.seq_lens,
                            S,
                        )
                    if i < n_rows:
                        lp_parts.append(token_lp)
                        if want_entropy:
                            ent_parts.append(token_ent)
                    del outputs, logits

        log_probs = torch.cat(lp_parts, dim=0)
        tensors = {"log_probs": log_probs.cpu(), "input_ids": batch["input_ids"]}
        if want_entropy and ent_parts:
            tensors["entropy"] = torch.cat(ent_parts, dim=0).cpu()
        out = DataProto(tensors=tensors, meta=dict(batch.meta))
        return out

    def _max_token_len_per_gpu(self) -> int:
        """Per-micro-batch token budget for the packed forward (0 if unset)."""
        policy = get_nested_config(self.config, "policy", default={}) or {}
        try:
            return int(policy.get("max_token_len_per_gpu", 0) or 0)
        except (TypeError, ValueError):
            return 0

    @stage_marker(STAGE_UPDATE_ACTOR)
    def update_policy(self, batch: DataProto) -> dict[str, float]:
        """verl-aligned worker-side PPO update over this actor's DP shard.

        The controller dispatches the full advantage-augmented batch across all
        actors (each gets ``global / num_workers`` rows) with ``batch_num_tokens``
        (GLOBAL response-token count) and ``dp_size`` in meta. This runs ONE
        optimizer step; the engine micro-batches internally (grad accumulation),
        deferring the FSDP2 reduce-scatter to the last micro. The per-token PG
        loss is normalized by the global token count and dp_size-compensated, so
        summing shard gradients (FSDP averages across ranks) yields the correct
        global token-mean -- matching the validated torchrun path.
        """
        if self._engine is None:
            raise RuntimeError("init_model() must be called before update_policy().")
        if batch.batch_size == 0:
            return {"loss": 0.0}

        # Megatron backend owns its own (GPTModel) forward-backward + DAPO loss.
        if hasattr(self._engine, "engine_update_policy"):
            with self._engine.train_mode():
                return self._engine.engine_update_policy(batch)

        data: dict[str, Any] = {k: v for k, v in batch.tensors.items()}
        # per-row ragged payloads (R3 rollout routing); the engine slices these
        # with the rows when it forms micro-batches.
        data.update(batch.ragged)
        # verl-aligned packed (remove-padding + varlen) training forward: the
        # engine packs each micro, dropping all pad tokens. This is the forward
        # that matches verl (use_remove_padding=True) and keeps old_log_probs
        # (also packed) consistent with the train forward (ratio ~= 1). The old
        # padded SDPA path flattened logits (AITER attn does not mask left-pad),
        # inflating entropy ~7x.
        data["use_packed_forward"] = True
        data["temperature"] = float(batch.meta.get("temperature", 1.0) or 1.0)
        # Resolved once per update; _policy_loss_fn reads it for every micro.
        self._sc = ScoreCentering.from_algo_config(batch.meta.get("algo_config", {}))
        if self._sc.enabled:
            data["sc_chunk_rows"] = self._sc.chunk_rows
        if getattr(self, "_draft_trainer", None) is not None:
            response_mask = data.get("response_mask")
            if response_mask is None:
                raise RuntimeError("online draft co-training requires a response_mask")
            from atomrl.draft_capture import build_full_width_draft_loss_mask

            data["draft_loss_mask"] = build_full_width_draft_loss_mask(response_mask)
        # Pack micros to the same token budget verl uses for
        # ppo_max_token_len_per_gpu. Falls back to one row per micro only if the
        # budget is unset.
        max_tok = self._max_token_len_per_gpu()
        if max_tok > 0:
            data["max_token_len_per_gpu"] = max_tok
        else:
            data["micro_batch_size"] = 1
        self._pol_meta = dict(batch.meta)
        if not getattr(self, "_logged_norm", False):
            self._logged_norm = True
            self._log.info(
                "update_policy norm: batch_num_tokens=%s dp_size=%s rows=%d has_ris=%s",
                self._pol_meta.get("batch_num_tokens"),
                self._pol_meta.get("dp_size"),
                batch.batch_size,
                "rollout_is_weights" in batch.tensors,
            )

        with self._engine.train_mode():
            output = self._engine.train_batch(data, self._policy_loss_fn)

        metrics: dict[str, float] = {}
        # Same normalization either way, applied at a different point: the
        # diagnostics are normalized by the controller, so reducing them here
        # cancels; ``loss`` is already normalized per unit because backward()
        # needs it there, which is why it is summed rather than averaged.
        for k, v in output.get("metrics", {}).items():
            metrics[k] = (sum(v) / len(v)) if isinstance(v, list) and v else float(v)
        if "loss" in output:
            lv = output["loss"]
            if self._pol_meta.get("task_type") == "sft":
                # sft_loss normalizes by each micro's own token count, so a unit
                # is already a mean and summing them would scale by the count.
                metrics["loss"] = (
                    (sum(lv) / len(lv)) if isinstance(lv, list) and lv else float(lv)
                )
            else:
                metrics["loss"] = reduce_reported_loss(lv)
        policy_units = output.get("metrics", {}).get("policy_loss_unit")
        metrics.pop("policy_loss_unit", None)
        if isinstance(policy_units, list) and policy_units:
            # Report the policy objective as "loss" so it is comparable with a
            # no-draft run; keep the optimized total (policy + weighted draft)
            # separately.
            metrics["loss_with_draft"] = metrics["loss"]
            metrics["loss"] = reduce_reported_loss(policy_units)
        metrics["lr"] = self._engine.lr_scheduler_step()
        return metrics

    def reset_memory_stats(self) -> bool:
        """Reset per-step CUDA/HIP peak memory counters for this actor rank."""
        self._peak_carry_alloc = 0.0
        self._peak_carry_reserved = 0.0
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        return True

    def atom_export_size(self) -> int | None:
        """Bound the ATOM sender bucket without consuming the export."""
        try:
            return self._engine.largest_export_tensor_bytes(
                os.environ.get("ATOMRL_SYNC_FP32") == "1"
            )
        except (NotImplementedError, RuntimeError):
            # Without a size bound, wait for the complete allocator release.
            return None

    def free_cached_memory(
        self,
        need_free_bytes: float | None = None,
        drain: bool = False,
        release_runtime_caches: bool = False,
        wait: bool = True,
    ) -> dict[str, float]:
        """Give the allocator's unused cached segments back to the driver.

        FSDP2 sharding frees the pre-shard full-precision weights, but they stay
        in the caching allocator until the first micro-batch calls
        ``empty_cache()``. A colocated rollout engine that budgets its KV cache
        from ``mem_get_info`` sees that cache as occupied, so it has to be
        returned before the engine is created. ``release_runtime_caches`` first
        drops the engine's rebuildable caches (rotary tables and, under native
        FP8, TE's FP8 weight copies); the trainer asks for it only with
        ``release_grads_between_updates``.

        By default this waits until the driver has cleared all of it. With
        ``need_free_bytes`` it returns as soon as the device has that much free
        -- what the rollout allocates next -- and leaves the rest clearing;
        ``drain`` then waits until the driver has cleared everything released
        since, before an allocation that needs it all. With ``wait=False`` it
        returns as soon as the allocator has given the segments back, without
        waiting for the driver (the trainer asks for that for vLLM).
        """
        if not torch.cuda.is_available():
            return {"reserved_before_bytes": 0.0, "reserved_after_bytes": 0.0}
        before = float(torch.cuda.memory_reserved())
        used_before = self._device_vram_used()
        free_before, total = (float(x) for x in torch.cuda.mem_get_info())
        if used_before is not None and not drain:
            self._vram_count_offset = used_before - (total - free_before)
        if release_runtime_caches and self._engine is not None:
            self._engine.release_runtime_caches()
        gc.collect()
        torch.cuda.empty_cache()
        after = float(torch.cuda.memory_reserved())
        if drain and self._vram_count_offset is not None:
            wait_s, timed_out = self._wait_until_cleared(free_before, before - after)
        elif not drain and (not wait or after >= before):
            # Not asked to wait, or no newly released segments to wait for. A
            # KV wake still drains earlier releases, even if this call freed
            # nothing.
            wait_s, timed_out = 0.0, False
        else:
            wait_s, timed_out = self._wait_until_free(
                used_before, free_before, before - after, need_free_bytes
            )
        return {
            "reserved_before_bytes": before,
            "reserved_after_bytes": after,
            "free_wait_s": wait_s,
            "free_wait_timed_out": timed_out,
        }

    @staticmethod
    @functools.lru_cache(maxsize=16)
    def _vram_counter_path(device: int) -> str:
        p = torch.cuda.get_device_properties(device)
        bdf = f"{p.pci_domain_id:04x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0"
        return f"/sys/bus/pci/devices/{bdf}/mem_info_vram_used"

    @staticmethod
    def _device_vram_used() -> float | None:
        """Read the current count each time. Only the PCI path is stable."""
        try:
            path = AtomActorWorker._vram_counter_path(torch.cuda.current_device())
            with open(path) as f:
                return float(f.read())
        except (AttributeError, OSError, RuntimeError, ValueError):
            return None

    @classmethod
    def _wait_until_free(
        cls,
        used_before: float | None,
        free_before: float,
        released: float,
        need_free_bytes: float | None = None,
        timeout_s: float = 30.0,
    ) -> tuple[float, bool]:
        """Wait until the driver counts the ``released`` bytes as free again,
        or, given ``need_free_bytes``, until the device has that much free.

        The runtime can report free memory before the driver finishes
        clearing it. Allocating rollout weights too early can evict peer-mapped
        RCCL buffers and stall subsequent collectives.
        """

        def freed() -> bool:
            used = cls._device_vram_used()
            if used is not None and used_before is not None:
                if (
                    need_free_bytes is not None
                    and torch.cuda.mem_get_info()[1] - used >= need_free_bytes
                ):
                    return True
                return used <= used_before - released + _DRIVER_USED_SLACK_BYTES
            return _runtime_freed(free_before, released, need_free_bytes)

        return _poll(freed, timeout_s, interval_s=0.1)

    def _wait_until_cleared(
        self, free_before: float, released: float, timeout_s: float = 30.0
    ) -> tuple[float, bool]:
        """Wait until the driver has cleared everything this device released.

        The runtime counts released memory free at once and the driver's used
        count drops only as it clears it. The gap
        between the two, beyond the one measured before the last release, is
        what is still being cleared.
        """

        def cleared() -> bool:
            used = self._device_vram_used()
            if used is None:
                return _runtime_freed(free_before, released)
            free, total = torch.cuda.mem_get_info()
            gap = used - (total - free)
            return gap <= self._vram_count_offset + _DRIVER_GAP_SLACK_BYTES

        return _poll(cleared, timeout_s, interval_s=0.05)

    def get_memory_stats(self) -> dict[str, float]:
        """Return current-step peak memory counters for this actor rank."""
        # Linux reports ru_maxrss in KiB. Keep this alongside HIP memory so the
        # controller can emit the same actor/perf memory family as verl.
        cpu_memory_used_bytes = (
            float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024.0
        )
        if not torch.cuda.is_available():
            return {
                "max_reserved_bytes": 0.0,
                "max_allocated_bytes": 0.0,
                "reserved_bytes": 0.0,
                "allocated_bytes": 0.0,
                "cpu_memory_used_bytes": cpu_memory_used_bytes,
            }
        return {
            "max_reserved_bytes": max(
                self._peak_carry_reserved,
                float(torch.cuda.max_memory_reserved()),
            ),
            "max_allocated_bytes": max(
                self._peak_carry_alloc,
                float(torch.cuda.max_memory_allocated()),
            ),
            "reserved_bytes": float(torch.cuda.memory_reserved()),
            "allocated_bytes": float(torch.cuda.memory_allocated()),
            "cpu_memory_used_bytes": cpu_memory_used_bytes,
        }

    def _policy_loss_fn(self, model_output, data):
        """DAPO/GRPO surrogate on ONE micro, using the micro's own tensors.

        Reads old_log_probs/advantages/response_mask/rollout_is_weights from the
        micro (``data``) -- NOT a closed-over full batch -- so shapes always
        match ``model_output``. Applies dual-clip + TIS + global-token
        normalization (batch_num_tokens / dp_size from meta), matching verl.
        """
        token_log_probs = model_output["log_probs"]
        L = token_log_probs.shape[-1]
        dev = token_log_probs.device
        meta = getattr(self, "_pol_meta", {}) or {}
        draft_trainer = getattr(self, "_draft_trainer", None)

        def add_draft_loss(
            policy_loss: torch.Tensor, metrics: dict[str, float]
        ) -> tuple[torch.Tensor, dict[str, float]]:
            if draft_trainer is None:
                return policy_loss, metrics
            teacher_batch = model_output.pop("draft_teacher_batch", None)
            if teacher_batch is None:
                raise RuntimeError(
                    "online draft co-training requires a captured teacher batch"
                )
            draft_loss, draft_metrics = draft_trainer.compute_loss(teacher_batch)
            combined = policy_loss + draft_trainer.loss_weight * draft_loss
            metrics.update(
                {
                    f"draft/{name}": (
                        float(value.detach())
                        if isinstance(value, torch.Tensor)
                        else float(value)
                    )
                    for name, value in draft_metrics.items()
                }
            )
            metrics["loss"] = float(combined.detach())
            # Per-unit policy-only loss: the draft term is not normalized per
            # unit, so the reported loss is rebuilt from this to match AR.
            metrics["policy_loss_unit"] = float(policy_loss.detach())
            return combined, metrics

        # SFT dispatch: when task_type is "sft", use supervised loss instead of RL.
        if meta.get("task_type") == "sft":
            if draft_trainer is not None:
                raise NotImplementedError(
                    "online draft co-training does not support SFT"
                )
            lm = data.get("loss_mask")
            if lm is None:
                lm = data.get("attention_mask")
            lm = lm.to(dev).float()
            # Shift loss_mask to align with log_probs (which predict token i+1).
            if lm.shape[-1] == L + 1:
                lm = lm[:, 1:]
            lm = lm[..., :L]
            dp = int(meta.get("dp_size", 1) or 1)
            dp_group = None
            if self._engine is not None:
                dp_group = self._engine.get_data_parallel_group()
            return sft_loss(
                token_log_probs,
                lm,
                loss_agg_mode=meta.get("loss_agg_mode", "token-mean"),
                dp_size=dp,
                dp_group=dp_group,
            )

        algo_name = str(meta.get("algorithm", "dapo")).lower()

        old_logp = data.get("old_log_probs")
        adv = data.get("advantages")
        if old_logp is None or adv is None:
            shift_labels = data["input_ids"][:, 1:].contiguous().to(dev)
            loss = F.cross_entropy(
                (
                    token_log_probs.reshape(-1, token_log_probs.shape[-1])
                    if token_log_probs.dim() == 3
                    else token_log_probs.reshape(-1)
                ),
                shift_labels.reshape(-1),
            )
            return add_draft_loss(loss, {"loss": float(loss.detach())})

        # response mask aligned to [., L]
        resp_mask = data.get("response_mask")
        if resp_mask is not None:
            mask = resp_mask.to(dev).float()
            if mask.shape[-1] == L + 1:
                mask = mask[:, 1:]
            mask = mask[..., :L]
        else:
            am = aligned_response_mask(data, L)
            mask = am.to(dev).float() if am is not None else None

        old_logp = old_logp.to(dev)[..., :L]
        adv = adv.to(dev)
        if adv.dim() == 1:
            adv = adv.unsqueeze(-1).expand_as(token_log_probs)
        elif adv.shape[-1] != L:
            adv = adv[..., :L]

        algo_cfg_full = meta.get("algo_config", {}) or {}
        _sub = algo_cfg_full.get(algo_name)
        _sub = _sub if isinstance(_sub, dict) else {}

        def _cfg(key, default):
            v = _sub.get(key, algo_cfg_full.get(key, default))
            return default if v is None else v

        bnt = meta.get("batch_num_tokens")
        dp = int(meta.get("dp_size", 1) or 1)
        loss_agg_mode = str(_cfg("loss_agg_mode", "token-mean"))
        global_batch_size = int(
            meta.get("global_batch_size") or token_log_probs.shape[0] * dp
        )
        ris = data.get("rollout_is_weights")
        if ris is not None:
            ris = ris.to(dev)
            if ris.dim() > 1 and ris.shape[-1] != L:
                ris = ris[..., :L]

        def clip_loss():
            if algo_name == AlgorithmName.DAPO.value:
                return asymmetric_clip_loss(
                    token_log_probs,
                    old_logp,
                    adv,
                    float(_cfg("clip_ratio_low", 0.2)),
                    float(_cfg("clip_ratio_high", 0.28)),
                    mask=mask,
                    clip_ratio_c=float(_cfg("clip_ratio_c", 0.0)),
                    batch_num_tokens=bnt,
                    dp_size=dp,
                    rollout_is_weights=ris,
                )
            if algo_name == AlgorithmName.GRPO.value:
                return asymmetric_clip_loss(
                    token_log_probs,
                    old_logp,
                    adv,
                    float(_cfg("clip_ratio", 0.2)),
                    float(_cfg("clip_ratio_high", 0.28)),
                    mask=mask,
                    batch_num_tokens=bnt,
                    dp_size=dp,
                    loss_agg_mode=loss_agg_mode,
                    global_batch_size=global_batch_size,
                    rollout_is_weights=ris,
                )
            return policy_gradient_loss(
                token_log_probs,
                old_logp,
                adv,
                float(_cfg("clip_ratio", 0.2)),
                mask=mask,
            )

        # The IS rule inside the score-centering correction is its own; controller
        # IS weights only ever enter through the clip loss (ppo_clip_additive).
        head_lp = model_output.get("head_log_probs")
        q_head = data.get("rollout_topk_logprobs")
        q_y = data.get("rollout_log_probs")
        loss, sc_stats = self._sc.policy_loss(
            clip_loss,
            algo_name=algo_name,
            token_lp=token_log_probs,
            head_lp=head_lp[..., :L, :] if head_lp is not None else None,
            q_y=q_y.to(dev)[..., :L] if q_y is not None else None,
            q_head=q_head.to(dev)[..., :L, :] if q_head is not None else None,
            advantages=adv,
            mask=mask,
            loss_agg_mode=loss_agg_mode,
            dp_size=dp,
            batch_num_tokens=bnt,
            global_batch_size=global_batch_size,
        )
        ref_logp = data.get("ref_log_probs")
        ref_kl = reference_kl_penalty(
            algo_name,
            _cfg,
            token_log_probs,
            ref_logp.to(dev)[..., :L] if ref_logp is not None else None,
            mask=mask,
            loss_agg_mode=loss_agg_mode,
            dp_size=dp,
            batch_num_tokens=bnt,
            global_batch_size=global_batch_size,
        )
        if ref_kl is not None:
            loss = loss + ref_kl.coeff * ref_kl.value

        # KL diagnostics (verl-aligned, detached, over response tokens). Return
        # per-micro SUM + token COUNT (not a per-sequence mean): the controller
        # aggregates as a GLOBAL token-weighted mean (verl masked_mean over the
        # whole batch). A mean-of-per-sequence-means would over-weight short/
        # outlier sequences and make core/kl look much noisier than verl.
        #   ppo_kl          = Σ(old_logp - new_logp) / Σtok  -> verl actor/ppo_kl
        #   rollout_corr/kl = Σ(rollout_logp - new_logp) / Σtok -> verl rollout_corr/kl
        out_metrics = {"loss": float(loss.detach()), **sc_stats}
        if mask is not None:
            with torch.no_grad():
                tok = float(mask.sum())
                out_metrics["ppo_kl_sum"] = float(
                    ((old_logp - token_log_probs) * mask).sum()
                )
                out_metrics["ppo_kl_tok"] = tok
                rlp = data.get("rollout_log_probs")
                if rlp is not None:
                    rlp = rlp.to(dev)[..., :L]
                    delta = (rlp - token_log_probs) * mask
                    out_metrics["rollout_corr_kl_sum"] = float(delta.sum())
                    out_metrics["rollout_corr_kl_tok"] = tok
                    out_metrics.update(self._mismatch_metrics(delta, mask, tok))
        return add_draft_loss(loss, out_metrics)

    @staticmethod
    def _mismatch_metrics(delta, mask, tok: float) -> dict[str, float]:
        """Train/rollout mismatch diagnostics beyond the signed mean.

        ``rollout_corr/kl`` is a SIGNED mean, so symmetric per-token disagreement
        cancels inside it. On a routed-expert model it hid an order of magnitude:
        measured mean |delta| 0.0226 behind a signed mean of 0.0019, because
        train/rollout expert-selection flips are large but unbiased. These are the
        quantities that do not cancel.

        Everything is returned as a SUM plus its denominator so the controller can
        form a global token-weighted (or sequence-weighted) mean; per-micro and
        per-worker averaging of both parts leaves the ratio exact.
        """
        # exp() of a log-ratio: clamp so a pathological sequence cannot turn the
        # whole metric into inf and hide the rest.
        w = torch.exp(delta.clamp(-10.0, 10.0))
        # FSDP2 pads uneven microbatch counts with fully masked rows. They
        # contribute neither a sequence observation nor a squared deviation.
        valid_seq = mask.bool().any(dim=-1)
        seq_delta = delta.sum(dim=-1).masked_fill(~valid_seq, 0.0)
        w_seq = torch.exp(seq_delta.clamp(-10.0, 10.0))
        # Read the total and count together to keep one device synchronization.
        seq_sum, n_seq = torch.stack(
            ((w_seq - 1.0).square().sum(), valid_seq.sum())
        ).tolist()
        return {
            # mean |delta|: the magnitude that the signed mean cancels away
            "mismatch_abs_sum": float(delta.abs().sum()),
            # k3 estimator E[e^r - r - 1] >= 0, unbiased and low-variance for small KL
            "mismatch_k3_sum": float((((w - 1.0) - delta) * mask).sum()),
            # second moment of the token-level IS weight: predicts gradient variance
            "mismatch_chi2_tok_sum": float((((w - 1.0) ** 2) * mask).sum()),
            # same at sequence level, where TIS actually clips
            "mismatch_chi2_seq_sum": seq_sum,
            "mismatch_seq_n": n_seq,
            # tail mass: the population driving the divergence (expert flips)
            "mismatch_tail_sum": float(((delta.abs() > 0.1).float() * mask).sum()),
            "mismatch_tok": tok,
        }

    def get_state_dict(self) -> dict[str, torch.Tensor]:
        """CPU full state dict for weight sync to rollout engines.

        FSDP2 shards parameters as ``DTensor`` across the actor process group,
        so ``full_tensor()`` all-gathers the unsharded tensor. This is a
        COLLECTIVE op: every actor must call ``get_state_dict`` concurrently or
        the all-gather deadlocks (see ``_fetch_actor_cpu_state``).
        """
        if self._engine is None:
            raise RuntimeError("init_model() must be called before get_state_dict().")
        out: dict[str, torch.Tensor] = {}
        # Inside the try: the engine reloads offloaded parameters before work
        # that can raise in the call itself.
        try:
            params, _ = self._engine.get_per_tensor_param()
            for name, full in _whole_tensors(params):
                # Megatron collectives inside get_per_tensor_param() must run on
                # every rank, but returning a complete CPU state from every Ray
                # actor multiplies host/object-store usage by world size.  The
                # controller only consumes states[0], so nonzero ranks participate
                # in the generator collectives and discard the resulting tensors.
                if self.rank != 0:
                    continue
                out[name] = full.detach().cpu()
        finally:
            self._engine.offload_exported_params()
        return out

    def get_rdma_rendezvous(self, interface: str) -> dict[str, Any]:
        """Return an interface address and free TCPStore port on this actor."""
        import fcntl
        import socket
        import struct

        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            packed = struct.pack("256s", interface[:15].encode("utf-8"))
            address = socket.inet_ntoa(
                fcntl.ioctl(sock.fileno(), 0x8915, packed)[20:24]
            )
        finally:
            sock.close()
        return {"address": address, "port": self.find_free_port()}

    def rdma_preflight(self, interface: str, hca: str) -> dict[str, Any]:
        from atomrl.utils.ib_devices import require_rdma

        uverbs = require_rdma(hca, "actor container")
        rendezvous = self.get_rdma_rendezvous(interface)
        return {
            "interface": interface,
            "hca": hca,
            "uverbs": len(uverbs),
            "address": rendezvous["address"],
        }

    def init_rdma_weight_group(
        self,
        master_addr: str,
        master_port: int,
        world_size: int,
        group_name: str,
        timeout_s: int = 600,
    ) -> bool:
        """Join the independent RCCL weight group as source rank zero."""
        from datetime import timedelta

        from atomrl.utils.independent_process_group import (
            init_independent_process_group,
        )

        if self.rank != 0:
            raise RuntimeError("only actor rank zero may source RDMA weights")
        existing = getattr(self, "_rdma_weight_group", None)
        if existing is not None:
            return True
        self._rdma_weight_group = init_independent_process_group(
            backend="nccl",
            init_method=f"tcp://{master_addr}:{master_port}",
            timeout=timedelta(seconds=int(timeout_s)),
            world_size=int(world_size),
            rank=0,
            group_name=group_name,
        )
        self._rdma_weight_group_name = group_name
        logger.info(
            "Actor rank 0 joined RDMA weight group %s at %s:%d (world=%d)",
            group_name,
            master_addr,
            master_port,
            world_size,
        )
        return True

    @stage_marker(STAGE_UPDATE_WEIGHTS)
    def send_weights_rdma(
        self,
        version: int,
        bucket_size_mb: int,
        fp8_quantize: bool = False,
        integrity_check: bool = False,
    ) -> dict[str, Any]:
        """Collect Megatron HF tensors on all ranks; rank zero broadcasts them.

        When ``fp8_quantize=True``, BF16 weights are quantized to FP8 e4m3 with
        per-128x128-block scaling on the actor side before RDMA broadcast. This
        halves transfer size and is compatible with vLLM's ``fp8_per_block`` mode.
        """
        if self._engine is None:
            raise RuntimeError("init_model() must be called before RDMA weight sync")
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        try:
            # Only rank zero sends, so only it needs the whole model: an engine
            # that streams it across PP stages (megatron_native) sends the stages
            # there alone instead of to every rank.
            params, _ = self._engine.get_per_tensor_param(sink_rank=0)
            params = _whole_tensors(params)
            if self.rank != 0:
                # All ranks must participate in TP/EP gathers and FSDP2 all-gathers.
                for _ in params:
                    pass
                return {"writer": False}
            return self._broadcast_weights_rdma(
                params, version, bucket_size_mb, fp8_quantize, integrity_check
            )
        finally:
            self._engine.offload_exported_params()

    def _broadcast_weights_rdma(
        self, params, version, bucket_size_mb, fp8_quantize, integrity_check
    ) -> dict[str, Any]:

        group = getattr(self, "_rdma_weight_group", None)
        if group is None:
            raise RuntimeError("RDMA weight group is not initialized")

        if os.environ.get("ATOMRL_SYNC_FP32") != "1":
            # The same FP32 -> BF16 cast as update_weights_ipc_send.
            params = (
                (name, t.to(torch.bfloat16) if t.dtype == torch.float32 else t)
                for name, t in params
            )

        integrity_enabled = (
            bool(integrity_check)
            or os.environ.get("ATOMRL_WEIGHT_SYNC_INTEGRITY", "0") == "1"
        )
        if integrity_enabled:
            from atomrl.engine.inference.weight_integrity import (
                require_finite_stream,
            )

            params = require_finite_stream(params, stage="export")

        if fp8_quantize:
            from atomrl.engine.inference.fp8_weight_quantizer import (
                quantize_weights_fp8_per_block,
            )

            params = quantize_weights_fp8_per_block(
                params,
                pow2_scales=bool(
                    get_nested_config(
                        self.config,
                        "quantization",
                        "rollout",
                        "use_weight_pow2_scale",
                        default=False,
                    )
                ),
            )
            if integrity_enabled:
                params = require_finite_stream(params, stage="fp8_quantize")

        from atomrl.engine.inference.rdma_weight_transfer import send_weight_stream

        stats = send_weight_stream(
            group,
            params,
            bucket_size_bytes=int(bucket_size_mb) * 1024 * 1024,
            version=int(version),
        )
        stats["writer"] = True
        stats["fp8_quantized"] = fp8_quantize
        logger.info("RDMA weight broadcast complete: %s", stats)
        return stats

    def destroy_rdma_weight_group(self) -> bool:
        group = getattr(self, "_rdma_weight_group", None)
        if group is not None:
            import torch.distributed as dist

            dist.destroy_process_group(group)
            self._rdma_weight_group = None
        return True

    @stage_marker(STAGE_UPDATE_WEIGHTS)
    def export_state_dict_safetensors(
        self,
        sync_dir: str,
        max_shard_bytes: int = 4 * 1024 * 1024 * 1024,
        include_names: list[str] | None = None,
        publish_http: bool = True,
    ) -> dict[str, Any]:
        """Collectively export HF weights without returning them through Ray.

        Every rank consumes the parameter generator so Megatron TP/EP
        collectives make progress.  Rank 0 streams bounded CPU shards directly
        to the shared filesystem; other ranks discard each gathered tensor.
        ``include_names`` limits files written by rank 0 while preserving all
        collective generator calls on every rank.
        """
        if self._engine is None:
            raise RuntimeError("init_model() must be called before exporting weights.")

        import json

        from safetensors.torch import save_file

        output_dir = Path(sync_dir)
        is_writer = self.rank == 0
        if is_writer:
            output_dir.mkdir(parents=True, exist_ok=True)
            for old in output_dir.glob("model-*.safetensors"):
                old.unlink()

        shard: dict[str, torch.Tensor] = {}
        shard_keys: list[list[str]] = []
        temp_paths: list[Path] = []
        current_bytes = 0
        total_bytes = 0
        num_params = 0
        selected_names = set(include_names) if include_names is not None else None

        def flush_shard() -> None:
            nonlocal shard, current_bytes
            if not shard:
                return
            idx = len(temp_paths) + 1
            path = output_dir / f"model-{idx:05d}.safetensors.tmp"
            save_file(shard, str(path))
            temp_paths.append(path)
            shard_keys.append(list(shard))
            shard = {}
            current_bytes = 0

        try:
            params, _ = self._engine.get_per_tensor_param()
            for name, param in _whole_tensors(params):
                if not is_writer:
                    continue
                if selected_names is not None and name not in selected_names:
                    continue
                tensor = param.detach().to("cpu").contiguous()
                tensor_bytes = tensor.numel() * tensor.element_size()
                if shard and current_bytes + tensor_bytes > max_shard_bytes:
                    flush_shard()
                shard[name] = tensor
                current_bytes += tensor_bytes
                total_bytes += tensor_bytes
                num_params += 1
        finally:
            self._engine.offload_exported_params()
        if is_writer:
            flush_shard()

            weight_map: dict[str, str] = {}
            shard_count = len(temp_paths)
            for idx, (temp_path, keys) in enumerate(zip(temp_paths, shard_keys), 1):
                filename = f"model-{idx:05d}-of-{shard_count:05d}.safetensors"
                temp_path.replace(output_dir / filename)
                for key in keys:
                    weight_map[key] = filename

            index = {
                "metadata": {"total_size": total_bytes},
                "weight_map": weight_map,
            }
            (output_dir / "model.safetensors.index.json").write_text(
                json.dumps(index, indent=2)
            )

        weight_url = (
            self._ensure_weight_http_server(output_dir)
            if is_writer and publish_http
            else ""
        )
        return {
            "writer": is_writer,
            "num_params": num_params,
            "total_bytes": total_bytes,
            "num_shards": len(temp_paths),
            "weight_url": weight_url,
            "tensor_names": list(weight_map) if is_writer else [],
        }

    def export_draft_state_dict_safetensors(
        self,
        sync_dir: str,
        max_shard_bytes: int = 4 * 1024 * 1024 * 1024,
    ) -> dict[str, Any]:
        """Collectively export the private draft weights under ATOM names."""
        draft_trainer = getattr(self, "_draft_trainer", None)
        if draft_trainer is None:
            raise RuntimeError("online draft trainer is not initialized")

        import json

        from safetensors.torch import save_file

        output_dir = Path(sync_dir)
        is_writer = self.rank == 0
        if is_writer:
            output_dir.mkdir(parents=True, exist_ok=True)
            for old in output_dir.glob("model-*.safetensors"):
                old.unlink()

        params = draft_trainer.iter_export_parameters(world_size=self.world_size)
        shard: dict[str, torch.Tensor] = {}
        shard_keys: list[list[str]] = []
        temp_paths: list[Path] = []
        current_bytes = 0
        total_bytes = 0
        num_params = 0

        def flush_shard() -> None:
            nonlocal shard, current_bytes
            if not shard:
                return
            idx = len(temp_paths) + 1
            path = output_dir / f"model-{idx:05d}.safetensors.tmp"
            save_file(shard, str(path))
            temp_paths.append(path)
            shard_keys.append(list(shard))
            shard = {}
            current_bytes = 0

        for name, param in params:
            if not is_writer:
                continue
            tensor = param.detach().to("cpu").contiguous()
            tensor_bytes = tensor.numel() * tensor.element_size()
            if shard and current_bytes + tensor_bytes > max_shard_bytes:
                flush_shard()
            shard[name] = tensor
            current_bytes += tensor_bytes
            total_bytes += tensor_bytes
            num_params += 1

        weight_map: dict[str, str] = {}
        if is_writer:
            flush_shard()
            shard_count = len(temp_paths)
            for idx, (temp_path, keys) in enumerate(zip(temp_paths, shard_keys), 1):
                filename = f"model-{idx:05d}-of-{shard_count:05d}.safetensors"
                temp_path.replace(output_dir / filename)
                for key in keys:
                    weight_map[key] = filename
            (output_dir / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "metadata": {"total_size": total_bytes},
                        "weight_map": weight_map,
                    },
                    indent=2,
                )
            )

        return {
            "writer": is_writer,
            "num_params": num_params,
            "total_bytes": total_bytes,
            "num_shards": len(temp_paths),
            "tensor_names": list(weight_map) if is_writer else [],
        }

    def _ensure_weight_http_server(self, output_dir: Path) -> str:
        """Expose exported shards to rollout nodes without assuming shared storage."""
        server = getattr(self, "_weight_http_server", None)
        server_root = getattr(self, "_weight_http_root", None)
        if server is None or server_root != output_dir:
            import functools
            import http.server
            import threading

            class _QuietHandler(http.server.SimpleHTTPRequestHandler):
                def log_message(self, _format, *_args) -> None:
                    return

            handler = functools.partial(_QuietHandler, directory=str(output_dir))
            server = http.server.ThreadingHTTPServer(("0.0.0.0", 0), handler)
            thread = threading.Thread(
                target=server.serve_forever,
                name="lumen-weight-http",
                daemon=True,
            )
            thread.start()
            self._weight_http_server = server
            self._weight_http_root = output_dir
            self._weight_http_thread = thread

        import ray

        host = ray.util.get_node_ip_address()
        return f"http://{host}:{server.server_port}"

    def save_checkpoint(self, local_path: str, global_step: int = 0) -> Any:
        """Save this actor rank's sharded training state.

        This mirrors verl's Ray worker checkpoint contract: every actor writes
        its own model/optimizer/scheduler shard under the same step directory.
        """
        if self._engine is None:
            raise RuntimeError("init_model() must be called before save_checkpoint().")
        rank = int(self.rank)
        world = int(self.world_size)
        draft_trainer = getattr(self, "_draft_trainer", None)
        path = Path(local_path)
        path.mkdir(parents=True, exist_ok=True)
        # Native Megatron engine: use sharded dist-checkpoint (no DP duplication,
        # resharding-capable) instead of per-rank torch.save of full weights.
        use_rank_local = (
            os.environ.get("ATOMRL_CHECKPOINT_FORMAT", "").lower() == "rank_local"
        )
        if not use_rank_local and hasattr(self._engine, "save_dist_checkpoint"):
            self._engine.save_dist_checkpoint(str(path), global_step=global_step)
            return True
        module = getattr(self._engine, "module", None)
        optimizer = getattr(self._engine, "optimizer", None)
        scheduler = getattr(self._engine, "lr_scheduler", None)
        if module is None:
            raise RuntimeError("Engine has no module to checkpoint.")

        def _save_rank_state() -> None:
            if module is not None:
                torch.save(
                    module.state_dict(),
                    path / f"model_world_size_{world}_rank_{rank}.pt",
                )
                if optimizer is not None:
                    torch.save(
                        optimizer.state_dict(),
                        path / f"optim_world_size_{world}_rank_{rank}.pt",
                    )
                if draft_trainer is not None and world == 1:
                    draft_trainer.save_checkpoint(
                        path,
                        world_size=world,
                        rank=rank,
                    )
                extra = {
                    "global_step": int(global_step),
                    "lr_scheduler": (
                        scheduler.state_dict() if scheduler is not None else None
                    ),
                    "rng": {
                        "cpu": torch.get_rng_state(),
                        "cuda": (
                            torch.cuda.get_rng_state()
                            if torch.cuda.is_available()
                            else None
                        ),
                    },
                }
                torch.save(
                    extra,
                    path / f"extra_state_world_size_{world}_rank_{rank}.pt",
                )
                del extra
                import gc

                gc.collect()
                try:
                    import ctypes

                    ctypes.CDLL("libc.so.6").malloc_trim(0)
                except (OSError, AttributeError):
                    pass

        def _save_parameter_state() -> None:
            optimizer.save_parameter_state(
                str(path / f"optim_parameter_state_world_size_{world}_rank_{rank}.pt")
            )

        checkpoint_group = create_checkpoint_control_group(world)
        try:
            # Megatron parameters are views of empty DDP storage while offloaded.
            with self._engine.params_on_gpu():
                phases = checkpoint_rank_phases(
                    rank,
                    world,
                    group=checkpoint_group,
                )
                for active_ranks in phases:
                    run_checkpoint_phase(
                        rank,
                        world,
                        _save_rank_state if rank in active_ranks else None,
                        group=checkpoint_group,
                    )
                # Megatron's parameter-state gather is collective, unlike the
                # per-rank writes above, so every rank runs it in one phase: a
                # failed write on the DP root reaches every rank, and none
                # commits. A rank that raises outside a phase's action (e.g.
                # reloading its parameters) or inside the gather before its
                # collective, or is interrupted, leaves the others waiting in
                # the gather or the phase exchange until their timeout.
                if hasattr(optimizer, "save_parameter_state"):
                    run_checkpoint_phase(
                        rank,
                        world,
                        _save_parameter_state,
                        group=checkpoint_group,
                    )
        finally:
            if checkpoint_group is not None:
                torch.distributed.destroy_process_group(checkpoint_group)
        if draft_trainer is not None and world > 1:
            # FSDP2/DCP is collective: every actor must enter together, after
            # the serialized policy writes have completed on every rank.
            draft_trainer.save_checkpoint(
                path,
                world_size=world,
                rank=rank,
            )
        policy_paths = [
            path / f"model_world_size_{world}_rank_{rank}.pt",
            path / f"optim_world_size_{world}_rank_{rank}.pt",
            path / f"optim_parameter_state_world_size_{world}_rank_{rank}.pt",
            path / f"extra_state_world_size_{world}_rank_{rank}.pt",
        ]
        # Only a co-training resume verifies these digests; hashing multi-GB
        # policy and optimizer shards on every save of a plain run is a cost
        # nothing reads back.
        policy_files = [
            {
                "filename": item.name,
                "size": item.stat().st_size,
                "sha256": sha256_file(item) if draft_trainer is not None else None,
            }
            for item in policy_paths
            if item.is_file()
        ]
        draft_manifest = None
        if draft_trainer is not None:
            draft_paths = (
                draft_trainer.distributed_checkpoint_paths(path, world_size=world)
                if world > 1
                else draft_trainer.checkpoint_paths(path, world_size=world, rank=rank)
            )
            draft_manifest_path = draft_paths["manifest"]
            draft_manifest = {
                "filename": draft_manifest_path.name,
                "size": draft_manifest_path.stat().st_size,
                "sha256": sha256_file(draft_manifest_path),
            }
        commit = {
            "version": 1,
            "global_step": int(global_step),
            "world_size": world,
            "rank": rank,
            "policy_files": policy_files,
            "draft_manifest": draft_manifest,
        }
        commit_path = path / f"actor_commit_world_size_{world}_rank_{rank}.pt"
        temporary_commit = commit_path.with_name(f".{commit_path.name}.tmp")
        torch.save(commit, temporary_commit)
        os.replace(temporary_commit, commit_path)
        return commit

    def get_checkpoint_commit(self, local_path: str) -> dict[str, Any] | None:
        path = (
            Path(local_path)
            / f"actor_commit_world_size_{int(self.world_size)}_rank_{int(self.rank)}.pt"
        )
        if not path.is_file():
            return None
        commit = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(commit, dict):
            raise TypeError(f"actor checkpoint commit must be a mapping: {path}")
        return commit

    def prune_checkpoints(
        self,
        checkpoint_root: str,
        max_to_keep: int,
        discard_step: int | None = None,
        committed_step: int | None = None,
        drop_newer: bool = True,
    ) -> list[str]:
        """Prune actor shards on the node-local filesystem that owns them.

        ``discard_step`` names a step whose directory the controller knows is an
        uncommitted leftover of a crashed save that is about to be written
        again. It is removed first and not counted, so that step-ordered
        pruning cannot keep it and delete the last committed checkpoint.

        ``committed_step`` names the last committed step: it is never removed,
        and every newer directory is the leftover of a crashed save (the
        tracker only moves once a save commits) and is removed too. That covers
        what ``discard_step`` cannot: after a resume with a different save
        interval a leftover can sit at a step other than the one about to be
        saved, and would otherwise take a keep slot and push out a real
        checkpoint. The committed directory still counts toward
        ``max_to_keep``; the oldest others go first. ``drop_newer=False`` keeps
        the protection but not the removal, for a prune after a commit, where a
        newer directory may be a real commit of a rewound run.
        """
        if int(self.rank) != 0:
            return []
        root = Path(checkpoint_root)
        if not root.is_dir():
            return []
        pattern = re.compile(r"global_step_(\d+)$")
        checkpoints: list[tuple[int, Path]] = []
        removed: list[str] = []
        for child in root.iterdir():
            match = pattern.match(child.name)
            if child.is_dir() and match:
                if discard_step is not None and int(match.group(1)) == discard_step:
                    shutil.rmtree(child, ignore_errors=True)
                    removed.append(str(child))
                    logger.info("Dropped stale actor-node checkpoint: %s", child)
                    continue
                step = int(match.group(1))
                if drop_newer and committed_step is not None and step > committed_step:
                    shutil.rmtree(child, ignore_errors=True)
                    removed.append(str(child))
                    logger.info("Dropped uncommitted actor-node checkpoint: %s", child)
                    continue
                checkpoints.append((step, child))
        checkpoints.sort(key=lambda item: item[0])
        while len(checkpoints) > max(0, int(max_to_keep)):
            index = next(
                (
                    i
                    for i, (step, _) in enumerate(checkpoints)
                    if step != committed_step
                ),
                None,
            )
            if index is None:
                break
            _, old = checkpoints.pop(index)
            shutil.rmtree(old)
            removed.append(str(old))
            logger.info("Pruned actor-node checkpoint: %s", old)
        return removed

    def load_checkpoint(self, local_path: str) -> int:
        """Load this actor rank's sharded training state and return global_step."""
        if self._engine is None:
            raise RuntimeError("init_model() must be called before load_checkpoint().")
        rank = int(self.rank)
        world = int(self.world_size)
        draft_trainer = getattr(self, "_draft_trainer", None)
        path = Path(local_path)
        use_rank_local = (
            os.environ.get("ATOMRL_CHECKPOINT_FORMAT", "").lower() == "rank_local"
        )
        if not use_rank_local and hasattr(self._engine, "load_dist_checkpoint"):
            return self._engine.load_dist_checkpoint(str(path))
        module = getattr(self._engine, "module", None)
        optimizer = getattr(self._engine, "optimizer", None)
        scheduler = getattr(self._engine, "lr_scheduler", None)
        if module is None:
            raise RuntimeError("Engine has no module to restore.")

        model_path = path / f"model_world_size_{world}_rank_{rank}.pt"
        optim_path = path / f"optim_world_size_{world}_rank_{rank}.pt"
        optim_parameter_path = (
            path / f"optim_parameter_state_world_size_{world}_rank_{rank}.pt"
        )
        extra_path = path / f"extra_state_world_size_{world}_rank_{rank}.pt"
        global_step = 0
        committed_global_step: int | None = None
        validated_draft = None
        legacy_policy_only = False
        distributed_draft = draft_trainer is not None and world > 1

        def _preflight_draft_state() -> None:
            nonlocal committed_global_step, legacy_policy_only, validated_draft
            commit_path = path / f"actor_commit_world_size_{world}_rank_{rank}.pt"
            draft_metadata = None
            if commit_path.is_file():
                commit = torch.load(commit_path, map_location="cpu", weights_only=False)
                if (
                    not isinstance(commit, dict)
                    or commit.get("version") != 1
                    or int(commit.get("world_size", -1)) != world
                    or int(commit.get("rank", -1)) != rank
                ):
                    raise ValueError("actor checkpoint commit descriptor is invalid")
                committed_global_step = int(commit.get("global_step", -1))
                expected_policy_files = {
                    f"model_world_size_{world}_rank_{rank}.pt",
                    f"extra_state_world_size_{world}_rank_{rank}.pt",
                }
                if optimizer is not None:
                    expected_policy_files.add(
                        f"optim_world_size_{world}_rank_{rank}.pt"
                    )
                    if hasattr(optimizer, "load_parameter_state"):
                        expected_policy_files.add(
                            "optim_parameter_state_"
                            f"world_size_{world}_rank_{rank}.pt"
                        )
                policy_metadata = commit.get("policy_files")
                if not isinstance(policy_metadata, list):
                    raise ValueError("actor checkpoint policy file manifest is invalid")
                metadata_names = [
                    metadata.get("filename")
                    for metadata in policy_metadata
                    if isinstance(metadata, dict)
                ]
                if (
                    len(metadata_names) != len(policy_metadata)
                    or any(not isinstance(name, str) for name in metadata_names)
                    or len(metadata_names) != len(set(metadata_names))
                    or set(metadata_names) != expected_policy_files
                ):
                    raise ValueError(
                        "actor checkpoint policy payload set mismatch: "
                        f"expected={sorted(expected_policy_files)!r}, "
                        f"actual={metadata_names!r}"
                    )
                for metadata in policy_metadata:
                    filename = (
                        metadata.get("filename") if isinstance(metadata, dict) else None
                    )
                    if not isinstance(filename, str) or Path(filename).name != filename:
                        raise ValueError("actor checkpoint filename is unsafe")
                    payload = path / filename
                    # A save without a draft records no digest (hashing every
                    # multi-GB shard of a plain run is a cost nothing reads):
                    # the size alone is checked then.
                    expected_digest = metadata.get("sha256")
                    if (
                        not payload.is_file()
                        or payload.stat().st_size != metadata.get("size")
                        or (
                            expected_digest is not None
                            and sha256_file(payload) != expected_digest
                        )
                    ):
                        raise ValueError(
                            f"actor checkpoint payload integrity failed: {filename}"
                        )
                draft_metadata = commit.get("draft_manifest")
                # ``None``: saved by a run without a draft, so a co-training
                # resume finds no draft state below and takes the policy-only
                # (or, distributed, the refusing) branch with its own message.
                if draft_metadata is not None and not isinstance(draft_metadata, dict):
                    raise ValueError("actor checkpoint draft manifest is invalid")
            elif distributed_draft:
                raise FileNotFoundError(
                    "distributed actor checkpoint commit descriptor is missing"
                )
            draft_paths = (
                draft_trainer.distributed_checkpoint_paths(path, world_size=world)
                if distributed_draft
                else draft_trainer.checkpoint_paths(
                    path,
                    world_size=world,
                    rank=rank,
                )
            )
            if any(draft_path.is_file() for draft_path in draft_paths.values()):
                if commit_path.is_file():
                    if draft_metadata is None:
                        raise ValueError(
                            "actor checkpoint holds draft state its commit "
                            "descriptor does not list"
                        )
                    draft_manifest_path = draft_paths["manifest"]
                    if (
                        draft_manifest_path.name != draft_metadata.get("filename")
                        or draft_manifest_path.stat().st_size
                        != draft_metadata.get("size")
                        or sha256_file(draft_manifest_path)
                        != draft_metadata.get("sha256")
                    ):
                        raise ValueError(
                            "actor checkpoint draft manifest integrity failed"
                        )
                # Keep all reads and structural checks ahead of every rank's
                # policy/draft mutation pass.
                validated_draft = draft_trainer.validate_checkpoint(
                    path,
                    world_size=world,
                    rank=rank,
                )
            elif distributed_draft:
                raise FileNotFoundError(
                    "distributed online-draft checkpoint is missing; refusing "
                    "to resume policy weights with a freshly initialized draft"
                )
            elif draft_metadata is not None:
                raise FileNotFoundError(
                    "actor checkpoint commit lists a draft manifest but the "
                    "draft checkpoint files are missing; refusing to resume "
                    "policy weights with a freshly initialized draft"
                )
            else:
                legacy_policy_only = True

        def _load_rank_state() -> None:
            nonlocal global_step
            if legacy_policy_only and not distributed_draft:
                logger.warning(
                    "Loading legacy policy-only checkpoint on actor rank %d; "
                    "the online draft model and optimizer remain freshly "
                    "initialized at draft step zero.",
                    rank,
                )
            if not model_path.is_file():
                raise FileNotFoundError(f"Missing actor checkpoint shard: {model_path}")
            module_state = torch.load(
                model_path, map_location="cpu", weights_only=False
            )
            module.load_state_dict(module_state)
            del module_state
            if optimizer is not None and optim_path.is_file():
                optim_state = torch.load(
                    optim_path, map_location="cpu", weights_only=False
                )
                patch_hybrid_load = getattr(
                    self._engine,
                    "_patch_hybrid_optimizer_checkpoint_load",
                    None,
                )
                if callable(patch_hybrid_load):
                    patch_hybrid_load()
                optimizer.load_state_dict(optim_state)
                del optim_state
            if hasattr(optimizer, "load_parameter_state"):
                # Only roots write a file; a chained optimizer can have a
                # different root for dense and expert optimizer state.
                parts = getattr(optimizer, "chained_optimizers", [optimizer])
                needs_file = any(
                    not hasattr(part, "data_parallel_group")
                    or part.data_parallel_group.rank() == 0
                    for part in parts
                )
                if needs_file and not optim_parameter_path.is_file():
                    raise FileNotFoundError(
                        "Missing distributed optimizer parameter state: "
                        f"{optim_parameter_path}"
                    )
            elif optimizer is not None and hasattr(optimizer, "reload_model_params"):
                optimizer.reload_model_params()
            if extra_path.is_file():
                extra = torch.load(extra_path, map_location="cpu", weights_only=False)
                global_step = int(extra.get("global_step", 0))
                if (
                    committed_global_step is not None
                    and global_step != committed_global_step
                ):
                    raise ValueError(
                        "actor checkpoint commit/global-step mismatch: "
                        f"commit={committed_global_step}, extra={global_step}"
                    )
                sched_state = extra.get("lr_scheduler")
                if scheduler is not None and sched_state is not None:
                    scheduler.load_state_dict(sched_state)
                rng = extra.get("rng") or {}
                if rng.get("cpu") is not None:
                    torch.set_rng_state(rng["cpu"])
                if torch.cuda.is_available() and rng.get("cuda") is not None:
                    torch.cuda.set_rng_state(rng["cuda"])
                del extra
            if validated_draft is not None and not distributed_draft:
                draft_trainer.load_checkpoint(
                    path,
                    world_size=world,
                    rank=rank,
                    validated_checkpoint=validated_draft,
                )
            import gc

            gc.collect()
            try:
                import ctypes

                ctypes.CDLL("libc.so.6").malloc_trim(0)
            except (OSError, AttributeError):
                pass

        checkpoint_group = create_checkpoint_control_group(world)
        try:
            with self._engine.params_on_gpu():
                if distributed_draft:
                    # Validate every rank's view before any policy or draft mutation,
                    # and propagate one rank's filesystem error to every peer.
                    run_checkpoint_phase(
                        rank,
                        world,
                        _preflight_draft_state,
                        group=checkpoint_group,
                    )
                phases = checkpoint_rank_phases(
                    rank,
                    world,
                    group=checkpoint_group,
                )
                if draft_trainer is not None and not distributed_draft:
                    for active_ranks in phases:
                        run_checkpoint_phase(
                            rank,
                            world,
                            _preflight_draft_state if rank in active_ranks else None,
                            group=checkpoint_group,
                        )
                for active_ranks in phases:
                    run_checkpoint_phase(
                        rank,
                        world,
                        _load_rank_state if rank in active_ranks else None,
                        group=checkpoint_group,
                    )
                # Every DP peer must enter the scatter, including non-roots
                # without an optimizer parameter file of their own. It runs
                # outside run_checkpoint_phase's failure exchange: a root whose
                # file exists but fails to load (e.g. truncated) raises alone,
                # and its peers wait in the scatter until the process-group
                # timeout.
                if hasattr(optimizer, "load_parameter_state"):
                    optimizer.load_parameter_state(str(optim_parameter_path))
        finally:
            if checkpoint_group is not None:
                torch.distributed.destroy_process_group(checkpoint_group)
        if distributed_draft and validated_draft is not None:
            draft_trainer.load_checkpoint(
                path,
                world_size=world,
                rank=rank,
                validated_checkpoint=validated_draft,
            )
        return global_step

    @staticmethod
    def _sent_nbytes(param: torch.Tensor, keep_fp32: bool) -> int:
        """Bytes sent for one parameter after the optional FP32-to-BF16 cast."""
        itemsize = param.element_size()
        if param.dtype == torch.float32 and not keep_fp32:
            itemsize = torch.bfloat16.itemsize
        return int(param.numel()) * itemsize

    def _rollout_fp8_checkpoint_layout(self) -> CheckpointLayout:
        """Layout of the block-FP8 checkpoint ``policy.model_name`` names, which
        an ATOM rollout loads and takes a checkpoint-format sync in
        (``option_paths.check_setup`` refuses an ``atom_cfg.engine_kwargs``
        model other than it, and ``RLTrainer._setup_ray_atom_rollout`` one that
        ``fp8_checkpoint_refusal`` names a reason for). Read on the first such
        sync and kept."""
        if not hasattr(self, "_fp8_checkpoint_layout"):
            self._fp8_checkpoint_layout = CheckpointLayout.from_model(
                str(get_nested_config(self.config, "policy", "model_name", default=""))
            )
        return self._fp8_checkpoint_layout

    @stage_marker(STAGE_UPDATE_WEIGHTS)
    def update_weights_ipc_send(
        self,
        bucket_size_mb: int = 512,
        use_shm: bool = False,
        version: int | None = None,
        fp8_quantize: bool = False,
        rollout_tp: int = 1,
        is_atom: bool = False,
    ) -> dict[str, float]:
        return self._update_weights_ipc_send(
            scope="policy",
            bucket_size_mb=bucket_size_mb,
            use_shm=use_shm,
            version=version,
            fp8_quantize=fp8_quantize,
            rollout_tp=rollout_tp,
            is_atom=is_atom,
        )

    def update_draft_weights_ipc_send(
        self,
        bucket_size_mb: int = 512,
        use_shm: bool = False,
        version: int | None = None,
        rollout_tp: int = 1,
        is_atom: bool = True,
    ) -> dict[str, float]:
        return self._update_weights_ipc_send(
            scope="draft",
            bucket_size_mb=bucket_size_mb,
            use_shm=use_shm,
            version=version,
            fp8_quantize=False,
            rollout_tp=rollout_tp,
            is_atom=is_atom,
        )

    def _update_weights_ipc_send(
        self,
        *,
        scope: str,
        bucket_size_mb: int,
        use_shm: bool,
        version: int | None,
        fp8_quantize: bool,
        rollout_tp: int = 1,
        is_atom: bool = False,
    ) -> dict[str, float]:
        """Stream full (all-gathered) weights to the colocated vLLM or ATOM replica.

        With ``fp8_quantize=True`` the weights are cast to FP8 e4m3 with
        per-128x128-block scales before they go on the wire: roughly 42% fewer
        bytes, and the rollout loads them directly instead of re-quantizing BF16.
        An ATOM rollout gets the tensors of the block-FP8 checkpoint it loads
        (``is_checkpoint_format_sync``, ``export_like_checkpoint``), which
        ``RLTrainer._setup_ray_atom_rollout`` checks it can take; a vLLM
        ``fp8_per_block`` model gets ``.weight`` plus ``.weight_scale_inv``, the
        same as ``send_weights_rdma`` sends, which
        ``WeightSyncConfig.validate_fp8_quantization_location`` requires.

        verl-aligned ZMQ CUDA-IPC weight sync. ``full_tensor()`` is an FSDP
        all-gather COLLECTIVE, so every actor must call this concurrently (the
        trainer dispatches it to all actors at once).

        Socket keys must match the receiver's ``_get_zmq_handle``, i.e.
        ``{job_id, replica_rank, local_rank}``. With a TP=N rollout engine per N
        actors, actor ``rank`` owns TP rank ``rank % N`` of replica ``rank // N``
        -- the same order VLLMReplicaManager used to build the engine's
        ``CUDA_VISIBLE_DEVICES``, so each actor talks to the worker sitting on
        its own GPU. Every worker receives the full tensors; vLLM's weight
        loaders take their own slice. For a BF16 sync an ATOM replica has only
        the rank-0 socket and copies each bucket to its other GPUs, so there only
        local rank 0 sends; for a checkpoint-format sync every ATOM TP rank has
        its own socket (``ATOMRayServer._update_weights_per_gpu_ipc_sync``), so
        every actor sends, as for vLLM. The trainer passes N as ``rollout_tp``,
        from its replica manager, and whether the rollout is ATOM as
        ``is_atom``. The sync gives back, also when it raises, what the engine
        reloaded for the export (``offload_exported_params``; the draft's
        export does not go through the engine, so there is nothing to give
        back).

        Returns a dict of sync-only timing and peak-memory metrics. The trainer
        aggregates the max across ranks.
        """
        if self._engine is None:
            raise RuntimeError(
                "init_model() must be called before update_weights_ipc_send()."
            )
        if scope not in {"policy", "draft"}:
            raise ValueError(f"invalid weight scope {scope!r}")
        if scope == "draft" and fp8_quantize:
            raise ValueError("online draft weight sync does not support FP8 transport")
        if scope == "draft":
            timeout_s = int(
                get_nested_config(
                    self.config,
                    "weight_sync",
                    "timeout_s",
                    default=600,
                )
                or 600
            )
            os.environ["LUMEN_WEIGHT_TRANSFER_ZMQ_TIMEOUT_MS"] = str(timeout_s * 1000)

        import asyncio

        import ray
        from torch.distributed.tensor import DTensor

        from atomrl.engine.inference.bucketed_weight_transfer import (
            BucketedWeightSender,
        )

        job_id = ray.get_runtime_context().get_job_id()
        replica_rank = self.rank // rollout_tp
        local_rank = self.rank % rollout_tp
        handle = (
            f"ipc:///tmp/lumen-colocate-zmq-{job_id}"
            f"-replica-{replica_rank}-rank-{local_rank}.sock"
        )
        backend = GenerationBackend.ATOM if is_atom else GenerationBackend.VLLM
        checkpoint_layout = (
            self._rollout_fp8_checkpoint_layout()
            if is_checkpoint_format_sync(backend.value, fp8_quantize)
            else None
        )
        # The checkpoint layout fixes each tensor's dtype, FP32 ones included.
        keep_fp32 = (
            checkpoint_layout is not None or os.environ.get("ATOMRL_SYNC_FP32") == "1"
        )

        gb = 1024.0**3
        alloc0 = 0.0
        if torch.cuda.is_available():
            self._peak_carry_alloc = max(
                self._peak_carry_alloc,
                float(torch.cuda.max_memory_allocated()),
            )
            self._peak_carry_reserved = max(
                self._peak_carry_reserved,
                float(torch.cuda.max_memory_reserved()),
            )
            alloc0 = float(torch.cuda.memory_allocated())
            torch.cuda.reset_peak_memory_stats()
            # The training-peak cache is already back: the trainer calls
            # free_cached_memory on every actor before this send.

        # Expert stacks load as one copy per stack instead of vLLM's per-expert
        # loader; only vLLM's receiver understands the stacked names.
        stack_experts = (
            not is_atom
            and os.environ.get("ATOMRL_WEIGHT_SYNC_STACK_EXPERTS", "1") != "0"
        )
        expected_names = None
        gather_s = 0.0
        try:
            # A BF16 ATOM replica only reads the export on its first rank.
            is_first_rank_only = is_atom and checkpoint_layout is None
            consumers = (
                frozenset(range(0, self.world_size, rollout_tp))
                if is_first_rank_only
                else None
            )
            if scope == "draft":
                draft_trainer = getattr(self, "_draft_trainer", None)
                if draft_trainer is None:
                    raise RuntimeError("online draft trainer is not initialized")
                expected_names = draft_trainer.export_parameter_names(
                    world_size=self.world_size
                )
                params = draft_trainer.iter_export_parameters(
                    world_size=self.world_size
                )
            else:
                params, _ = self._engine.get_per_tensor_param(
                    stack_experts=stack_experts,
                    stage_on_gpu=False,
                    consumer_ranks=consumers,
                )
            policy_model_type = str(
                getattr(
                    getattr(getattr(self._engine, "module", None), "config", None),
                    "model_type",
                    "",
                )
                or ""
            )

            def _gather_ipc_tensor(param):
                # CPU-offloaded shards must reach the mesh device on every rank,
                # including those that only participate in the all-gather.
                if not isinstance(param, DTensor):
                    return param
                if param.device.type != param.device_mesh.device_type:
                    param = param.to("cuda", non_blocking=True)
                return param.full_tensor()

            if is_first_rank_only and local_rank != 0:
                # A BF16 ATOM sync listens on its replica's rank-0 socket only;
                # its weight loader packs each bucket and copies it to the
                # replica's other GPUs. The export still has to be drained: its
                # gathers are collectives the sending rank waits on.
                t0 = time.perf_counter()
                for _name, param in params:
                    _gather_ipc_tensor(param)
                gather_s = time.perf_counter() - t0
                peak = (
                    torch.cuda.max_memory_allocated()
                    if torch.cuda.is_available()
                    else 0
                )
                return {
                    "gather_s": gather_s,
                    "send_s": 0.0,
                    "total_s": gather_s,
                    "peak_alloc_gb": peak / gb,
                    "peak_extra_gb": max(0.0, peak - alloc0) / gb,
                }

            def _gen():
                nonlocal gather_s
                it = iter(params)
                while True:
                    t0 = time.perf_counter()
                    try:
                        name, param = next(it)
                    except StopIteration:
                        break
                    full = _gather_ipc_tensor(param).detach()
                    if full.dtype == torch.float32 and not keep_fp32:
                        full = full.to(torch.bfloat16)
                    if not full.is_cuda:
                        full = full.to("cuda", non_blocking=True)
                    gather_s += time.perf_counter() - t0
                    if scope == "policy" and is_atom:
                        name = _atom_policy_weight_name(name, policy_model_type)
                    yield name, full
                    del full, param, name

            # ATOM's ModelRunner opens the staging buffer once per update cycle and
            # holds that mapping until the last bucket, so the bucket must be able to
            # hold the largest single tensor -- growing it mid-cycle would leave the
            # runner reading through a stale, shorter mapping. Qwen3-30B-A3B's fused
            # expert weight is 768 MiB, past the 512 MiB default. vLLM re-opens per
            # bucket and needs no such floor.
            # The engine says how large that is: the Megatron engines hand out a
            # one-shot stream gathered by collectives, which only the send drains.
            # A block-FP8 checkpoint's own tensors are sized by its layout.
            min_bucket_bytes = 0
            if checkpoint_layout is not None:
                min_bucket_bytes = checkpoint_layout.max_sent_nbytes()
            elif is_atom:
                if scope == "draft":
                    min_bucket_bytes = max(
                        (
                            self._sent_nbytes(p, keep_fp32)
                            for _, p in self._draft_trainer.model.named_parameters()
                        ),
                        default=0,
                    )
                else:
                    min_bucket_bytes = self._engine.largest_export_tensor_bytes(
                        keep_fp32
                    )

            # ATOM's receive loop needs the whole bucket for its largest tensor
            # and one mapping per cycle, so it keeps the verl protocol.
            legacy = {"gc_collect": True, "double_buffer": False} if is_atom else {}

            stream = _gen()
            if checkpoint_layout is not None:
                stream = export_like_checkpoint(stream, checkpoint_layout)
            elif fp8_quantize:
                # After _gen(), not inside it: the quantizer needs the full
                # (all-gathered), device-resident tensor that _gen() produces.
                from atomrl.engine.inference.fp8_weight_quantizer import (
                    quantize_weights_fp8_per_block,
                )

                stream = quantize_weights_fp8_per_block(
                    stream,
                    pow2_scales=bool(
                        get_nested_config(
                            self.config,
                            "quantization",
                            "rollout",
                            "use_weight_pow2_scale",
                            default=False,
                        )
                    ),
                )

            sender = BucketedWeightSender(
                zmq_handle=handle,
                bucket_size_mb=int(bucket_size_mb),
                use_shm=bool(use_shm),
                version=version,
                scope=scope,
                expected_names=expected_names,
                min_bucket_bytes=min_bucket_bytes,
                **legacy,
            )
            t_send = time.perf_counter()
            asyncio.run(sender.async_send_weights(stream))
            total_s = time.perf_counter() - t_send
        finally:
            self._engine.offload_exported_params()
        peak_alloc = 0.0
        if torch.cuda.is_available():
            peak_alloc = float(torch.cuda.max_memory_allocated())
        result = {
            "gather_s": gather_s,
            "send_s": max(0.0, total_s - gather_s),
            "total_s": total_s,
            "peak_alloc_gb": peak_alloc / gb,
            "peak_extra_gb": max(0.0, peak_alloc - alloc0) / gb,
            **{f"sender_{k}": float(v) for k, v in sender.stats.items()},
        }
        if scope == "draft":
            result["joint_local_version"] = float(
                self._draft_trainer.joint_local_version
            )
            result["rollout_refit_version"] = float(version or 0)
        return result

    def cleanup(self) -> None:
        self._engine = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        super().cleanup()
