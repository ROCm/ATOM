# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Unified YAML + OmegaConf configuration system for AtomRL."""

from __future__ import annotations

import argparse
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from atomrl.architecture.config.assembly_config import RuntimeAssemblyConfig
from atomrl.core.types import (
    AlgorithmName,
    GenerationBackend,
    TrainingBackend,
)

logger = logging.getLogger(__name__)


@dataclass
class FSDPEngineConfig:
    """Configuration for the FSDP2 training engine."""

    strategy: str = "fsdp2"
    fsdp_size: int = -1
    param_offload: bool = False
    optimizer_offload: bool = False
    grad_offload: bool = False
    reshard_after_forward: bool = True
    forward_only: bool = False
    seed: int = 42
    model_dtype: str = "bf16"
    mixed_precision: dict | None = None
    use_remove_padding: bool = True
    ulysses_sequence_parallel_size: int = 1
    forward_prefetch: bool = False
    use_orig_params: bool = True
    use_torch_compile: bool = False
    # Opt-in stub body for tests and offline development: when set, the engine
    # builds _TinyLM with this arch instead of loading ``local_path``.
    tiny_lm: dict | None = None
    # Load FSDP2 actor shards from a shared checkpoint directory created by
    # atomrl.dcp_weights. If unset, rank 0 loads the Hugging Face weights.
    dcp_path: str | None = None


@dataclass
class OptimizerConfig:
    """Optimizer and LR scheduler configuration."""

    optimizer_type: str = "adamw"
    lr: float = 1e-6
    weight_decay: float = 0.01
    clip_grad: float = 1.0
    lr_scheduler_type: str = "cosine"
    lr_warmup_steps: int = 10
    lr_warmup_steps_ratio: float = 0.0
    # PolicyConfig.lr_warmup_init; read by megatron_native only.
    lr_warmup_init: float = 0.0
    total_training_steps: int = 1000
    min_lr_ratio: float = 0.0
    num_cycles: float = 0.5
    # Mirror of the same four fields on PolicyConfig, which is where configs
    # set them. ``actor_worker._build_optimizer_config`` forwards them here for
    # the Megatron engines to read; declaring them keeps the FSDP2 path, which
    # builds this dataclass from that same dict, from rejecting them.
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_eps: float = 1e-8
    sgd_momentum: float = 0.0


@dataclass
class LoRAConfig:
    """LoRA / PEFT configuration."""

    enabled: bool = False
    rank: int = 0
    alpha: int = 16
    target_modules: list | None = None
    exclude_modules: list | None = None
    merge: bool = False
    adapter_path: str | None = None


@dataclass
class HFModelConfig:
    """HuggingFace model loading configuration."""

    local_path: str = ""
    model_type: str = "language_model"
    trust_remote_code: bool = True
    use_remove_padding: bool = True
    enable_gradient_checkpointing: bool = True
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    use_liger: bool = False
    use_fused_kernels: bool = False
    calculate_entropy: bool = False
    calculate_sum_pi_squared: bool = False


@dataclass
class ClusterConfig:
    num_nodes: int = 1
    gpus_per_node: int = 1
    ray_address: str | None = None


@dataclass
class RayWorkerRoleConfig:
    """Per-role worker-group orchestration knobs for Ray controller path."""

    # 0 means auto-infer from pool world size.
    num_workers: int = 0
    # Supported dispatch modes:
    # - dp_compute_proto (default)
    # - dp_compute
    # - dp_compute_proto_with_func
    # - dp_compute_metric
    # - one_to_all
    # - all_to_all
    # - rank_zero
    # - direct_rollout_method (forbidden in controller dispatch path)
    # Legacy alias accepted at runtime: broadcast -> one_to_all
    dispatch_mode: str = "dp_compute_proto"
    mesh_mapping: list[int] | None = None
    lazy_dispatch_key: str | None = None
    detached: bool = False
    process_on_nodes: list[int] | None = None
    max_colocate_count: int = 1
    topology_tags: dict[str, str] = field(default_factory=dict)
    # Placement for a worker that holds several GPUs, runs on its own image or
    # keeps its own environment, such as an actor on another framework driving
    # a node's trainer GPUs from one process. GPUs per worker (0 keeps the
    # pool's share, at most one; above one, a whole number), custom Ray
    # resources per worker (for example {"jax_trainer": 4}, which
    # `ray start --resources` gives that image's nodes), and a Ray runtime_env
    # for the worker, under the launch hook's patch.
    gpus_per_worker: float = 0.0
    resources: dict[str, float] = field(default_factory=dict)
    runtime_env: dict[str, Any] = field(default_factory=dict)


@dataclass
class FullyAsyncRolloutConfig:
    """Streaming rollout ahead of training, as in verl's fully_async_policy.

    Needs controller.ray.rollout.num_workers > 0 and the vLLM rollout.
    """

    enabled: bool = False
    # Optimizer steps between two weight syncs.
    trigger_parameter_sync_step: int = 1
    # Per sync period the rollout budgets (1 + this) periods' worth of prompt
    # groups, counting the ones in flight at the recent filter_groups keep rate,
    # so a period can end over budget when more of them are kept. Even at 0
    # some groups train one sync late: those still in flight at a sync, and
    # with filter_groups the surplus submitted to make up for dropped groups.
    staleness_threshold: float = 0.0
    # On a weight sync, freeze in-flight requests and continue them on the new
    # weights instead of waiting for them to finish.
    partial_rollout: bool = False
    # Prompt groups generating at once; 0 = max_num_seqs // n per replica.
    max_inflight_groups: int = 0
    # Validate on a background thread while training goes on, sharing the
    # rollout pool with the training groups. With partial_rollout a weight sync
    # freezes validation requests along with the groups and they finish on the
    # newer weights (val/finished_version says how much newer); without it the
    # next sync waits for validation to finish. The final step validates in
    # the foreground.
    overlap_validation: bool = False


@dataclass
class RayControllerConfig:
    """Ray-controller runtime options for the trainer main path."""

    enabled: bool = False
    fuse_actor_ref: bool = False
    # Reference log-probs from the actors themselves: each keeps its shard of
    # the initial weights on the GPU by default. Set
    # policy.training.megatron_cfg.reference_weights_on_cpu for pinned host
    # storage between forwards. No reference workers start. megatron_native only.
    ref_in_actor: bool = False
    actor: RayWorkerRoleConfig = field(default_factory=RayWorkerRoleConfig)
    ref: RayWorkerRoleConfig = field(default_factory=RayWorkerRoleConfig)
    rollout: RayWorkerRoleConfig = field(default_factory=RayWorkerRoleConfig)
    # Optional role->pool name mapping for complex topology routing.
    topology_map: dict[str, str] = field(default_factory=dict)
    # Generate step s+1 on the rollout pool while step s trains, as in verl's
    # one_step_off_policy. Needs rollout.num_workers > 0; every batch after the
    # first then trains one update after the weights that generated it.
    one_step_off_policy: bool = False
    fully_async: FullyAsyncRolloutConfig = field(
        default_factory=FullyAsyncRolloutConfig
    )


@dataclass
class ControllerConfig:
    ray: RayControllerConfig = field(default_factory=RayControllerConfig)


@dataclass
class MegatronConfig:
    # Parallelism sizes. NOTE: field names match what ``actor_worker`` and the
    # Megatron engines read (``*_model_parallel_size`` + ``context_parallel_size``).
    # (Previously named ``tensor_parallel_size`` / ``pipeline_parallel_size`` /
    # ``expert_parallel_size``, which silently never reached the engine -> TP/PP
    # config was ignored. See megatron-native-refactor handoff §2.)
    tensor_model_parallel_size: int = 1
    pipeline_model_parallel_size: int = 1
    context_parallel_size: int = 1
    expert_model_parallel_size: int = 1
    # Sequence parallelism (TP-only): shards activations along the sequence dim.
    # Requires seq length divisible by TP, so it is OFF by default for RL's
    # variable-length forwards (per-sequence / packed thd).
    sequence_parallel: bool = False
    # DSV4 TileLang indexer launch tuning. MI300X requires block_n=64 and
    # num_stages=1 to stay within its 64 KiB LDS limit.
    v4_indexer_block_n: int | None = None
    v4_indexer_num_stages: int | None = None
    # ---- MoE / Expert Parallel ----
    # ``num_experts`` (a.k.a. num_moe_experts) is auto-detected from the HF config
    # when None; set it explicitly only to override. All the ``moe_*`` knobs below
    # are likewise auto-derived from the HF config when left None, and forwarded to
    # Megatron's TransformerConfig only when the model is MoE (dense path ignores
    # them). ``expert_model_parallel_size`` shards experts across EP ranks;
    # ``expert_tensor_parallel_size`` (ETP) additionally TP-shards each expert.
    num_experts: int | None = None
    moe_grouped_gemm: bool = True
    expert_tensor_parallel_size: int | None = None
    moe_router_topk: int | None = None
    moe_router_load_balancing_type: str = (
        "aux_loss"  # "aux_loss" | "none" | "seq_aux_loss"
    )
    moe_router_pre_softmax: bool | None = None
    moe_router_score_function: str | None = None  # "softmax" | "sigmoid"
    # fp32 router improves expert-selection stability (bf16 top-k flips experts ->
    # large train/rollout log-prob mismatch). Defaults to fp32 for MoE.
    moe_router_dtype: str | None = "fp32"  # None | "fp32" | "fp64"
    moe_router_topk_scaling_factor: float | None = None
    moe_shared_expert_intermediate_size: int | None = None
    moe_aux_loss_coeff: float = 0.0  # 0 keeps RL loss unchanged
    moe_router_bias_update_rate: float | None = None
    # Keep the router at its initial weights (NeMo-RL's GRPO default).
    # megatron_native only; other backends refuse it.
    freeze_moe_router: bool = False
    # "fp32": the experts get fp32 routing probabilities from an fp64 router, so the
    # probability-weighted activation runs in fp32 (about 4e-6 of the bf16
    # activations move by one ulp). None keeps the router's dtype.
    moe_expert_probs_dtype: str | None = None
    # Write routed-token counts per expert and MoE layer here after every update.
    moe_expert_load_dump: str | None = None
    # Place experts on EP ranks by such counts instead of contiguously; only where
    # an expert runs changes. Not with dist checkpoints; a rank-local checkpoint
    # resumes only with the same counts file and EP size.
    moe_expert_placement: str | None = None
    # Sort the router's top-k in no-grad (log-prob / reference) forwards too, as
    # training forwards do; unsorted, ROCm's order varies and those forwards do
    # not reproduce bit for bit.
    moe_router_sorted_topk: bool = False
    moe_token_dispatcher_type: str = "alltoall"
    # Flex dispatcher backend when ``moe_token_dispatcher_type`` is ``flex``.
    # ``mori`` matches Megatron-LM ``ENABLE_MORI=true``
    # (``--moe-token-dispatcher-type flex --moe-flex-dispatcher-backend mori``).
    moe_flex_dispatcher_backend: str | None = None  # "deepep" | "hybridep" | "mori"
    moe_mori_max_tokens_per_rank: int | None = None
    moe_mori_kernel_type: str | None = None
    moe_permute_fusion: bool = False
    # Distributed optimizer: shard FP32 master + Adam state across DP ranks.
    use_distributed_optimizer: bool = True
    # MILES numerical-alignment knobs for BF16 training.
    grad_reduce_in_fp32: bool = True
    # Hold the actor's reference weights in pinned host memory instead of on the GPU
    # (controller.ray.ref_in_actor), swapped in for each reference forward.
    reference_weights_on_cpu: bool = False
    # megatron_native only. Release DDP gradients for colocated rollout,
    # then restore and zero them before the next update. Before the rollout is
    # set up and before each weight sync to it, also empty the actors' allocator
    # cache and drop their rotary tables and FP8 weight copies.
    release_grads_between_updates: bool = False
    # megatron_native: skip an update whose gradient is not finite on some rank
    # (BF16 has no loss scaler, so Megatron would apply it), holding the LR schedule.
    skip_nonfinite_grad: bool = False
    # megatron_native: drop response tokens whose rollout log-prob is not finite
    # from the loss, the in-loss importance weights and token_mult_prob_error.
    # Needs the ray_http rollout with policy.generation.vllm_cfg.calculate_log_probs.
    mask_nonfinite_rollout_logprobs: bool = False
    # megatron_native only. Elements per bucket when gradient reduction overlaps.
    ddp_bucket_size: int | None = None
    # megatron_native only. Start bucket reductions in the last backward.
    overlap_grad_reduce: bool = False
    # megatron_native only, for families using the generic TransformerConfig.
    # Enable fused RoPE and fused SwiGLU respectively.
    apply_rope_fusion: bool = False
    bias_activation_fusion: bool = False
    attention_softmax_in_fp32: bool = True
    # Activation recomputation (gradient checkpointing) for long sequences.
    recompute_granularity: str | None = None  # None | "full" | "selective"
    recompute_method: str | None = None  # "uniform" | "block"
    recompute_num_layers: int | None = None
    # Long-sequence memory: flash attention (O(L) vs local O(L^2)) + memory-efficient
    # chunked/fused token log-prob. Both default off (unchanged smoke behavior).
    attention_backend: str = "unfused"  # "flash" | "unfused"
    # Megatron native: TransformerEngine's attention backend, as Megatron's
    # attention_backend (auto | flash | fused | unfused). None or auto: TE's own
    # choice, on ROCm flash_attn's backend when that package is installed; the
    # release configs set fused.
    te_attention_backend: str | None = None
    use_packed_sequences: bool = (
        True  # varlen flash packing; disable for incompatible ROCm kernels
    )
    log_probs_chunk_size: int = 0  # >0 enables fused/chunked log-prob
    # Dynamic-batch packing: concat multiple sequences into one packed TE forward.
    enable_dynamic_batch: bool = False
    max_tokens_per_gpu: int = 0  # per-forward token budget (0 -> 21504)
    # Main's native-Megatron initialization controls. Keep these available
    # without replacing the DSV4 engine's scheduling/offload controls below.
    dist_checkpoint_path: str | None = None
    deterministic_mode: bool | None = None
    build_optimizer: bool = True
    # Bind each Ray actor to CPUs on the NUMA node local to its assigned GPU.
    numa_affinity: bool = False
    # Optimizer CPU offload: move Adam states (exp_avg/exp_avg_sq) to CPU memory.
    # Frees ~2x model-size GPU memory at the cost of slower optimizer steps.
    optimizer_cpu_offload: bool = False
    optimizer_offload_fraction: float = 1.0  # fraction of states to offload (0.0-1.0)
    overlap_cpu_optimizer_d2h_h2d: bool = True
    # Streaming mode: off | sgd | adam.
    streamed_optimizer_mode: str = "off"
    # Positive MiB; validated at DSV4 startup.
    streamed_optimizer_chunk_size_mib: int = 256
    # Persistent Adam moment storage; bf16 halves host-memory residency.
    streamed_optimizer_moment_dtype: str = "fp32"
    # Let Megatron's optimizer own the FP32 master directly. With full CPU
    # offload this avoids first materializing another FP32 master on GPU.
    use_precision_aware_optimizer: bool = False
    # PP layer distribution: override uniform layer-per-stage split.
    num_layers_in_first_pipeline_stage: int | None = None
    num_layers_in_last_pipeline_stage: int | None = None
    # R3 routing replay (MoE only)
    moe_enable_routing_replay: bool = False


# The MegatronConfig options only megatron_native implements. The actor worker
# passes them to the engine and warns when another backend is given them, and
# the trainer refuses them off that path (trainer/option_paths.py).
MEGATRON_NATIVE_ONLY_OPTIONS = (
    "reference_weights_on_cpu",
    "release_grads_between_updates",
    "skip_nonfinite_grad",
    "mask_nonfinite_rollout_logprobs",
    "ddp_bucket_size",
    "overlap_grad_reduce",
    "apply_rope_fusion",
    "bias_activation_fusion",
)


@dataclass
class AtomConfig:
    tensor_parallel_size: int = 1
    kv_cache_dtype: str = "auto"
    max_model_len: int | None = None
    gpu_memory_utilization: float = 0.6
    gpu_id: int | None = None
    # Ray-controller online rollout path. The common rollout knobs (sampling,
    # sequence limits, IPC bucket size, sleep) are still read from vllm_cfg so the
    # DAPO vLLM/ATOM configs stay comparable.
    transport: str = "fifo"
    data_parallel_size: int = 1
    expert_parallel_size: int = 1
    enable_prefix_caching: bool = False
    online_quant_config: dict | None = None
    engine_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class VLLMConfig:
    """Native vLLM rollout engine configuration (vanilla upstream vLLM).

    Mirrors the runbook's ``actor_rollout_ref.rollout`` vLLM knobs so a DAPO run
    can use vLLM for inference + Lumen FSDP for training without verl.
    """

    tensor_parallel_size: int = 1
    kv_cache_dtype: str = "auto"
    max_model_len: int | None = None
    gpu_memory_utilization: float = 0.6
    gpu_id: int | None = None
    dtype: str = "bfloat16"
    enforce_eager: bool = True
    disable_custom_all_reduce: bool = False
    # vLLM `moe_backend=` / `linear_backend=`. "auto" (or "") leaves vLLM's own
    # selection and is not passed through. DeepSeek-V4 on gfx950 must pass
    # "triton": vLLM's own selection picks AITER and dies in the first forward at
    # `moe_sorting_opus_fwd`, and "triton_unfused" is FP4-only and raises
    # ValueError.
    moe_backend: str = "auto"
    linear_backend: str = "auto"
    enable_chunked_prefill: bool = True
    enable_prefix_caching: bool = False
    max_num_batched_tokens: int = 8192
    max_num_seqs: int = 64
    swap_space: int = 4
    trust_remote_code: bool = True
    # Rollout quantization: "" / "fp8" / "fp8_per_block" (vLLM `quantization=`)
    quantization: str = ""
    # When True, vLLM returns per-token rollout log-probs needed for TIS / MIS
    # rollout correction (verl: actor_rollout_ref.rollout.calculate_log_probs).
    calculate_log_probs: bool = False
    # verl alignment: verl seeds each vLLM engine with ``replica_rank + data.seed``
    # so rollout sampling is reproducible and matched across ranks. ``None`` keeps
    # vLLM's internal default. Set by the trainer from the top-level ``config.seed``;
    # the engine adds the per-rank offset (local_rank) at worker launch.
    seed: int | None = None
    # Keep the vLLM engine resident across steps and update weights in place via
    # `collective_rpc("reload_weights")` instead of killing + rebuilding the
    # subprocess each step. Removes the per-step rebuild (~45s) AND the ROCm
    # rebuild-leak OOM. Memory: one resident engine (gpu_memory_utilization)
    # coexists with FSDP training.
    persistent: bool = True
    # Data-parallel rollout: every rank runs its own vLLM on its local GPU and
    # generates a shard of the batch (then all-gather), instead of rank-0
    # generating everything. ~Nx generation throughput on N GPUs.
    data_parallel_rollout: bool = True
    # verl-style ONLINE rollout: drive the engine with vLLM v1 ``AsyncLLM`` and
    # submit every prompt as its own concurrent ``generate(request_id=...)`` call
    # (continuous batching), matching verl's async server, instead of the offline
    # ``LLM.generate(list)`` batch call. Weight updates are applied in place via
    # ``collective_rpc("reload_weights", weights_path=...)`` + ``reset_prefix_cache``
    # (no engine rebuild). Overridable with env ``LUMEN_VLLM_ASYNC=0/1``.
    online: bool = True
    # Rollout transport / orchestration:
    #   "fifo"    -> per-rank subprocess + named-FIFO JSON (default, VLLMEngine)
    #   "ray_http"-> verl-style: each rank hosts vLLM AsyncLLM inside a Ray actor
    #                that also runs a uvicorn HTTP server; the trainer drives it
    #                via Ray RPC (VLLMHttpEngine). Same 8×TP=1 DP layout as verl's
    #                rollout replicas (tensor_model_parallel_size=1).
    transport: str = "fifo"
    # ray_http-only knobs:
    ray_http_base_port: int = 8700  # actor i listens on base_port + local_rank
    ray_http_start_server: bool = True  # also launch uvicorn OpenAI server in actor
    # cumem sleep/wake (verl alignment). On ROCm (cumem_available=False) the
    # gpu_worker patch falls back to KV-cache-only sleep with weights resident;
    # on CUDA with cumem, level 2 offloads weights too.
    enable_sleep_mode: bool = True
    sleep_level: int = 2
    # ZMQ CUDA-IPC bucketed weight transfer (verl BucketedWeightSender/Receiver).
    update_weights_bucket_megabytes: int = 512
    use_shm: bool = False  # use shared-memory buffer instead of CUDA IPC (NPU)
    # Sampling defaults (overridable per-algorithm in the trainer).
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1


@dataclass
class TrainingConfig:
    megatron_cfg: MegatronConfig = field(default_factory=MegatronConfig)
    fsdp_cfg: dict | None = None
    # Real tokenizer vocabulary used to normalize sampled-token log-probabilities.
    # Only the ATOM rollout backend blanks the padded lm_head tail, so only it
    # sets this: 0 means "derive it from the policy tokenizer before workers are
    # launched" with ``generation_backend='atom'`` and "do not mask" with any
    # other backend, which refuses a non-zero value.
    sampled_logprob_vocab_size: int = 0
    # Compute (forward/backward) dtype used by FSDP2 MixedPrecisionPolicy
    # param_dtype. The optimizer ALWAYS keeps FP32 master weights + Adam
    # moments regardless of this value, so small updates (lr ~1e-6) are not
    # lost to bf16 rounding. Use "bf16" for mixed precision (recommended) or
    # "fp32" for full FP32. Reduce dtype is always FP32 for stability.
    optimizer_dtype: str = "bf16"
    # Cap on the actor's caching allocator, as a fraction of device memory. With a
    # colocated rollout engine the uncapped cache grows into every free byte, and
    # allocations it cannot reclaim (the engine's, RCCL's) then OOM. None = no cap.
    max_memory_fraction: float | None = None

    def __post_init__(self) -> None:
        vocab_size = self.sampled_logprob_vocab_size
        if (
            isinstance(vocab_size, bool)
            or not isinstance(vocab_size, int)
            or vocab_size < 0
        ):
            raise ValueError(
                "policy.training.sampled_logprob_vocab_size must be a "
                "non-negative integer"
            )
        frac = self.max_memory_fraction
        if frac is not None and not 0.0 < float(frac) <= 1.0:
            raise ValueError(
                f"policy.training.max_memory_fraction must be in (0, 1], got {frac}"
            )


@dataclass
class GenerationConfig:
    atom_cfg: AtomConfig = field(default_factory=AtomConfig)
    vllm_cfg: VLLMConfig = field(default_factory=VLLMConfig)


@dataclass
class DSparkLossConfig:
    """DSpark draft loss weights, shared by ``policy.draft`` (online RL draft
    co-training) and ``algorithm.spec_distill`` (offline distillation).

    Both inherit these fields, so they stay top-level YAML keys on each side.
    ``loss_decay_gamma`` is the one default the two sides set differently;
    the anchor count is not here, because ``spec_distill.anchor_num`` also
    sizes DFlash drafts while ``policy.draft.num_anchors`` only feeds DSpark.
    """

    ce_loss_alpha: float = 0.1
    l1_loss_alpha: float = 0.9
    confidence_loss_alpha: float = 1.0
    loss_decay_gamma: float = 7.0

    def _validate_dspark_loss(self, prefix: str) -> None:
        gamma = self.loss_decay_gamma
        if isinstance(gamma, bool) or not math.isfinite(gamma) or gamma <= 0:
            raise ValueError(f"{prefix}.loss_decay_gamma must be positive")
        for field_name in (
            "ce_loss_alpha",
            "l1_loss_alpha",
            "confidence_loss_alpha",
        ):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{prefix}.{field_name} cannot be negative")


@dataclass
class PolicyDraftConfig(DSparkLossConfig):
    """Online draft co-training configuration owned by the RL policy."""

    enabled: bool = False
    model_name: str | None = None
    speculator_type: str = "dspark"
    # Policy layers whose hidden states feed the draft. None takes the taps
    # the draft checkpoint was trained with (its dspark_target_layer_ids /
    # dflash_config.target_layer_ids); a checkpoint that declares none needs
    # them set here.
    target_layer_ids: list[int] | None = None
    loss_weight: float = 1.0
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    num_anchors: int = 32
    # Matches the Qwen3 DSpark model's own default (Qwen3DSparkModel's
    # decay_gamma=4.0); offline distillation keeps 7.0. Smaller decays the
    # per-position weight exp(-k / gamma) faster.
    loss_decay_gamma: float = 4.0
    share_policy_embed_and_head: bool = True
    # Refuse to train unless flex attention is compiled (otherwise the draft
    # attention falls back to an eager path that is much slower).
    require_compiled_flex: bool = False

    def __post_init__(self) -> None:
        if not self.enabled:
            return
        if not self.model_name:
            raise ValueError(
                "policy.draft.model_name is required when policy.draft.enabled=true"
            )
        if self.speculator_type != "dspark":
            raise ValueError(
                "policy.draft.speculator_type must be 'dspark' in the first version"
            )
        if self.target_layer_ids is not None and (
            not self.target_layer_ids
            or any(
                type(value) is not int or value < 0 for value in self.target_layer_ids
            )
            or len(set(self.target_layer_ids)) != len(self.target_layer_ids)
        ):
            raise ValueError(
                "policy.draft.target_layer_ids must be distinct non-negative integers"
            )
        for field_name in ("loss_weight", "learning_rate"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"policy.draft.{field_name} must be positive")
        if (
            isinstance(self.weight_decay, bool)
            or not math.isfinite(self.weight_decay)
            or self.weight_decay < 0
        ):
            raise ValueError("policy.draft.weight_decay cannot be negative")
        if (
            isinstance(self.num_anchors, bool)
            or not isinstance(self.num_anchors, int)
            or self.num_anchors <= 0
        ):
            raise ValueError("policy.draft.num_anchors must be a positive integer")
        self._validate_dspark_loss("policy.draft")
        if not self.share_policy_embed_and_head:
            raise ValueError(
                "policy.draft.share_policy_embed_and_head=false is not supported"
            )


@dataclass
class PolicyConfig:
    model_name: str = ""
    training_backend: str = TrainingBackend.FSDP2.value
    generation_backend: str = GenerationBackend.ATOM.value
    training: TrainingConfig = field(default_factory=TrainingConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    draft: PolicyDraftConfig = field(default_factory=PolicyDraftConfig)
    max_total_sequence_length: int = 4096
    max_response_length: int = 20480
    # Prompt tokens the rollout keeps; longer prompts are truncated. 0 keeps the
    # old cap, min(max_total_sequence_length // 2, 1024). When set, a prompt that
    # fills max_total_sequence_length is left out of the loss, as NeMo-RL does.
    # RLTrainer's Ray ray_http and HF rollouts apply it (HF only below
    # max_total_sequence_length); its fifo and non-Ray vLLM / ATOM rollouts,
    # AsyncRLTrainer and OPDTrainer refuse it.
    max_prompt_length: int = 0
    train_global_batch_size: int = 64
    # Number of *prompt* sequences sampled per generation round for DAPO dynamic
    # sampling (verl: data.gen_batch_size). 0 = same as the number of prompts
    # implied by train_global_batch_size (no over-sampling). When DAPO
    # filter_groups is enabled this should be a multiple of the train prompt
    # count (e.g. 3x) so degenerate groups can be filtered out.
    gen_batch_size: int = 0
    train_micro_batch_size: int = 8
    max_token_len_per_gpu: int = 0
    ppo_mini_batch_size: int = 0
    optimizer_type: str = "adamw"
    learning_rate: float = 1e-6
    lr_warmup_steps: int = 10
    # Learning rate the warmup starts from (NeMo-RL's lr_warmup_init). With 0
    # the first update is a no-op. megatron_native only; other backends refuse it.
    lr_warmup_init: float = 0.0
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    sgd_momentum: float = 0.0
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_eps: float = 1e-8
    warmup_ratio: float = 0.0
    min_lr: float = 0.0
    lr_decay_style: str = "cosine"  # constant, linear, cosine, WSD
    wsd_decay_ratio: float = 0.2
    wsd_decay_style: str = "cosine"
    balance_batch: bool = False  # seqlen-balanced partitioning across DP ranks

    def __post_init__(self) -> None:
        # Spell the backends one way, as the engine registry does, so every
        # check of them, score centering's among them, accepts Megatron-Native,
        # FSDP2, its alias fsdp, or VLLM alike.
        backend = getattr(self.training_backend, "value", self.training_backend)
        backend = str(backend).strip().lower().replace("-", "_")
        self.training_backend = "fsdp2" if backend == "fsdp" else backend
        generation = getattr(self.generation_backend, "value", self.generation_backend)
        self.generation_backend = str(generation).strip().lower()


@dataclass
class GRPOConfig:
    num_generations: int = 8
    kl_coeff: float = 0.0
    clip_ratio: float = 0.2
    num_ppo_epochs: int = 1
    num_mini_batches: int = 1
    discount: float = 1.0


@dataclass
class FilterGroupsConfig:
    """DAPO dynamic-sampling filter (verl recipe/dapo filter_groups).

    When enabled the trainer over-samples prompts (``policy.gen_batch_size``),
    drops prompt groups whose per-prompt ``metric`` has zero std (all-correct or
    all-wrong → zero GRPO advantage), and keeps generating up to
    ``max_num_gen_batches`` rounds until ``train_batch_size`` valid prompt groups
    are collected.
    """

    enable: bool = False
    metric: str = "acc"  # acc / score / seq_reward / seq_final_reward
    max_num_gen_batches: int = 0  # <=0 means unlimited rounds


@dataclass
class OverlongBufferConfig:
    """DAPO soft overlong-buffer reward shaping (verl reward_manager/dapo).

    penalty = min(-(resp_len - (max_resp_len - len)) / len * penalty_factor, 0)
    so the penalty ramps linearly from 0 to ``-penalty_factor`` across the last
    ``len`` tokens before ``max_resp_len``.
    """

    enable: bool = False
    len: int = 0
    penalty_factor: float = 0.0
    log: bool = False


@dataclass
class DAPOConfig:
    num_generations: int = 8
    kl_coeff: float = 0.0
    clip_ratio_low: float = 0.2
    clip_ratio_high: float = 0.28
    clip_ratio_c: float = 3.0
    dynamic_sampling: bool = True
    token_level_pg: bool = True
    overlong_reward_shaping: bool = True
    loss_mode: str = (
        "token_level"  # "token_level" (standard DAPO) or "gmpo" (geometric mean PO)
    )
    discount: float = 1.0
    # verl-faithful dynamic sampling + soft overlong shaping.
    filter_groups: FilterGroupsConfig = field(default_factory=FilterGroupsConfig)
    overlong_buffer: OverlongBufferConfig = field(default_factory=OverlongBufferConfig)
    # Max response length used by the soft overlong buffer (tokens). 0 = use
    # policy.max_response_length.
    max_resp_len: int = 0


@dataclass
class PPOConfig:
    kl_coeff: float = 0.02
    clip_ratio: float = 0.2
    num_ppo_epochs: int = 4
    num_mini_batches: int = 4
    gae_lambda: float = 0.95
    discount: float = 1.0


@dataclass
class OPDConfig:
    """On-Policy Distillation (DeepSeek-V4 style)."""

    kl_direction: str = "reverse"
    temperature: float = 1.0
    position_weighting: bool = False
    position_decay: float = 0.8
    opd_coeff: float = 1.0
    lazy_logits: bool = True
    teacher_micro_batch_size: int = 4


@dataclass
class SpecDistillConfig(DSparkLossConfig):
    """Speculative Decoding draft model distillation.

    The DSpark loss weights (and ``loss_decay_gamma``, which the DFlash and
    Eagle3 ``ce_decay`` losses use too) come from ``DSparkLossConfig``.
    """

    draft_type: str = "eagle3"
    loss_type: str = "forward_kl"
    position_decay: float = 0.8
    num_target_layers: int = 1
    aux_hidden_state_layer_ids: list[int] | None = None
    anchor_num: int = 512
    spec_length: int = 5
    # How teacher extraction and draft training share the cluster. None trains
    # against a teacher on the same node. "streaming_disaggregated" is for
    # teachers that need a whole node's GPUs for tensor parallelism: the
    # teacher runs on its own nodes and streams hidden states to the trainer.
    sequential_mode: str | None = None
    # Streaming mode. Ray assigns one whole batch to each teacher replica in
    # round-robin order; the tensors travel through Mooncake.
    teacher_replicas: int = 1
    teacher_actor_prefix: str = "kimi-k3-sddd-teacher"
    stream_prefetch_batches: int = 8
    # The launcher exports this file and passes its path; there is no default
    # location for the trainer to pick up a file from.
    teacher_weights_path: str = ""

    def __post_init__(self) -> None:
        if self.sequential_mode not in {None, "streaming_disaggregated"}:
            raise ValueError(
                f"Unsupported spec_distill.sequential_mode {self.sequential_mode!r}; "
                "leave it unset or choose 'streaming_disaggregated'."
            )
        self._validate_dspark_loss("algorithm.spec_distill")


@dataclass
class TeacherConfig:
    """Teacher / target model configuration."""

    model_name: str = ""
    key: str = ""  # routing key for multi-teacher
    lm_head_key: str = "lm_head.weight"
    norm_key: str = "model.norm.weight"
    load_norm: bool = False
    inference_backend: str = "hf"  # "hf" | "atom" | "vllm"
    quantization: str = ""  # "" | "fp8" | "fp4" | "mxfp4"
    tensor_parallel_size: int = 1  # ATOM tensor parallelism
    gpu_ids: list[int] | None = None  # GPUs for ATOM inference
    transport: str = "mooncake"  # "mooncake" | "mori"
    atom: Any = None  # ATOM config extra args
    # MORI-IO P2P RDMA for GPU-direct hidden state transfer
    mori_io_host: str = "127.0.0.1"  # OOB communication address
    mori_io_port: int = 0  # 0 = auto-assign
    mori_io_qp_per_transfer: int = 2  # RDMA queue pairs per transfer

    def __post_init__(self) -> None:
        if self.inference_backend not in {"hf", "atom", "vllm"}:
            raise ValueError(
                "Unsupported teacher inference backend "
                f"{self.inference_backend!r}; choose 'hf', 'atom', or 'vllm'."
            )


@dataclass
class DraftModelConfig:
    """Draft model (student) configuration for speculative distillation."""

    model_name: str = ""
    from_scratch: bool = False
    head_dim: int | None = None
    num_layers: int | None = None
    num_heads: int | None = None
    num_kv_heads: int | None = None
    ffn_dim: int | None = None
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    rope_scaling_type: str | None = None
    rope_scaling_factor: float = 64.0
    rope_original_max_pos: int = 4096
    rope_beta_fast: float = 32.0
    rope_beta_slow: float = 1.0
    rope_mscale: float = 1.0
    rope_mscale_all_dim: float = 1.0
    # Llama3-specific RoPE (nvidia/gpt-oss-120b-Eagle3 layout)
    rope_low_freq_factor: float = 1.0
    rope_high_freq_factor: float = 4.0
    # HF eagle_config toggles
    use_aux_hidden_state: bool = True
    use_input_layernorm_in_first_layer: bool = True
    use_last_layernorm: bool = True
    use_mtp_layernorm: bool = False
    attention_bias: bool = False
    mlp_bias: bool = False
    max_window_layers: int | None = None
    dtype: str = "float16"
    resume_from: str | None = None
    # MLA dimensions (DSpark)
    q_lora_rank: int = 1536
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 128
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128
    # DSpark-specific
    markov_rank: int = 0
    markov_head_type: str = "vanilla"
    enable_confidence_head: bool = False
    confidence_head_with_markov: bool = False
    mask_token_id: int | None = None
    block_size: int = 7


@dataclass
class DistillationConfig:
    """Multi-teacher distillation configuration."""

    enabled: bool = False
    teacher_key: str = "data_source"  # field name in dataset used to route samples
    teachers: dict = field(default_factory=dict)  # key -> teacher config overrides
    loss_mode: str = "reverse_kl"  # k1, k3, forward_kl, reverse_kl
    topk: int | None = None  # for top-k distillation losses
    use_task_rewards: bool = False  # combine with task rewards
    distillation_loss_coef: float = 1.0  # coefficient for distillation loss


@dataclass
class ScoreCenteringConfig:
    """Score centering (arXiv 2609.20807): REINFORCE + a correction that removes
    the sampler/trainer drift term, from the sampler's top-k head.

    See ``docs/score_centering.md``. Cross-config guards live in
    ``atomrl.algorithms.score_centering.validate_score_centering``.
    """

    enabled: bool = False
    # reinforce: REINFORCE + score centering (paper, verl, slime, Vime, Miles).
    # ppo_clip_additive: keep the algorithm's clip loss (with controller token-IS
    # weights) and add the score-centering correction on top (NeMo RL #4818).
    base_objective: str = "reinforce"
    top_k: int = 32  # sampler head size (paper's conservative default: 128)
    is_mode: str = "tis"  # none | tis | icepop  (IS rule inside the correction)
    tis_clip: float = 2.0  # tis:    f(r) = min(r, c)
    icepop_low: float = 0.5  # icepop: f(r) = r * 1[lo <= r <= hi]
    icepop_high: float = 5.0
    eps: float = 1e-6  # floor on both tail masses
    # rho := 1 when both tails are below this: on near-deterministic tokens the
    # tail ratio is fp32 rounding noise (measured on Qwen3-8B rollouts: every
    # rho < 0.5 came from tails < 1e-5), and the tail term is bounded by the
    # tail mass anyway. 0 disables.
    rho_pin_tail: float = 1e-5
    chunk_rows: int = 4096  # trainer top-k op row chunk (fp32 rows x V workspace)
    # Filtered sampling (vLLM top_k < top_k above, any top_p): the sampler's
    # support always fits in the captured head, so the trainer renormalizes over
    # it and the correction is exact (rho = 1, no tail model).
    support_replay: bool = False
    validate_rows: bool = True  # check captured rollout rows on the controller

    def __post_init__(self) -> None:
        if self.base_objective not in ("reinforce", "ppo_clip_additive"):
            raise ValueError(
                "score_centering.base_objective must be reinforce|ppo_clip_additive, got "
                f"{self.base_objective!r}"
            )
        if self.top_k < 1:
            raise ValueError(f"score_centering.top_k must be >= 1, got {self.top_k}")
        if self.is_mode not in ("none", "tis", "icepop"):
            raise ValueError(
                f"score_centering.is_mode must be none|tis|icepop, got {self.is_mode!r}"
            )
        if self.tis_clip <= 0:
            raise ValueError(
                f"score_centering.tis_clip must be > 0, got {self.tis_clip}"
            )
        if not 0 <= self.icepop_low < self.icepop_high:
            raise ValueError(
                "score_centering needs 0 <= icepop_low < icepop_high, got "
                f"[{self.icepop_low}, {self.icepop_high}]"
            )
        if self.eps <= 0:
            raise ValueError(f"score_centering.eps must be > 0, got {self.eps}")
        if self.rho_pin_tail < 0:
            raise ValueError(
                f"score_centering.rho_pin_tail must be >= 0, got {self.rho_pin_tail}"
            )
        if self.chunk_rows < 1:
            raise ValueError(
                f"score_centering.chunk_rows must be >= 1, got {self.chunk_rows}"
            )


@dataclass
class AlgorithmConfig:
    name: str = AlgorithmName.GRPO.value
    adv_estimator: str = ""  # empty = auto-infer from algorithm.name
    grpo: GRPOConfig = field(default_factory=GRPOConfig)
    dapo: DAPOConfig = field(default_factory=DAPOConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    opd: OPDConfig = field(default_factory=OPDConfig)
    spec_distill: SpecDistillConfig = field(default_factory=SpecDistillConfig)
    teacher: TeacherConfig = field(default_factory=TeacherConfig)
    draft: DraftModelConfig = field(default_factory=DraftModelConfig)
    distillation: DistillationConfig = field(default_factory=DistillationConfig)
    # KL controller settings (verl/trainer/ppo/core_algos.py L193-212)
    kl_ctrl_type: str = "fixed"  # "fixed" | "adaptive"
    # KL estimator. The KL in the reward (use_kl_in_reward) takes kl, abs, mse,
    # k3, k3+, ...; the reference KL in the loss (kl_coeff > 0, every backend)
    # takes kl / k1, mse / k2 or low_var_kl / k3, checked at setup.
    kl_penalty: str = "kl"
    kl_target: float = 0.01  # target KL for adaptive controller
    kl_horizon: int = 10000  # horizon for adaptive controller
    use_kl_in_reward: bool = (
        False  # apply KL penalty to token rewards before advantages
    )
    # Policy loss registry (verl/trainer/ppo/core_algos.py L50-85)
    loss_mode: str = ""  # "" = use algorithm default; or "vanilla", "gspo", etc.
    loss_agg_mode: str = (
        "token-mean"  # token-mean, seq-mean-token-sum, seq-mean-token-sum-norm, seq-mean-token-mean
    )
    # Unified clip ratios for policy loss registry
    clip_ratio: float = 0.2
    clip_ratio_low: float | None = None
    clip_ratio_high: float | None = None
    clip_ratio_c: float = 3.0
    # Rollout correction (also available via quantization.rollout_correction)
    rollout_correction: RolloutCorrectionConfig | None = None
    # Score centering; lives under ``algorithm`` so workers get it through
    # ``meta["algo_config"]`` with no extra plumbing.
    score_centering: ScoreCenteringConfig = field(default_factory=ScoreCenteringConfig)

    # Use the training forward's own log-probs, detached, as the old log-probs
    # and skip the separate old-log-prob forward (NeMo-RL's
    # force_on_policy_ratio). Exact because the Ray path makes one optimizer
    # step per batch, so the old policy is the one being trained. Ray path and
    # megatron_native only; the non-Ray path refuses it at setup. Rollout IS
    # stays, formed in the loss from exp(detached training logp - rollout logp)
    # as NeMo-RL does, so it needs policy.generation.vllm_cfg.calculate_log_probs;
    # refused are rollout_is_batch_normalize, rollout RS, bypass_mode and
    # rollout_correction.enabled, which need the old log-probs before training
    # or the whole batch's weights at once.
    force_on_policy_ratio: bool = False

    @property
    def reference_kl_coeff(self) -> float:
        """The configured algorithm's ``kl_coeff``, the weight of the reference
        KL its loss adds: GRPO, DAPO and PPO carry one, OPD and SpecDistill add
        none."""
        name = str(self.name).lower()
        carries = {
            AlgorithmName.GRPO.value: self.grpo,
            AlgorithmName.DAPO.value: self.dapo,
            AlgorithmName.PPO.value: self.ppo,
        }
        if name in carries:
            return float(carries[name].kl_coeff)
        if name in (AlgorithmName.OPD.value, AlgorithmName.SPEC_DISTILL.value):
            return 0.0
        raise ValueError(
            f"algorithm.name={self.name!r} is not one of "
            f"{sorted([*carries, AlgorithmName.OPD.value, AlgorithmName.SPEC_DISTILL.value])}"
        )

    def __post_init__(self) -> None:
        if self.spec_distill.draft_type != "dspark":
            return
        # A DSpark draft has no fallback for these: each has to match the
        # config.json the draft is served with.
        unset = [
            name
            for name in ("num_layers", "num_heads", "ffn_dim", "mask_token_id")
            if getattr(self.draft, name) is None
        ]
        if unset:
            raise ValueError(
                "draft_type 'dspark' needs algorithm.draft."
                + ", algorithm.draft.".join(unset)
            )


@dataclass
class RolloutQuantConfig:
    precision: str = "bf16"
    use_deep_gemm: bool = True
    num_first_layers_in_bf16: int = 0
    num_last_layers_in_bf16: int = 0
    # Round rollout weight block scales to powers of two, matching TE's
    # force_pow_2_scales. Makes the trainer's and the rollout's quantisation of the
    # same weights bit-identical rather than merely close -- with continuous scales
    # the two differ by ~1e-7 from arithmetic order alone. Costs up to 1 bit of e4m3
    # range utilisation. Only meaningful when the training side also uses pow-2
    # scales (NVTE_FP8_BLOCK_SCALING_FP32_SCALES=0, TE's default).
    use_weight_pow2_scale: bool = False


@dataclass
class TrainingQuantConfig:
    fp8: str | None = None
    fp8_recipe: str = "blockwise"
    fp8_weight_cache: bool = False
    # BF16 keep-outs at each end of the stack. None = follow rollout; an
    # asymmetric keep-out skews the importance ratio on those layers.
    num_first_layers_in_bf16: int | None = None
    num_last_layers_in_bf16: int | None = None
    lumen_norm: bool = False
    fused_mlp: bool = False
    fused_rope: bool = False
    lumen_linear: bool = False
    hf_attn_patch: bool = False


@dataclass
class RolloutCorrectionConfig:
    enabled: bool = False
    method: str = "tis"
    clip: float = 1.5
    # Abort after metric reduction when train/rollout mean absolute log-prob
    # disagreement exceeds this value. 0 disables the guard.
    mismatch_abs_diff_abort: float = 0.0
    # IS weights (verl rollout_corr_helper.py)
    rollout_is: str | None = ""  # "token" | "sequence" | "" | None
    # Thresholds are strings so that a single field can carry either a number
    # or an IcePop "lower_upper" pair / a comma-separated list. YAML written
    # against the older float fields still works: __post_init__ coerces.
    rollout_is_threshold: str | float = "2.0"
    rollout_is_batch_normalize: bool = False
    # How the per-token log-ratios of a sequence combine for
    # ``rollout_is: sequence``. "sum" is the full sequence likelihood ratio;
    # "mean" divides by the response length for the geometric mean, which is
    # the only form that stays in a usable range on long responses -- at 4k
    # tokens the sum saturates the +-20 safety bound and then the threshold
    # clamp almost always. Runs are not comparable across this setting.
    rollout_is_seq_reduction: str = "sum"  # "sum" | "mean"
    # Rejection sampling (11 criteria: token_k1/k2/k3, seq_sum/mean/max_k1/k2/k3)
    rollout_rs: str = ""  # comma-separated: "seq_mean_k1", "seq_mean_k3", etc.
    rollout_rs_threshold: str | float = ""  # comma-separated; K1 uses "lower_upper"
    # Bypass mode: set pi_old = pi_rollout, skip old_log_prob computation
    bypass_mode: bool = False
    loss_type: str = "ppo_clip"  # "ppo_clip" | "reinforce" (bypass mode only)

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.mismatch_abs_diff_abort)
            or self.mismatch_abs_diff_abort < 0
        ):
            raise ValueError(
                "rollout_correction.mismatch_abs_diff_abort must be finite "
                "and non-negative"
            )
        # Numbers from YAML reach the parsers as strings, which is what the
        # "lower_upper" and comma-separated forms need them to be.
        if not isinstance(self.rollout_is_threshold, str):
            self.rollout_is_threshold = str(self.rollout_is_threshold)
        if not isinstance(self.rollout_rs_threshold, str):
            self.rollout_rs_threshold = str(self.rollout_rs_threshold)
        if self.rollout_is_seq_reduction not in ("sum", "mean"):
            raise ValueError(
                "rollout_is_seq_reduction must be 'sum' or 'mean', got "
                f"{self.rollout_is_seq_reduction!r}"
            )


@dataclass
class QuantizationConfig:
    rollout: RolloutQuantConfig = field(default_factory=RolloutQuantConfig)
    training: TrainingQuantConfig = field(default_factory=TrainingQuantConfig)
    rollout_correction: RolloutCorrectionConfig = field(
        default_factory=RolloutCorrectionConfig
    )


@dataclass
class R3Config:
    # Production R3 is vLLM + hard_assignment only. ``assert_supported_r3``
    # fail-closes ATOM backends and replay_mode=distribution.
    enabled: bool = False
    record_router_logits: bool = False
    replay_mode: str = "hard_assignment"
    # Rollout Routing Replay (arXiv 2510.11370): take the top-k expert ids the
    # ROLLOUT engine actually selected and replay them in the training forward
    # and backward, instead of re-deriving routing from the trainer's own
    # hidden states. ``enabled`` above is the older trainer-internal replay
    # (old-logprob forward -> update), which is a different mechanism.
    #
    # This is the only thing that removes train/rollout expert-selection flips
    # rather than making them less likely: on Qwen3-30B-A3B, 6.4% of
    # (token, layer) decisions change under a mere bf16->fp32 router recompute,
    # so only ~4% of tokens route identically through all 48 layers, and forcing
    # the gate to fp32 on both sides measured as no improvement at all.
    rollout_replay: bool = False
    # Print ``r3_verify/*`` (same-weight train vs rollout log-prob mismatch).
    # Off by default; independent of ``enabled``.
    print_train_rollout_mismatch: bool = False


@dataclass
class MoEConfig:
    r3: R3Config = field(default_factory=R3Config)


@dataclass
class RewardConfig:
    dataset: str = ""
    dataset_split: str = "train"
    # verl alignment: verl's dataloader shuffles the training prompts with a
    # torch.Generator seeded by ``data.seed`` (RandomSampler). Lumen historically
    # read prompts sequentially, which fed a *different* prompt set per step and
    # diverged from verl on step-1 metrics. Enable a verl-equivalent shuffle so
    # both frameworks consume the same prompt order. ``shuffle_seed=None`` falls
    # back to the top-level ``config.seed``.
    shuffle: bool = True
    shuffle_seed: int | None = None
    # The REWARD_REGISTRY scorer every trainer scores math rollouts with
    # (score_math_responses): "dapo" (math_reward.compute_score, string match on
    # the last Answer: line or \boxed{}, +-1) or "hf_math_verify" (NeMo-RL's
    # symbolic Math-Verify check, 1 / 0) in ``num_workers`` spawned processes.
    scorer: str = "dapo"
    num_workers: int = 8


@dataclass
class DatasetConfig:
    """Dataset preprocessing configuration for speculative distillation."""

    chat_template: str = ""
    last_turn_loss_only: str = "false"  # "true", "false", or "auto"
    min_loss_tokens: int = 0
    num_preprocess_workers: int = 16
    cache_dir: str = "/dev/shm/atomrl_cache"
    # Drop samples that do not fit the window instead of truncating them.
    # Truncation ends a conversation mid-response with no terminator, so the
    # draft learns to continue text the teacher would never have produced.
    drop_overlong: bool = False
    # Passed to the Kimi K3 chat template. Non-thinking keeps the response
    # inside a small window; with thinking on, the reasoning can fill it.
    thinking: bool = True


@dataclass
class EvalConfig:
    """Validation / evaluation configuration."""

    enabled: bool = False
    interval: int = 1000
    num_samples: int = 256
    micro_batch_size: int = 8
    num_generations: int = 1
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = -1
    # Fixed eval slices, each an entry of {path, prefix}. The slice implied by
    # ``num_samples`` is the tail of whatever dataset this run trains on, so it
    # moves with the training set and its metrics are not comparable across
    # runs. A slice listed here stays the same from run to run.
    extra_slices: list = field(default_factory=list)


@dataclass
class CriticConfig:
    """Configuration for the critic (value) network used by PPO/GAE."""

    enabled: bool = False
    model_name: str = ""
    training_backend: str = "fsdp2"
    learning_rate: float = 1e-5
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    value_clip_ratio: float = 0.2
    num_critic_epochs: int = 1
    # No FSDP2 value model is registered, so the FSDP2 critic has no value
    # head: its values are the model's token log-probs. The critic refuses
    # them unless this is set.
    allow_log_prob_values: bool = False


@dataclass
class CheckpointConfig:
    checkpoint_dir: str = "results/default"
    save_steps: int = 50
    # Checkpoints kept. A save prunes down to ``limit - 1`` first, so peak disk
    # is ``limit`` checkpoints. On the Ray-controller path it never prunes below
    # one committed checkpoint, so at 1 the previous one stays until the new one
    # has committed (peak two); the single-process path prunes to 0 first.
    save_total_limit: int = 3
    resume: bool = True


@dataclass
class WandbConfig:
    project: str = "atomrl"
    name: str = ""
    entity: str | None = None


@dataclass
class LoggerConfig:
    wandb_enabled: bool = False
    wandb: WandbConfig = field(default_factory=WandbConfig)
    log_interval: int = 1
    num_val_samples_to_print: int = 5


@dataclass
class MooncakeTransferConfig:
    """Mooncake distributed KV store for hidden state transfer."""

    master_server_address: str | None = None
    metadata_server: str | None = None
    local_hostname: str = ""
    protocol: str = "rdma"
    device_name: str = ""
    global_segment_size: str = "16GB"
    local_buffer_size: str = "4GB"
    host_buffer_size: int = 536870912  # 512 MB
    gpu_buffer_size: int = 536870912
    async_put_pool_size: int = 4
    enable_gpu_direct: bool = False
    enable_hard_pin: bool = False
    kv_lease_ttl_s: float = 120.0
    get_retry_wait_seconds: float = 1.0
    get_retry_max_wait_seconds: float = 90.0


@dataclass
class RDMAWeightSyncConfig:
    """RCCL/RoCE transport settings for cross-node policy weight updates."""

    backend: str = "rccl"
    require_rdma: bool = True
    hca: str = "mlx5_0"
    interface: str = "ens11np0"
    gid_index: int = 3
    gdr_mode: str = "auto"  # off | auto | required
    # Where online-FP8 reload copies each received tensor while vLLM holds it
    # until its module is complete. cpu if the held modules don't fit on the GPU.
    online_staging: str = "gpu"  # gpu | cpu


@dataclass
class WeightSyncConfig:
    """Policy weight transport between separated training and rollout nodes."""

    enabled: bool = True
    # auto preserves the legacy selection; production choices are
    # shared_folder and rdma. Any other name is a generic backend
    # (architecture/abc/weight_sync.py): vllm_nccl, or one another package
    # declares under the atomrl.weight_sync entry-point group.
    backend: str = "auto"  # auto | shared_folder | rdma | vllm_nccl | <registered>
    # Settings passed untouched to a generic backend's sender.
    options: dict[str, Any] = field(default_factory=dict)
    # Bring-up check for a generic backend: after its first sync, reload the
    # same weights from files and compare every rollout parameter by hash.
    verify_with_files: bool = False
    shared_folder: str = "/volumes/oss1/atomrl_weight_sync"
    bucket_size_mb: int = 1024
    timeout_s: int = 600
    verify_full_load: bool = True
    fp8_quantize: bool = (
        False  # Quantize BF16 weights to FP8 per-block before sync (halves transfer size)
    )
    fp8_quantization_location: str | None = (
        None  # trainer | inference; None uses legacy fp8_quantize
    )
    rdma: RDMAWeightSyncConfig = field(default_factory=RDMAWeightSyncConfig)

    def resolve_fp8_quantize(self) -> bool:
        """Return whether weight-sync copies are quantized on the trainer."""
        location = self.fp8_quantization_location
        if location is None:
            return bool(self.fp8_quantize)
        if location not in {"trainer", "inference"}:
            raise ValueError(
                "weight_sync.fp8_quantization_location must be "
                f"'trainer' or 'inference', got {location!r}"
            )
        if self.fp8_quantize and location != "trainer":
            raise ValueError(
                "weight_sync.fp8_quantization_location='inference' conflicts "
                "with legacy weight_sync.fp8_quantize=true"
            )
        return location == "trainer"

    def validate_fp8_quantization_location(
        self,
        rollout_quantization: str | None,
    ) -> None:
        """Validate cross-component requirements for an explicit FP8 location."""
        location = self.fp8_quantization_location
        if location is None and not self.fp8_quantize:
            return
        self.resolve_fp8_quantize()
        if self.backend not in {"rdma", "auto"}:
            raise ValueError(
                "weight_sync.fp8_quantization_location requires "
                "weight_sync.backend='rdma' (separated) or 'auto' (colocated "
                f"CUDA IPC), got {self.backend!r}"
            )
        if rollout_quantization != "fp8_per_block":
            raise ValueError(
                "weight_sync.fp8_quantization_location requires "
                "policy.generation.vllm_cfg.quantization='fp8_per_block'"
            )

    def validate_online_draft_transport(
        self,
        enabled: bool,
        *,
        separated_one_step: bool = False,
    ) -> None:
        """Allow shared-folder draft sync only for the separated one-step layout."""
        if not enabled:
            return
        if self.backend == "shared_folder" and separated_one_step:
            return
        if self.backend != "auto":
            raise ValueError(
                "online draft co-training requires weight_sync.backend='auto' "
                "for colocated CUDA IPC/SHM, or backend='shared_folder' for a "
                "one-step separated rollout; "
                f"got backend={self.backend!r}, separated_one_step={separated_one_step}"
            )


@dataclass
class AsyncTrainingConfig:
    """Configuration for fully-async separated rollout + training."""

    enabled: bool = False
    require_batches: int = 4
    trigger_parameter_sync_step: int = 4
    staleness_threshold: float = 0.0
    partial_rollout: bool = False
    use_rollout_log_probs: bool = True
    rollout_n_gpus: int = 0
    trainer_n_gpus: int = 0
    queue_maxsize: int = 64
    weight_sync_dir: str = "/tmp/atomrl_weight_sync"


@dataclass
class TorchProfilerScheduleConfig:
    """Schedule for ``torch.profiler.schedule``.

    The profiler cycles through skip_first -> (wait -> warmup -> active) x repeat.
    Scheduling is only enabled when ``active > 0``; otherwise the profiler runs
    in continuous mode.
    """

    skip_first: int = 0
    wait: int = 0
    warmup: int = 1
    active: int = 3
    repeat: int = 0


@dataclass
class TorchProfilerToolConfig:
    """Configuration for torch.profiler backend."""

    # Supported values: "cpu", "cuda", "memory", "shapes", "stack"
    contents: list[str] = field(default_factory=lambda: ["cpu", "cuda"])
    schedule: TorchProfilerScheduleConfig | None = None


@dataclass
class RocprofToolConfig:
    """Configuration for ROCm `rocprof` command-line profiling."""

    # Trace toggles.
    hip_trace: bool = True
    hsa_trace: bool = True
    kernel_trace: bool = False
    memory_copy_trace: bool = False
    sys_trace: bool = False
    timestamp_on: bool = True

    # Optional summary/statistics dump.
    stats: bool = False

    # Output control.
    output_file: str = "rocprof_trace"
    output_format: str = "csv"  # csv | json

    # Optional kernel filter (regex), only when kernel tracing is enabled.
    kernel_regex: str | None = None

    # Extra raw CLI arguments appended at the end.
    extra_args: list[str] = field(default_factory=list)


@dataclass
class ProfilerConfig:
    """Global profiler configuration for trainer/controller process.

    Example (rocprof):

    ```yaml
    profiler:
      tool: rocprof
      enable: true
      all_ranks: false
      ranks: [0]
      save_path: outputs/profile
      steps: [10, 20, 30]
      profile_continuous_steps: false
      tool_config:
        hip_trace: true
        hsa_trace: true
        kernel_trace: true
        memory_copy_trace: true
        sys_trace: false
        timestamp_on: true
        stats: true
        output_file: rocprof_trace
        output_format: csv
        kernel_regex: null
        extra_args: []
    ```
    """

    tool: str = "torch"
    enable: bool = False
    all_ranks: bool = False
    ranks: list[int] = field(default_factory=list)
    save_path: str = "outputs/profile"
    steps: list[int] | None = None
    profile_continuous_steps: bool = False
    # NOTE: typed ``Any`` (not a Union of dataclasses) because OmegaConf's
    # structured-config schema does not support unions of containers. The
    # profiler consumers (utils/profiler.py) re-validate via isinstance and fall
    # back to the appropriate default tool config, so YAML still works.
    tool_config: Any = field(default_factory=TorchProfilerToolConfig)


@dataclass
class InsightEventBusConfig:
    """Bounds on each Insight sink's queue."""

    queue_size: int = 65536  # events per sink; a full queue drops the new event
    max_queue_mb: float = 64.0  # estimated bytes per sink
    shutdown_timeout_s: float = 5.0


def _insight_sinks() -> dict[str, Any]:
    return {"jsonl": {"enabled": True, "flush_interval_s": 2.0}}


def _insight_collectors() -> dict[str, Any]:
    return {
        "engine": {
            "enabled": True,
            "backend": "auto",
            "interval_s": 2.0,
            "timeout_s": 5.0,
        }
    }


def _insight_profilers() -> dict[str, Any]:
    return {
        "rtl": {
            "enabled": False,
            "roles": ["actor"],
            "ranks": [0],  # an empty list traces every rank of the roles
            "mode": "lite",  # lite, standard or hip; full only on ROCm 7.13+
            "force": False,  # allow an environment that isn't validated
            "max_steps": 50,
            "max_trace_gb": 20.0,
            "preflight_timeout_s": 180.0,
        }
    }


@dataclass
class InsightConfig:
    """AtomRL Insight: RL observability, off by default.

    Each plugin section is keyed by the plugin's name, so one override enables
    a plugin: ``insight.profilers.rtl.enabled=true``. Analyzers and reporters
    run offline and are chosen on ``python -m atomrl.insight``'s command line.
    """

    enabled: bool = False
    output_dir: str = "outputs/insight"
    run_id: str = ""  # empty: generated; an existing run's id continues it
    event_bus: InsightEventBusConfig = field(default_factory=InsightEventBusConfig)
    sinks: dict[str, Any] = field(default_factory=_insight_sinks)
    collectors: dict[str, Any] = field(default_factory=_insight_collectors)
    profilers: dict[str, Any] = field(default_factory=_insight_profilers)


@dataclass
class AtomRLConfig:
    """Top-level configuration for AtomRL."""

    cluster: ClusterConfig = field(default_factory=ClusterConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    algorithm: AlgorithmConfig = field(default_factory=AlgorithmConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    quantization: QuantizationConfig = field(default_factory=QuantizationConfig)
    moe: MoEConfig = field(default_factory=MoEConfig)
    critic: CriticConfig = field(default_factory=CriticConfig)
    checkpointing: CheckpointConfig = field(default_factory=CheckpointConfig)
    logger: LoggerConfig = field(default_factory=LoggerConfig)
    mooncake: MooncakeTransferConfig = field(default_factory=MooncakeTransferConfig)
    weight_sync: WeightSyncConfig = field(default_factory=WeightSyncConfig)
    async_training: AsyncTrainingConfig = field(default_factory=AsyncTrainingConfig)
    profiler: ProfilerConfig = field(default_factory=ProfilerConfig)
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    assembly: RuntimeAssemblyConfig = field(default_factory=RuntimeAssemblyConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    insight: InsightConfig = field(default_factory=InsightConfig)
    num_training_steps: int = 1000
    seed: int = 42
    val_dataset: str = ""
    val_steps: int = 0  # validate every N steps; 0 = no validation
    val_batch_size: int = 16

    def __post_init__(self) -> None:
        self.weight_sync.validate_online_draft_transport(
            self.policy.draft.enabled,
            separated_one_step=bool(
                self.controller.ray.one_step_off_policy
                and self.controller.ray.rollout.num_workers > 0
            ),
        )
        if self.policy.draft.enabled and not self.weight_sync.enabled:
            raise ValueError(
                "policy.draft.enabled=true requires weight_sync.enabled=true"
            )
        if (
            self.policy.draft.enabled
            and self.policy.generation_backend.lower() != GenerationBackend.ATOM.value
        ):
            raise ValueError(
                "policy.draft.enabled=true requires policy.generation_backend='atom'"
            )
        if self.policy.draft.enabled and not self.controller.ray.enabled:
            raise ValueError(
                "policy.draft.enabled=true requires controller.ray.enabled=true"
            )
        if self.policy.draft.enabled and self.policy.training_backend.lower() not in (
            "fsdp",
            "fsdp2",
        ):
            raise ValueError(
                "policy.draft.enabled=true requires policy.training_backend='fsdp2'"
            )
        if self.policy.draft.enabled:
            ray = self.controller.ray
            if int(self.cluster.num_nodes) != 1:
                raise ValueError(
                    "online draft co-training supports one node only; "
                    f"got cluster.num_nodes={self.cluster.num_nodes}"
                )
            if ray.fully_async.enabled:
                raise ValueError(
                    "online draft co-training does not support fully_async"
                )
            vllm_cfg = self.policy.generation.vllm_cfg
            atom_cfg = self.policy.generation.atom_cfg
            actor_workers = int(ray.actor.num_workers)
            topology = (
                actor_workers,
                int(ray.rollout.num_workers),
                int(atom_cfg.tensor_parallel_size),
                int(atom_cfg.data_parallel_size),
            )
            if ray.one_step_off_policy:
                if (
                    topology != (4, 4, 1, 1)
                    or self.weight_sync.backend != "shared_folder"
                ):
                    raise ValueError(
                        "one-step online draft co-training currently requires "
                        "4 trainer workers + 4 rollout workers, ATOM TP=1/DP=1, "
                        "and weight_sync.backend='shared_folder'; "
                        f"got topology={topology}, backend={self.weight_sync.backend!r}"
                    )
                if vllm_cfg.enable_sleep_mode:
                    raise ValueError(
                        "one-step online draft co-training requires "
                        "enable_sleep_mode=false"
                    )
                if self.checkpointing.resume or bool(self.checkpointing.checkpoint_dir):
                    raise ValueError(
                        "one-step 4+4 online draft checkpoint/resume is not "
                        "implemented yet; set checkpointing.resume=false and "
                        "checkpointing.checkpoint_dir=''"
                    )
            else:
                if actor_workers < 1 or topology[1:] != (0, 1, 1):
                    raise ValueError(
                        "synchronous online draft co-training requires one or more "
                        "colocated actor/replicas with actor.num_workers>=1, "
                        "rollout.num_workers=0, TP=1, "
                        f"and DP=1; got {topology}"
                    )
                if not vllm_cfg.enable_sleep_mode or int(vllm_cfg.sleep_level) != 2:
                    raise ValueError(
                        "synchronous online draft co-training requires "
                        "enable_sleep_mode=true and sleep_level=2"
                    )
        # Fail-close unsupported R3 combinations at construction. Reuses the
        # single source of truth in ``r3_scope`` (imported directly, not via
        # ``atomrl.moe``, to avoid cycling through ``R3Manager``). Runs on
        # ``OmegaConf.to_object`` too, so ``from_yaml`` needs no extra check.
        if self.moe.r3.enabled:
            from atomrl.moe.r3_scope import assert_supported_r3

            assert_supported_r3(
                replay_mode=self.moe.r3.replay_mode,
                generation_backend=self.policy.generation_backend,
            )
        if self.algorithm.score_centering.enabled:
            from atomrl.algorithms.score_centering import validate_score_centering

            validate_score_centering(self)

    @classmethod
    def from_yaml(
        cls, path: str | Path, overrides: list[str] | None = None
    ) -> AtomRLConfig:
        """Load config from YAML file with optional CLI overrides."""
        schema = OmegaConf.structured(cls)
        file_cfg = OmegaConf.load(path)
        merged = OmegaConf.merge(schema, file_cfg)
        if overrides:
            cli_cfg = OmegaConf.from_dotlist(overrides)
            merged = OmegaConf.merge(merged, cli_cfg)
        return OmegaConf.to_object(merged)  # type: ignore[return-value]

    @classmethod
    def from_cli(cls) -> AtomRLConfig:
        """Parse config from command-line arguments."""
        parser = argparse.ArgumentParser(description="AtomRL")
        parser.add_argument(
            "--config", type=str, required=True, help="Path to YAML config"
        )
        args, unknown = parser.parse_known_args()
        return cls.from_yaml(args.config, overrides=unknown)


def load_config(
    config_path: str | Path, overrides: list[str] | None = None
) -> AtomRLConfig:
    """Convenience function to load a AtomRLConfig."""
    return AtomRLConfig.from_yaml(config_path, overrides=overrides)
