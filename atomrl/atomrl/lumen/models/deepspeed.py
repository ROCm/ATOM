# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DeepSpeed integration for Lumen quantized training.

The supported contract is ZeRO-1/2 with BF16 or Lumen FP8 compute and
ZeRO-3 with BF16 compute. Parameter/optimizer offload and DeepSpeed-native
FP8 are rejected until their interaction with Lumen scaling state is defined.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from typing import Any

import torch
import torch.distributed as dist
from torch import nn

from atomrl.lumen.config import LumenConfig
from atomrl.lumen.models.training_contract import add_fsdp_fp8_contract_args

__all__ = [
    "add_common_deepspeed_args",
    "build_deepspeed_config",
    "get_zero_stage",
    "initialize_deepspeed",
    "make_lumen_deepspeed_model_provider",
    "prepare_deepspeed_model",
    "register_deepspeed_quant_hooks",
    "validate_deepspeed_quant_config",
]


def _load_deepspeed():
    try:
        import deepspeed
    except ImportError as exc:
        raise ImportError(
            "DeepSpeed support requires the optional 'deepspeed' package. "
            "Install a ROCm-compatible DeepSpeed build."
        ) from exc
    return deepspeed


def _as_dict(config: Any) -> Mapping[str, Any]:
    if isinstance(config, Mapping):
        return config
    if hasattr(config, "config") and isinstance(config.config, Mapping):
        return config.config
    raise TypeError("deepspeed_config must be a mapping or expose mapping '.config'")


def get_zero_stage(deepspeed_config: Mapping[str, Any]) -> int:
    """Return a validated ZeRO stage."""
    zero = _as_dict(deepspeed_config).get("zero_optimization", {})
    if isinstance(zero, int):
        stage = int(zero)
    else:
        if not isinstance(zero, Mapping):
            raise TypeError("DeepSpeed 'zero_optimization' must be an int or mapping")
        stage = int(zero.get("stage", 0))
    if stage not in (1, 2, 3):
        raise ValueError(
            f"Lumen DeepSpeed supports ZeRO stages 1, 2, and 3; got stage {stage}."
        )
    return stage


def _offload_enabled(zero: Mapping[str, Any], key: str) -> bool:
    value = zero.get(key)
    if not value:
        return False
    if isinstance(value, Mapping):
        return str(value.get("device", "none")).lower() != "none"
    return bool(value)


def validate_deepspeed_quant_config(
    config: LumenConfig,
    deepspeed_config: Mapping[str, Any],
) -> None:
    """Fail before model mutation when a DeepSpeed combination is unsupported."""
    ds_config = _as_dict(deepspeed_config)
    stage = get_zero_stage(ds_config)

    zero = ds_config.get("zero_optimization", {})
    zero = zero if isinstance(zero, Mapping) else {}
    if _offload_enabled(zero, "offload_param") or _offload_enabled(
        zero, "offload_optimizer"
    ):
        raise ValueError(
            "DeepSpeed CPU/NVMe parameter or optimizer offload is not supported yet"
        )

    native_fp8 = ds_config.get("fp8", {})
    native_fp8_enabled = (
        native_fp8.get("enabled", False)
        if isinstance(native_fp8, Mapping)
        else bool(native_fp8)
    )
    if native_fp8_enabled:
        raise ValueError(
            "DeepSpeed native FP8 and Lumen FP8 cannot be enabled together"
        )

    unsupported = {
        "fp8_param_manager": config.fp8_param_manager,
        "fp8_param_gather": config.fp8_param_gather,
        "fp8_weight_cache": config.fp8_weight_cache,
        "cpu_offload": config.cpu_offload,
        "gradient quantization": config.quantize_grad is not None,
        "FP8 attention": config.fp8_attn != "none",
        "LoRA": config.lora_rank > 0,
        "HIP graphs": config.hip_graphs,
        "delayed weight gradients": config.delay_wgrad,
        "gradient accumulation fusion": config.gradient_accumulation_fusion,
    }
    enabled = [name for name, value in unsupported.items() if value]
    if enabled:
        raise ValueError(
            "The initial DeepSpeed integration does not support: " + ", ".join(enabled)
        )

    is_quantized = config.scaling not in ("none", None)
    if stage == 3 and is_quantized:
        raise ValueError(
            "DeepSpeed ZeRO-3 is currently validated for BF16 only; FP8 scaling "
            "state is not synchronized with stage-3 parameter release"
        )
    if is_quantized:
        if config.lumen_linear:
            raise ValueError(
                "lumen_linear is the BF16 Linear path and cannot be combined "
                "with DeepSpeed FP8 Linear quantization"
            )
        if config.format not in ("fp8_e4m3", "hybrid"):
            raise ValueError(
                "DeepSpeed quantized training supports format='fp8_e4m3' "
                "or 'hybrid' only"
            )
        if config.scaling not in ("dynamic", "delayed", "blockwise2d"):
            raise ValueError(
                "DeepSpeed quantized training supports scaling='dynamic', "
                "'delayed', or 'blockwise2d' only"
            )
        if config.scaling == "delayed" and config.format != "hybrid":
            raise ValueError("DeepSpeed delayed scaling requires format='hybrid'")
        if config.scaling != "delayed" and config.format != "fp8_e4m3":
            raise ValueError(
                "DeepSpeed hybrid format is supported only with delayed scaling"
            )

    if os.environ.get("LUMEN_WEIGHT_QUANT_ONCE", "0") == "1":
        raise ValueError(
            "LUMEN_WEIGHT_QUANT_ONCE is unsupported with DeepSpeed because "
            "cache invalidation is not wired to ZeRO updates"
        )


def _parameter_ids(model: nn.Module) -> dict[str, int]:
    return {name: id(param) for name, param in model.named_parameters()}


def prepare_deepspeed_model(
    model: nn.Module,
    config: LumenConfig,
    deepspeed_config: Mapping[str, Any],
    *,
    dp_group=None,
    backend: str = "aiter",
):
    """Patch a model in place before ``deepspeed.initialize``."""
    validate_deepspeed_quant_config(config, deepspeed_config)
    before = _parameter_ids(model)
    original_model = model
    config._preserve_parameter_identity = True
    try:
        manager, model = config.enable(model, dp_group=dp_group, backend=backend)
    finally:
        del config._preserve_parameter_identity

    if model is not original_model:
        raise RuntimeError(
            "LumenConfig.enable() replaced the model object; DeepSpeed requires "
            "in-place patching"
        )
    if before != _parameter_ids(model):
        raise RuntimeError(
            "LumenConfig.enable() changed Parameter identity before DeepSpeed "
            "initialization"
        )
    return manager, model


def make_lumen_deepspeed_model_provider(
    model_builder: Callable[..., nn.Module],
    config: LumenConfig,
    deepspeed_config: Mapping[str, Any],
    *,
    backend: str = "aiter",
) -> Callable[..., tuple[Any, nn.Module]]:
    """Build and patch a model, using ``deepspeed.zero.Init`` for scratch ZeRO-3."""
    validate_deepspeed_quant_config(config, deepspeed_config)

    def model_provider(*args, **kwargs):
        builder_args = args[0] if args else kwargs.get("args")
        hf_pretrained_load = bool(
            builder_args is not None
            and getattr(builder_args, "model_name_or_path", None)
        )
        if get_zero_stage(deepspeed_config) == 3 and not hf_pretrained_load:
            deepspeed = _load_deepspeed()
            build_context = deepspeed.zero.Init(
                config_dict_or_path=dict(_as_dict(deepspeed_config))
            )
        else:
            build_context = nullcontext()
        with build_context:
            model = model_builder(*args, **kwargs)
            return prepare_deepspeed_model(
                model,
                config,
                deepspeed_config,
                # DeepSpeed establishes the authoritative data-parallel group
                # during initialize(); register_deepspeed_quant_hooks wires it
                # before the first training forward.
                dp_group=None,
                backend=backend,
            )

    return model_provider


def register_deepspeed_quant_hooks(
    engine,
    manager,
    *,
    enable_fp8_weight_cache: bool = False,
) -> None:
    """Attach scaling and optimizer state after DeepSpeed initialization."""
    if manager is None:
        return

    group = getattr(engine, "data_parallel_group", None)
    if group is None:
        group = getattr(getattr(engine, "optimizer", None), "dp_process_group", None)
    if manager.config.reduce_amax:
        if group is not None:
            manager.set_dp_group(group)
        elif (
            getattr(manager, "_dp_group", None) is None
            and dist.is_initialized()
            and dist.get_world_size() > 1
        ):
            raise RuntimeError(
                "DeepSpeed did not expose a data-parallel process group for "
                "distributed amax reduction"
            )

    if enable_fp8_weight_cache:
        manager.enable_fp8_params(engine.module)
    if enable_fp8_weight_cache or manager.needs_optimizer_step_hook:
        manager.register_fp8_optimizer_hook(engine.optimizer)


def build_deepspeed_config(args, *, world_size: int) -> dict[str, Any]:
    """Build the validated ZeRO-1/2/3 runtime configuration."""
    train_batch_size = (
        args.micro_batch_size * args.gradient_accumulation_steps * world_size
    )
    zero_config = {
        "stage": args.zero_stage,
        "overlap_comm": True,
        "contiguous_gradients": True,
        "reduce_scatter": True,
    }
    if args.zero_stage == 3:
        zero_config.update(
            {
                "stage3_prefetch_bucket_size": 50_000_000,
                "stage3_param_persistence_threshold": 100_000,
                "stage3_max_live_parameters": 1_000_000_000,
                "stage3_max_reuse_distance": 1_000_000_000,
            }
        )
    return {
        "train_micro_batch_size_per_gpu": args.micro_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "train_batch_size": train_batch_size,
        "bf16": {"enabled": True},
        "fp16": {"enabled": False},
        "zero_optimization": zero_config,
        "gradient_clipping": args.max_grad_norm,
        "zero_allow_untested_optimizer": True,
        "steps_per_print": max(int(args.log_interval), 1),
        "wall_clock_breakdown": False,
    }


def initialize_deepspeed(
    model: nn.Module,
    args,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler=None,
    manager=None,
):
    """Initialize DeepSpeed around a model already patched by Lumen."""
    deepspeed = _load_deepspeed()
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    ds_config = build_deepspeed_config(args, world_size=world_size)
    if args.zero_stage == 3 and getattr(args, "deepspeed_fp8_weight_cache", False):
        raise ValueError("DeepSpeed FP8 weight cache is not supported with ZeRO-3")
    engine, optimizer, _, scheduler = deepspeed.initialize(
        model=model,
        model_parameters=model.parameters(),
        optimizer=optimizer,
        lr_scheduler=scheduler,
        config=ds_config,
    )
    register_deepspeed_quant_hooks(
        engine,
        manager,
        enable_fp8_weight_cache=getattr(args, "deepspeed_fp8_weight_cache", False),
    )
    return engine, optimizer, scheduler


def add_common_deepspeed_args(parser):
    """Register model-independent training, ZeRO, and Lumen arguments."""
    training = parser.add_argument_group("training")
    training.add_argument("--micro-batch-size", type=int, default=1)
    training.add_argument("--gradient-accumulation-steps", type=int, default=1)
    training.add_argument("--max-steps", type=int, default=50)
    training.add_argument("--lr", type=float, default=1e-5)
    training.add_argument("--min-lr", type=float, default=0.0)
    training.add_argument("--weight-decay", type=float, default=0.1)
    training.add_argument("--max-grad-norm", type=float, default=1.0)
    training.add_argument("--log-interval", type=int, default=1)
    training.add_argument("--step-time-atol", type=float, default=0.0)
    training.add_argument("--performance-warmup-steps", type=int, default=2)
    training.add_argument("--profile-step", type=int, default=0)
    training.add_argument("--profile-output", type=str, default="")
    training.add_argument("--save-interval", type=int, default=0)
    training.add_argument("--save-dir", type=str, default="./checkpoints")
    training.add_argument("--seed", type=int, default=1234)
    training.add_argument("--num-workers", type=int, default=2)
    training.add_argument("--lr-warmup-steps", type=int, default=0)
    training.add_argument("--eval-interval", type=int, default=0)
    checkpointing = training.add_mutually_exclusive_group()
    checkpointing.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Enable gradient checkpointing / activation recomputation.",
    )
    checkpointing.add_argument(
        "--no-gradient-checkpointing",
        dest="gradient_checkpointing",
        action="store_false",
        help="Disable gradient checkpointing / activation recomputation.",
    )
    parser.set_defaults(gradient_checkpointing=True)

    deepspeed_group = parser.add_argument_group("deepspeed")
    deepspeed_group.add_argument("--zero-stage", type=int, choices=[1, 2, 3], default=2)
    deepspeed_group.add_argument(
        "--linear-backend",
        choices=["auto"],
        default="auto",
    )
    deepspeed_group.add_argument("--resume-from-checkpoint", type=str, default=None)
    deepspeed_group.add_argument(
        "--deepspeed-fp8-weight-cache",
        action="store_true",
        default=False,
    )
    for name in ("hf-attn-patch", "lumen-fused-rope", "lumen-fused-mlp", "lumen-norm"):
        destination = name.replace("-", "_")
        deepspeed_group.add_argument(
            f"--{name}", dest=destination, action="store_true", default=False
        )
        deepspeed_group.add_argument(
            f"--no-{name}", dest=destination, action="store_false"
        )
    deepspeed_group.add_argument("--lumen-linear", action="store_true", default=False)

    fp8 = parser.add_argument_group("linear-fp8")
    add_fsdp_fp8_contract_args(fp8)
    fp8.add_argument("--linear-fp8-wgrad", action="store_true", default=True)
    fp8.add_argument(
        "--no-linear-fp8-wgrad",
        dest="linear_fp8_wgrad",
        action="store_false",
    )
    fp8.add_argument(
        "--linear-fp8-quantize-output-layer",
        action="store_true",
        default=False,
    )
    return parser
