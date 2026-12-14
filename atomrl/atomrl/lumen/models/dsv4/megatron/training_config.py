# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DSV4 model and FP8 settings shared by Lumen pretraining and AtomRL.

The two entries build their ``TransformerConfig`` differently (Megatron CLI args vs. the
checkpoint's HF config); :func:`apply_dsv4_training_config` writes every setting that has
to agree between them, before the model is built, and :func:`enable_dsv4_linear_fp8`
switches the linears to FP8 after it is built.

``linear_fp8`` (``config.lumen_dsv4_linear_fp8``) switches on the quantization recipe,
the format ATOM's FP8 rollout serves; without it the model runs in BF16 throughout:

* linears: blockwise2d, weights one power-of-two scale per 128x128 tile, activations one
  float scale per 128 values; every layer, no BF16 first/last layers. The compressor,
  the indexer ``weights_proj``, the router, mHC, embedding and output layer stay BF16;
* fake quantization (``atomrl.lumen.ops.dsv4.fp8_fake_quant``) of the tensors ATOM
  rounds outside those linears: ``wo_a`` (BF16 GEMM on a rounded weight and input),
  the KV latent, attention query and compressed KV (its FP8 KV cache) and the indexer
  q/k (its FP8 indexer).
"""

from __future__ import annotations

import os
from collections.abc import Iterable

__all__ = [
    "DSV4_BF16_LINEAR_NAMES",
    "DSV4_CSA_MODES",
    "DSV4_EXPERT_BIAS_UPDATE_RATE",
    "DSV4_FP8_BLOCK_SIZE",
    "DSV4_FP8_LINEAR_NAMES",
    "DSV4_SWIGLU_LIMIT",
    "apply_dsv4_training_config",
    "check_dsv4_sample_isolation_args",
    "dsv4_training_config_items",
    "enable_dsv4_linear_fp8",
    "select_dsv4_fp8_linears",
]

DSV4_SWIGLU_LIMIT = 10.0
DSV4_EXPERT_BIAS_UPDATE_RATE = 1e-3
DSV4_FP8_BLOCK_SIZE = 128
# C4-layer attention modes, see indexer_training.
DSV4_CSA_MODES = ("dense", "warmup", "sparse")

# Leaf module names of the Lumen linears in the DSV4 spec.
DSV4_FP8_LINEAR_NAMES = frozenset(
    {
        "wq_a",
        "wq_b",
        "wkv",
        "wo_b",
        "linear_wq_b",  # indexer
        "linear_fc1",  # routed and shared experts
        "linear_fc2",
        "e_proj",  # MTP
        "h_proj",
    }
)
DSV4_BF16_LINEAR_NAMES = frozenset(
    {
        "wo_a",  # weight fake quant only; the module's forward is never called
        "linear_weights_proj",  # indexer
    }
)

# Paths that compute SwiGLU without Megatron's activation_func_clamp_value.
_UNCLAMPED_SWIGLU_FIELDS = (
    "bias_activation_fusion",
    "use_te_activation_func",
    "moe_shared_expert_overlap",
)


def _settings(
    linear_fp8: bool,
    swiglu_limit: float,
    freeze_router_gate: bool,
    freeze_expert_bias: bool,
    csa_mode: str = "sparse",
    indexer_loss_coeff: float = 0.0,
    sample_isolation: bool = False,
    indexer_replay: bool = False,
) -> dict:
    return {
        "dsv4_csa_mode": csa_mode,
        "dsa_indexer_loss_coeff": float(indexer_loss_coeff),
        "dsv4_indexer_replay": bool(indexer_replay),
        "dsv4_sample_isolation": bool(sample_isolation),
        "activation_func_clamp_value": float(swiglu_limit),
        "activation_func_clamp_shared_expert": True,
        "moe_router_freeze_gate": bool(freeze_router_gate),
        "freeze_e_score_correction_bias": bool(freeze_expert_bias),
        "moe_router_enable_expert_bias": True,
        # Megatron never reads freeze_e_score_correction_bias; a zero rate is what keeps
        # the expert bias fixed.
        "moe_router_bias_update_rate": (
            0.0 if freeze_expert_bias else DSV4_EXPERT_BIAS_UPDATE_RATE
        ),
        "lumen_dsv4_linear_fp8": bool(linear_fp8),
    }


def dsv4_training_config_items(config) -> dict:
    """The fields :func:`apply_dsv4_training_config` owns, read back from ``config``."""
    names = list(_settings(False, DSV4_SWIGLU_LIMIT, False, False)) + ["vocab_size"]
    return {name: getattr(config, name, None) for name in names}


def apply_dsv4_training_config(
    config,
    *,
    linear_fp8: bool,
    freeze_router_gate: bool = False,
    freeze_expert_bias: bool = False,
    vocab_size: int | None = None,
    swiglu_limit: float = DSV4_SWIGLU_LIMIT,
    csa_mode: str = "sparse",
    indexer_loss_coeff: float | None = 0.0,
    sample_isolation: bool = False,
    indexer_replay: bool = False,
) -> None:
    """Write the DSV4 model and quantization settings into ``config``.

    Call before the model is built (the router reads ``moe_router_freeze_gate`` in its
    constructor). Freezing the router gate or the expert bias is a training choice left
    to the caller. ``linear_fp8`` turns on the FP8 linears and the fake quantization
    together (see the module docstring). ``vocab_size`` is the
    unpadded vocabulary the hash-routing table ``tid2eid`` is indexed with.
    ``csa_mode`` is the C4 layers' attention mode and ``indexer_loss_coeff`` the weight
    of the indexer KL (see ``indexer_training``); ``warmup`` also keeps the expert bias
    fixed. ``indexer_replay`` has the C4 layers select a sample's top-k rows once and
    take the same rows in its later forwards (see ``indexer_replay``).
    ``sample_isolation`` lets the attention take several samples packed into one
    sequence (``atomrl.lumen.ops.dsv4.packed``). Values that differ from what the caller had set
    are logged, since these settings take precedence over CLI flags and engine configs.
    """
    indexer_loss_coeff = float(indexer_loss_coeff or 0.0)
    _check_csa_mode(config, csa_mode, indexer_loss_coeff)
    for name in _UNCLAMPED_SWIGLU_FIELDS:
        if getattr(config, name, False):
            raise ValueError(
                f"DSV4 requires {name}=False: that path does not apply the SwiGLU clamp"
            )
    if os.environ.get("LUMEN_FUSED_SWIGLU_QUANT", "0") == "1":
        raise ValueError(
            "DSV4 requires LUMEN_FUSED_SWIGLU_QUANT=0: the fused SwiGLU skips the clamp"
        )
    if getattr(config, "fp8", None) is not None:
        raise ValueError(
            f"DSV4 runs its FP8 linears through Lumen (linear_fp8=True); got config.fp8={config.fp8!r}"
        )
    if getattr(config, "first_last_layers_bf16", False):
        raise ValueError(
            "DSV4 FP8 keeps every layer in FP8; got first_last_layers_bf16=True"
        )

    settings = _settings(
        linear_fp8,
        swiglu_limit,
        freeze_router_gate,
        freeze_expert_bias or csa_mode == "warmup",
        csa_mode,
        indexer_loss_coeff,
        sample_isolation,
        indexer_replay,
    )
    if vocab_size is not None:
        settings["vocab_size"] = int(vocab_size)
    changed = []
    for name, value in settings.items():
        old = getattr(config, name, None)
        if old != value:
            changed.append(f"{name}: {old!r} -> {value!r}")
        setattr(config, name, value)
    if changed:
        _log_rank0("DSV4 training config overrides: " + "; ".join(changed))


def check_dsv4_sample_isolation_args(args) -> None:
    """Megatron's ``--reset-attention-mask`` isolates the samples packed into a sequence
    (``sample_isolation`` of :func:`apply_dsv4_training_config`)."""
    if not args.reset_attention_mask:
        if args.reset_position_ids:
            raise ValueError(
                "DSV4: --reset-position-ids without --reset-attention-mask restarts RoPE positions "
                "while the samples still attend to each other"
            )
        return
    required = {
        "--reset-position-ids": args.reset_position_ids,
        "--eod-mask-loss": args.eod_mask_loss,
        "--no-create-attention-mask-in-dataloader": not args.create_attention_mask_in_dataloader,
        "--micro-batch-size 1": args.micro_batch_size == 1,
        "--tensor-model-parallel-size 1": args.tensor_model_parallel_size == 1,
        "--context-parallel-size 1": args.context_parallel_size == 1,
        "no virtual pipeline stages": args.virtual_pipeline_model_parallel_size is None,
    }
    missing = [name for name, ok in required.items() if not ok]
    if missing:
        raise ValueError(
            f"DSV4 sample isolation (--reset-attention-mask) needs {', '.join(missing)}"
        )


def _check_csa_mode(config, csa_mode: str, coeff: float) -> None:
    if csa_mode not in DSV4_CSA_MODES:
        raise ValueError(
            f"dsv4_csa_mode must be one of {DSV4_CSA_MODES}; got {csa_mode!r}"
        )
    if csa_mode == "warmup" and coeff <= 0:
        raise ValueError(
            "dsv4_csa_mode=warmup trains only the indexer: dsa_indexer_loss_coeff must be > 0"
        )
    if csa_mode == "dense" and coeff != 0:
        raise ValueError(
            f"dsv4_csa_mode=dense does not call the indexer: dsa_indexer_loss_coeff must be 0, got {coeff}"
        )
    if coeff > 0:
        for name in ("tensor_model_parallel_size", "context_parallel_size"):
            if (getattr(config, name, 1) or 1) > 1:
                raise ValueError(
                    f"DSV4 indexer KL loss supports {name}=1 only; got {getattr(config, name)}"
                )


def enable_dsv4_linear_fp8(model) -> list[str]:
    """Switch the DSV4 linears of ``model`` (or a list of model chunks) to FP8.

    Returns the module names that were switched. Raises if a Lumen linear is neither in
    :data:`DSV4_FP8_LINEAR_NAMES` nor in :data:`DSV4_BF16_LINEAR_NAMES` (so a new linear
    is never quantized by accident) or if nothing was switched.
    """
    import torch

    from atomrl.lumen.models._swiglu_fp8_fuse import set_fused_swiglu_scaling
    from atomrl.lumen.models.dsv4.megatron.layers import LumenDuplicatedLinear
    from atomrl.lumen.modules.grouped_linear import LumenGroupedLinear
    from atomrl.lumen.modules.parallel_linear import (
        LumenColumnParallelLinear,
        LumenRowParallelLinear,
    )
    from atomrl.lumen.ops.quantize.linear import (
        set_blockwise2d_weight_cache,
        set_blockwise2d_weight_pow2_scale,
    )
    from atomrl.lumen.quantize import QuantConfig, ScalingManager
    from atomrl.lumen.quantize.config import _get_float8_e4m3

    linear_types = (
        LumenColumnParallelLinear,
        LumenRowParallelLinear,
        LumenGroupedLinear,
        LumenDuplicatedLinear,
    )
    selected, unexpected = select_dsv4_fp8_linears(_named_modules(model), linear_types)
    if unexpected:
        raise RuntimeError(
            f"DSV4 FP8: Lumen linears outside the FP8/BF16 lists: {unexpected[:8]}"
        )
    if not selected:
        raise RuntimeError(
            "DSV4 FP8 was requested but the model has no DSV4 linear to switch"
        )

    fp8_dtype = _get_float8_e4m3()
    if fp8_dtype != torch.float8_e4m3fn:
        raise RuntimeError(
            f"DSV4 FP8 checkpoints and rollout use OCP float8_e4m3fn; this GPU quantizes to {fp8_dtype}"
        )

    set_blockwise2d_weight_pow2_scale(True)
    # One FP8 copy of each weight per optimizer step instead of one per micro batch and recompute
    # (atomrl.lumen.ops.quantize.linear.set_blockwise2d_weight_cache); costs 1 byte a parameter of memory.
    if os.environ.get("LUMEN_DSV4_FP8_WEIGHT_CACHE", "0") == "1":
        set_blockwise2d_weight_cache(True)
    set_fused_swiglu_scaling("blockwise2d", DSV4_FP8_BLOCK_SIZE)
    quant_config = QuantConfig.from_str(
        "fp8_e4m3", "blockwise2d", block_size=DSV4_FP8_BLOCK_SIZE
    )
    for _, module in selected:
        module.enable_fp8(
            scaling_manager=ScalingManager(quant_config),
            scaling_type="blockwise2d",
            fp8_dtype=fp8_dtype,
            block_size=DSV4_FP8_BLOCK_SIZE,
        )
        if hasattr(module, "gradient_accumulation_fusion"):
            module.gradient_accumulation_fusion = False
        if hasattr(module, "delay_wgrad"):
            module.delay_wgrad = False

    names = [name for name, _ in selected]
    _log_rank0(
        f"DSV4 FP8: {len(names)} linears switched to blockwise2d (pow2 weight scales)"
    )
    return names


def select_dsv4_fp8_linears(
    named_modules: Iterable, linear_types: tuple
) -> tuple[list, list[str]]:
    """Split ``(name, module)`` pairs into the linears to quantize and unknown linears."""
    selected, unexpected = [], []
    for name, module in named_modules:
        if not isinstance(module, linear_types):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf in DSV4_BF16_LINEAR_NAMES:
            continue
        if leaf in DSV4_FP8_LINEAR_NAMES:
            selected.append((name, module))
        else:
            unexpected.append(name)
    return selected, unexpected


def _named_modules(model):
    chunks = model if isinstance(model, (list, tuple)) else [model]
    for idx, chunk in enumerate(chunks):
        prefix = f"{idx}." if len(chunks) > 1 else ""
        for name, module in chunk.named_modules():
            yield prefix + name, module


def _log_rank0(message: str) -> None:
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0:
        print(message, flush=True)
