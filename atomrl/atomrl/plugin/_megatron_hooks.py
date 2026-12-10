# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ZhangDanyang-AMD
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Framework-neutral Megatron and Lumen hook implementations."""

from __future__ import annotations

import logging
import os
from argparse import Namespace
from typing import Any

logger = logging.getLogger(__name__)
_fp8_manager: Any | None = None


def clear_fp8_manager() -> Any | None:
    """Detach and return the process-local FP8 manager.

    Call this only after the previous trainer/model lifecycle has ended.
    """
    global _fp8_manager

    manager = _fp8_manager
    _fp8_manager = None
    return manager


def megatron_init(args: Namespace) -> None:
    """Create the Lumen FP8 manager after Megatron distributed init."""
    global _fp8_manager

    if _fp8_manager is not None:
        raise RuntimeError(
            "atomrl FP8 manager is already initialized in this process; "
            "re-entry could reuse stale model or scaling state"
        )
    fp8_config = getattr(args, "atomrl_fp8_config", None)
    if fp8_config is None and os.environ.get("ATOMRL_PLUGIN_TRAIN_FP8") == "1":
        from atomrl.core.config import QuantizationConfig, TrainingQuantConfig

        fp8_config = QuantizationConfig(
            training=TrainingQuantConfig(
                fp8="fp8",
                fp8_recipe="blockwise",
            )
        )
    if fp8_config is None:
        logger.info("atomrl: args.atomrl_fp8_config not set; FP8 disabled")
        return

    from atomrl.core.config import (
        QuantizationConfig,
        RolloutQuantConfig,
        TrainingQuantConfig,
    )
    from atomrl.quantization.fp8_training import FP8TrainingManager

    if isinstance(fp8_config, dict):
        values = dict(fp8_config)
        if isinstance(values.get("rollout"), dict):
            values["rollout"] = RolloutQuantConfig(**values["rollout"])
        if isinstance(values.get("training"), dict):
            values["training"] = TrainingQuantConfig(**values["training"])
        quant_config = QuantizationConfig(**values)
    else:
        quant_config = fp8_config
    _fp8_manager = FP8TrainingManager(quant_config)


def model_provider(
    pre_process: bool,
    post_process: bool,
    vp_stage: int | None = None,
):
    """Build a Megatron GPTModel and apply Lumen FP8 when configured."""
    from megatron.core.models.gpt import GPTModel
    from megatron.core.models.gpt.gpt_layer_specs import (
        get_gpt_decoder_block_spec,
        get_gpt_layer_local_spec,
        get_gpt_layer_with_transformer_engine_spec,
    )
    from megatron.training.arguments import core_transformer_config_from_args
    from megatron.training.global_vars import get_args as megatron_get_args

    args = megatron_get_args()
    config = core_transformer_config_from_args(args)
    use_te = getattr(args, "transformer_impl", "local") == "transformer_engine"
    num_experts = getattr(args, "num_experts", None)
    if num_experts:
        spec_kwargs = {"use_transformer_engine": use_te}
        if vp_stage is not None:
            spec_kwargs["vp_stage"] = vp_stage
        transformer_layer_spec = get_gpt_decoder_block_spec(config, **spec_kwargs)
    else:
        layer_kwargs = {
            "moe_grouped_gemm": getattr(args, "moe_grouped_gemm", False),
            "qk_layernorm": getattr(args, "qk_layernorm", False),
            "multi_latent_attention": getattr(args, "multi_latent_attention", False),
        }
        if use_te:
            transformer_layer_spec = get_gpt_layer_with_transformer_engine_spec(
                **layer_kwargs
            )
        else:
            transformer_layer_spec = get_gpt_layer_local_spec(
                **layer_kwargs,
                normalization=getattr(args, "normalization", "LayerNorm"),
            )

    model = GPTModel(
        config=config,
        transformer_layer_spec=transformer_layer_spec,
        vocab_size=args.padded_vocab_size,
        max_sequence_length=args.max_position_embeddings,
        pre_process=pre_process,
        post_process=post_process,
        fp16_lm_cross_entropy=getattr(args, "fp16_lm_cross_entropy", False),
        parallel_output=True,
        share_embeddings_and_output_weights=not getattr(
            args, "untie_embeddings_and_output_weights", False
        ),
        position_embedding_type=getattr(args, "position_embedding_type", "rope"),
        rotary_percent=getattr(args, "rotary_percent", 1.0),
        rotary_base=getattr(args, "rotary_base", 10000),
        rope_scaling=getattr(args, "use_rope_scaling", False),
        **({"vp_stage": vp_stage} if vp_stage is not None else {}),
    )
    if _fp8_manager is not None:
        _fp8_manager.enable(model)
    return model


def post_save_hook(
    args: Any,
    rollout_id: int,
    checkpoint_dir: str,
    hf_checkpoint_dir: str | None,
) -> None:
    """Reload ATOM from the full HF checkpoint exported by the host."""
    manager = getattr(args, "_atomrl_atom_manager", None)
    if manager is None:
        logger.debug("atomrl: no ATOM manager; post-save reload skipped")
        return
    if not hf_checkpoint_dir:
        raise RuntimeError(
            "ATOM rollout requires a full Hugging Face checkpoint after each "
            "MILES save; configure --save-hf and --save-interval 1"
        )
    _reload_full_checkpoint(args, hf_checkpoint_dir)
    logger.info(
        "atomrl: ATOM weights reloaded after rollout %d from %s",
        rollout_id,
        hf_checkpoint_dir,
    )


def reset_fp8_state(args: Any, model: Any) -> None:
    """Reset delayed-scaling state before training or log-prob forwards."""
    if _fp8_manager is None:
        return
    chunks = model if isinstance(model, (list, tuple)) else [model]
    for chunk in chunks:
        _fp8_manager.reset_fp8_state(chunk)


def update_weight_post_write(
    args: Any,
    version_dir: str,
    rollout_engines: list,
) -> None:
    """Reload a full checkpoint, rejecting MILES compressed disk deltas."""
    if getattr(args, "update_weight_transfer_mode", None) == "disk-delta":
        raise RuntimeError(
            "ATOM rollout does not support MILES disk-delta checkpoints; "
            "export a full Hugging Face checkpoint with --save-hf instead"
        )
    _reload_full_checkpoint(args, version_dir)


def _reload_full_checkpoint(args: Any, checkpoint_dir: str) -> None:
    """Reload a complete checkpoint on ATOM once, from distributed rank zero.

    No barrier follows. Only rank zero talks to the ATOM manager, and
    ``reload_weights_from_path`` returns once ATOM holds the new weights, so
    the hook does not return on that rank before the reload is done. The other
    ranks never read ATOM's weights; they return at once and wait at the host's
    next collective. MILES (``miles/backends/megatron_utils/actor.py``,
    ``save_model``) calls the hook on rank zero only, and its driver awaits
    ``save_model`` on every rank before it starts the next rollout.
    """
    import torch.distributed as dist

    if dist.is_initialized():
        if dist.get_rank() != 0:
            return
    elif int(os.environ.get("LOCAL_RANK", "0")) != 0:
        return
    manager = getattr(args, "_atomrl_atom_manager", None)
    if manager is None:
        logger.debug("atomrl: no ATOM manager; checkpoint reload skipped")
        return
    manager.wake_all(tags=["weights"])
    manager.reload_weights_from_path(checkpoint_dir)
    manager.wake_all(tags=["kv_cache"])
    logger.info("atomrl: ATOM weights reloaded from %s", checkpoint_dir)
