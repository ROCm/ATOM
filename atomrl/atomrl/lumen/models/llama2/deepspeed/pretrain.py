# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""LLaMA2 model and CLI configuration for DeepSpeed + Lumen pretraining."""

from __future__ import annotations

import argparse

import torch
from torch import nn

from atomrl.lumen.models.deepspeed import add_common_deepspeed_args
from atomrl.lumen.models.deepspeed_trainer import (
    DeepSpeedTrainer,
    validate_deepspeed_training_args,
)

__all__ = [
    "DeepSpeedTrainer",
    "build_model",
    "get_args",
    "validate_deepspeed_training_args",
]


def build_model(args) -> nn.Module:
    """Build a HuggingFace LLaMA2 model from a checkpoint or from scratch."""
    from transformers import LlamaConfig, LlamaForCausalLM

    if args.model_name_or_path:
        if args.zero_stage == 3:
            from transformers.integrations import HfDeepSpeedConfig

            args._hf_deepspeed_config = HfDeepSpeedConfig(args._deepspeed_config)
        model = LlamaForCausalLM.from_pretrained(
            args.model_name_or_path,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
    else:
        config = LlamaConfig(
            hidden_size=args.hidden_size,
            intermediate_size=args.intermediate_size,
            num_hidden_layers=args.num_layers,
            num_attention_heads=args.num_attention_heads,
            num_key_value_heads=args.num_key_value_heads,
            vocab_size=args.vocab_size,
            max_position_embeddings=args.max_position_embeddings,
            rope_theta=args.rope_theta,
            rms_norm_eps=1e-5,
            attention_bias=False,
            hidden_act="silu",
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            use_cache=False,
        )
        model = LlamaForCausalLM(config).to(dtype=torch.bfloat16)

    model.config.use_cache = False
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    return model


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LLaMA2 pretraining with DeepSpeed + Lumen",
    )
    model = parser.add_argument_group("model")
    model.add_argument("--model-name-or-path", type=str, default=None)
    model.add_argument("--tokenizer-name-or-path", type=str, required=True)
    model.add_argument("--hidden-size", type=int, default=4096)
    model.add_argument("--intermediate-size", type=int, default=11008)
    model.add_argument("--num-layers", type=int, default=32)
    model.add_argument("--num-attention-heads", type=int, default=32)
    model.add_argument("--num-key-value-heads", type=int, default=32)
    model.add_argument("--vocab-size", type=int, default=32000)
    model.add_argument("--max-position-embeddings", type=int, default=4096)
    model.add_argument("--rope-theta", type=float, default=10000.0)
    model.add_argument("--seq-length", type=int, default=4096)

    data = parser.add_argument_group("data")
    data.add_argument("--train-data-path", type=str, required=True)
    data.add_argument("--val-data-path", type=str, default=None)
    data.add_argument("--train-samples", type=int, default=None)
    data.add_argument("--val-samples", type=int, default=None)
    data.add_argument("--repeat-corpus", action="store_true", default=False)
    data.add_argument("--eval-iters", type=int, default=10)
    data.add_argument(
        "--target-loss",
        type=float,
        default=0.0,
        help="Fail at the end when final training loss is above this value; 0 disables.",
    )

    add_common_deepspeed_args(parser)
    parser.set_defaults(
        linear_fp8_scaling="dynamic",
        linear_fp8_format="fp8_e4m3",
        gradient_checkpointing=False,
        hf_attn_patch=True,
        lumen_fused_rope=True,
    )
    return parser.parse_args()
