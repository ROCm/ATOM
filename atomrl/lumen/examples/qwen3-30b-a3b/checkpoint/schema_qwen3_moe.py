# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""MCore schema for Qwen3-MoE fields missing from the bundled converter."""

from schema_base import ModelSchema

# The TE layer spec folds the input norm into linear_qkv and leaves
# input_layernorm as an IdentityOp; the local spec keeps a standalone norm.
INPUT_NORM_PATHS = (
    "input_layernorm.weight",
    "self_attention.linear_qkv.layer_norm_weight",
)


def resolve_input_norm_path(layer) -> str:
    """Return the input-norm weight path that exists on ``layer``."""
    for path in INPUT_NORM_PATHS:
        if ModelSchema._get_deep_attr(layer, path) is not None:
            return path
    raise ValueError(f"no input norm weight under {INPUT_NORM_PATHS}")


def get_qwen3_moe_schema(
    num_local_experts: int,
    input_norm_path: str = INPUT_NORM_PATHS[0],
) -> ModelSchema:
    layer = {
        "self_attn_norm_weight": input_norm_path,
        "self_attn_qkv_weight": "self_attention.linear_qkv.weight",
        "self_attn_proj_weight": "self_attention.linear_proj.weight",
        "q_norm_weight": "self_attention.q_layernorm.weight",
        "k_norm_weight": "self_attention.k_layernorm.weight",
        "mlp_norm_weight": "pre_mlp_layernorm.weight",
        "router_weight": "mlp.router.weight",
    }
    for expert_idx in range(num_local_experts):
        layer[f"mlp_fc1_weight.{expert_idx}"] = (
            f"mlp.experts.local_experts.{expert_idx}.linear_fc1.weight"
        )
        layer[f"mlp_fc2_weight.{expert_idx}"] = (
            f"mlp.experts.local_experts.{expert_idx}.linear_fc2.weight"
        )
    return ModelSchema(
        {
            "embeddings": {
                "pos": "embedding.position_embeddings.weight",
                "word": "embedding.word_embeddings.weight",
            },
            "layer_prefix": "decoder.layers",
            "layer": layer,
            "final_norm": {
                "weight": "decoder.final_layernorm.weight",
                "bias": "decoder.final_layernorm.bias",
            },
            "output_layer": {"weight": "output_layer.weight"},
            # Required by Megatron's generic ModelSchema even for decoder-only
            # models. These heads are absent from Qwen3-MoE.
            "pooler": {},
            "lm_head": {},
            "binary_head": {},
        }
    )
