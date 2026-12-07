# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Registered ModelSpec entries for HF-bridge families (dense, MoE, DSv3).

DSv4 is omitted: it has no HF bridge and loads from a dist checkpoint, which
the offline probe does not use.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from atomrl.weight_sync.adapters.trainers.megatron.bridges import dsv3, gpt
from atomrl.weight_sync.adapters.trainers.megatron.model_registry import (
    MODEL_REGISTRY,
    ModelCaps,
    ModelSpec,
    hf_num_experts,
    resolve_head_dim,
)


def _effective_num_experts(hf: Mapping[str, Any], ec: Mapping[str, Any]) -> int:
    return int(ec.get("num_experts") or hf_num_experts(hf) or 0)


def _dense_dims(hf: Mapping[str, Any]) -> gpt.GPTDims:
    return gpt.GPTDims(
        num_layers=hf["num_hidden_layers"],
        hidden=hf["hidden_size"],
        num_heads=hf["num_attention_heads"],
        num_kv_groups=hf["num_key_value_heads"],
        head_dim=resolve_head_dim(hf),
        ffn=hf["intermediate_size"],
        vocab=hf["vocab_size"],
    )


DSV3 = MODEL_REGISTRY.register(
    ModelSpec(
        name="deepseek_v3",
        detect=lambda hf, ec: dsv3.is_dsv3(hf),
        caps=ModelCaps(builds_own_config=True, supports_hf_bridge=True),
        build_dims=dsv3.build_dsv3_dims,
        build_config=dsv3.build_dsv3_config,
        build_layer_spec=None,
        routing_defaults={"moe_router_pre_softmax": False},
    )
)

QWEN3_MOE = MODEL_REGISTRY.register(
    ModelSpec(
        name="gpt_moe",
        detect=lambda hf, ec: _effective_num_experts(hf, ec) > 1,
        build_dims=gpt.build_moe_dims,
        routing_defaults={"moe_router_pre_softmax": False},
    )
)

QWEN3_DENSE = MODEL_REGISTRY.register(
    ModelSpec(
        name="gpt_dense",
        detect=lambda hf, ec: True,
        build_dims=_dense_dims,
    )
)
