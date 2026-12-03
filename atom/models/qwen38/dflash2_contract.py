# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Framework-neutral admission contract for the public Qwen3.8 DFlash2 pair."""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import torch

TARGET_ARCHITECTURE = "Qwen3_5ForConditionalGeneration"
DRAFT_ARCHITECTURE = "DFlash2DraftModel"
TARGET_LAYER_IDS = (5, 19, 33, 47, 61)


@dataclass(frozen=True)
class DFlash2Geometry:
    block_size: int
    proposal_count: int
    hidden_size: int
    conv_kernel_size: int
    conv_group_size: int
    selector_rank: int
    selector_top_k: int
    target_layer_ids: tuple[int, ...]
    mask_token_id: int
    sliding_window: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    num_target_layers: int


def _only_architecture(config, field: str) -> str:
    architectures = tuple(getattr(config, "architectures", ()) or ())
    if len(architectures) != 1:
        raise ValueError(
            f"{field} architecture: expected one value, got {architectures}"
        )
    return architectures[0]


def _require_equal(field: str, observed, expected) -> None:
    if observed != expected:
        raise ValueError(f"{field}: checkpoint has {observed!r}, expected {expected!r}")


def _get_text_config(config):
    getter = getattr(config, "get_text_config", None)
    if callable(getter):
        return getter()
    return getattr(config, "text_config", config)


def validate_dflash2_admission(
    draft_config,
    target_config,
    num_speculative_tokens: int,
    *,
    pipeline_parallel_size: int = 1,
    prefill_context_parallel_size: int = 1,
    enable_mixed_prefill_decode: bool = False,
    draft_uses_mrope: bool = False,
    draft_is_multimodal: bool = False,
    mono_enabled: bool = False,
) -> DFlash2Geometry:
    """Validate DFlash2 before framework model weights or caches are allocated."""
    _require_equal(
        "draft architecture",
        _only_architecture(draft_config, "draft"),
        DRAFT_ARCHITECTURE,
    )
    _require_equal(
        "target architecture",
        _only_architecture(target_config, "target"),
        TARGET_ARCHITECTURE,
    )
    target_text_config = _get_text_config(target_config)
    _require_equal("hidden_size", int(draft_config.hidden_size), 5120)
    _require_equal(
        "target hidden_size",
        int(target_text_config.hidden_size),
        int(draft_config.hidden_size),
    )
    _require_equal(
        "vocab_size",
        int(draft_config.vocab_size),
        int(target_text_config.vocab_size),
    )
    _require_equal("draft num_hidden_layers", int(draft_config.num_hidden_layers), 5)
    _require_equal("num_attention_heads", int(draft_config.num_attention_heads), 32)
    _require_equal("num_key_value_heads", int(draft_config.num_key_value_heads), 8)
    _require_equal("head_dim", int(draft_config.head_dim), 128)
    _require_equal("intermediate_size", int(draft_config.intermediate_size), 17408)
    _require_equal("num_target_layers", int(draft_config.num_target_layers), 64)
    _require_equal(
        "target num_hidden_layers",
        int(target_text_config.num_hidden_layers),
        64,
    )
    _require_equal("sliding_window", int(draft_config.sliding_window), 2048)
    _require_equal(
        "layer_types",
        tuple(draft_config.layer_types),
        ("sliding_attention",) * 5,
    )

    values = draft_config.dflash_config
    block_size = int(values["block_size"])
    _require_equal("block_size", block_size, 8)
    proposal_count = int(num_speculative_tokens)
    if not 1 <= proposal_count < block_size:
        raise ValueError(
            "num_speculative_tokens must be between 1 and checkpoint "
            f"block_size - 1 ({block_size - 1}), got {proposal_count}"
        )
    _require_equal("conv_kernel_size", int(values["conv_kernel_size"]), 2)
    _require_equal("conv_group_size", int(values["conv_group_size"]), 16)
    _require_equal("selector_rank", int(values["selector_rank"]), 256)
    _require_equal("selector_top_k", int(values["selector_top_k"]), 16)
    _require_equal("mask_token_id", int(values["mask_token_id"]), 248070)
    layer_ids = tuple(int(value) for value in values["target_layer_ids"])
    _require_equal("target_layer_ids", layer_ids, TARGET_LAYER_IDS)
    if any(a >= b for a, b in itertools.pairwise(layer_ids)):
        raise ValueError(
            f"target_layer_ids must be strictly increasing, got {layer_ids}"
        )
    target_layers = int(target_text_config.num_hidden_layers)
    if any(not 0 <= value < target_layers for value in layer_ids):
        raise ValueError(
            f"target_layer_ids {layer_ids} must be in [0, {target_layers})"
        )

    if pipeline_parallel_size != 1:
        raise ValueError(
            "DFlash2 does not support pipeline parallelism: shared target "
            "embedding/head and five target taps require PP=1."
        )
    if prefill_context_parallel_size != 1:
        raise ValueError("DFlash2 does not support prefill context parallelism (PCP).")
    if enable_mixed_prefill_decode:
        raise ValueError(
            "DFlash2 does not support mixed prefill/decode with lossless q staging."
        )
    if draft_uses_mrope:
        raise ValueError(
            "DFlash2 is text-only; an MRoPE draft configuration is unsupported."
        )
    if draft_is_multimodal:
        raise ValueError(
            "DFlash2 is text-only; a multimodal draft configuration is unsupported."
        )
    if mono_enabled:
        raise ValueError(
            "Qwen3.8 Mono cannot run with DFlash2: DFlash2 requires the "
            "production Qwen3.5 layer ABI."
        )

    return DFlash2Geometry(
        block_size=block_size,
        proposal_count=proposal_count,
        hidden_size=5120,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=256,
        selector_top_k=16,
        target_layer_ids=layer_ids,
        mask_token_id=248070,
        sliding_window=2048,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        intermediate_size=17408,
        num_target_layers=64,
    )


def validate_text_only_request(
    positions: torch.Tensor,
    multimodal_data: object | None,
) -> None:
    if multimodal_data:
        raise ValueError(
            "DFlash2 is text-only; use non-speculative Qwen3.8 for multimodal input"
        )
    if positions.ndim != 1:
        raise ValueError(
            "DFlash2 accepts scalar text positions only; MRoPE positions are "
            "unsupported by this text-only draft"
        )


def reject_qwen38_mono(enabled: bool) -> None:
    if enabled:
        raise ValueError(
            "Qwen3.8 Mono cannot run with DFlash2: DFlash2 requires the "
            "production Qwen3.5 layer ABI"
        )
