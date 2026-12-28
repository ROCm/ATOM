# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A DSparkModel small enough to build and run on a CPU."""

from __future__ import annotations

from atomrl.models import DSparkModel

HIDDEN = 32
VOCAB = 64
BLOCK = 3
TARGET_LAYERS = 2


def tiny_dspark_model(**overrides) -> DSparkModel:
    kwargs = {
        "hidden_dim": HIDDEN,
        "vocab_size": VOCAB,
        "num_heads": 4,
        "num_kv_heads": 4,
        "num_layers": 2,
        "num_target_layers": TARGET_LAYERS,
        "block_size": BLOCK,
        "ffn_dim": 64,
        "anchor_num": 4,
        "markov_rank": 8,
        "enable_confidence_head": True,
        "confidence_head_with_markov": True,
        "mask_token_id": VOCAB - 1,
        "q_lora_rank": 16,
        "kv_lora_rank": 8,
        "qk_nope_head_dim": 8,
        "qk_rope_head_dim": 8,
        "v_head_dim": 8,
    }
    kwargs.update(overrides)
    return DSparkModel(**kwargs)
