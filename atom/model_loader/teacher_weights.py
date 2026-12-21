# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Native DeepSeek V4 weights used to reconstruct teacher logits."""

from pathlib import Path

from safetensors import safe_open

from atom.model_loader.weight_utils import safetensors_weight_map


def load_native_v4_weights(model_dir: str):
    """Load the three native tensors, or fall back for an entirely HF-named model."""
    root = Path(model_dir)
    weight_map = safetensors_weight_map(root)
    names = ("head.weight", "embed.weight", "norm.weight")
    if not any(name in weight_map for name in names):
        return None, None, None
    tensors = []
    for name in names:
        if name not in weight_map:
            raise ValueError(
                f"Native V4 teacher checkpoint {model_dir} is missing {name}"
            )
        with safe_open(root / weight_map[name], framework="pt", device="cpu") as shard:
            tensors.append(shard.get_tensor(name))
    return tuple(tensors)
