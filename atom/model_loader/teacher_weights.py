# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Native DeepSeek V4 weights used to reconstruct teacher logits."""

from pathlib import Path

from safetensors import safe_open

from atom.model_loader.weight_iterator import _weight_files
from atom.model_loader.weight_utils import safetensors_weight_map


def load_native_v4_weights(model_dir: str):
    """Load the same three checkpoint tensors consumed by the native engine."""
    root = Path(model_dir)
    weight_map = safetensors_weight_map(root)
    # An index can name a nested shard that native prefill will never open.
    # Check the whole checkpoint: a skipped layer also changes teacher logits.
    engine_shards = {Path(path) for path in _weight_files(str(root))}
    for shard in sorted(set(weight_map.values())):
        if root / shard not in engine_shards:
            raise ValueError(f"Native V4 engine does not load checkpoint shard {shard}")

    names = ("head.weight", "embed.weight", "norm.weight")
    tensors = []
    for name in names:
        if name not in weight_map:
            raise ValueError(
                f"Native V4 teacher checkpoint {model_dir} is missing {name}"
            )
        with safe_open(root / weight_map[name], framework="pt", device="cpu") as shard:
            tensors.append(shard.get_tensor(name))
    return tuple(tensors)
