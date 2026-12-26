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
    for name in names:
        if name not in weight_map:
            raise ValueError(
                f"Native V4 teacher checkpoint {model_dir} is missing {name}"
            )

    # The native engine loads every key in a selected shard, even unindexed
    # keys. Both the bare and model-prefixed spellings write the same parameter.
    mapped = {"model." + name for name in names}
    tensors = {}
    for path in sorted(engine_shards):
        with safe_open(path, framework="pt", device="cpu") as shard:
            shard_keys = shard.keys()
            for key in shard_keys:
                if key in mapped or (key in names and path != root / weight_map[key]):
                    raise ValueError(
                        f"Competing native V4 teacher weight {key} in {path}"
                    )
                if key in names:
                    tensors[key] = shard.get_tensor(key)
    for name in names:
        if name not in tensors:
            raise ValueError(f"Native V4 shard {weight_map[name]} is missing {name}")
    return tuple(tensors[name] for name in names)
