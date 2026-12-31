# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""MAGI-2 DiT weight loading: each rank reads only its own experts."""

import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor

import torch

from atom.diffusion.models.magi2.arch import Magi2Arch
from atom.diffusion.models.magi2.dit import Magi2DiT, RoutedExperts
from atom.diffusion.ulysses import UlyssesGroup

logger = logging.getLogger(__name__)

AUDIO_STATS_FILE = "audio_latent_stats.safetensors"
"""Belongs to the audio decoder, but is released next to the DiT shards."""


@torch.no_grad()
def load_weights(model: Magi2DiT, path: str, *, workers: int = 4) -> int:
    """Load a safetensors checkpoint into ``model`` and prepare the experts.

    Expert tensors are ordered by MoE head, so a rank's share is one contiguous
    range of dim 0. Any missing, unexpected or misshapen tensor raises: a partly
    loaded DiT produces plausible noise, not an error.
    """
    from safetensors import safe_open

    from atom.model_loader.weight_utils import local_model_dir, safetensors_weight_map

    path = local_model_dir(path)
    # Without a shard index the map is every safetensors file in the directory.
    weight_map = {
        name: shard
        for name, shard in safetensors_weight_map(path).items()
        if shard != AUDIO_STATS_FILE
    }
    own = model.state_dict()
    missing = sorted(own.keys() - weight_map.keys())
    unexpected = sorted(weight_map.keys() - own.keys())
    if missing or unexpected:
        raise RuntimeError(
            f"checkpoint does not match the model: {len(missing)} missing "
            f"{missing[:3]}, {len(unexpected)} unexpected {unexpected[:3]}"
        )

    experts = {n: m for n, m in model.named_modules() if isinstance(m, RoutedExperts)}
    sharded = {f"{n}.{key}" for n, m in experts.items() for key in m.state_dict()}
    # BF16 in the checkpoint, quantized as they are read.
    quantized = {
        f"{n}.{key}": (m, key)
        for n, m in experts.items()
        if m.quant
        for key in ("W_gate_up", "W_down")
    }
    world, rank = model.ulysses.world_size, model.ulysses.rank
    by_shard: dict[str, list[str]] = {}
    for name, shard in weight_map.items():
        by_shard.setdefault(shard, []).append(name)

    def load_shard(shard: str) -> int:
        with safe_open(os.path.join(path, shard), framework="pt") as f:
            for name in by_shard[shard]:
                target, source = own[name], f.get_slice(name)
                expected = list(target.shape)
                start = 0
                if name in sharded:
                    start = rank * expected[0]
                    expected[0] *= world
                if list(source.get_shape()) != expected:
                    raise ValueError(
                        f"{name}: checkpoint shape {source.get_shape()} != {expected}"
                    )
                tensor = source[start : start + target.shape[0]]
                wanted = torch.bfloat16 if name in quantized else target.dtype
                if tensor.dtype != wanted:
                    raise ValueError(
                        f"{name}: checkpoint dtype {tensor.dtype} != {wanted}"
                    )
                if name in quantized:
                    module, key = quantized[name]
                    module.load_quantized(key, tensor)
                else:
                    target.copy_(tensor)
        return len(by_shard[shard])

    with ThreadPoolExecutor(workers) as pool:
        loaded = sum(pool.map(load_shard, sorted(by_shard)))
    for module in experts.values():
        module.prepare_weights()
    logger.info("loaded %d tensors from %s", loaded, path)
    return loaded


def _gfx() -> str:
    from aiter.jit.utils.chip_info import get_gfx_runtime

    return get_gfx_runtime()


def _check_gpu(
    arch: Magi2Arch,
    ulysses: UlyssesGroup | None,
    device: torch.device,
    moe_quant: str | None = None,
) -> None:
    """Refuse a GPU the model is not validated on, or too few to hold it."""
    if device.type != "cuda":
        return
    # MOE_INTERMEDIATE_BYTES was measured there; past the kernels' real limit the
    # output is wrong without an error.
    if (gfx := _gfx()) != "gfx950":
        raise ValueError(f"MAGI-2 is validated on gfx950 only, not {gfx}")
    with torch.device("meta"):
        parameters = list(Magi2DiT(arch, ulysses, moe_quant).parameters())
    need = sum(p.numel() * p.element_size() for p in parameters)
    free, _ = torch.cuda.mem_get_info(device)
    if need > free:
        world = ulysses.world_size if ulysses else 1
        raise ValueError(
            f"the DiT takes {need / 2**30:.0f} GiB per GPU on {world} GPU(s) and "
            f"{free / 2**30:.0f} GiB is free; use more GPUs"
        )


def build_dit(
    path: str,
    *,
    device: torch.device | str,
    ulysses: UlyssesGroup | None = None,
    moe_quant: str | None = None,
) -> Magi2DiT:
    """The checkpoint's DiT, allocated on ``device`` and loaded from ``path``."""
    from atom.model_loader.weight_utils import local_model_dir

    path = local_model_dir(path)
    with open(os.path.join(path, "config.json"), encoding="utf-8") as f:
        arch = Magi2Arch.from_config(json.load(f))
    _check_gpu(arch, ulysses, torch.device(device), moe_quant)
    with torch.device(device):
        model = Magi2DiT(arch, ulysses, moe_quant)
    load_weights(model, path)
    return model.eval()
