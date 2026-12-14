# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Trainer weights in the layout of the block-FP8 checkpoint the rollout loaded.

A rollout engine that loaded a block-FP8 checkpoint (DeepSeek ``quant_method:
fp8``, 128x128 ``weight_block_size``) gets every sync in that checkpoint's own
format: the same tensor names, shapes and dtypes.

* A ``.weight`` with a ``.scale`` next to it in the checkpoint is quantized to
  FP8 with one power-of-two scale per 128x128 tile, by the Lumen function the
  FP8 training forward quantizes its weights with, so the rollout computes with
  exactly the trainer's FP8 weights.
* Every other tensor is cast to its checkpoint dtype, which keeps the FP32 ones
  (expert bias, ``hc_*``, ``attn_sink``, ``ape``) in FP32.

The checkpoint's ``mtp.*`` tensors are not part of the trained model and are
not sent.
"""

from __future__ import annotations

import json
import math
import struct
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

import torch

FP8_BLOCK_SIZE = 128
_UNSENT_PREFIXES = ("mtp.",)

_SAFETENSORS_DTYPES = {
    "F8_E4M3": torch.float8_e4m3fn,
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "I32": torch.int32,
    "I64": torch.int64,
}


@dataclass(frozen=True)
class TensorSpec:
    shape: tuple[int, ...]
    dtype: torch.dtype


def _read_safetensors_header(path: Path) -> dict[str, TensorSpec]:
    with path.open("rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(length))
    header.pop("__metadata__", None)
    specs = {}
    for name, entry in header.items():
        dtype = _SAFETENSORS_DTYPES.get(entry["dtype"])
        if dtype is None:
            raise ValueError(
                f"{path.name}: {name} has unsupported dtype {entry['dtype']}"
            )
        specs[name] = TensorSpec(tuple(entry["shape"]), dtype)
    return specs


def is_fp8_block_checkpoint(model_dir: str | Path) -> bool:
    """True for a checkpoint quantized to FP8 E4M3 with 128x128 weight blocks."""
    config_path = Path(model_dir) / "config.json"
    if not config_path.is_file():
        return False
    quant = json.loads(config_path.read_text()).get("quantization_config") or {}
    return (
        quant.get("quant_method") == "fp8"
        and quant.get("fmt", "e4m3") == "e4m3"
        and list(quant.get("weight_block_size") or ())
        == [FP8_BLOCK_SIZE, FP8_BLOCK_SIZE]
    )


class CheckpointLayout:
    """Names, shapes and dtypes of every tensor in a safetensors checkpoint."""

    def __init__(self, tensors: Mapping[str, TensorSpec]):
        self.tensors = dict(tensors)

    @classmethod
    def from_dir(cls, model_dir: str | Path) -> CheckpointLayout:
        root = Path(model_dir)
        index = root / "model.safetensors.index.json"
        if index.is_file():
            shards = sorted(set(json.loads(index.read_text())["weight_map"].values()))
        else:
            shards = ["model.safetensors"]
        tensors: dict[str, TensorSpec] = {}
        for shard in shards:
            tensors.update(_read_safetensors_header(root / shard))
        return cls(tensors)

    def scale_name(self, name: str) -> str | None:
        """The checkpoint's ``.scale`` for a ``.weight``, if it has one."""
        if not name.endswith(".weight"):
            return None
        scale = name.removesuffix(".weight") + ".scale"
        return scale if scale in self.tensors else None

    def sent_names(self) -> set[str]:
        return {name for name in self.tensors if not name.startswith(_UNSENT_PREFIXES)}

    def max_sent_nbytes(self) -> int:
        """Bytes of the largest tensor `export_like_checkpoint` sends."""
        return max(
            (
                self.tensors[name].dtype.itemsize * math.prod(self.tensors[name].shape)
                for name in self.sent_names()
            ),
            default=0,
        )


def export_like_checkpoint(
    named_tensors: Iterable[tuple[str, torch.Tensor]],
    layout: CheckpointLayout,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield the trainer's tensors as the checkpoint stores them.

    Fails on a tensor the checkpoint does not have, a shape that differs from
    the checkpoint's, a tensor sent twice, and -- once the input is exhausted --
    on any checkpoint tensor that was never sent, because the rollout would keep
    serving its old value.
    """
    expected = layout.sent_names()
    sent: set[str] = set()
    for name, tensor in named_tensors:
        if name not in expected:
            raise KeyError(
                f"trainer tensor {name!r} is not in the rollout's FP8 checkpoint"
            )
        if name in sent:
            raise RuntimeError(f"trainer sent {name!r} twice")
        spec = layout.tensors[name]
        if tuple(tensor.shape) != spec.shape:
            raise ValueError(
                f"trainer tensor {name!r} has shape {tuple(tensor.shape)}, "
                f"the checkpoint has {spec.shape}"
            )
        scale_name = layout.scale_name(name)
        if scale_name is None:
            sent.add(name)
            yield name, tensor.to(spec.dtype)
            continue
        if spec.dtype != torch.float8_e4m3fn:
            raise ValueError(
                f"{name!r} has a .scale but is stored as {spec.dtype}, not FP8 E4M3"
            )
        from atomrl.lumen.ops.quantize.blockwise2d_pow2 import (
            quant_fp8_blockwise2d_weight_pow2,
        )

        q, scale = quant_fp8_blockwise2d_weight_pow2(tensor, spec.dtype, FP8_BLOCK_SIZE)
        scale_spec = layout.tensors[scale_name]
        if tuple(scale.shape) != scale_spec.shape:
            raise ValueError(
                f"{scale_name!r} came out as {tuple(scale.shape)}, the checkpoint has {scale_spec.shape}"
            )
        sent.update((name, scale_name))
        yield name, q
        yield scale_name, scale.to(scale_spec.dtype)
    missing = sorted(expected - sent)
    if missing:
        raise RuntimeError(
            f"weight sync left {len(missing)} FP8 checkpoint tensors unsent: "
            f"{missing[:8]}{' ...' if len(missing) > 8 else ''}"
        )
