# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Trainer weights in the layout of the block-FP8 checkpoint the rollout loaded.

An ATOM rollout that loaded a block-FP8 checkpoint (``quant_method: fp8``,
``fmt: e4m3`` or no ``fmt``, 128x128 ``weight_block_size``) takes a trainer-quantized sync
only in that checkpoint's own format (ATOM's ``is_checkpoint_format`` IPC
update): the same tensor names, shapes and dtypes.

* A ``.weight`` with a ``.scale`` next to it in the checkpoint is quantized to
  FP8 with one power-of-two scale per 128x128 tile, by the Lumen function the
  FP8 training forward quantizes its weights with, so the rollout computes with
  exactly the trainer's FP8 weights.
* Every other tensor is cast to its checkpoint dtype, which keeps the FP32 ones
  (expert bias, ``hc_*``, ``attn_sink``, ``ape``) in FP32.

The checkpoint's ``mtp.*`` tensors are not part of the trained model and are
not sent.

The checkpoint is located and its tensor table read with ATOM's own functions
(``local_model_dir``, ``tensor_table``), the table ATOM's ``CheckpointFormatSync``
checks each received tensor against. They are imported where they are called, so
importing this module does not import ATOM.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

import safetensors.torch
import torch

FP8_BLOCK_SIZE = 128
_UNSENT_PREFIXES = ("mtp.",)


@dataclass(frozen=True)
class TensorSpec:
    shape: tuple[int, ...]
    dtype: torch.dtype


def _local_model_dir(model: str) -> str:
    """The directory *model* (a path or a hub id) resolves to, as ATOM resolves it."""
    from atom.model_loader.weight_utils import local_model_dir

    return local_model_dir(str(model))


def is_fp8_block_checkpoint(model: str) -> bool:
    """True for a checkpoint whose ``quantization_config`` has ``quant_method``
    fp8, ``fmt`` e4m3 or no ``fmt``, and ``weight_block_size`` [128, 128].

    *model* is ``policy.model_name``: a directory, or a hub id resolved to its
    local snapshot. False when the resolved directory has no ``config.json``.
    """
    config_path = Path(_local_model_dir(model)) / "config.json"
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
    def from_model(cls, model: str) -> CheckpointLayout:
        """The layout of the checkpoint *model* (a directory or a hub id) names.

        Raises ``ValueError`` for a tensor whose safetensors dtype torch has no
        dtype for: the sender could not cast to it.
        """
        # Importing weight_iterator registers F8_E8M0 in safetensors' dtype
        # table, the one ATOM's CheckpointFormatSync checks dtypes against.
        from atom.model_loader.weight_iterator import tensor_table

        tensors: dict[str, TensorSpec] = {}
        for name, (dtype_name, shape) in tensor_table(_local_model_dir(model)).items():
            dtype = safetensors.torch._TYPES.get(dtype_name)
            if dtype is None:
                raise ValueError(
                    f"checkpoint tensor {name!r} has safetensors dtype "
                    f"{dtype_name}, which has no torch dtype here"
                )
            tensors[name] = TensorSpec(tuple(shape), dtype)
        return cls(tensors)

    def scale_name(self, name: str) -> str | None:
        """The checkpoint's ``.scale`` for a ``.weight``, if it has one."""
        if not name.endswith(".weight"):
            return None
        scale = name.removesuffix(".weight") + ".scale"
        return scale if scale in self.tensors else None

    def sent_names(self) -> set[str]:
        return {name for name in self.tensors if not name.startswith(_UNSENT_PREFIXES)}

    def unscaled_fp8_names(self) -> list[str]:
        """The sent tensors stored in a one-byte float dtype that are neither a
        ``.weight`` with a ``.scale`` beside it (`scale_name`) nor such a
        ``.scale``: `export_like_checkpoint` would cast the trainer's tensor to
        that dtype without a scale."""
        scales = {self.scale_name(name) for name in self.tensors}
        return sorted(
            name
            for name in self.sent_names()
            if self.tensors[name].dtype.is_floating_point
            and self.tensors[name].dtype.itemsize == 1
            and self.scale_name(name) is None
            and name not in scales
        )

    def export_refusal(self) -> str | None:
        """Why `export_like_checkpoint` cannot send this layout's tensors, or
        None where neither check below finds a reason.

        Checked in this order: no sent tensor is in `unscaled_fp8_names`, and
        every sent ``.weight`` with a ``.scale`` beside it is stored as FP8 E4M3,
        the one format the export quantizes to.
        """
        unscaled = self.unscaled_fp8_names()
        if unscaled:
            return (
                f"{len(unscaled)} FP8 tensor(s) are neither a <name>.weight with a "
                f"<name>.scale beside it nor that .scale ({unscaled[:3]}); the "
                "export pairs each FP8 .weight with its .scale, as DeepSeek-V4's "
                "FP8 checkpoints do"
            )
        not_e4m3 = sorted(
            name
            for name in self.sent_names()
            if self.scale_name(name) is not None
            and self.tensors[name].dtype != torch.float8_e4m3fn
        )
        if not_e4m3:
            return (
                f"{len(not_e4m3)} .weight tensor(s) with a .scale beside them are "
                f"not stored as FP8 E4M3 ({not_e4m3[:3]}), the one format the "
                "export quantizes to"
            )
        return None

    def max_sent_nbytes(self) -> int:
        """Bytes of the largest tensor `export_like_checkpoint` sends."""
        return max(
            (
                self.tensors[name].dtype.itemsize * math.prod(self.tensors[name].shape)
                for name in self.sent_names()
            ),
            default=0,
        )


def fp8_checkpoint_refusal(model: str) -> str | None:
    """Why the trainer cannot export its weights in the layout of the checkpoint
    *model* names, or None where neither check below finds a reason.

    Checked in this order: the checkpoint is block-FP8 (`is_fp8_block_checkpoint`),
    and its layout passes `CheckpointLayout.export_refusal`. Raises where
    `CheckpointLayout.from_model` does (a dtype torch lacks, an unreadable shard
    header).
    """
    if not is_fp8_block_checkpoint(model):
        return (
            f"the rollout model {model!r} is not a block-FP8 checkpoint "
            "(quant_method fp8, fmt e4m3 or unset, weight_block_size [128, 128])"
        )
    refusal = CheckpointLayout.from_model(model).export_refusal()
    if refusal is not None:
        return f"the rollout model {model!r}: {refusal}"
    return None


def export_like_checkpoint(
    named_tensors: Iterable[tuple[str, torch.Tensor]],
    layout: CheckpointLayout,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield the trainer's tensors as the checkpoint stores them.

    Fails before yielding anything on a layout `CheckpointLayout.export_refusal`
    names a reason for; then on a tensor the checkpoint does not have (or one
    under ``mtp.``), a shape that differs from the checkpoint's, a tensor sent
    twice (a ``.scale`` counts as sent with its ``.weight``), a computed scale
    whose shape differs from the checkpoint's, and -- once the input is
    exhausted -- on any checkpoint tensor outside ``mtp.`` that was never sent,
    because ATOM's checkpoint-format sync refuses to finish without the tensors
    its load read.
    """
    refusal = layout.export_refusal()
    if refusal is not None:
        raise ValueError(refusal)
    expected = layout.sent_names()
    sent: set[str] = set()
    for name, tensor in named_tensors:
        if name not in expected:
            raise KeyError(
                f"trainer tensor {name!r} is not one a sync to the rollout's FP8 "
                "checkpoint sends (absent from the checkpoint, or under mtp.)"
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
        if scale_name in sent:
            raise RuntimeError(
                f"trainer sent {scale_name!r} twice: itself, and as the scale of {name!r}"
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
