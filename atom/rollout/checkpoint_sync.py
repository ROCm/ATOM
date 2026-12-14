# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A weight sync in the checkpoint's own format.

The trainer sends what the checkpoint stores -- its tensor names and dtypes,
FP8 weights next to their block scales -- and each tensor is written the way
the initial load wrote it: the load's own name rewriter and dispatcher
(`make_checkpoint_writer`) put it into the parameter, TP shard and expert slot
it went to, through that parameter's loader. Nothing is requantized, so the
rollout serves exactly the FP8 values and scales the trainer computed.

What the load's post-processing derived from those weights -- aiter's
preshuffled layouts, caches built from a weight, packed forms -- is re-derived
in place by the layer that owns it, through optional methods:

- ``weight_sync_unsupported() -> str | None``: why this layer's load-time state
  cannot be restored this way, or None. Asked before anything is written. A
  layer that post-processes its weights at load and does not answer is
  refused, since nothing then says its state can be restored.
- ``prepare_weight_sync()``: before the first write of a sync.
- ``finish_weight_sync()``: after the last write, if a parameter in the layer's
  subtree was written. Children run before their parents.

A parameter whose stored form differs from the checkpoint's is written by its
module through ``sync_weight(param_name, tensor, shard_id) -> bool``, the hook
the other updates already honour.

Kept free of AITER, like `loading_core`: the host-specific callables are passed
in.
"""

import glob
import logging
import os
from collections.abc import Callable, Mapping
from typing import NamedTuple

import torch
from torch import nn
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME

from atom.model_loader.expert_staging import ExpertStagingPool
from atom.model_loader.loading_core import make_checkpoint_writer
from atom.model_loader.weight_iterator import _read_header
from atom.model_loader.weight_utils import filter_duplicate_safetensors_files

logger = logging.getLogger("atom")

_SAFETENSORS_DTYPES = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
}
if hasattr(torch, "float8_e8m0fnu"):
    _SAFETENSORS_DTYPES["F8_E8M0"] = torch.float8_e8m0fnu


class CheckpointTensor(NamedTuple):
    # None for a safetensors dtype torch has no name for here.
    dtype: torch.dtype | None
    shape: tuple[int, ...]


def _safetensors_header(path: str) -> dict:
    parsed = _read_header(path)
    if parsed is None:
        raise ValueError(f"{path!r} has no readable safetensors header")
    return parsed[0]


def checkpoint_tensors(model_path: str) -> dict[str, CheckpointTensor]:
    """The dtype and shape of every tensor the checkpoint at *model_path*
    stores, read from the headers of the shards the load reads."""
    paths = filter_duplicate_safetensors_files(
        glob.glob(os.path.join(model_path, "*.safetensors")),
        model_path,
        SAFE_WEIGHTS_INDEX_NAME,
    )
    tensors = {
        name: CheckpointTensor(
            _SAFETENSORS_DTYPES.get(entry["dtype"]), tuple(entry["shape"])
        )
        for path in sorted(paths)
        for name, entry in _safetensors_header(path).items()
    }
    if not tensors:
        raise FileNotFoundError(
            f"No safetensors checkpoint at {model_path!r}: a checkpoint-format "
            f"weight sync checks every tensor the load read against it."
        )
    return tensors


def _post_processes_at_load(module: nn.Module) -> bool:
    return hasattr(module, "process_weights_after_loading") or hasattr(
        getattr(module, "quant_method", None), "process_weights_after_loading"
    )


def unsupported_layouts(model: nn.Module) -> list[str]:
    """Why a checkpoint-format sync cannot restore *model*'s load-time state.

    Empty when it can. One entry per layer that says it cannot, or that
    post-processes its weights at load without saying whether it can.
    """
    reasons = []
    for name, module in model.named_modules():
        label = name or type(module).__name__
        check = getattr(module, "weight_sync_unsupported", None)
        if callable(check):
            reason = check()
            if reason:
                reasons.append(f"{label}: {reason}")
        elif _post_processes_at_load(module):
            reasons.append(
                f"{label}: {type(module).__name__} post-processes its weights "
                f"at load and does not say whether a sync can redo that "
                f"(weight_sync_unsupported)"
            )
    return reasons


class CheckpointFormatSync:
    """One checkpoint-format weight sync, across all of its buckets.

    *fence(param)* returns once nothing still reads *param*; every write waits
    on it first, like the updater's own writes. *param_to_module* maps each
    parameter's full name to ``(module, param_name, param)``.
    """

    def __init__(
        self,
        model: nn.Module,
        hf_config,
        checkpoint: Mapping[str, CheckpointTensor],
        *,
        default_weight_loader: Callable,
        fuse_shared_expert: Callable[[str, str], bool],
        fence: Callable[[nn.Parameter], None],
        param_to_module: Mapping[str, tuple[nn.Module, str, nn.Parameter]],
    ):
        reasons = unsupported_layouts(model)
        if reasons:
            raise NotImplementedError(
                "A checkpoint-format weight sync cannot restore this model's "
                "load-time layout:\n  " + "\n  ".join(reasons)
            )
        self._model = model
        self._fence = fence
        for module in model.modules():
            prepare = getattr(module, "prepare_weight_sync", None)
            if callable(prepare):
                prepare()

        self._rewriter, self._dispatcher = make_checkpoint_writer(
            model,
            hf_config,
            submit=self._write,
            # Without batching the pool is only told what it does not own.
            staging_pool=ExpertStagingPool(lambda _name: None),
            batching_enabled=False,
            default_weight_loader=default_weight_loader,
            fuse_shared_expert=fuse_shared_expert,
            # As `ModelRunner._build_and_load_model` passes it to the load.
            load_fused_expert_weights_fn=getattr(
                model, "load_fused_expert_weights", None
            ),
        )
        self._owners = param_to_module
        self._checkpoint = checkpoint
        self._expected = {
            name for name in checkpoint if self._rewriter.rewrite(name) is not None
        }
        self._received: set[str] = set()
        self._written: dict[int, nn.Parameter] = {}

    def _write(self, loader: Callable, param: nn.Parameter, *args) -> None:
        self._fence(param)
        loader(param, *args)
        self._written[id(param)] = param

    def apply(self, name: str, tensor: torch.Tensor) -> None:
        """Write the checkpoint tensor *name* where the load wrote it."""
        stored = self._checkpoint.get(name)
        if stored is None:
            raise KeyError(
                f"{name!r} is not a tensor of the checkpoint this model was "
                f"loaded from; a checkpoint-format sync sends the checkpoint's "
                f"own names."
            )
        if name in self._received:
            raise ValueError(f"{name!r} arrived twice in one weight sync")
        # A loader's copy would cast a mismatched dtype, not quantize it.
        if tuple(tensor.shape) != stored.shape or (
            stored.dtype is not None and tensor.dtype != stored.dtype
        ):
            raise ValueError(
                f"{name!r} arrived as {tensor.dtype} {tuple(tensor.shape)}; "
                f"the checkpoint stores {stored.dtype} {stored.shape}"
            )
        self._received.add(name)
        target = self._rewriter.rewrite(name)
        if target is None:
            return
        owner = self._owners.get(target)
        if owner is not None:
            module, param_name, param = owner
            sync = getattr(module, "sync_weight", None)
            if callable(sync):
                self._fence(param)
                if sync(param_name, tensor, None):
                    self._written[id(param)] = param
                    return
        self._dispatcher.dispatch(name, target, tensor)
        if self._dispatcher.dropped_ckpt_keys:
            ckpt_name, param_name = self._dispatcher.dropped_ckpt_keys[0]
            raise KeyError(
                f"{ckpt_name!r} maps to {param_name!r}, which this model has no "
                f"parameter for"
            )

    def finish(self) -> int:
        """Re-derive what the load derived from the written weights.

        Refuses a sync that did not resend every tensor the load read: a layer
        missing one would be re-derived from half-old weights. Returns how many
        layers re-derived something.
        """
        missing = sorted(self._expected - self._received)
        if missing:
            shown = ", ".join(missing[:8])
            more = f" and {len(missing) - 8} more" if len(missing) > 8 else ""
            raise RuntimeError(
                f"The weight sync ended without {len(missing)} checkpoint "
                f"tensor(s) the load read: {shown}{more}. Every one has to be "
                f"resent for the layers to be re-derived from new weights only."
            )
        written = self._written
        if written:
            self._fence(next(iter(written.values())))
        finished = 0
        for _, module in reversed(list(self._model.named_modules())):
            finish = getattr(module, "finish_weight_sync", None)
            if callable(finish) and any(id(p) in written for p in module.parameters()):
                finish()
                finished += 1
        return finished
