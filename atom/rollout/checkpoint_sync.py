# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Sync the trainer's FP8 weights and scales without requantizing them.

Use the initial load's rewriter, dispatcher and parameter loaders so every
tensor lands in the same TP shard and expert slot.

Layers restore their own layouts in place through these hooks, in order:

- ``checkpoint_sync_refusal() -> str | None``: return a reason to refuse or
  None to accept. Before preparation or writes, `unsupported_layouts` rejects
  layers that post-process weights at load (directly or via a quant method)
  without declaring support.
- ``prepare_checkpoint_sync()``: set up the layer once before the first write.
- ``sync_weight(param_name, tensor, shard_id) -> bool``: return True if the
  layer handled the write. Otherwise the checkpoint loader handles it.
- ``finish_checkpoint_sync()``: once all expected tensors have arrived, rebuild
  derived state for layers whose subtree was written, children before parents.

"""

from collections.abc import Callable, Mapping

import safetensors.torch
import torch
from torch import nn

from atom.model_engine.collective_rpc import WeightReloadRefused
from atom.model_loader.expert_staging import ExpertStagingPool
from atom.model_loader.loading_core import (
    benign_checkpoint_drop,
    make_checkpoint_writer,
)


def _post_processes_at_load(module: nn.Module) -> bool:
    return hasattr(module, "process_weights_after_loading") or hasattr(
        getattr(module, "quant_method", None), "process_weights_after_loading"
    )


def unsupported_layouts(model: nn.Module) -> list[str]:
    """Return a reason per layer that cannot restore its load-time layout."""
    reasons = []
    for name, module in model.named_modules():
        label = name or type(module).__name__
        check = getattr(module, "checkpoint_sync_refusal", None)
        if callable(check):
            reason = check()
            if reason:
                reasons.append(f"{label}: {reason}")
        elif _post_processes_at_load(module):
            reasons.append(
                f"{label}: {type(module).__name__} post-processes its weights "
                f"at load and does not say whether a sync can redo that "
                f"(checkpoint_sync_refusal)"
            )
    return reasons


def layout_refusal(model: nn.Module) -> str | None:
    """Why *model* cannot take a checkpoint-format sync because of a layer
    `unsupported_layouts` names, or None when it names none."""
    reasons = unsupported_layouts(model)
    if not reasons:
        return None
    return (
        f"{len(reasons)} layer(s) cannot restore their load-time layout "
        f"after a checkpoint-format sync, {reasons[0]!r} among them"
    )


class CheckpointFormatSync:
    """One checkpoint-format weight sync, across all of its buckets.

    A model with a layer `unsupported_layouts` names is refused
    (`WeightReloadRefused`) before anything is prepared or written, and so is
    a checkpoint with a tensor whose route names a parameter the model does
    not have: stacked fused-expert tensors among them, as a sync offers them
    to no fused-expert loader and a stacked name is no parameter. Checkpoint
    metadata the load writes nowhere (`benign_checkpoint_drop`) is skipped
    before that check, neither refused nor required. Any other tensor the
    load writes nowhere, naming no parameter for it (an expert bias the layer
    does not have), is accepted and still has to be resent.

    `fence(param)` must let every pending reader on that parameter's device
    finish, not only the readers of that parameter. Each write waits for it,
    and `finish` waits once before the layers rewrite their parameters and
    derived tensors on that device in place.

    Writes are in place and cannot be undone, and `finish` re-derives one
    layer after another. So one object serves one sync: once `finish` has
    found every tensor, or a write in `apply` has raised, it refuses any
    further `apply` or `finish`. A failure leaves the weights partly
    rewritten (a DeepSeek-V4 wo_a scale with no e8m0 form, for example, is
    found only in `finish`): resend every tensor in a new sync before
    serving again. A tensor refused before its write (an unknown name, a
    duplicate, a dtype or shape the checkpoint does not store), and a
    `finish` refused for missing tensors, leave the sync usable.
    """

    def __init__(
        self,
        model: nn.Module,
        hf_config,
        checkpoint: Mapping[str, tuple[str, tuple[int, ...]]],
        *,
        default_weight_loader: Callable,
        fuse_shared_expert: Callable[[str, str], bool],
        fence: Callable[[nn.Parameter], None],
        param_to_module: Mapping[str, tuple[nn.Module, str, nn.Parameter]],
    ):
        refusal = layout_refusal(model)
        if refusal is not None:
            raise WeightReloadRefused(refusal)
        # No fused-expert loader: a stacked fused-expert tensor's route names
        # its stacked name, which is no parameter, so it is refused below.
        rewriter, self._dispatcher = make_checkpoint_writer(
            model,
            hf_config,
            submit=self._write,
            # Without batching the pool is only told what it does not own.
            staging_pool=ExpertStagingPool(lambda _name: None),
            batching_enabled=False,
            default_weight_loader=default_weight_loader,
            fuse_shared_expert=fuse_shared_expert,
        )
        self._targets: dict[str, str] = {}
        unwritable = []
        for name in checkpoint:
            target = rewriter.rewrite(name)
            if target is None:
                continue
            route = self._dispatcher.route(target)
            # Metadata is optional only if the load writes it nowhere: asked of
            # the dispatcher that does the writing, not decided again here.
            if benign_checkpoint_drop(name, target) and not route.writes:
                continue
            if route.dropped:
                unwritable.append(name)
            self._targets[name] = target
        if unwritable:
            raise WeightReloadRefused(
                f"{len(unwritable)} checkpoint tensor(s) route to a parameter "
                f"this model does not have, {unwritable[0]!r} among them, so a "
                f"sync cannot write them (experts stacked into one tensor do "
                f"too: a sync offers them to no fused-expert loader)"
            )
        self._model = model
        self._fence = fence
        for module in model.modules():
            prepare = getattr(module, "prepare_checkpoint_sync", None)
            if callable(prepare):
                prepare()
        self._owners = param_to_module
        self._checkpoint = checkpoint
        self._received: set[str] = set()
        self._written: dict[int, nn.Parameter] = {}
        # Why this object takes no more calls, once it does not.
        self._spent: str | None = None

    def _refuse_if_spent(self) -> None:
        if self._spent is not None:
            raise RuntimeError(
                f"This checkpoint-format sync {self._spent}; resend every "
                f"tensor in a new one."
            )

    def _write(self, loader: Callable, param: nn.Parameter, *args) -> None:
        self._fence(param)
        loader(param, *args)
        self._written[id(param)] = param

    def apply(self, name: str, tensor: torch.Tensor) -> None:
        """Write the checkpoint tensor *name* where the load wrote it."""
        self._refuse_if_spent()
        stored = self._checkpoint.get(name)
        if stored is None:
            raise KeyError(
                f"{name!r} is not a tensor of the checkpoint this model was "
                f"loaded from; a checkpoint-format sync sends the checkpoint's "
                f"own names."
            )
        if name in self._received:
            raise ValueError(f"{name!r} arrived twice in one weight sync")
        # A loader's copy would cast a mismatched dtype, not quantize it. None
        # for a safetensors dtype torch has no name for here.
        stored_dtype, stored_shape = stored
        dtype = safetensors.torch._TYPES.get(stored_dtype)
        if tuple(tensor.shape) != stored_shape or (
            dtype is not None and tensor.dtype != dtype
        ):
            raise ValueError(
                f"{name!r} arrived as {tensor.dtype} {tuple(tensor.shape)}; "
                f"the checkpoint stores {stored_dtype} {stored_shape}"
            )
        try:
            self._write_tensor(name, tensor)
        except BaseException:
            self._spent = f"failed while writing {name!r}"
            raise
        self._received.add(name)

    def _write_tensor(self, name: str, tensor: torch.Tensor) -> None:
        target = self._targets.get(name)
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

    def finish(self) -> int:
        """Re-derive what the load derived from the written weights.

        Refuses a sync that did not resend every tensor the load read: a layer
        missing one would be re-derived from half-old weights. Returns how many
        layers ran `finish_checkpoint_sync`.
        """
        self._refuse_if_spent()
        missing = sorted(self._targets.keys() - self._received)
        if missing:
            shown = ", ".join(missing[:8])
            more = f" and {len(missing) - 8} more" if len(missing) > 8 else ""
            raise RuntimeError(
                f"The weight sync ended without {len(missing)} checkpoint "
                f"tensor(s) the load read: {shown}{more}. Every one has to be "
                f"resent for the layers to be re-derived from new weights only."
            )
        self._spent = "has already run finish()"
        written = self._written
        if written:
            # One wait covers every hook: the fence releases the whole device.
            self._fence(next(iter(written.values())))
        num_finished = 0
        for _, module in reversed(list(self._model.named_modules())):
            finish = getattr(module, "finish_checkpoint_sync", None)
            if callable(finish) and any(id(p) in written for p in module.parameters()):
                finish()
                num_finished += 1
        return num_finished
