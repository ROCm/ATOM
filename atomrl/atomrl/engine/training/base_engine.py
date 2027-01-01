# SPDX-License-Identifier: Apache-2.0
# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# Modified by Advanced Micro Devices, Inc.
# Source: https://github.com/verl-project/verl/blob/8357f1e0a7ce4c06dc970c2c637d49b33815f5cc/verl/workers/engine/base.py

#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# This file contains code adapted from the verl project
# (https://github.com/verl-project/verl).
# Original: verl/workers/engine/base.py

"""Abstract base classes and registry for training engines."""

from __future__ import annotations

import logging
import typing
from abc import abstractmethod
from collections.abc import Callable, Generator
from contextlib import AbstractContextManager, nullcontext
from typing import Any

import torch

logger = logging.getLogger(__name__)


def _sent_itemsize(dtype: torch.dtype, keep_fp32: bool) -> int:
    """Bytes per element of a tensor as a weight sync sends it: FP32 as BF16
    unless kept."""
    if dtype == torch.float32 and not keep_fp32:
        return torch.bfloat16.itemsize
    return dtype.itemsize


class BaseEngine:
    """Abstract base class defining the interface for model training engines.

    Engine implementations must subclass BaseEngine and provide concrete
    behaviour for all methods.
    """

    def initialize(self) -> None:
        """Instantiate or load the model, optimizer, and learning-rate scheduler."""
        raise NotImplementedError

    @property
    @abstractmethod
    def is_param_offload_enabled(self) -> bool:
        raise NotImplementedError

    @property
    @abstractmethod
    def is_optimizer_offload_enabled(self) -> bool:
        raise NotImplementedError

    def train_mode(self, **kwargs) -> AbstractContextManager:
        """Context manager that switches the engine into training mode."""
        raise NotImplementedError

    def eval_mode(self, **kwargs) -> AbstractContextManager:
        """Context manager that switches the engine into evaluation mode."""
        raise NotImplementedError

    def optimizer_zero_grad(self) -> None:
        raise NotImplementedError

    def optimizer_step(self) -> float:
        """Perform an optimisation step. Returns grad_norm."""
        raise NotImplementedError

    def optimizer_grad_norm(self) -> torch.Tensor:
        """Clip and return the policy gradient norm without stepping."""
        raise NotImplementedError

    def optimizer_apply_step(self) -> None:
        """Apply a policy update after gradients have already been clipped."""
        raise NotImplementedError

    def lr_scheduler_step(self) -> float:
        """Advance the LR scheduler. Returns current learning rate."""
        raise NotImplementedError

    def forward_backward_batch(
        self,
        data: dict[str, Any],
        loss_function: Callable,
        forward_only: bool = False,
    ) -> Any:
        raise NotImplementedError

    def train_batch(self, data: dict[str, Any], loss_function: Callable) -> Any:
        draft_trainer = getattr(self, "draft_trainer", None)
        if draft_trainer is None:
            self.optimizer_zero_grad()
            outputs = self.forward_backward_batch(
                data, loss_function, forward_only=False
            )
            grad_norm = self.optimizer_step()
            # Legacy policy-only training advances its scheduler even when the
            # optimizer skips a non-finite update. Reset a stale co-training
            # rejection if the draft trainer was detached.
            self.last_optimizer_step_applied = True
            if self.is_mp_src_rank_with_outputs():
                assert "grad_norm" not in outputs.get("metrics", {})
                outputs.setdefault("metrics", {})["grad_norm"] = grad_norm
            return outputs

        # The draft never gates the policy. Speculative decoding is lossless, so
        # a stale draft costs only acceptance; a skipped policy update costs RL
        # progress. Only a non-finite POLICY gradient skips the policy (and then
        # the draft too, so one bad batch updates neither); a bad or empty DRAFT
        # gradient skips just the draft, and the policy is published with the
        # previous draft at the new version.
        self.optimizer_zero_grad()
        policy_applied = False
        try:
            draft_trainer.begin_train_batch()
            outputs = self.forward_backward_batch(
                data, loss_function, forward_only=False
            )
            policy_grad_norm = torch.as_tensor(self.optimizer_grad_norm())
            draft_grad_norm = torch.as_tensor(draft_trainer.compute_grad_norm())
            policy_ok = bool(torch.isfinite(policy_grad_norm))
            # Exactly 0 means no valid anchor in the whole global batch.
            draft_ok = (
                policy_ok
                and bool(torch.isfinite(draft_grad_norm))
                and bool(draft_grad_norm > 0)
            )
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                decision = torch.tensor(
                    [int(policy_ok), int(draft_ok)],
                    device=policy_grad_norm.device,
                    dtype=torch.int32,
                )
                torch.distributed.all_reduce(
                    decision, op=torch.distributed.ReduceOp.MIN
                )
                policy_ok, draft_ok = bool(decision[0]), bool(decision[1])
                draft_ok = draft_ok and policy_ok
            policy_applied = policy_ok
            if policy_ok:
                # Policy first: its failure leaves the draft untouched, so a
                # failed step never leaves a half-applied pair.
                self.optimizer_apply_step()
                if draft_ok:
                    try:
                        draft_trainer.apply_optimizer_step()
                    except BaseException as exc:
                        raise RuntimeError(
                            "Draft optimizer failed after the policy optimizer "
                            "updated; the worker is in fail-stop state and must "
                            "restart worker from the last checkpoint."
                        ) from exc
                    draft_trainer.step_scheduler()
                else:
                    draft_trainer.zero_grad()
                    logger.warning(
                        "Draft optimizer step skipped on every rank (this rank: "
                        "draft grad norm=%s; non-finite, or exactly 0 for example "
                        "with no valid anchors in the global batch). The policy "
                        "step was applied and is published with the previous draft.",
                        float(draft_grad_norm),
                    )
                # One joint version per applied policy step, whether or not the
                # draft moved with it.
                draft_trainer.record_joint_step(draft_applied=draft_ok)
            else:
                self.optimizer_zero_grad()
                draft_trainer.zero_grad()
                logger.warning(
                    "Policy and draft optimizer steps skipped on every rank "
                    "(this rank: policy grad norm=%s, draft grad norm=%s): the "
                    "policy gradient is non-finite.",
                    float(policy_grad_norm),
                    float(draft_grad_norm),
                )
            self.last_optimizer_step_applied = policy_applied
            if self.is_mp_src_rank_with_outputs():
                metrics = outputs.setdefault("metrics", {})
                assert "grad_norm" not in metrics
                metrics["grad_norm"] = float(policy_grad_norm)
                metrics["draft/grad_norm"] = float(draft_grad_norm)
                metrics["optimizer_step_applied"] = float(policy_applied)
                metrics["draft/optimizer_step_applied"] = float(draft_ok)
            return outputs
        except BaseException:
            self.optimizer_zero_grad()
            draft_trainer.zero_grad()
            self.last_optimizer_step_applied = False
            raise
        finally:
            draft_trainer.finish_train_batch(step_applied=policy_applied)

    def infer_batch(
        self,
        data: dict[str, Any],
        loss_function: Callable | None = None,
    ) -> Any:
        with torch.no_grad():
            outputs = self.forward_backward_batch(
                data, loss_function, forward_only=True
            )
        return outputs

    def get_per_tensor_param(
        self,
        **kwargs,
    ) -> tuple[Generator[tuple[str, torch.Tensor], None, None], dict | None]:
        """Yield ``(name, tensor)`` pairs and an optional peft config dict.

        Pipeline exporters can use sink_rank or consumer_ranks to avoid
        forwarding stages to ranks that will only drain the iterator.
        Other engines ignore these hints."""
        raise NotImplementedError

    _export_sizes: tuple[int, int] | None = None

    def release_runtime_caches(self) -> None:
        """Drop optional engine caches before the actor releases device memory."""

    def offload_exported_params(self) -> None:
        """Give back what ``get_per_tensor_param`` loaded onto the GPU to export.

        The actor calls it after each consumer of the export (the IPC, RDMA and
        safetensors senders, ``get_state_dict``) is done with the tensors, not
        when the stream ends: an engine's tensors may be views of its own
        buffers that a sender still reads after the last one is yielded. The
        default does nothing, for engines whose export leaves nothing loaded.
        """

    def params_on_gpu(self) -> AbstractContextManager[None]:
        """The parameters usable through ``module`` inside the ``with`` block,
        for code that reads or writes them outside ``train_mode`` and
        ``eval_mode`` (the actor's rank-local checkpoint save and load). The
        default does nothing, for engines whose parameters stay usable where
        they are kept; ``MegatronEngine`` reloads them with ``param_offload``,
        since offloaded they are views of freed DDP storage."""
        return nullcontext()

    def largest_export_tensor_bytes(self, keep_fp32: bool = False) -> int:
        """Bytes of the largest tensor ``get_per_tensor_param`` hands out, FP32
        counted as the BF16 it is sent as unless ``keep_fp32``: the floor of a
        sync bucket that has to hold any one tensor, known without draining the
        export."""
        raise NotImplementedError

    def _recorded_export_tensor_bytes(self, keep_fp32: bool) -> int:
        """``largest_export_tensor_bytes`` from the sizes ``_record_export_sizes``
        kept, for engines whose export is a one-shot stream gathered by
        collectives (the Megatron ones): its sizes cannot be read off it."""
        if self._export_sizes is None:
            raise RuntimeError(
                f"{type(self).__name__} was not loaded from an HF checkpoint, which "
                "is where it learns the size of the largest tensor it exports"
            )
        fp32_numel, other_bytes = self._export_sizes
        return max(fp32_numel * _sent_itemsize(torch.float32, keep_fp32), other_bytes)

    def _record_export_sizes(self, hf_state: dict[str, torch.Tensor]) -> None:
        """What ``largest_export_tensor_bytes`` answers, from the HF checkpoint
        being loaded: the export sends those tensors under those names."""
        tensors = hf_state.values()
        self._export_sizes = (
            max((t.numel() for t in tensors if t.dtype == torch.float32), default=0),
            max(
                (
                    t.numel() * t.element_size()
                    for t in tensors
                    if t.dtype != torch.float32
                ),
                default=0,
            ),
        )

    def get_data_parallel_size(self) -> int:
        raise NotImplementedError

    def get_data_parallel_rank(self) -> int:
        raise NotImplementedError

    def get_data_parallel_group(self):
        raise NotImplementedError

    def to(
        self,
        device: str,
        model: bool = True,
        optimizer: bool = True,
        grad: bool = True,
    ) -> None:
        if grad:
            assert model, "Gradient buffers must be moved along with model parameters"

    def save_checkpoint(
        self,
        local_path: str,
        global_step: int = 0,
        max_ckpt_to_keep: int | None = None,
        **kwargs: Any,
    ) -> None:
        raise NotImplementedError

    def load_checkpoint(self, local_path: str, **kwargs: Any) -> None:
        raise NotImplementedError

    def is_mp_src_rank_with_outputs(self) -> bool:
        """Whether the current rank is the model-parallel source that holds outputs."""
        raise NotImplementedError

    def disable_adapter(self) -> AbstractContextManager:
        """Temporarily disable LoRA adapters."""
        return nullcontext()


class BaseEngineCtx:
    """Context manager that handles device offload/reload around mode switches.

    Adapted from verl's ``BaseEngineCtx``.
    """

    def __init__(self, engine: BaseEngine, mode: str, **kwargs: Any) -> None:
        self.engine = engine
        self.mode = mode
        assert self.mode in ("train", "eval")
        self.disable_auto_offload = kwargs.pop("disable_auto_offload", False)

    def _get_device_name(self) -> str:
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"

    def _context_switch(self, device: str) -> None:
        if self.disable_auto_offload:
            return
        if device != "cpu" and (
            not self.engine.is_param_offload_enabled
            and not self.engine.is_optimizer_offload_enabled
        ):
            return
        if self.mode == "eval":
            self.engine.to(
                device=device,
                model=self.engine.is_param_offload_enabled,
                optimizer=False,
                grad=False,
            )
        elif self.mode == "train":
            self.engine.to(
                device=device,
                model=self.engine.is_param_offload_enabled,
                optimizer=self.engine.is_optimizer_offload_enabled,
                grad=self.engine.is_param_offload_enabled,
            )

    def __enter__(self):
        self._context_switch(self._get_device_name())
        self.engine.mode = self.mode

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._context_switch("cpu")
        self.engine.mode = None


class EngineRegistry:
    """Registry for mapping ``(model_type, backend)`` to concrete engine classes."""

    _engines: typing.ClassVar[dict[str, dict[str, dict[str, type]]]] = {}

    @classmethod
    def register(
        cls,
        model_type: str,
        backend: list[str] | str,
        device: list[str] | str = "cuda",
    ):
        def decorator(engine_class: type) -> type:
            assert issubclass(engine_class, BaseEngine)
            if model_type not in cls._engines:
                cls._engines[model_type] = {}

            backends = backend if isinstance(backend, list) else [backend]
            devices = device if isinstance(device, list) else [device]
            for b in backends:
                if b not in cls._engines[model_type]:
                    cls._engines[model_type][b] = {}
                for d in devices:
                    cls._engines[model_type][b][d] = engine_class

            return engine_class

        return decorator

    @classmethod
    def get_engine_cls(cls, model_type: str, backend: str) -> type:
        assert model_type in cls._engines, f"Unknown model_type: {model_type}"
        assert backend in cls._engines[model_type], f"Unknown backend: {backend}"
        device = "cuda" if torch.cuda.is_available() else "cpu"
        assert (
            device in cls._engines[model_type][backend]
        ), f"No engine for device={device}, model_type={model_type}, backend={backend}"
        return cls._engines[model_type][backend][device]

    @classmethod
    def new(
        cls, model_type: str, backend: str, *args: Any, **kwargs: Any
    ) -> BaseEngine:
        engine_cls = cls.get_engine_cls(model_type, backend)
        return engine_cls(*args, **kwargs)
