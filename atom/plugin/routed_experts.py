# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Routed-expert replay under a host framework: ATOM routes, the host collects.

A host turns capture on by its own flag and owns the buffer, the prefix cache's
rows, the copy to the CPU and the request output. ATOM's MoE replaces the layer
the host would read the routes from, so all it adds is that hand-over: each
target FusedMoE gives its logical expert ids to the host's collector.

- vLLM binds a callback to every module of the target model that has a
  ``layer_id`` and a ``capture_fn``: `RoutedExpertsSource`, one per FusedMoE.
- SGLang keeps one collector per process, made after the target model loaded:
  `install_sglang_routed_experts` binds the FusedMoE modules to it there.

ATOM's own capture (`atom/model_engine/routed_experts.py`) is not used: it lives
in the ModelRunner, which a host does not run.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

import torch

from atom.model_ops.fused_moe.routed_experts_capturer import (
    bind_host_capture,
    fused_moe_modules,
)
from atom.models.utils import extract_layer_index


def host_flag_enabled(framework: str, config: Any) -> bool:
    """Whether the host was asked to return routed experts.

    ``config`` is the ``VllmConfig`` or SGLang's ``ServerArgs``. vLLM keeps the
    flag in ``aux_output_config``; releases before it had one kept it on the
    model config.
    """
    holders = (
        (getattr(config, "aux_output_config", None), config.model_config)
        if framework == "vllm"
        else (config,)
    )
    return any(
        getattr(holder, "enable_return_routed_experts", False) is True
        for holder in holders
    )


def target_moe_layers(model: Any, top_k: int) -> list[tuple[Any, int]]:
    """``model``'s FusedMoE modules and their decoder layers.

    Raises for a model whose routes the host's buffer, ``[tokens, decoder
    layers, top_k]``, cannot hold.
    """
    layers = [(m, extract_layer_index(m.prefix)) for m in fused_moe_modules(model)]
    if not layers:
        raise ValueError(
            "enable_return_routed_experts requires at least one FusedMoE module; "
            f"{type(model).__name__} has none"
        )
    layer_ids = [layer_id for _, layer_id in layers]
    if len(set(layer_ids)) != len(layer_ids):
        raise ValueError(
            "enable_return_routed_experts: FusedMoE modules share a decoder layer "
            f"id in {sorted(layer_ids)}; their routes would overwrite each other"
        )
    for moe, _ in layers:
        if int(moe.top_k) != int(top_k):
            raise ValueError(
                f"enable_return_routed_experts: FusedMoE {moe.prefix!r} routes to "
                f"{moe.top_k} experts per token, the host's buffer holds {top_k}"
            )
    return layers


class RoutedExpertsSource(torch.nn.Module):
    """One FusedMoE as vLLM's ``RoutedExpertsCaptureSource``.

    Setting ``capture_fn``, which vLLM does with the KV cache, binds the layer.
    """

    def __init__(self, moe: Any, layer_id: int) -> None:
        super().__init__()
        # Not a submodule: the model holds the layer already.
        self.__dict__["_moe"] = moe
        self.layer_id = layer_id
        self._capture_fn: Callable[[torch.Tensor], None] | None = None

    @property
    def capture_fn(self) -> Callable[[torch.Tensor], None] | None:
        return self._capture_fn

    @capture_fn.setter
    def capture_fn(self, capture_fn: Callable[[torch.Tensor], None] | None) -> None:
        self._capture_fn = capture_fn
        bind_host_capture(self._moe, capture_fn)


def vllm_capture_sources(model: Any, top_k: int) -> torch.nn.ModuleList:
    """The modules vLLM's ``bind_routed_experts_capturer`` finds, for the wrapper
    of a target model to hold."""
    return torch.nn.ModuleList(
        RoutedExpertsSource(moe, layer_id)
        for moe, layer_id in target_moe_layers(model, top_k)
    )


def bind_sglang_capturer(model: Any, capturer: Any) -> None:
    """Have ``model``'s FusedMoE modules write SGLang's ``capturer``."""
    from sglang.srt.state_capturer.base import BaseTopkCapturer

    for moe, layer_id in target_moe_layers(model, capturer.topk_size):
        bind_host_capture(moe, functools.partial(capturer.capture, layer_id))
    # Under DP attention SGLang's own MoE routes every rank's rows, and its
    # capturer reads this rank's at their offset. ATOM routes the rank's own
    # rows only, which start at 0: the base class's slice.
    capturer._get_local_slice = functools.partial(
        BaseTopkCapturer._get_local_slice, capturer
    )


def install_sglang_routed_experts() -> None:
    """Bind ATOM's MoE to SGLang's capturer where SGLang makes it.

    ``ModelRunner.init_routed_experts_capturer`` runs once the target model is
    loaded and before any graph is captured; a draft worker makes no capturer.
    """
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer

    original = getattr(ModelRunner, "init_routed_experts_capturer", None)
    if original is None:
        raise RuntimeError(
            "enable_return_routed_experts: this SGLang's ModelRunner has no "
            "init_routed_experts_capturer, where ATOM's MoE layers are bound"
        )
    if getattr(original, "binds_atom_moe", False):
        return

    @functools.wraps(original)
    def init_and_bind(self):
        original(self)
        if self.is_draft_worker:
            return
        capturer = get_global_experts_capturer()
        if capturer is not None and fused_moe_modules(self.model):
            bind_sglang_capturer(self.model, capturer)

    init_and_bind.binds_atom_moe = True
    ModelRunner.init_routed_experts_capturer = init_and_bind
