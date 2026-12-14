# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Return, with each finished request, the experts every MoE layer routed it to.

An RL trainer replays these routes (rollout routing replay) so the forward it
trains on picks the experts the rollout sampled with. The rows take the path
in `token_rows.py`; here are their shape, what writes them, and what refuses
them.
"""

from dataclasses import dataclass

import numpy as np
import torch

from atom.model_engine.token_rows import TokenRowsCapture, token_rows_refusal


@dataclass(frozen=True)
class RoutedExpertsShape:
    """Per token, `num_layers` x `top_k` expert ids."""

    num_layers: int
    top_k: int
    num_experts: int

    @classmethod
    def from_hf_config(cls, hf_config) -> "RoutedExpertsShape":
        num_experts = getattr(hf_config, "n_routed_experts", None) or getattr(
            hf_config, "num_experts", None
        )
        if not num_experts:
            raise ValueError("enable_return_routed_experts needs a MoE model")
        return cls(
            num_layers=int(hf_config.num_hidden_layers),
            top_k=int(hf_config.num_experts_per_tok),
            num_experts=int(num_experts),
        )

    @property
    def numpy_dtype(self) -> np.dtype:
        return np.dtype(np.uint8 if self.num_experts <= 256 else np.int16)

    @property
    def torch_dtype(self) -> torch.dtype:
        return torch.uint8 if self.num_experts <= 256 else torch.int16


def routed_experts_refusal(config) -> str | None:
    """The feature in `config` that keeps routes from being returned, or None:
    what refuses any forward's rows, and ids that are not the logical experts
    (EPLB); EP has not been checked."""
    refusal = token_rows_refusal(config)
    if refusal is not None:
        return refusal
    if config.enable_expert_parallel:
        return "expert parallelism"
    if (
        config.eplb_enable
        or config.fake_eplb
        or config.eplb_config.num_redundant_experts > 0
    ):
        return "expert load balancing"
    return None


class RoutedExpertsCapture(TokenRowsCapture):
    """The GPU rows a forward's MoE layers write their top-k ids into."""

    def __init__(self, shape: RoutedExpertsShape, max_rows: int, device):
        super().__init__(shape, max_rows, device)
        # Filled on the host, so only by forwards that run eagerly or are
        # being captured: enough to check at startup that every layer writes.
        self.layers_seen: set[int] = set()

    def record(self, layer_id: int, topk_ids: torch.Tensor) -> None:
        if not 0 <= layer_id < self.shape.num_layers:
            # An MTP layer, numbered past the target's.
            return
        # A fused shared expert rides in a column after the routed ones.
        self.layer_rows(topk_ids.shape[0], layer_id).copy_(
            topk_ids[:, : self.shape.top_k]
        )
        self.layers_seen.add(layer_id)


_capture: RoutedExpertsCapture | None = None


def set_routed_experts_capture(capture: RoutedExpertsCapture | None) -> None:
    global _capture
    _capture = capture


def capture_routed_experts(layer: torch.nn.Module, topk_ids: torch.Tensor) -> None:
    """Called by every MoE layer with the experts it routed the rows to.

    Takes the layer, not its id: without a capture, a MoE pass reads nothing
    more than it did before routes could be returned."""
    if _capture is not None:
        _capture.record(layer.layer_id, topk_ids)
