# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The routed experts every MoE layer chose for each row of a forward, for an
RL trainer that replays the rollout's routing (`Config.enable_return_routed_experts`).

One device buffer `[rows, layers, top_k]` int16 per runner, written at each
layer's routing (`FusedMoE._route`) before any gather or placement, so its
ids are the global logical ones and its rows the rank's own. Graph-safe: a
captured forward writes the same rows of the same buffer.
"""

import torch

_recorder: "RoutedExpertsRecorder | None" = None


class RoutedExpertsRecorder:
    def __init__(self, num_layers: int, top_k: int, max_rows: int, device):
        self.top_k = top_k
        self.rows = torch.full(
            (max_rows, num_layers, top_k), -1, dtype=torch.int16, device=device
        )

    def record(self, layer_id: int, topk_ids: torch.Tensor) -> None:
        # Draft layers sit past the model's own and are not replayed.
        if not 0 <= layer_id < self.rows.shape[1]:
            return
        rows = topk_ids.shape[0]
        if rows > self.rows.shape[0]:
            raise RuntimeError(
                f"routed experts: a forward routed {rows} rows, past the "
                f"{self.rows.shape[0]} the recorder holds"
            )
        self.rows[:rows, layer_id].copy_(topk_ids[:, : self.top_k])


def set_routed_experts_recorder(recorder: RoutedExpertsRecorder | None) -> None:
    global _recorder
    _recorder = recorder


def routed_experts_recorder() -> RoutedExpertsRecorder | None:
    return _recorder


def record_routed_experts(layer: torch.nn.Module, topk_ids: torch.Tensor) -> None:
    if _recorder is not None:
        _recorder.record(getattr(layer, "layer_id", -1), topk_ids)
