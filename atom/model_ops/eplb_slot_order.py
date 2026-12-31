# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The order of the slots within each GPU (`EPLBConfig.slot_order`), on top
of the `naive` and `biased` placement policies.

A placement policy decides which experts a GPU holds and how many replicas
each has; within a GPU the slots' order is free. AITER's MegaMoEV2
large-input kernel reads it: a rank sends a destination's rows by their lowest
expert there, GEMM1 claims the m-tiles in slot order and waits for a claimed
tile's rows. Two things then decide the time:

- a hot expert has many m-tiles, so it should start early: claimed late, its
  tiles end the GEMMs. At decode size, where every row is sent before the
  GEMMs start, this one decides;
- a GPU that holds a replica sends that expert's rows to itself, so an expert
  with a replica on most GPUs gets its rows from its own GPU alone. In front,
  GEMM1 waits for that one sender while the other GPUs' rows are already there.

``"remote_first"`` weighs both: the slots by per-replica load, the rows a GPU
sends itself counted as a part, most first. An expert on every GPU so counts
for a half (two GPUs) to a third (many) of its load, so not last either.
Without replicas that is the per-replica load, the order `naive` writes. That a
GPU's slot order is worth choosing for this kernel is from ROCm/ATOM#4770.

Only a MoE method whose kernel reads the order takes it
(`FusedMoEMethodBase.reads_slot_order`); EPLB refuses the key elsewhere.
Whether to set it is the deployment's choice (see docs/eplb_guide.md): an EP8
decode instance, whose rows are all sent before the GEMMs start, keeps
``"none"``.

`SlotOrderPolicy` wraps `naive` or `biased` (`swap` keeps its own order, cold
first). Which GPU holds an expert and its replica counts stay the
policy's; a kept layer keeps its live replica map. A layer whose GPUs keep
the same experts keeps its live order, so a load wiggle never moves an expert
within a GPU.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Any

import torch

from atom.model_ops.eplb_policy import PlacementPlan, PlacementPolicy, PlanContext

logger = logging.getLogger("atom")


def remote_first_order(
    physical_to_logical: list[int],
    logical_load: list[float],
    replica_count: list[int],
    num_local_physical_experts: int,
) -> list[int]:
    """The slots of one layer, each GPU's by per-replica load times
    ``num_gpus / 2`` + the GPUs without a replica (they are the senders of its
    rows; a GPU with a replica keeps its own), most first. Ties: by per-replica
    load, then as in ``physical_to_logical``.

    ``physical_to_logical[slot]`` is the slot's expert, ``logical_load`` and
    ``replica_count`` the experts' load and replica counts. A GPU sends an
    expert's rows to its own replica if it holds one, else spread over all of
    them. Returns ``order``: slot ``order[i]`` goes to slot i."""
    num_gpus = len(physical_to_logical) // num_local_physical_experts
    holders: dict[int, set[int]] = {}  # expert -> the GPUs holding a replica
    for slot, expert in enumerate(physical_to_logical):
        holders.setdefault(expert, set()).add(slot // num_local_physical_experts)

    def key(slot: int) -> tuple[float, float]:
        expert = physical_to_logical[slot]
        replica_load = logical_load[expert] / replica_count[expert]
        senders = num_gpus - len(holders[expert])
        return -replica_load * (num_gpus + 2 * senders), -replica_load

    order: list[int] = []
    for start in range(0, len(physical_to_logical), num_local_physical_experts):
        order += sorted(range(start, start + num_local_physical_experts), key=key)
    return order


def _gpu_sets(
    physical_to_logical: list[int], num_local_physical_experts: int
) -> list[list[int]]:
    """Each GPU's experts, sorted."""
    return [
        sorted(physical_to_logical[g : g + num_local_physical_experts])
        for g in range(0, len(physical_to_logical), num_local_physical_experts)
    ]


class SlotOrderPolicy(PlacementPolicy):
    """``inner`` with its plans' slots in `remote_first_order` (see the module
    docstring)."""

    def __init__(self, inner: PlacementPolicy):
        self.inner = inner
        self.places_all_layers = inner.places_all_layers
        self.gated = inner.gated
        # Layer -> (ordered_row: the row a committed plan of ours gave it,
        # policy_row: the policy's own row it is a permutation of). A live row
        # equal to ordered_row is ours (a reset or restored placement is not).
        self._ordered: dict[int, tuple[list[int], list[int]]] = {}
        # The same for the last plan, until its layers commit
        # (`before_layers_commit`); a discarded plan's never do.
        self._pending: dict[int, tuple[list[int], list[int]]] = {}

    # The rest of the policy interface is the inner policy's.
    def check_deployment(self, **kwargs) -> None:
        self.inner.check_deployment(**kwargs)

    def start(self, monitor: Any, live: Any) -> None:
        self.inner.start(monitor, live)

    def stop(self, monitor: Any) -> None:
        self.inner.stop(monitor)

    def before_layers_commit(self, layer_ids: list[int]) -> None:
        for layer in layer_ids:
            if layer in self._pending:
                self._ordered[layer] = self._pending.pop(layer)
        self.inner.before_layers_commit(layer_ids)

    def _policy_row(self, layer: int, live_row: list[int]) -> list[int]:
        """``layer``'s live row in the policy's own slot order: `biased` reads
        its hot experts from the slots it wrote them in."""
        ordered_row, policy_row = self._ordered.get(layer, (None, None))
        return policy_row if ordered_row == live_row else live_row

    def plan(self, monitor: Any, ctx: PlanContext) -> PlacementPlan | None:
        live = ctx.live
        # A plan before this one either committed or was discarded.
        self._pending.clear()
        live_p2l = live.physical_to_logical_map
        num_local = int(live.num_local_physical_experts)
        live_rows = live_p2l.tolist()
        view = torch.tensor(
            [self._policy_row(i, row) for i, row in enumerate(live_rows)],
            dtype=live_p2l.dtype,
            device=live_p2l.device,
        )
        plan = self.inner.plan(
            monitor,
            dataclasses.replace(
                ctx, live=dataclasses.replace(live, physical_to_logical_map=view)
            ),
        )
        if plan is None:
            return None
        new_rows = plan.physical_to_logical.tolist()
        logical_load = plan.logical_load.to(torch.float64).cpu().tolist()
        replica_count = plan.replica_count.tolist()
        orders: dict[int, list[int]] = {}
        kept: list[int] = []
        # Only the layers EPLB places: the maps also have rows for the others
        # (a dense layer before the first MoE one).
        for layer in sorted(ctx.moe_layers):
            policy_row, live_row = new_rows[layer], live_rows[layer]
            ordered_row, _ = self._ordered.get(layer, (None, None))
            if ordered_row == live_row and _gpu_sets(
                policy_row, num_local
            ) == _gpu_sets(live_row, num_local):
                # The same experts a GPU, already ordered: no expert moves. The
                # live row stays ours; the policy's own row is this plan's,
                # which `_policy_row` hands it next time.
                self._pending[layer] = (live_row, policy_row)
                new_rows[layer] = live_row
                kept.append(layer)
                continue
            order = remote_first_order(
                policy_row, logical_load[layer], replica_count[layer], num_local
            )
            row = [policy_row[slot] for slot in order]
            self._pending[layer] = (row, policy_row)
            new_rows[layer] = row
            orders[layer] = order
        logger.info(
            "EPLB slot order remote_first: %d layer(s) ordered, %d kept",
            len(orders),
            len(kept),
        )
        p2l, l2p = self._maps(plan, live, new_rows, orders, kept)
        # A kept layer has the same experts a GPU, so the same replica counts.
        return dataclasses.replace(
            plan, physical_to_logical=p2l, logical_to_physical=l2p
        )

    @staticmethod
    def _maps(
        plan: PlacementPlan,
        live: Any,
        physical_to_logical: list[list[int]],
        orders: dict[int, list[int]],
        kept: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The plan's maps with rows ``physical_to_logical``: an ordered
        layer's replica map with each slot renumbered, a kept one's live;
        padded to the live width."""
        dev = plan.physical_to_logical.device
        p2l = torch.tensor(physical_to_logical, dtype=torch.int32, device=dev)
        width = int(live.logical_to_physical_map.shape[-1])
        src = plan.logical_to_physical.to(torch.int64)
        l2p = torch.full(
            (src.shape[0], src.shape[1], width), -1, dtype=torch.int64, device=dev
        )
        l2p[:, :, : src.shape[2]] = src
        for layer in kept:
            l2p[layer] = live.logical_to_physical_map[layer].to(dev, torch.int64)
        for layer, order in orders.items():
            # order[new slot] = the plan's slot now there.
            inverse = torch.empty(len(order), dtype=torch.int64, device=dev)
            inverse[torch.tensor(order, device=dev)] = torch.arange(
                len(order), device=dev
            )
            row = l2p[layer]
            valid = row >= 0
            row[valid] = inverse[row[valid]]
        return p2l, l2p.to(torch.int32)
