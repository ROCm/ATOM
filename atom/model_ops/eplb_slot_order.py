# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The order of the slots within each GPU (`EPLBConfig.slot_order`), on top
of any placement policy.

A placement policy decides which experts a GPU holds and how many replicas
each has; within a GPU the slots' order is free. AITER's MegaMoEV2
large-input kernel takes a GPU's experts in slot order: the dispatch sends a
destination's rows by their lowest expert there and GEMM1 claims the m-tiles
in index order, so the slots in front fill first and the last ones end the
GEMMs. ``"hot_middle"`` (from ROCm/ATOM#4770) puts the lightest experts at
both ends and the hottest one in the middle: the front starts GEMM1 while the
hot experts' rows are still arriving, and no long hot expert is left for last.

`SlotOrderPolicy` wraps a policy. Each plan re-orders the slots of the
layers whose experts moved, by the plan's per-replica load, when the ranks'
mean rows a forward reach the large-input kernel (`slot_ordered_route` of
the MoE method, or ``slot_order_min_rows``); else it keeps the policy's own
order. A layer whose GPUs keep the same experts keeps its live order, so a
load wiggle never moves an expert within a GPU. Which GPU holds an expert,
the replica counts and the routing stay the policy's.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Any

import torch

from atom.model_ops.eplb_policy import PlacementPlan, PlacementPolicy, PlanContext

logger = logging.getLogger("atom")

SLOT_ORDERS = ("none", "hot_middle")


def hot_middle_order(load: list[float], experts: list[int]) -> list[int]:
    """Positions of one GPU's slots in hot-middle order: by ``load``
    (per-replica) the hottest in the middle, rising to it from the front and
    falling from it to the back, ties by expert id. ``load[i]`` and
    ``experts[i]`` are slot i's."""
    desc = sorted(range(len(load)), key=lambda s: (-load[s], experts[s]))
    return desc[::2][::-1] + desc[1::2]


def _gpu_sets(row: list[int], per_gpu: int) -> list[list[int]]:
    return [sorted(row[g : g + per_gpu]) for g in range(0, len(row), per_gpu)]


def _canonical_row(row: list[int], per_gpu: int) -> list[int]:
    """``row`` with each GPU's experts most replicated first, then by id: the
    layout `biased` writes (its hot block, fully replicated, in id order, in
    front), so its keep-the-placement check sees a slot-ordered live
    placement as its own."""
    copies: dict[int, int] = {}
    for e in row:
        copies[e] = copies.get(e, 0) + 1
    out: list[int] = []
    for g in range(0, len(row), per_gpu):
        out += sorted(row[g : g + per_gpu], key=lambda e: (-copies[e], e))
    return out


class _LiveView:
    """The live placement with another ``physical_to_logical_map``."""

    def __init__(self, live: Any, p2l: torch.Tensor) -> None:
        self._live = live
        self.physical_to_logical_map = p2l

    def __getattr__(self, name: str) -> Any:
        return getattr(self._live, name)


class SlotOrderPolicy(PlacementPolicy):
    """``inner`` with its plans' slots in ``order`` within each GPU (see the
    module docstring). ``min_rows`` > 0: order from that many mean rows a
    rank a forward instead of at the kernel's own large-input threshold,
    still only where the MoE method answers for a slot-ordered kernel."""

    def __init__(self, inner: PlacementPolicy, order: str, min_rows: int = 0):
        assert order in SLOT_ORDERS and order != "none", order
        self.inner = inner
        self.order = order
        self.min_rows = int(min_rows)
        self.places_all_layers = inner.places_all_layers
        self.gated = inner.gated
        # The rows each layer had when a plan of ours last ordered it: a live
        # row equal to it is ordered (a reset placement is not).
        self._ordered: dict[int, list[int]] = {}
        self._rows = 0
        self._forwards = 0
        self._chained = None

    # The rest of the policy interface is the inner policy's.
    def check_deployment(self, **kwargs) -> None:
        self.inner.check_deployment(**kwargs)

    def start(self, monitor: Any, live: Any) -> None:
        self.inner.start(monitor, live)
        self._rows = self._forwards = 0
        # Count each forward's rows, then hand it on to the inner policy's
        # observer, if any.
        self._chained = monitor.pass_observer
        monitor.set_pass_observer(self.observe_pass)

    def stop(self, monitor: Any) -> None:
        monitor.set_pass_observer(self._chained)
        self._chained = None
        self.inner.stop(monitor)

    def before_layers_commit(self, layer_ids: list[int]) -> None:
        self.inner.before_layers_commit(layer_ids)

    def order_load(self, plan: PlacementPlan) -> torch.Tensor | None:
        return self.inner.order_load(plan)

    def observe_pass(
        self, counts: torch.Tensor, *, prefill_tokens: int, decode_tokens: int
    ) -> None:
        rows = int(prefill_tokens) + int(decode_tokens)
        if rows > 0:
            self._rows += rows
            self._forwards += 1
        if self._chained is not None:
            self._chained(
                counts, prefill_tokens=prefill_tokens, decode_tokens=decode_tokens
            )

    def _mean_rows(self, monitor: Any, device: torch.device) -> float:
        """The group's mean rows a rank a forward since the last plan (each
        rank's forwards with rows), the same on every rank."""
        sums = torch.tensor([self._rows, self._forwards], dtype=torch.int64)
        sums = monitor.all_reduce_counts(sums.to(device))
        rows, forwards = (int(v) for v in sums.tolist())
        self._rows = self._forwards = 0
        return rows / forwards if forwards else 0.0

    def _ordering(self, ctx: PlanContext, rows: float) -> bool:
        if rows <= 0 or not ctx.moe_layers:
            return False
        # Only a kernel that takes the slots in order answers (True/False);
        # any other MoE backend answers None or has no query, and keeps the
        # policy's order whatever ``min_rows`` says.
        layer = ctx.moe_layers[min(ctx.moe_layers)]
        query = getattr(layer.quant_method, "slot_ordered_route", None)
        large = None if query is None else query(int(rows))
        if large is None:
            return False
        return rows >= self.min_rows if self.min_rows > 0 else bool(large)

    def plan(self, monitor: Any, ctx: PlanContext) -> PlacementPlan | None:
        live = ctx.live
        live_p2l = live.physical_to_logical_map
        per_gpu = int(live.num_physical_experts) // int(live.ep_size)
        live_rows = live_p2l.tolist()
        view = torch.tensor(
            [_canonical_row(r, per_gpu) for r in live_rows],
            dtype=live_p2l.dtype,
            device=live_p2l.device,
        )
        plan = self.inner.plan(
            monitor, dataclasses.replace(ctx, live=_LiveView(live, view))
        )
        rows = self._mean_rows(monitor, live_p2l.device)
        if plan is None:
            return None
        ordering = self._ordering(ctx, rows)
        load = self.order_load(plan) if ordering else None
        if ordering and load is None:
            ordering = False
        placed = set(ctx.moe_layers)
        return self._order(plan, live, live_rows, per_gpu, load, ordering, rows, placed)

    def _order(self, plan, live, live_rows, per_gpu, load, ordering, rows, placed):
        new_rows = plan.physical_to_logical.tolist()
        cnt = plan.replica_count.tolist()
        load_rows = None if load is None else load.to(torch.float64).cpu().tolist()
        # Old slot -> new slot of every layer, to carry the replica map over.
        perms: list[list[int] | None] = []
        out_rows: list[list[int]] = []
        layer_ids = set(plan.layer_ids)
        reordered = 0
        for layer, (new, old) in enumerate(zip(new_rows, live_rows)):
            if layer not in placed:
                # A row EPLB does not place (a dense layer before the first
                # MoE one, a target layer below the draft's): the plan's row,
                # never ordered and never added to layer_ids.
                out_rows.append(new)
                perms.append([])
                continue
            same = _gpu_sets(new, per_gpu) == _gpu_sets(old, per_gpu)
            if same and (not ordering or self._ordered.get(layer) == old):
                # The same experts a GPU, already ordered or not to be: the
                # live slots as they are, so no expert moves.
                out_rows.append(old)
                perms.append(None)
                # Still in layer_ids if the policy listed it (an empty list
                # stops rebalancing); its migration moves nothing.
                continue
            if not ordering:
                # Experts move and no ordering: the policy's own order.
                out_rows.append(new)
                perms.append([])
                self._ordered.pop(layer, None)
                continue
            w, c = load_rows[layer], cnt[layer]
            perm: list[int] = []
            for g in range(0, len(new), per_gpu):
                experts = new[g : g + per_gpu]
                per = [w[e] / max(c[e], 1) for e in experts]
                perm += [g + s for s in hot_middle_order(per, experts)]
            row = [new[s] for s in perm]
            out_rows.append(row)
            perms.append(perm)
            self._ordered[layer] = row
            if row != old:
                layer_ids.add(layer)
                reordered += 1
        p2l, l2p = self._maps(plan, live, out_rows, perms)
        logger.info(
            "EPLB slot order %s: %.0f mean rows a rank a forward, %s; %d layer(s) "
            "re-ordered",
            self.order,
            rows,
            "ordering" if ordering else "kept the policy's order",
            reordered,
        )
        # A layer kept live has the same experts on each GPU, so the same
        # replica counts: the plan's stand.
        return dataclasses.replace(
            plan,
            physical_to_logical=p2l,
            logical_to_physical=l2p,
            layer_ids=sorted(layer_ids),
        )

    @staticmethod
    def _maps(plan, live, out_rows, perms):
        """The plan's maps with ``out_rows``: a layer kept live (perm None)
        takes the live replica map, a re-ordered one the plan's with each
        slot renumbered, the others the plan's; padded to the live width."""
        dev = plan.physical_to_logical.device
        p2l = torch.tensor(out_rows, dtype=torch.int32, device=dev)
        width = int(live.logical_to_physical_map.shape[-1])
        src = plan.logical_to_physical.to(torch.int64)
        l2p = torch.full(
            (src.shape[0], src.shape[1], width), -1, dtype=torch.int64, device=dev
        )
        l2p[:, :, : src.shape[2]] = src
        for layer, perm in enumerate(perms):
            if perm is None:
                l2p[layer] = live.logical_to_physical_map[layer].to(dev, torch.int64)
            elif perm:
                # perm[new slot] = the plan's slot now there.
                inverse = torch.empty(len(perm), dtype=torch.int64, device=dev)
                inverse[torch.tensor(perm, device=dev)] = torch.arange(
                    len(perm), device=dev
                )
                row = l2p[layer]
                valid = row >= 0
                row[valid] = inverse[row[valid]]
        return p2l, l2p.to(torch.int32)
