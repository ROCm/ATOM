# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The "node_swap" placement policy: experts trade places with experts of the
same node, on the decode load of an EP group over one node or several.

A rebalance makes the `swap` policy's greedy swaps (`eplb_swap.greedy_swaps`)
among the ranks of each node alone, on the load window. No weight crosses
nodes.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
import torch

from atom.config import get_current_atom_config
from atom.model_ops.eplb_policy import PlacementPlan, PlacementPolicy, PlanContext
from atom.model_ops.eplb_swap import (
    SWAP_BUDGET,
    SWAP_WEIGHTS,
    greedy_swaps,
    rank_loads,
    swap_terms,
)
from atom.utils import envs

logger = logging.getLogger("atom")

# The least a layer's busiest rank must lose, as a part of a rank's mean load:
# below it a steady load keeps moving layers on the window's noise.
MIN_LAYER_GAIN = 0.01


def swap_in_nodes(
    terms: np.ndarray, slot_of_expert: np.ndarray, num_ranks: int, ranks_per_node: int
) -> np.ndarray:
    """One layer's ``slot_of_expert`` after at most `SWAP_BUDGET` swaps in each
    node, or as it is where they gain less than `MIN_LAYER_GAIN`. ``terms``:
    the experts' loads (`eplb_swap.swap_terms`)."""
    slots_per_rank = len(slot_of_expert) // num_ranks
    rank_of_expert = slot_of_expert // slots_per_rank
    swapped = slot_of_expert.copy()
    for first_rank in range(0, num_ranks, ranks_per_node):
        here = np.flatnonzero(
            rank_of_expert // ranks_per_node == first_rank // ranks_per_node
        )
        for swap in greedy_swaps(
            terms[here],
            rank_of_expert[here] - first_rank,
            len(here) // slots_per_rank,
            budget=SWAP_BUDGET,
        ):
            pair = here[list(swap)]
            swapped[pair] = swapped[pair[::-1]]
    before, after = (
        np.dot(rank_loads(terms, ranks, num_ranks).max(axis=0), SWAP_WEIGHTS)
        for ranks in (rank_of_expert, swapped // slots_per_rank)
    )
    return swapped if before - after >= MIN_LAYER_GAIN else slot_of_expert


class NodeSwapPolicy(PlacementPolicy):
    """`placement_policy: "node_swap"`: no redundant experts, dp_size ==
    ep_size, nodes of the same size, decode statistics. A rebalance in which no
    layer moves is not counted, and the next one plans again: the policy never
    stops by itself."""

    places_own_launches = True

    def check_deployment(
        self, *, num_logical: int, num_physical: int, ep_size: int, dp_size: int
    ) -> None:
        local = get_current_atom_config().parallel_config.data_parallel_size_local
        if (
            num_physical != num_logical
            or dp_size != ep_size
            or local < 2
            or ep_size % local
        ):
            raise RuntimeError(
                "EPLB placement_policy 'node_swap' needs one slot an expert, DP "
                "attention over the EP group and nodes of the same size, two ranks "
                f"or more; got {num_logical} experts in {num_physical} slots, "
                f"dp_size={dp_size}, ep_size={ep_size}, {local} ranks on this node"
            )
        if not envs.ATOM_EPLB_DECODE_STATS:
            raise RuntimeError(
                "EPLB placement_policy 'node_swap' plans on decode load: set "
                "ATOM_EPLB_DECODE_STATS=1"
            )

    def start(self, monitor: Any, live: Any) -> None:
        """Refuse nodes of different sizes, on every rank: one rank plans a layer,
        and takes all nodes to be of its own's size."""
        local = get_current_atom_config().parallel_config.data_parallel_size_local
        sizes = torch.zeros(
            live.ep_size, dtype=torch.int64, device=live.logical_to_physical_map.device
        )
        sizes[live.ep_rank] = local
        sizes = monitor.all_reduce_counts(sizes).tolist()
        if len(set(sizes)) > 1:
            raise RuntimeError(
                "EPLB placement_policy 'node_swap' needs nodes of the same size; the "
                f"ranks' nodes have {sizes} ranks"
            )

    def plan(self, monitor: Any, ctx: PlanContext) -> PlacementPlan | None:
        live = ctx.live
        load = monitor.dump_global_logical_load().cpu().numpy()
        if not load.any():
            return None
        start = time.perf_counter()
        old = live.logical_to_physical_map[:, :, 0].cpu().numpy()
        layer_ids = sorted(ctx.moe_layers)
        planned = torch.zeros(
            old.shape, dtype=torch.int64, device=live.logical_to_physical_map.device
        )
        # One rank plans a layer: floats may round differently on another host,
        # and every rank must commit the same placement.
        for layer_id in layer_ids[live.ep_rank :: live.ep_size]:
            layer, picks = ctx.moe_layers[layer_id], load[layer_id]
            routes, layout = layer.top_k, layer.expert_layout
            if layout.shared_is_routed:  # routes of every row, in `picks` too
                routes += layout.num_fused_shared_experts
            # The group's rows in a forward, on average over the window.
            num_rows = picks.sum() / routes / monitor.num_passes
            tile_rows = layer.quant_method.decode_m_tile(
                round(num_rows / ctx.dp_size), dp_size=ctx.dp_size
            )
            terms = swap_terms(
                np.zeros(len(picks)),  # no term for prefill rows
                picks,
                num_rows,
                routes,
                live.ep_size,
                tile_rows,
            )
            planned[layer_id] = torch.from_numpy(
                swap_in_nodes(
                    terms,
                    old[layer_id],
                    live.ep_size,
                    layer.moe_parallel_config.local_ep_size,
                )
            )
        planned = monitor.all_reduce_counts(planned).cpu().numpy()
        new = old.copy()
        new[layer_ids] = planned[layer_ids]
        moved = [i for i in layer_ids if (new[i] != old[i]).any()]
        if live.ep_rank == 0:
            logger.info(
                "EPLB node_swap plan: %d experts of %d layers (of %d) move, on the "
                "load of %d forwards",
                (new != old).sum(),
                len(moved),
                len(layer_ids),
                monitor.num_passes,
            )
        if not moved:
            return None
        slot_of_expert = torch.from_numpy(new).to(live.logical_to_physical_map)
        return PlacementPlan(
            physical_to_logical=slot_of_expert.argsort(dim=1).to(torch.int32),
            logical_to_physical=slot_of_expert.unsqueeze(-1),
            replica_count=torch.ones_like(slot_of_expert),
            layer_ids=moved,
            rearrange_ms=(time.perf_counter() - start) * 1000.0,
        )
