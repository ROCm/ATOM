# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Place each MoE layer's experts on expert-parallel ranks by load.

Megatron gives EP rank ``r`` experts ``r*n .. r*n + n - 1``. With a frozen router
and no load balancing a few experts carry several times the average load, and
the busiest rank sets the pace of every all-to-all. A placement gives each MoE
layer a permutation ``slot -> expert``: slot ``s`` is local expert ``s % n`` of EP
rank ``s // n`` and holds expert ``perm[s]``.

Only where an expert runs changes, not the arithmetic:

* the router scores the experts in their own order; its probabilities and
  routing map are relabelled to slot order on the way out (a column gather);
* each expert receives the same tokens in the same order (the dispatcher
  orders an expert's tokens by source rank, then by position);
* a token's expert outputs are summed in expert order, as without a
  placement. TE's permute lists a token's rows by slot in its ``row_id_map``;
  the list is re-sorted by expert before the two kernels that sum over it --
  the combine and the permute's backward -- read it.

``ExpertLoadCounter`` writes the routed-token counts a placement is built
from; ``balanced_placement`` balances them for the run's EP size.
"""

from __future__ import annotations

import re

import torch

from atomrl.lumen.models.moe_expert_placement import (
    ExpertLoadCounter,
    ExpertPlacement,
    balanced_placement,
    busiest_rank_share,
    read_load_file,
)

__all__ = [
    "ExpertLoadCounter",
    "ExpertPlacement",
    "balanced_placement",
    "busiest_rank_share",
    "install_router_hooks",
    "read_load_file",
    "sort_row_id_map_by_expert",
]

_ROUTER_RE = re.compile(r"(?:^|\.)decoder\.layers\.(\d+)\.mlp\.router$")

# (slot -> expert on the device, top-k) left by the router that ran last, for
# the permute that follows it in the same MoE layer.
_PENDING: list = [None]


def sort_row_id_map_by_expert(
    row_id_map: torch.Tensor, perm: torch.Tensor, num_experts: int, topk: int
) -> None:
    """Re-sort each token's routed entries of TE's ``row_id_map`` by expert, in place.

    Per token TE stores its destination rows (descending, so by descending
    slot), then the matching slots, then their count, and its kernels sum the
    rows in that order. Without a placement slot == expert, so the sums run in
    descending expert order; this restores that order under ``perm``.
    """
    e, k = num_experts, topk
    rows = row_id_map[:, :k]
    slots = row_id_map[:, e : e + k]
    n_routed = row_id_map[:, 2 * e :].long()
    valid = torch.arange(k, device=row_id_map.device) < n_routed
    key = torch.where(valid, perm[slots.long().clamp(0, e - 1)], -1)
    order = key.argsort(dim=1, descending=True)
    row_id_map[:, :k] = rows.gather(1, order)
    row_id_map[:, e : e + k] = slots.gather(1, order)


def _patch_make_row_id_map() -> None:
    import transformer_engine.pytorch.triton.permutation as triton_permutation

    if getattr(triton_permutation.make_row_id_map, "_atomrl_expert_placement", False):
        return
    make = triton_permutation.make_row_id_map

    def make_row_id_map(routing_map, num_tokens, num_experts):
        row_id_map = make(routing_map, num_tokens, num_experts)
        pending, _PENDING[0] = _PENDING[0], None
        if pending is not None and pending[0].numel() == num_experts:
            sort_row_id_map_by_expert(row_id_map, pending[0], num_experts, pending[1])
        return row_id_map

    make_row_id_map._atomrl_expert_placement = True
    triton_permutation.make_row_id_map = make_row_id_map


def _router_hook(layer: int, topk: int, placement: ExpertPlacement | None, counter):
    perm_list = None if placement is None else placement.perms.get(layer)
    if placement is not None and perm_list is None:
        raise ValueError(f"the expert placement has no MoE layer {layer}")
    on_device: dict[torch.device, torch.Tensor] = {}

    def hook(_module, _args, out):
        probs, routing_map = out
        if counter is not None:
            counter.add(layer, routing_map)
        if perm_list is None:
            return None
        perm = on_device.get(probs.device)
        if perm is None:
            perm = on_device[probs.device] = torch.tensor(
                perm_list, device=probs.device
            )
        _PENDING[0] = (perm, topk)
        return probs.index_select(1, perm), routing_map.index_select(1, perm)

    return hook


def install_router_hooks(
    module: torch.nn.Module,
    layer_offset: int,
    topk: int,
    placement: ExpertPlacement | None = None,
    counter: ExpertLoadCounter | None = None,
) -> int:
    """Hook every MoE router in ``module``; returns how many were hooked.

    ``layer_offset`` turns a pipeline stage's local layer index into the global
    one the placement and the counter use.
    """
    if placement is not None:
        _patch_make_row_id_map()
    hooked = 0
    for name, m in module.named_modules():
        match = _ROUTER_RE.search(name)
        if match is None or getattr(m, "_atomrl_router_hooked", False):
            continue
        layer = int(match.group(1)) + layer_offset
        m.register_forward_hook(_router_hook(layer, topk, placement, counter))
        m._atomrl_router_hooked = True
        hooked += 1
    return hooked
