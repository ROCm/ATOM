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

import json
import os
import re
from collections.abc import Sequence

import torch
import torch.distributed as dist

_ROUTER_RE = re.compile(r"(?:^|\.)decoder\.layers\.(\d+)\.mlp\.router$")

# (slot -> expert on the device, top-k) left by the router that ran last, for
# the permute that follows it in the same MoE layer.
_PENDING: list = [None]


def balanced_placement(load: Sequence[float], ep: int) -> list[int]:
    """``slot -> expert`` with ``len(load) // ep`` experts on each EP rank.

    Largest load first, each to the least-loaded rank with room (ties: lower
    rank; equal loads: lower expert id first), so every rank computes the same
    placement. A rank's slots hold its experts in ascending id order.
    """
    n = len(load) // ep
    if n * ep != len(load):
        raise ValueError(f"{len(load)} experts do not divide over {ep} EP ranks")
    totals = [0.0] * ep
    members: list[list[int]] = [[] for _ in range(ep)]
    for e in sorted(range(len(load)), key=lambda e: (-load[e], e)):
        r = min(
            (r for r in range(ep) if len(members[r]) < n), key=lambda r: (totals[r], r)
        )
        members[r].append(e)
        totals[r] += load[e]
    return [e for m in members for e in sorted(m)]


def busiest_rank_share(load: Sequence[float], perm: Sequence[int], ep: int) -> float:
    """Load of the busiest EP rank over the mean rank load, under ``perm``."""
    n = len(perm) // ep
    totals = [sum(load[e] for e in perm[r * n : (r + 1) * n]) for r in range(ep)]
    mean = sum(totals) / ep
    return max(totals) / mean if mean else 1.0


class ExpertPlacement:
    """Per MoE layer (global index) ``slot -> expert`` permutations."""

    def __init__(self, perms: dict[int, list[int]], num_experts: int):
        for layer, perm in perms.items():
            if sorted(perm) != list(range(num_experts)):
                raise ValueError(
                    f"layer {layer}: placement is not a permutation of {num_experts} experts"
                )
        self.perms = perms
        self.num_experts = num_experts

    def expert(self, layer: int, slot: int) -> int:
        perm = self.perms.get(layer)
        if perm is None:
            raise ValueError(f"the expert placement has no MoE layer {layer}")
        return perm[slot]


def read_load_file(path: str, num_experts: int) -> dict[int, list[int]]:
    """Per MoE layer routed-token counts, as ``ExpertLoadCounter.dump`` writes them."""
    with open(path) as f:
        data = json.load(f)
    if int(data.get("num_experts", -1)) != num_experts:
        raise ValueError(
            f"{path}: counts are for {data.get('num_experts')} experts, the model has {num_experts}"
        )
    layers = {int(k): [int(c) for c in v] for k, v in data["layers"].items()}
    for layer, counts in layers.items():
        if len(counts) != num_experts:
            raise ValueError(
                f"{path}: layer {layer} has {len(counts)} counts, not {num_experts}"
            )
    return layers


class ExpertLoadCounter:
    """Routed tokens per expert and MoE layer, summed over forwards and ranks."""

    def __init__(self, num_layers: int, num_experts: int):
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.counts: dict[int, torch.Tensor] = {}

    def add(self, layer: int, routing_map: torch.Tensor) -> None:
        c = routing_map.sum(dim=0, dtype=torch.int64)
        if layer in self.counts:
            self.counts[layer] += c
        else:
            self.counts[layer] = c

    def dump(self, path: str) -> None:
        """Collective (every rank calls it); global rank 0 writes ``path``.

        A token is counted once per expert it is routed to, on the rank that
        routed it, so the sum over all ranks counts each token once whatever
        the DP / CP / SP split; a pipeline stage contributes only its layers.
        """
        device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        buf = torch.zeros(
            self.num_layers, self.num_experts + 1, dtype=torch.int64, device=device
        )
        for layer, c in self.counts.items():
            buf[layer, :-1] = c
            buf[layer, -1] = 1
        if dist.is_initialized():
            dist.all_reduce(buf)
        if dist.is_initialized() and dist.get_rank() != 0:
            return
        rows = buf.cpu().tolist()
        out = {
            "num_experts": self.num_experts,
            "layers": {str(i): r[:-1] for i, r in enumerate(rows) if r[-1]},
        }
        tmp = f"{path}.tmp"
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(tmp, "w") as f:
            json.dump(out, f)
        os.replace(tmp, path)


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
