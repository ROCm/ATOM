# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Megatron expert loads and slot-to-expert placement, independent of weight storage."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence

import torch
import torch.distributed as dist


def balanced_placement(load: Sequence[float], ep: int) -> list[int]:
    """``slot -> expert`` with ``len(load) // ep`` experts on each EP rank.

    Largest load first, each to the least-loaded rank with room (ties: lower
    rank; equal loads: lower expert id first), so every rank computes the same
    placement. A rank's slots hold its experts in ascending id order.
    """
    n = len(load) // ep
    if n * ep != len(load):
        raise ValueError(f"{len(load)} experts do not divide over {ep} EP ranks")
    totals: list[float] = [0] * ep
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


def routed_token_counts(
    routing_map: torch.Tensor, *, dtype=torch.int64
) -> torch.Tensor:
    """Count routes in original expert order, reducing all token dimensions."""
    return routing_map.detach().sum(dim=tuple(range(routing_map.ndim - 1)), dtype=dtype)


class ExpertLoadCounter:
    """Routed tokens per expert and MoE layer, summed over forwards and ranks."""

    def __init__(self, num_layers: int, num_experts: int):
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.counts: dict[int, torch.Tensor] = {}

    def add(self, layer: int, routing_map: torch.Tensor) -> None:
        c = routed_token_counts(routing_map)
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
