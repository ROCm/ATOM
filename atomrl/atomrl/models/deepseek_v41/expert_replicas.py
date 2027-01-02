# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Replicas of frozen routed experts, to even out the experts' load over the EP ranks.

Under LoRA the routed experts are frozen: a copy of one is read-only weights, with no gradient
to keep in sync. Each EP rank holds its `n_local` experts and `slots` replica slots, so every
rank has `n_local + slots` physical experts (Megatron's alltoall dispatcher wants the same count,
contiguous, on every rank); physical expert `rank * (n_local + slots) + j` is the rank's own
expert `rank * n_local + j` for j < n_local and a replica for j >= n_local.

`plan_replicas` fills the slots from each logical expert's token count; `expand_routing` sends
each (token, expert) of the router's [tokens, experts] map to one copy of that expert. The
router, the combine and the backward are unchanged: every (token, expert) still lands on exactly
one set of the expert's weights, with its routing weight.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class ReplicaPlan:
    n_experts: int
    ep: int
    slots: int
    hosted: tuple[
        tuple[int, ...], ...
    ]  # [ep][slots]: the logical expert in each replica slot

    @property
    def n_local(self) -> int:
        return self.n_experts // self.ep

    @property
    def n_physical(self) -> int:
        return self.ep * (self.n_local + self.slots)

    def physical(self, rank: int, slot: int) -> int:
        return rank * (self.n_local + self.slots) + slot

    def copies(self) -> list[list[int]]:
        """Each logical expert's physical experts, its own first."""
        out = [
            [self.physical(e // self.n_local, e % self.n_local)]
            for e in range(self.n_experts)
        ]
        for rank, hosted in enumerate(self.hosted):
            for j, e in enumerate(hosted):
                out[e].append(self.physical(rank, self.n_local + j))
        return out

    def logical(self) -> list[int]:
        """The logical expert behind each physical one: whose weights it loads."""
        out = [0] * self.n_physical
        for e, phys in enumerate(self.copies()):
            for p in phys:
                out[p] = e
        return out


def plan_replicas(counts, ep: int, slots: int) -> ReplicaPlan:
    """Fill `slots` replica slots a rank from `counts` [experts], one layer's tokens per expert
    over all ranks: again and again, the busiest copy on the busiest rank gets one more copy on the
    least busy rank that has a free slot and no copy of it, an expert's tokens split evenly over
    its copies. It stops at the first one that has no rank to go to or would not lower the busiest
    rank's load, though another expert might. The slots left over take the least busy
    experts of their rank's own, so every slot holds some expert's weights."""
    counts = [
        float(c) for c in (counts.tolist() if hasattr(counts, "tolist") else counts)
    ]
    n = len(counts)
    if n % ep:
        raise ValueError(f"{n} experts do not split over EP {ep}")
    n_local = n // ep
    home = [e // n_local for e in range(n)]
    where = [[home[e]] for e in range(n)]  # ranks holding a copy of e
    load = [0.0] * ep
    for e, c in enumerate(counts):
        load[home[e]] += c
    hosted: list[list[int]] = [[] for _ in range(ep)]
    while True:
        busiest = max(range(ep), key=load.__getitem__)
        candidates = [e for e in range(n) if busiest in where[e]]
        e = max(candidates, key=lambda e: counts[e] / len(where[e]))
        free = [r for r in range(ep) if len(hosted[r]) < slots and r not in where[e]]
        if not free:
            break
        target = min(free, key=load.__getitem__)
        k = len(where[e])
        before, after = counts[e] / k, counts[e] / (k + 1)
        if load[target] + after >= load[busiest]:
            break
        for r in where[e]:
            load[r] -= before - after
        load[target] += after
        where[e].append(target)
        hosted[target].append(e)
    for r in range(ep):
        own = sorted(range(r * n_local, (r + 1) * n_local), key=lambda e: counts[e])
        left = slots - len(hosted[r])
        hosted[r] += [own[i % n_local] for i in range(left)]
    return ReplicaPlan(n, ep, slots, tuple(tuple(h) for h in hosted))


def copy_table(plan: ReplicaPlan, device=None) -> tuple[Tensor, Tensor]:
    """[experts, most copies] physical experts (padded with the first) and [experts] copies each."""
    copies = plan.copies()
    width = max(len(c) for c in copies)
    table = torch.tensor(
        [c + [c[0]] * (width - len(c)) for c in copies], dtype=torch.long, device=device
    )
    return table, torch.tensor(
        [len(c) for c in copies], dtype=torch.long, device=device
    )


def expand_routing(
    routing_map: Tensor, probs: Tensor, table: Tensor, n_copies: Tensor, n_physical: int
):
    """The router's `routing_map` [tokens, experts] (bool) and `probs` [tokens, experts] over the
    physical experts: the k-th token (in token order) routed to expert e goes to e's copy
    k mod (e's copies), with its routing weight. Differentiable in `probs`."""
    rank = torch.cumsum(routing_map.long(), dim=0) - 1
    tokens, experts = routing_map.nonzero(as_tuple=True)
    which = rank[tokens, experts] % n_copies[experts]
    phys = table[experts, which]
    out_map = torch.zeros(
        routing_map.size(0), n_physical, dtype=torch.bool, device=routing_map.device
    )
    out_map[tokens, phys] = True
    out_probs = probs.new_zeros(probs.size(0), n_physical).index_put(
        (tokens, phys), probs[tokens, experts]
    )
    return out_map, out_probs
