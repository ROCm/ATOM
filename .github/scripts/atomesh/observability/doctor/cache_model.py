# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The cache model of the routing evaluation.

The mocker's virtual workers implement the same model in Rust; both pass
atom/mesh/mocker/fixtures/cache_model_vectors.json, whose `rules` state the
model in words.

A unit holds blocks, named by their hash, in a device tier of `capacity`
blocks. A request holds every block of its chain from its start to its finish.
A block no request holds is evictable; of one finished request's blocks the
last of the chain goes first, and requests go in the order they finished.
Units of one group see each other's device tiers, and a unit may have a lower
tier that takes the blocks its device tier evicts.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable, Sequence


class LowerTier:
    """Blocks evicted from device tiers, least recently used first."""

    def __init__(self, capacity: int | None):
        self.capacity = capacity
        self.blocks: OrderedDict[int, None] = OrderedDict()

    def put(self, block: int) -> None:
        self.blocks[block] = None
        self.blocks.move_to_end(block)
        if self.capacity is not None and len(self.blocks) > self.capacity:
            self.blocks.popitem(last=False)


class Unit:
    def __init__(self, name, capacity, group=None, lower=None):
        self.name, self.capacity, self.group, self.lower = name, capacity, group, lower
        # Every block of the device tier and the number of requests holding it.
        self.holders: dict[int, int] = {}
        # The blocks nobody holds, next victim first.
        self.evictable: OrderedDict[int, None] = OrderedDict()
        self.peers: list[Unit] = []

    def evict(self) -> None:
        block, _ = self.evictable.popitem(last=False)
        del self.holders[block]
        if self.lower is not None:
            self.lower.put(block)

    def hold(self, blocks: Iterable[int]) -> None:
        """Gives every block one more holder, inserting those not here."""
        if self.capacity is None:
            # Nothing ever leaves a unit without bound: who holds what is moot.
            self.holders.update(dict.fromkeys(blocks, 1))
            return
        missing = []
        for block in blocks:
            held = self.holders.get(block)
            if held is None:
                missing.append(block)
                continue
            if held == 0:
                del self.evictable[block]
            self.holders[block] = held + 1
        for block in missing:
            if block in self.holders:  # the chain repeats a block
                self.holders[block] += 1
                continue
            # A full unit with nothing evictable goes over its capacity.
            if (
                self.capacity is not None
                and len(self.holders) >= self.capacity
                and self.evictable
            ):
                self.evict()
            self.holders[block] = 1

    def release(self, chain: Sequence[int]) -> None:
        if self.capacity is None:
            return
        for block in reversed(chain):
            self.holders[block] -= 1
            if self.holders[block] == 0:
                self.evictable[block] = None
        while (
            self.capacity is not None
            and len(self.holders) > self.capacity
            and self.evictable
        ):
            self.evict()


class CacheModel:
    """`units`: name -> {"capacity": blocks or None for no bound, "group": name,
    "lower": name}; `lower_tiers`: name -> capacity. Group and lower are optional.
    """

    def __init__(self, units: dict, lower_tiers: dict | None = None):
        lowers = {n: LowerTier(c) for n, c in (lower_tiers or {}).items()}
        self.units = {
            name: Unit(
                name, u.get("capacity"), u.get("group"), lowers.get(u.get("lower"))
            )
            for name, u in units.items()
        }
        for unit in self.units.values():
            unit.peers = [
                other
                for other in self.units.values()
                if other is not unit
                and unit.group is not None
                and other.group == unit.group
            ]
        self.running: dict = {}

    def lookup(self, unit: str, chain: Sequence[int], touch: bool = False) -> dict:
        """Blocks of the chain a request on the unit reuses, by tier."""
        u = self.units[unit]
        n, gpu = len(chain), 0
        while gpu < n and chain[gpu] in u.holders:
            gpu += 1
        group = store = 0
        for block in chain[gpu:] if u.peers or u.lower is not None else ():
            if any(block in peer.holders for peer in u.peers):
                group += 1
            elif u.lower is not None and block in u.lower.blocks:
                store += 1
                if touch:
                    u.lower.blocks.move_to_end(block)
            else:
                break
        return {"gpu": gpu, "group": group, "store": store}

    def start(
        self, request, unit: str, chain: Sequence[int], reused_only: bool = False
    ) -> dict:
        """Counts the hit and takes hold of the chain; with `reused_only`, of
        the reused prefix alone, for a caller that adds the rest with `extend`
        once it is computed (rule 9 of the vectors)."""
        if request in self.running:
            raise ValueError(f"request {request!r} started twice")
        hit = self.lookup(unit, chain, touch=True)
        held = chain[: sum(hit.values())] if reused_only else chain
        self.units[unit].hold(held)
        self.running[request] = (self.units[unit], held)
        return hit

    def extend(self, request, blocks: Sequence[int]) -> None:
        """Blocks a running request adds to its chain, as decode output does."""
        unit, chain = self.running[request]
        unit.hold(blocks)
        self.running[request] = (unit, [*chain, *blocks])

    def finish(self, request) -> None:
        unit, chain = self.running.pop(request)
        unit.release(chain)


def run_case(case: dict) -> list[dict]:
    """The hits of a vector case's `start` steps, in order."""
    model = CacheModel(
        {u["name"]: u for u in case["units"]},
        {t["name"]: t.get("capacity") for t in case.get("lower_tiers", [])},
    )
    hits = []
    for step in case["steps"]:
        if step["op"] == "start":
            hits.append(model.start(step["request"], step["unit"], step["chain"]))
        elif step["op"] == "extend":
            model.extend(step["request"], step["blocks"])
        elif step["op"] == "finish":
            model.finish(step["request"])
        else:
            raise ValueError(f"unknown op {step['op']!r}")
    return hits
