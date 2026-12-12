# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The cache model of `doctor analyze` against its vectors and a naive model."""

import json
import random
import sys
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / ".github/scripts/atomesh/observability"
sys.path.insert(0, str(SCRIPTS))

from doctor import cache_model

# The one copy of the vectors: the mocker's, which its Rust tests read too.
VECTORS = json.loads(
    (
        Path(__file__).resolve().parents[1]
        / "atom/mesh/mocker/fixtures/cache_model_vectors.json"
    ).read_text()
)


class Naive:
    """The rules of cache_model_vectors.json, written out with lists."""

    def __init__(self, units, lower_tiers):
        self.units = {u["name"]: u for u in units}
        self.device = {name: [] for name in self.units}
        self.holders = {name: {} for name in self.units}
        self.queue = {name: [] for name in self.units}
        self.lower = {t["name"]: [] for t in lower_tiers}
        self.lower_capacity = {t["name"]: t.get("capacity") for t in lower_tiers}
        self.running = {}

    def evict(self, name):
        block = self.queue[name].pop(0)
        self.device[name].remove(block)
        tier = self.units[name].get("lower")
        if tier is not None:
            if block in self.lower[tier]:
                self.lower[tier].remove(block)
            self.lower[tier].append(block)
            if len(self.lower[tier]) > (self.lower_capacity[tier] or float("inf")):
                self.lower[tier].pop(0)

    def hold(self, name, blocks):
        capacity = self.units[name].get("capacity")
        here = [b for b in blocks if b in self.device[name]]
        for block in here:
            if block in self.queue[name]:
                self.queue[name].remove(block)
            self.holders[name][block] = self.holders[name].get(block, 0) + 1
        for block in blocks:
            if block in here:
                continue
            if block not in self.device[name]:
                full = capacity is not None and len(self.device[name]) >= capacity
                if full and self.queue[name]:
                    self.evict(name)
                self.device[name].append(block)
            self.holders[name][block] = self.holders[name].get(block, 0) + 1

    def start(self, request, name, chain):
        unit = self.units[name]
        peers = [
            n
            for n, u in self.units.items()
            if n != name and unit.get("group") and u.get("group") == unit["group"]
        ]
        hit = {"gpu": 0, "group": 0, "store": 0}
        position = 0
        while position < len(chain) and chain[position] in self.device[name]:
            position += 1
        hit["gpu"] = position
        tier = unit.get("lower")
        for block in chain[position:]:
            if any(block in self.device[p] for p in peers):
                hit["group"] += 1
            elif tier is not None and block in self.lower[tier]:
                hit["store"] += 1
                self.lower[tier].remove(block)
                self.lower[tier].append(block)
            else:
                break
        self.hold(name, chain)
        self.running[request] = (name, list(chain))
        return hit

    def extend(self, request, blocks):
        name, chain = self.running[request]
        self.hold(name, blocks)
        chain.extend(blocks)

    def finish(self, request):
        name, chain = self.running.pop(request)
        for block in reversed(chain):
            self.holders[name][block] -= 1
            if self.holders[name][block] == 0:
                self.queue[name].append(block)
        capacity = self.units[name].get("capacity")
        while capacity is not None and len(self.device[name]) > capacity:
            if not self.queue[name]:
                break
            self.evict(name)


def random_case(rng):
    """Chains are paths of one small tree, so prefixes are shared as real ones are."""
    names = ["a", "b", "c"][: rng.randint(1, 3)]
    tiers = [{"name": "s", "capacity": rng.choice([None, 2, 5, 9])}]
    units = [
        {
            "name": n,
            "capacity": rng.choice([None, 2, 3, 5, 8]),
            "group": rng.choice([None, "g", "g", "h"]),
            "lower": rng.choice([None, "s"]),
        }
        for n in names
    ]
    steps, running = [], []
    for serial in range(rng.randint(5, 60)):
        roll = rng.random()
        if running and roll < 0.45:
            steps.append(
                {"op": "finish", "request": running.pop(rng.randrange(len(running)))}
            )
        elif running and roll < 0.55:
            blocks = [1000 * serial + i for i in range(rng.randint(1, 3))]
            steps.append(
                {"op": "extend", "request": rng.choice(running), "blocks": blocks}
            )
        else:
            chain, node = [], 0
            for _ in range(rng.randint(1, 7)):
                node = node * 3 + rng.randint(1, 3)
                chain.append(node)
            request = f"r{serial}"
            running.append(request)
            steps.append(
                {
                    "op": "start",
                    "request": request,
                    "unit": rng.choice(names),
                    "chain": chain,
                }
            )
    return {"units": units, "lower_tiers": tiers, "steps": steps}


def naive_hits(case):
    model = Naive(case["units"], case.get("lower_tiers", []))
    hits = []
    for step in case["steps"]:
        if step["op"] == "start":
            hits.append(model.start(step["request"], step["unit"], step["chain"]))
        elif step["op"] == "extend":
            model.extend(step["request"], step["blocks"])
        else:
            model.finish(step["request"])
    return hits


class CacheModelTest(unittest.TestCase):
    def test_every_vector_case_returns_its_expected_hits(self):
        self.assertGreaterEqual(len(VECTORS["cases"]), 15)
        for case in VECTORS["cases"]:
            expected = [s["expect"] for s in case["steps"] if s["op"] == "start"]
            with self.subTest(case["name"]):
                self.assertEqual(cache_model.run_case(case), expected)
                self.assertEqual(naive_hits(case), expected)

    def test_the_vectors_cover_every_rule_of_the_model(self):
        names = {case["name"] for case in VECTORS["cases"]}
        for wanted in (
            "lru_order_follows_finish",
            "tail_first",
            "shared_group",
            "groups_are_separate",
            "blocks_added_when_computed",
            "lower_tier",
            "prefix_and_divergence",
        ):
            self.assertIn(wanted, names)
        optional = [c["name"] for c in VECTORS["cases"] if c.get("optional")]
        self.assertEqual(optional, ["decode_output_extends_chain"])

    def test_random_sequences_match_the_naive_model(self):
        rng = random.Random(20261211)
        with_hit = {"gpu": 0, "group": 0, "store": 0}
        for index in range(400):
            case = random_case(rng)
            got = cache_model.run_case(case)
            self.assertEqual(got, naive_hits(case), f"case {index}: {json.dumps(case)}")
            for hit in got:
                for tier in with_hit:
                    with_hit[tier] += hit[tier] > 0
        # The comparison means something only if every tier was exercised.
        self.assertGreater(min(with_hit.values()), 300, with_hit)

    def test_a_unit_without_held_blocks_stays_within_its_capacity(self):
        model = cache_model.CacheModel({"a": {"capacity": 5}})
        for serial in range(50):
            model.start(serial, "a", [serial * 10 + i for i in range(7)])
            self.assertEqual(len(model.units["a"].holders), 7)
            model.finish(serial)
            self.assertEqual(len(model.units["a"].holders), 5)

    def test_misuse_is_an_error(self):
        model = cache_model.CacheModel({"a": {}})
        model.start("r", "a", [1])
        with self.assertRaises(ValueError):
            model.start("r", "a", [1])
        with self.assertRaises(KeyError):
            model.finish("unknown")
        with self.assertRaises(KeyError):
            model.start("s", "nowhere", [1])
        with self.assertRaises(ValueError):
            cache_model.run_case({"units": [{"name": "a"}], "steps": [{"op": "stop"}]})


if __name__ == "__main__":
    unittest.main()
