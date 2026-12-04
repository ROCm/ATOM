#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Record what ATOM's `share_cache` DP router decides, for atomesh's port to replay.

Drives `ShareCacheRouter` (`atom/model_engine/dp_routing/share_cache.py`) through seeded
random request lifecycles and writes every call with its result to
`tests/fixtures/share_cache/parity.json`. The `share_cache` policy's index
(`src/policies/share_cache/index.rs`) replays the file in its tests and must decide alike.
Run it again whenever the Python router changes:

    python3 atom/mesh/scripts/share_cache_parity.py

It imports the router's modules without ATOM's package `__init__`, so it needs no GPU
stack, only the Python standard library.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import random
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1] / "tests/fixtures/share_cache/parity.json"


def _stub_packages() -> None:
    """Name the packages of the modules used without running their `__init__`."""
    for name in (
        "atom",
        "atom.model_engine",
        "atom.model_engine.dp_routing",
        "atom.kv_transfer",
        "atom.kv_transfer.offload",
    ):
        module = types.ModuleType(name)
        module.__path__ = [str(ROOT.joinpath(*name.split(".")))]
        sys.modules[name] = module


_stub_packages()
from atom.kv_transfer.offload.tier import OffloadTierProfile
from atom.model_engine.dp_routing.share_cache import ShareCacheRouter

OUTCOMES = {
    "share_cache_source_rank_total": "source_rank",
    "share_cache_hit_total": "hit",
    "share_cache_cold_total": "cold",
}


class Chain:
    def __init__(self, hashes: list[int], block: int) -> None:
        self.hashes = hashes
        self.hash_block_size = block
        self.cache_seed = 0


class Seq:
    def __init__(self, seq_id: int, chain: Chain, prompt: int) -> None:
        self.id = seq_id
        self.prompt_hash_chain = chain
        self.num_prompt_tokens = prompt


def chained(contents: list[int]) -> list[int]:
    """Block hashes that each name the whole prefix up to their block. The file records
    the blocks' contents; the replay chains them its own way, as only equality counts.
    """
    hashes, parent = [], b""
    for content in contents:
        parent = hashlib.blake2b(
            parent + content.to_bytes(8, "little"), digest_size=8
        ).digest()
        hashes.append(int.from_bytes(parent, "little"))
    return hashes


def scenario(
    seed: int,
    ranks: int,
    block: int,
    tier: dict,
    cap: int,
    steps: int,
    aborts: bool = True,
) -> dict:
    """One recorded run. Without `aborts` a request is released only after its prefill
    completed: an abort hands intervals over in the order of a Python set of objects,
    which decides what a small `cap` evicts next and differs from run to run."""
    rng = random.Random(seed)
    req_equiv = rng.choice([0, 64, 512])
    router = ShareCacheRouter(OffloadTierProfile(**tier), req_equiv)
    router.CAP = cap
    # A few system prompts, each shared by several sessions.
    fresh = itertools.count(1).__next__
    systems = [[fresh() for _ in range(rng.randint(2, 12))] for _ in range(3)]
    sessions: list[list[int]] = []
    reqs = [0] * ranks
    tokens = [0] * ranks
    # seq id -> [rank, prefill tokens still charged]
    live: dict[int, list[int]] = {}
    prefilling: set[int] = set()
    credited: dict[int, int] = {}
    ops = []
    next_id = 0

    def prompt_contents() -> list[int]:
        if not sessions or rng.random() < 0.15:
            sessions.append(list(rng.choice(systems)))
        session = rng.choice(sessions)
        roll = rng.random()
        if roll < 0.10 and len(session) > 2:
            # An edited history: the tail is replaced.
            del session[rng.randrange(1, len(session)) :]
        if roll < 0.85:
            session.extend(fresh() for _ in range(rng.randint(0, 6)))
        return list(session)

    for _ in range(steps):
        roll = rng.random()
        if roll < 0.45 or not live:
            contents = prompt_contents()
            # Now and then a prompt shorter than a block: no chain at all.
            blocks = [] if rng.random() < 0.03 else contents
            hashes = chained(blocks)
            prompt = len(hashes) * block + rng.randrange(block)
            seq = Seq(next_id, Chain(hashes, block), prompt)
            next_id += 1
            route = router.select(seq, list(tokens), list(reqs), None, None)
            hit = router.charge(seq.id, route.credit)
            cost = max(0, prompt - hit)
            reqs[route.rank] += 1
            tokens[route.rank] += cost
            live[seq.id] = [route.rank, cost]
            prefilling.add(seq.id)
            credited[seq.id] = hit
            ops.append(
                {
                    "op": "select",
                    "id": seq.id,
                    "blocks": blocks,
                    "prompt": prompt,
                    "backlog": [t for t in tokens],
                    "requests": list(reqs),
                    "rank": route.rank,
                    "outcome": OUTCOMES[route.decision],
                    "hit": route.credit,
                    "loaded": route.moved_tokens,
                }
            )
            # The op records the load after the charge; undo it for the replay's input.
            ops[-1]["backlog"][route.rank] -= cost
            ops[-1]["requests"][route.rank] -= 1
        elif roll < 0.60 and prefilling:
            seq_id = rng.choice(sorted(prefilling))
            hit = credited[seq_id]
            reused = rng.choice([hit, max(0, hit - block), rng.randrange(hit + 1)])
            stale = router.note_reuse(seq_id, reused)
            ops.append({"op": "reuse", "id": seq_id, "reused": reused, "stale": stale})
        elif roll < 0.80 and prefilling:
            seq_id = rng.choice(sorted(prefilling))
            prefilling.discard(seq_id)
            router.prefill_complete(seq_id)
            rank, cost = live[seq_id]
            tokens[rank] -= cost
            live[seq_id][1] = 0
            ops.append({"op": "complete", "id": seq_id})
        else:
            done = sorted(live) if aborts else sorted(set(live) - prefilling)
            if not done:
                continue
            seq_id = rng.choice(done)
            debts = router.release(seq_id)
            prefilling.discard(seq_id)
            rank, cost = live.pop(seq_id)
            reqs[rank] -= 1
            tokens[rank] -= cost
            for successor, (extra, retained) in debts.items():
                credited[successor] = retained
                if successor in live:
                    live[successor][1] += extra
                    tokens[live[successor][0]] += extra
            ops.append(
                {
                    "op": "release",
                    "id": seq_id,
                    "debts": sorted(
                        [successor, extra, retained]
                        for successor, (extra, retained) in debts.items()
                    ),
                }
            )
        ops[-1]["indexed_tokens"] = router.indexed_tokens
    return {
        "seed": seed,
        "ranks": ranks,
        "block": block,
        "tier": tier,
        "cap": cap,
        "request_token_equivalent": req_equiv,
        "ops": ops,
        "counters": router.index_counters(),
    }


def main() -> None:
    store = {
        "loads": True,
        "min_load_tokens": 512,
        "load_chunk_tokens": 256,
        "lowers_hbm_hit_to_chunk": True,
    }
    fine_store = {
        "loads": True,
        "min_load_tokens": 32,
        "load_chunk_tokens": 16,
        "lowers_hbm_hit_to_chunk": True,
    }
    plain_tier = {
        "loads": True,
        "min_load_tokens": 48,
        "load_chunk_tokens": 1,
        "lowers_hbm_hit_to_chunk": False,
    }
    no_tier = {
        "loads": False,
        "min_load_tokens": 0,
        "load_chunk_tokens": 1,
        "lowers_hbm_hit_to_chunk": False,
    }
    unbounded = 1 << 29
    scenarios = [
        scenario(1, 4, 16, fine_store, unbounded, 350),
        scenario(2, 8, 16, fine_store, unbounded, 350),
        scenario(3, 4, 64, store, unbounded, 350),
        scenario(4, 2, 16, plain_tier, unbounded, 300),
        scenario(5, 4, 16, no_tier, unbounded, 300),
        scenario(6, 3, 8, fine_store, unbounded, 400),
        # A budget of a few prompts: history is trimmed and evicted all along.
        scenario(7, 4, 16, fine_store, 4096, 400, aborts=False),
        scenario(8, 4, 16, no_tier, 2048, 400, aborts=False),
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"scenarios": scenarios}, separators=(",", ":")) + "\n")
    counts = {}
    for item in scenarios:
        for op in item["ops"]:
            key = op["op"] if op["op"] != "select" else op["outcome"]
            counts[key] = counts.get(key, 0) + 1
    stale = sum(op.get("stale", False) for item in scenarios for op in item["ops"])
    debts = sum(len(op.get("debts", ())) for item in scenarios for op in item["ops"])
    print(f"{OUT}: {len(scenarios)} scenarios, {counts}, stale {stale}, debts {debts}")


if __name__ == "__main__":
    main()
