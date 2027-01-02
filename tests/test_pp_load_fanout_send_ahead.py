# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""`PPLoadFanout._send_ahead`'s one union test per load against a scan of
every footprint, load by load, on random batches in flight and loads."""

import random
from types import SimpleNamespace

from aiter_stub import stubbed_aiter

with stubbed_aiter():
    from atom.kv_transfer.disaggregation.multi.multi_connector import (
        MultiConnectorMetadata,
    )
    from atom.kv_transfer.offload.metadata import LMCacheOffloadMetadata
    from atom.kv_transfer.offload.pp_load_fanout import (
        Footprint,
        PPLoadFanout,
        load_id,
        offload_metas,
    )


def picked_per_footprint(meta, prints) -> list[frozenset]:
    """What a scan of each footprint picks, offload by offload."""
    out = []
    for offload in offload_metas(meta):
        slots = {rid: slot for rid, _h, slot in offload.state_loads}
        out.append(
            frozenset(
                load_id(r)
                for r in offload.requests
                if r.load_spec is not None
                and not any(
                    slots.get(r.req_id, -1) in fp.slots
                    or bool(fp.units and not fp.units.isdisjoint(r.block_ids))
                    for fp in prints
                )
            )
        )
    return out


def random_case(rng: random.Random):
    prints = [
        Footprint(
            rows=(),
            slots=frozenset(rng.sample(range(64), rng.randrange(4))),
            units=frozenset(rng.sample(range(5000), rng.choice([0, 0, 5, 160]))),
        )
        for _ in range(rng.randrange(17))
    ]
    offloads = []
    for _ in range(rng.choice([1, 1, 2])):
        meta = LMCacheOffloadMetadata()
        for r in range(rng.randrange(6)):
            meta.requests.append(
                SimpleNamespace(
                    req_id=f"r{r}",
                    load_spec=None if rng.random() < 0.2 else object(),
                    load_operation=None if rng.random() < 0.5 else ("op", r),
                    block_ids=rng.sample(range(5000), rng.randrange(400)),
                )
            )
            if rng.random() < 0.5:
                meta.state_loads.append((f"r{r}", 0, rng.randrange(64)))
        offloads.append(meta)
    meta = offloads[0] if len(offloads) == 1 else MultiConnectorMetadata(offloads)
    return meta, prints


def test_send_ahead_picks_what_the_per_footprint_scan_picked():
    rng = random.Random(1)
    fanout = PPLoadFanout.__new__(PPLoadFanout)
    fanout._socks = []
    picked = 0
    for _ in range(3000):
        meta, prints = random_case(rng)
        want = picked_per_footprint(meta, prints)
        fanout._send_ahead(meta, prints)
        assert [o.fanned_out_loads for o in offload_metas(meta)] == want
        picked += sum(map(len, want))
    assert picked > 1000
