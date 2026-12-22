# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The weight cache on device memory: a zero-byte device buffer, the daemon's
compaction of its caching allocator's segments, and what it leaves out for a
drafter that attaches to its target. The rest: test_weight_cache.py."""

from types import SimpleNamespace

import torch
from torch import nn

from atom.model_loader.weight_cache import export


def test_zero_byte_cuda_buffer_is_rebuilt_locally():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("e", torch.zeros(0, 5, device="cuda"))

    daemon = M()
    before = export.snapshot(daemon)
    daemon.e = torch.zeros(0, 5, device="cuda")  # loading replaced it
    exp = export.build_export(daemon, before, export.snapshot(daemon))
    exp["storages"] = export.share_storages(exp.pop("views"))
    assert exp["plan"][""]["buffers"]["e"].get("empty")  # no allocation to share
    client = M()
    export.apply_export(client, exp, torch.device("cuda"))
    assert client.e.shape == (0, 5) and client.e.is_cuda


def test_compact_moves_weights_out_of_segments_with_gaps():
    from atom.model_loader.weight_cache import daemon

    # Best fit in the shared allocator can place kept in a smaller hole
    # left by a previous test, leaving too little free space to compact.
    source_pool = torch.cuda.MemPool()
    with torch.cuda.use_mem_pool(source_pool):
        oversized = torch.empty(100 << 20, dtype=torch.uint8, device="cuda")
        del oversized
        kept = torch.arange(30 << 18, dtype=torch.float32, device="cuda")
        small = torch.ones(1000, device="cuda")
    kept_address = kept.data_ptr()
    (segment,) = (
        s
        for s in torch.cuda.memory_snapshot()
        if s["address"] <= kept_address < s["address"] + s["total_size"]
    )
    free_bytes = sum(b["size"] for b in segment["blocks"] if b["state"] == "inactive")
    assert free_bytes >= 20 << 20  # The minimum gap daemon._compact will move.
    views = {
        i: torch.empty(0, dtype=torch.uint8, device="cuda").set_(
            t.untyped_storage(), 0, (t.untyped_storage().nbytes(),), (1,)
        )
        for i, t in enumerate((kept, small))
    }
    expected = {k: v.cpu() for k, v in views.items()}
    pool = daemon._compact(views, "test")
    assert all(torch.equal(views[k].cpu(), expected[k]) for k in views)
    # Read the sizes before asserting so pytest never formats GPU storage.
    kept_bytes = kept.untyped_storage().nbytes()
    small_bytes = small.untyped_storage().nbytes()
    assert kept_bytes == 0
    assert small_bytes > 0
    del views, pool, source_pool


def test_daemon_leaves_out_what_attaching_replaces():
    """A drafter whose attach_to_target swaps its embedding for the target's:
    the daemon holds no copy of the drafter's own."""
    from atom.model_loader.weight_cache import daemon

    class Draft(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(64, 32, device="cuda")
            self.w = nn.Parameter(torch.zeros(32, device="cuda"), requires_grad=False)

    class Drafter:
        def __init__(self):
            self.model = Draft()

        def attach_to_target(self, target, loaded):
            del self.model.embed
            self.model.embed = target.embed

    d, target = Drafter(), Draft()
    before = export.snapshot(d.model)
    d.model.w.fill_(1.0)  # its load
    exp = export.build_export(d.model, before, export.snapshot(d.model))
    load = SimpleNamespace(drafter=d, model=d.model, loaded=set(), export=exp)
    assert daemon._leave_out_shared(load, target) == []
    assert set(exp["plan"]) == {""}
    assert list(exp["views"]) == [d.model.w.untyped_storage().data_ptr()]
