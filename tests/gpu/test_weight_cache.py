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


def test_compact_moves_weights_out_of_segments_with_gaps(monkeypatch):
    from atom.model_loader.weight_cache import daemon

    kept = torch.arange(30 << 18, dtype=torch.float32, device="cuda")
    small = torch.ones(1000, device="cuda")
    views = {
        i: torch.empty(0, dtype=torch.uint8, device="cuda").set_(
            t.untyped_storage(), 0, (t.untyped_storage().nbytes(),), (1,)
        )
        for i, t in enumerate((kept, small))
    }
    expected = {k: v.cpu() for k, v in views.items()}

    # The allocator can reuse a different cached block, depending on the worker's
    # preceding tests. Control the segment layout while exercising real GPU copies.
    device = torch.cuda.current_device()
    segments = [
        {
            "device": device,
            "blocks": [
                {"state": "active_allocated", "address": tensor.data_ptr()},
                {"state": "inactive", "size": free_bytes},
            ],
        }
        for tensor, free_bytes in ((kept, 70 << 20), (small, 1 << 20))
    ]
    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "memory_snapshot", lambda: segments)
        pool = daemon._compact(views, "test")

    assert all(torch.equal(views[k].cpu(), expected[k]) for k in views)
    assert kept.untyped_storage().nbytes() == 0  # moved out of the 70 MiB gap
    assert small.untyped_storage().nbytes() > 0  # no gap worth moving it for
    del views, pool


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
