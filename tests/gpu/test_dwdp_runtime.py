# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`DWDPRuntime.run` on one GPU: same-device tensors stand in for the peers'
IPC slices. The CPU half of DWDP is `tests/test_dwdp.py`."""

import torch

from atom.model_ops.fused_moe import dwdp


def _gpu_runtime():
    """A one-layer runtime. Returns it, the layer, the whole table and the
    layer's own tensor."""
    world, per, shared, rank, rows = 4, 2, 1, 1, 3
    full = torch.arange(world * per + shared, device="cuda").repeat_interleave(rows)
    full = full.view(-1, 1).float()
    local = torch.cat(
        [full[rank * per * rows : (rank + 1) * per * rows], full[world * per * rows :]]
    )

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w13_weight = torch.nn.Parameter(local.clone(), requires_grad=False)
            self.register_buffer("expert_mask", torch.ones(1))
            self.register_buffer("expert_map", torch.zeros(1))

    layer = Layer()
    rt = object.__new__(dwdp.DWDPRuntime)
    rt.layers, rt.rank, rt.world, rt.device = [layer], rank, world, full.device
    rt.per_rank, rt.local_experts, rt.shared = per, per + shared, shared
    rt.names = ["w13_weight"]
    rt.rows = dwdp.table_rows(per, world, shared)
    layer._dwdp_index = 0
    rt.peers = {
        p: [[full[p * per * rows : (p + 1) * per * rows]]]
        for p in range(world)
        if p != rank
    }
    rt.slots = [
        {"w13_weight": torch.nn.Parameter(torch.empty_like(full), requires_grad=False)}
        for _ in range(2)
    ]
    rt.order = [p for p in range(world) if p != rank]
    rt.streams = {p: torch.cuda.Stream() for p in rt.order}
    rt.ready = [{p: torch.cuda.Event() for p in rt.order} for _ in range(2)]
    rt.local_ready = [torch.cuda.Event() for _ in range(2)]
    rt.consumed = [torch.cuda.Event() for _ in range(2)]
    rt.schedule = dwdp.SlotSchedule(1)
    rt.stats, rt.waits = False, []
    return rt, layer, full, local


def test_a_run_sees_the_whole_table_and_no_ep_map():
    """The expert pass sees every rank's slice in global order plus the shared
    tail, with no EP mask or map, and the layer gets its own tensors back
    afterwards."""
    rt, layer, full, local = _gpu_runtime()
    seen = {}

    def expert_pass(*args, **kwargs):
        seen["table"] = layer.w13_weight.clone()
        seen["mask"], seen["map"] = layer.expert_mask, layer.expert_map
        seen["args"] = args, kwargs
        return 0

    for _ in range(3):
        rt.run(layer, expert_pass, 1, shared_add=2)
        torch.cuda.synchronize()
        assert torch.equal(seen["table"], full)
        assert seen["mask"] is None and seen["map"] is None
        assert seen["args"] == ((1,), {"shared_add": 2})
    assert torch.equal(layer.w13_weight, local)
    assert layer.expert_mask is not None and layer.expert_map is not None


def test_a_load_issued_on_another_stream_is_waited_for(monkeypatch):
    """A forward's last layers issue the next forward's first loads on their
    stream, and the next forward may run on another: it must wait for this
    rank's slice and shared tail, copied on the issuing stream. Whether the
    two streams overlap depends on the HW queue mapping, so the wait itself is
    checked too."""
    rt, layer, full, _ = _gpu_runtime()
    waited = []
    wait_event = torch.cuda.Stream.wait_event

    def record(stream, event):
        waited.append(event)
        return wait_event(stream, event)

    monkeypatch.setattr(torch.cuda.Stream, "wait_event", record)
    for slot in rt.slots:
        slot["w13_weight"].data.fill_(-1)
    issuing, running = torch.cuda.Stream(), torch.cuda.Stream()
    rt.schedule.claim(0, 0)
    with torch.cuda.stream(issuing):
        # Holds the local copy back well past the peers' copies.
        torch.cuda._sleep(200_000_000)
        rt.issue(0, 0)
    seen = {}
    waited.clear()
    with torch.cuda.stream(running):
        rt.run(layer, lambda: seen.setdefault("table", layer.w13_weight.clone()))
    torch.cuda.synchronize()
    assert any(e is r for e in waited for r in rt.local_ready)
    assert torch.equal(seen["table"], full)
