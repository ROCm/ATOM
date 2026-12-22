# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`DWDPRuntime.run` on one GPU: same-device tensors stand in for the peers'
IPC slices. The CPU half of DWDP is `tests/test_dwdp.py`."""

import types

import pytest
import torch

from atom.model_ops.fused_moe import dwdp

# Long enough for an unordered copy to land before the slowed work reads.
SLOW = 200_000_000


def _gpu_runtime(n_layers=1):
    """A runtime over `n_layers` layers, each with its own whole table (layer
    i's entries offset by 100 * i). Returns it, the layers, their whole
    tables and their own tensors."""
    world, per, shared, rank, rows = 4, 2, 1, 1, 3
    base = torch.arange(world * per + shared, device="cuda").repeat_interleave(rows)
    fulls = [(base + 100 * i).view(-1, 1).float() for i in range(n_layers)]

    def own(full):
        return torch.cat(
            [
                full[rank * per * rows : (rank + 1) * per * rows],
                full[world * per * rows :],
            ]
        )

    class Layer(torch.nn.Module):
        def __init__(self, local):
            super().__init__()
            self.w13_weight = torch.nn.Parameter(local.clone(), requires_grad=False)
            self.register_buffer("expert_mask", torch.ones(1))
            self.register_buffer("expert_map", torch.zeros(1))

    locals_ = [own(full) for full in fulls]
    layers = [Layer(local) for local in locals_]
    rt = object.__new__(dwdp.DWDPRuntime)
    rt.layers, rt.rank, rt.world, rt.device = layers, rank, world, base.device
    rt.per_rank, rt.local_experts, rt.shared = per, per + shared, shared
    rt.names = ["w13_weight"]
    rt.rows = dwdp.table_rows(per, world, shared)
    rt.peers = {
        p: [[full[p * per * rows : (p + 1) * per * rows]] for full in fulls]
        for p in range(world)
        if p != rank
    }
    rt.slots = [
        {
            "w13_weight": torch.nn.Parameter(
                torch.empty_like(fulls[0]), requires_grad=False
            )
        }
        for _ in range(dwdp.SLOTS)
    ]
    rt.order = [p for p in range(world) if p != rank]
    rt.streams = {p: torch.cuda.Stream() for p in rt.order}
    rt.ready = [{p: torch.cuda.Event() for p in rt.order} for _ in range(dwdp.SLOTS)]
    rt.local_ready = [torch.cuda.Event() for _ in range(dwdp.SLOTS)]
    rt.consumed = [torch.cuda.Event() for _ in range(dwdp.SLOTS)]
    rt.schedule = dwdp.SlotSchedule(n_layers)
    rt.stats, rt.waits = False, []
    # The tables above are written on the default stream and read by the peer
    # copy streams, which do not wait for it. `init_dwdp_runtime` synchronizes
    # the same way after mapping the peers, before the first run.
    torch.cuda.synchronize()
    return rt, layers, fulls, locals_


def _record_waits(monkeypatch):
    """Every `Stream.wait_event` call, as (stream, event)."""
    waited = []
    wait_event = torch.cuda.Stream.wait_event

    def record(stream, event):
        waited.append((stream, event))
        return wait_event(stream, event)

    monkeypatch.setattr(torch.cuda.Stream, "wait_event", record)
    return waited


def test_a_run_sees_the_whole_table_and_no_ep_map():
    """The expert pass sees every rank's slice in global order plus the shared
    tail, with no EP mask or map, and the layer gets its own tensors back
    afterwards."""
    rt, (layer,), (full,), (local,) = _gpu_runtime()
    seen = {}

    def expert_pass(*args, **kwargs):
        seen["table"] = layer.w13_weight.clone()
        seen["mask"], seen["map"] = layer.expert_mask, layer.expert_map
        seen["args"] = args, kwargs
        return 0

    for _ in range(3):
        rt.run(0, layer, expert_pass, 1, shared_add=2)
        torch.cuda.synchronize()
        assert torch.equal(seen["table"], full)
        assert seen["mask"] is None and seen["map"] is None
        assert seen["args"] == ((1,), {"shared_add": 2})
    assert torch.equal(layer.w13_weight, local)
    assert layer.expert_mask is not None and layer.expert_map is not None


def test_a_slow_pass_never_sees_the_next_load(monkeypatch):
    """A run hands its slot to the layer two runs on as soon as it is issued;
    every copy (each peer's on its stream, this rank's own on the compute
    stream) must wait for the run to let go of the slot (`consumed`), or a
    pass still running reads the next layer's bytes. The passes are slowed so
    an unordered copy lands first; whether the streams overlap depends on the
    HW queue mapping, so the waits themselves are checked too."""
    n = 3
    rt, layers, fulls, _ = _gpu_runtime(n)
    waited = _record_waits(monkeypatch)
    seen = []

    def slow_pass(layer):
        torch.cuda._sleep(SLOW)
        seen.append(layer.w13_weight.clone())
        return 0

    for _ in range(2):
        for i, layer in enumerate(layers):
            rt.run(i, layer, slow_pass, layer)
    torch.cuda.synchronize()
    assert len(seen) == 2 * n
    for k, table in enumerate(seen):
        assert torch.equal(table, fulls[k % n]), f"run {k} saw another layer"
    compute = torch.cuda.current_stream().cuda_stream
    for s in range(dwdp.SLOTS):
        for stream in rt.streams.values():
            assert any(
                st is stream and ev is rt.consumed[s] for st, ev in waited
            ), f"a peer copy into slot {s} does not wait for its last run"
        assert any(
            st.cuda_stream == compute and ev is rt.consumed[s] for st, ev in waited
        ), f"the local copy into slot {s} does not wait for its last run"


def test_verify_checks_the_shared_tail_too(monkeypatch):
    """`verify` passes a faithful staging and fails one whose shared-expert
    tail (this rank's own, not a peer's) came out wrong."""
    rt, _, (full,), _ = _gpu_runtime()
    width = rt.per_rank * rt._rows("w13_weight")

    def byte_sum(t):
        return int(t.view(torch.uint8).sum(dtype=torch.int64))

    owners = [[[byte_sum(full[p * width : (p + 1) * width])]] for p in range(rt.world)]

    def gather(out, own, group=None):
        out[:] = owners

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    rt.verify(None)
    issue = rt.issue

    def corrupt_tail(i, s):
        issue(i, s)
        rt.slots[s]["w13_weight"].data[-1:].add_(1)
        rt.local_ready[s].record()

    monkeypatch.setattr(rt, "issue", corrupt_tail)
    with pytest.raises(RuntimeError, match="staging mismatch"):
        rt.verify(None)


def test_the_constructor_maps_the_peers_here_and_slots_keep_param_attrs(
    monkeypatch,
):
    """The real constructor, world 2: this rank's slices go out through
    `reduce_tensor` and the peer's come back through `_open_here`. One process
    plays both ranks, and a process cannot open its own IPC handle, so the
    peer's handles keep `reduce_tensor`'s real arguments but a rebuild that
    records the device it is asked for and returns the slice. The peer slices
    are opened on this GPU, the staging slots carry the attributes the kernels
    read off the parameter (`is_shuffled`), and a run sees the whole table
    with them."""
    from torch.multiprocessing.reductions import reduce_tensor

    from atom.model_ops.moe import Mxfp4MoEMethod

    world, per, shared, rows, n = 2, 2, 1, 3, 2
    device = torch.device("cuda", torch.cuda.current_device())
    base = torch.arange(world * per + shared, device=device).repeat_interleave(rows)
    fulls = [(base + 100 * i).view(-1, 1).float() for i in range(n)]

    def own(full, rank):
        return torch.cat(
            [
                full[rank * per * rows : (rank + 1) * per * rows],
                full[world * per * rows :],
            ]
        )

    class Layer(torch.nn.Module):
        def __init__(self, i, local):
            super().__init__()
            self.prefix = f"model.layers.{i}.mlp.experts"
            self.quant_method = object.__new__(Mxfp4MoEMethod)
            self.local_num_experts = per + shared
            self.num_fused_shared_experts = shared
            self.expert_layout = types.SimpleNamespace(num_routed_physical=world * per)
            self.w13_weight = torch.nn.Parameter(local.clone(), requires_grad=False)
            self.w13_weight.is_shuffled = True
            self.register_buffer("expert_mask", torch.ones(1))
            self.register_buffer("expert_map", torch.zeros(1))

    layers = [Layer(i, own(full, 0)) for i, full in enumerate(fulls)]
    peer = [Layer(i, own(full, 1)) for i, full in enumerate(fulls)]
    opened_on = []

    def handle(peer_slice):
        def rebuild(*args):
            opened_on.append(args[6])
            return peer_slice

        return rebuild, reduce_tensor(peer_slice)[1]

    peer_handles = [
        [handle(layer.w13_weight.narrow(0, 0, per * rows))] for layer in peer
    ]

    def gather(out, mine, group=None):
        out[:] = [mine, peer_handles]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    rt = dwdp.DWDPRuntime(layers, 0, world, device, None)

    assert opened_on == [device.index] * n
    for i, full in enumerate(fulls):
        (t,) = rt.peers[1][i]
        assert t.device == device
        assert torch.equal(t, full[per * rows : 2 * per * rows])
    for slot in rt.slots:
        assert slot["w13_weight"].is_shuffled is True
    seen = []

    def expert_pass(layer):
        seen.append((layer.w13_weight.clone(), layer.w13_weight.is_shuffled))
        return 0

    for i, layer in enumerate(layers):
        rt.run(i, layer, expert_pass, layer)
    torch.cuda.synchronize()
    for (table, shuffled), full in zip(seen, fulls):
        assert torch.equal(table, full) and shuffled is True


def test_a_load_issued_on_another_stream_is_waited_for(monkeypatch):
    """A forward's last layers issue the next forward's first loads on their
    stream, and the next forward may run on another: it must wait for every
    copy, each peer's on its own stream and this rank's slice and shared tail
    on the issuing one. The copies are held back so an unordered read sees
    the unfilled slot; whether the streams overlap depends on the HW queue
    mapping, so the waits themselves are checked too."""
    rt, (layer,), (full,), _ = _gpu_runtime()
    waited = _record_waits(monkeypatch)
    for slot in rt.slots:
        slot["w13_weight"].data.fill_(-1)
    # The fill runs on the default stream, unordered with the copy streams:
    # let it land first, or a late fill overwrites a peer's copied slice.
    torch.cuda.synchronize()
    issuing, running = torch.cuda.Stream(), torch.cuda.Stream()
    rt.schedule.claim(0, 0)
    for stream in (issuing, rt.streams[rt.order[0]]):
        with torch.cuda.stream(stream):
            torch.cuda._sleep(SLOW)
    with torch.cuda.stream(issuing):
        rt.issue(0, 0)
    seen = {}
    waited.clear()
    with torch.cuda.stream(running):
        rt.run(0, layer, lambda: seen.setdefault("table", layer.w13_weight.clone()))
    torch.cuda.synchronize()
    assert any(ev is rt.local_ready[0] for _, ev in waited)
    for p in rt.order:
        assert any(ev is rt.ready[0][p] for _, ev in waited), f"peer {p}"
    assert torch.equal(seen["table"], full)
