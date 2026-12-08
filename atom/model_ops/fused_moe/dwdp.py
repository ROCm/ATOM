# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DWDP: every DP engine keeps its EP slice of each layer's routed experts and
fetches the other slices from its peers before the layer runs.

At startup each engine exports its slices over CUDA IPC and maps its peers'
(`init_dwdp_runtime`, one collective on the DP group's CPU group). Every MoE
layer then runs once on a staging slot holding the layer's whole expert table
in global order -- the peers' slices, its own slice and its fused shared
expert -- which the copy streams filled while the layers before it ran
(`dwdp_experts`): two slots, the copies of the layer two runs on issued once a
layer lets go of its slot, one stream per peer so the copies land on all the
links at once. The pass is then the unsharded expert pass, with no mask: an
EP mask over a partial table does not map ids the same way on every aiter
MoE path.
"""

from __future__ import annotations

import logging
import os

import torch

logger = logging.getLogger("atom")

# The per-expert tensors a layer's experts read, in the order they are copied.
EXPERT_TENSORS = (
    "w13_weight",
    "w13_weight_scale",
    "w2_weight",
    "w2_weight_scale",
    "w13_bias",
    "w2_bias",
)
SLOTS = 2
# Forwards between two lines of the prefetch-stall log.
STATS_EVERY = 50

_RUNTIME: DWDPRuntime | None = None
# The DWDP MoE layers in construction order, which is the order they run in:
# a model wrapper (mono, SP) need not expose them through `modules()`.
_LAYERS: list = []


def register_dwdp_layer(layer) -> None:
    _LAYERS.append(layer)


def _open_here(rebuild, args, device: torch.device) -> torch.Tensor:
    """Rebuild a peer's IPC tensor on `device` instead of the GPU it lives on."""
    import inspect

    names = list(inspect.signature(rebuild).parameters)
    args = list(args)
    args[names.index("storage_device")] = device.index
    t = rebuild(*args)
    assert t.device == device, f"DWDP peer slice opened on {t.device}"
    return t


def table_rows(per_rank: int, world: int, shared: int) -> list[tuple[int, int, int]]:
    """Where each part of a layer's table lands in a staging slot, as
    (source, first expert, experts): peer `p`'s routed slice at block `p`,
    then the fused shared experts (source -1: this rank's own tail)."""
    rows = [(p, p * per_rank, per_rank) for p in range(world)]
    if shared:
        rows.append((-1, per_rank * world, shared))
    return rows


class DWDPRuntime:
    def __init__(self, layers, rank: int, world: int, device: torch.device, group):
        from torch.multiprocessing.reductions import reduce_tensor

        self.layers = layers
        self.rank, self.world, self.device = rank, world, device
        first = layers[0]
        self.per_rank = first.expert_layout.num_routed_physical // world
        self.local_experts = first.local_num_experts
        self.shared = self.local_experts - self.per_rank
        self.names = [n for n in EXPERT_TENSORS if getattr(first, n, None) is not None]

        # This rank's routed slice of every layer (its fused shared expert,
        # the table's tail, stays home), shared with the peers.
        own = []
        for i, layer in enumerate(layers):
            assert layer.local_num_experts == self.local_experts and all(
                getattr(layer, n).shape == getattr(first, n).shape for n in self.names
            ), "DWDP shares one staging layout across MoE layers"
            layer._dwdp_index = i
            own.append([reduce_tensor(self._routed(layer, n)) for n in self.names])
        handles = [None] * world
        torch.distributed.all_gather_object(handles, own, group=group)
        # Map the peers' slices as tensors of this GPU: a copy from a tensor
        # of another GPU runs on that GPU's stream, so every engine would keep
        # queues on all its peers, which time-slices their compute.
        self.peers = {
            p: [
                [_open_here(fn, args, device) for fn, args in layer]
                for layer in handles[p]
            ]
            for p in range(world)
            if p != rank
        }

        table = self.per_rank * world + self.shared
        self.slots = []
        for _ in range(SLOTS):
            slot = {}
            for n in self.names:
                src = getattr(first, n)
                rows = src.shape[0] // self.local_experts
                param = torch.nn.Parameter(
                    torch.empty(
                        (table * rows, *src.shape[1:]),
                        dtype=src.dtype,
                        device=device,
                    ),
                    requires_grad=False,
                )
                param.__dict__.update(src.__dict__)
                slot[n] = param
            self.slots.append(slot)

        # Staggered: rank r starts at r+1, so no source serves every rank first.
        self.order = [(rank + k) % world for k in range(1, world)]
        self.streams = {
            p: torch.cuda.Stream(device=device, priority=-1) for p in self.order
        }
        self.ready = [{p: torch.cuda.Event() for p in self.order} for _ in range(SLOTS)]
        self.consumed = [torch.cuda.Event() for _ in range(SLOTS)]
        # The layer each slot holds or is loading, and the runs so far.
        self.pending: list[int | None] = [None] * SLOTS
        self.runs = 0
        # (before, after) the compute stream's wait on a slot, read back only
        # when the log line is due: the time the copies were not hidden.
        self.waits: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []

        slot_bytes = sum(t.numel() * t.element_size() for t in self.slots[0].values())
        logger.info(
            "DWDP: rank %d of %d owns routed experts [%d, %d) of %d layers; "
            "staging %d x %.2f GiB",
            rank,
            world,
            rank * self.per_rank,
            (rank + 1) * self.per_rank,
            len(layers),
            SLOTS,
            slot_bytes / 2**30,
        )

    def _routed(self, layer, name: str) -> torch.Tensor:
        t = getattr(layer, name)
        rows = t.shape[0] // self.local_experts
        return t.narrow(0, 0, self.per_rank * rows)

    def _rows(self, name: str) -> int:
        return getattr(self.layers[0], name).shape[0] // self.local_experts

    def issue(self, i: int, s: int) -> None:
        """Fill slot `s` with layer `i`'s table once its last user let go: the
        peers' slices over their streams, this rank's slice and shared tail on
        the compute stream."""
        if self.pending[s] == i:
            return
        self.pending[s] = i
        layer = self.layers[i]
        for p in self.order:
            stream = self.streams[p]
            stream.wait_event(self.consumed[s])
            with torch.cuda.stream(stream):
                for n, src in zip(self.names, self.peers[p][i]):
                    rows = self._rows(n)
                    self.slots[s][n].narrow(
                        0, p * self.per_rank * rows, src.shape[0]
                    ).copy_(src, non_blocking=True)
            self.ready[s][p].record(stream)
        compute = torch.cuda.current_stream()
        compute.wait_event(self.consumed[s])
        for n in self.names:
            rows = self._rows(n)
            own = getattr(layer, n)
            dst = self.slots[s][n]
            dst.narrow(0, self.rank * self.per_rank * rows, self.per_rank * rows).copy_(
                own.narrow(0, 0, self.per_rank * rows), non_blocking=True
            )
            if self.shared:
                dst.narrow(
                    0, self.per_rank * self.world * rows, self.shared * rows
                ).copy_(
                    own.narrow(0, self.per_rank * rows, self.shared * rows),
                    non_blocking=True,
                )

    def run(self, layer, fn):
        """Layer runs alternate slots in the order they happen, across
        forwards too: layer i's run frees its slot for the layer two runs on,
        (i + 2) % layers, so the next forward's first layers load while this
        one's last run. A run that finds its slot holding another layer (a
        forward cut short) loads it there and then."""
        n_layers = len(self.layers)
        i = layer._dwdp_index
        s = self.runs % SLOTS
        self.issue(i, s)
        self.issue((i + 1) % n_layers, (s + 1) % SLOTS)
        compute = torch.cuda.current_stream()
        before = torch.cuda.Event(enable_timing=True)
        before.record(compute)
        for p in self.order:
            compute.wait_event(self.ready[s][p])
        after = torch.cuda.Event(enable_timing=True)
        after.record(compute)
        self.waits.append((before, after))
        saved = {n: layer._parameters[n] for n in self.names}
        saved_mask = layer._buffers["expert_mask"]
        try:
            layer._parameters.update(self.slots[s])
            layer._buffers["expert_mask"] = None
            out = fn()
        finally:
            layer._parameters.update(saved)
            layer._buffers["expert_mask"] = saved_mask
        self.consumed[s].record(compute)
        self.runs += 1
        self.issue((i + SLOTS) % n_layers, s)
        if self.runs % (STATS_EVERY * n_layers) == 0:
            self._log_stalls()
        return out

    def verify(self, group) -> None:
        """Stage every layer once and check each block of the slot against
        its owner's slice (sums of the bytes), before serving."""
        own = [
            [
                self._routed(layer, n).view(torch.uint8).sum(dtype=torch.int64).item()
                for n in self.names
            ]
            for layer in self.layers
        ]
        sums = [None] * self.world
        torch.distributed.all_gather_object(sums, own, group=group)
        bad = 0
        for i in range(len(self.layers)):
            s = i % SLOTS
            self.pending[s] = None
            self.issue(i, s)
            compute = torch.cuda.current_stream()
            for p in self.order:
                compute.wait_event(self.ready[s][p])
            for k, n in enumerate(self.names):
                rows = self._rows(n)
                for p in range(self.world):
                    got = (
                        self.slots[s][n]
                        .narrow(0, p * self.per_rank * rows, self.per_rank * rows)
                        .view(torch.uint8)
                        .sum(dtype=torch.int64)
                        .item()
                    )
                    bad += got != sums[p][i][k]
            self.consumed[s].record(compute)
        self.pending = [None] * SLOTS
        logger.info("DWDP verify: rank %d, %d mismatched blocks", self.rank, bad)
        assert bad == 0, f"DWDP staging mismatch on rank {self.rank}"

    def _log_stalls(self) -> None:
        """The copies' time the layers waited for, over the last forwards."""
        # Every pair must have completed; the newest is at most one layer old.
        self.waits[-1][1].synchronize()
        stalled = sum(a.elapsed_time(b) for a, b in self.waits)
        logger.info(
            "DWDP: rank %d waited %.1f ms for expert copies over %d forwards "
            "(%.2f ms per forward)",
            self.rank,
            stalled,
            STATS_EVERY,
            stalled / STATS_EVERY,
        )
        self.waits.clear()


def init_dwdp_runtime(device: torch.device) -> None:
    """Export this engine's expert slices, map its peers', and allocate the
    staging slots: before the warmup's memory profile, so the KV budget
    counts them. Every DP engine calls it at the same point of its startup."""
    from aiter.dist.parallel_state import get_dp_group

    global _RUNTIME
    layers = list(_LAYERS)
    if not layers:
        raise ValueError("--enable-dwdp: the model has no MoE layer to shard")
    group = get_dp_group()
    _RUNTIME = DWDPRuntime(
        layers, group.rank_in_group, group.world_size, device, group.cpu_group
    )
    torch.cuda.synchronize()
    if os.environ.get("ATOM_DWDP_VERIFY") == "1":
        _RUNTIME.verify(group.cpu_group)


def dwdp_experts(layer, fn):
    """`fn()` (the layer's expert pass) on its whole staged expert table."""
    assert _RUNTIME is not None, "DWDP runtime not initialized"
    return _RUNTIME.run(layer, fn)
