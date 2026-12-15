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
links at once. The pass is then the unsharded expert pass, with no mask and no
expert map: an EP mask over a partial table does not map ids the same way on
every aiter MoE path.
"""

from __future__ import annotations

import logging

import torch

from atom.utils import envs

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
# Static per-tensor activation scales: each EP slice holds the max over its own
# experts, and the whole table runs on one, so every rank takes the max of all.
INPUT_SCALES = ("w13_input_scale", "w2_input_scale")
SLOTS = 2
# Forwards between two lines of the prefetch-stall log (ATOM_DWDP_STATS).
STATS_EVERY = 50

_RUNTIME: DWDPRuntime | None = None
# The target model's DWDP MoE layers in construction order, which is the order
# they run in: a model wrapper need not expose them through `modules()`.
# Sealed once the target is built: a MoE layer built after it (a
# drafter's) would hold only its own slice with nothing staging the rest, so
# it is refused as it is built.
_LAYERS: list = []
_SEALED = False


def register_dwdp_layer(layer) -> None:
    if _SEALED:
        raise ValueError(
            "--enable-dwdp: a MoE layer was built after the target model (a "
            "drafter's?); only the target's MoE layers are staged"
        )
    _LAYERS.append(layer)


def seal_dwdp_layers() -> None:
    """The target model is built: a MoE layer built later is refused."""
    global _SEALED
    _SEALED = True


def _open_here(rebuild, args, device: torch.device) -> torch.Tensor:
    """Rebuild a peer's IPC tensor on `device` instead of the GPU it lives on."""
    import inspect

    names = list(inspect.signature(rebuild).parameters)
    if "storage_device" not in names:
        raise RuntimeError(
            "--enable-dwdp: torch's CUDA IPC rebuild takes no storage_device "
            f"(parameters {names}); peer slices cannot be mapped on this GPU"
        )
    args = list(args)
    args[names.index("storage_device")] = device.index
    t = rebuild(*args)
    if t.device != device:
        raise RuntimeError(f"DWDP peer slice opened on {t.device}, not {device}")
    return t


def table_rows(per_rank: int, world: int, shared: int) -> list[tuple[int, int, int]]:
    """Where each part of a layer's table lands in a staging slot, as
    (source, first expert, experts): peer `p`'s routed slice at block `p`,
    then the fused shared experts (source -1: this rank's own tail)."""
    rows = [(p, p * per_rank, per_rank) for p in range(world)]
    if shared:
        rows.append((-1, per_rank * world, shared))
    return rows


def routed_slice(routed: int, world: int, local: int, shared: int) -> int:
    """Routed experts per engine. The staged table puts peer `p`'s slice at
    block `p`, which holds only if every engine owns `routed // world` of
    them: EP gives a remainder to the last rank, and FusedMoE's assert that
    rules it out is gone under `python -O`."""
    per_rank, rest = divmod(routed, world)
    if rest or local != per_rank + shared:
        raise ValueError(
            f"--enable-dwdp: {routed} routed experts do not split evenly over "
            f"{world} engines (this one holds {local}, {shared} of them fused "
            "shared)"
        )
    return per_rank


def staged_names(layers) -> list[str]:
    """The per-expert tensors to stage, in `EXPERT_TENSORS` order. Every layer
    shares one staging layout, so every layer must hold the same tensors with
    the same shapes and dtypes: one a later layer adds (its own quant scale, a
    bias) would not be staged, and its kernel would read the local slice by
    global id."""

    def layout(layer):
        return {
            n: (tuple(t.shape), t.dtype)
            for n in EXPERT_TENSORS
            if (t := getattr(layer, n, None)) is not None
        }

    first = layout(layers[0])
    for layer in layers[1:]:
        if layout(layer) != first:
            raise ValueError(
                f"--enable-dwdp: MoE layer {getattr(layer, 'prefix', '?')} holds "
                f"expert tensors {layout(layer)}, "
                f"{getattr(layers[0], 'prefix', 'the first')} {first}; DWDP "
                "stages one layout for every layer"
            )
    return list(first)


def check_validated(layers) -> None:
    """DWDP is validated with MXFP4 experts only: another format's kernels may
    read tensors outside `EXPERT_TENSORS` or index them otherwise. The exact
    class: a subclass (e.g. the mega kernel's) may read other tensors."""
    from atom.model_ops.moe import Mxfp4MoEMethod

    for layer in layers:
        method = getattr(layer, "quant_method", None)
        if type(method) is not Mxfp4MoEMethod:
            name = "no quant method" if method is None else type(method).__name__
            raise TypeError(
                f"--enable-dwdp: MoE layer {getattr(layer, 'prefix', '?')} uses "
                f"{name}; DWDP is validated with MXFP4 experts only"
            )


def whole_table_scale(scale: torch.Tensor, value: float, local: int, table: int):
    """A static activation scale set to `value` for the whole staged table. A
    per-expert scale (one entry per local expert) gets one entry per staged
    expert, so it stays in range if a kernel reads it by expert id (whether an
    aiter path does is not established); a per-tensor scale keeps its shape."""
    if scale.dim() >= 1 and scale.shape[0] == local:
        return torch.full(
            (table, *scale.shape[1:]), value, dtype=scale.dtype, device=scale.device
        )
    return torch.full_like(scale, value)


class SlotSchedule:
    """Which layer each staging slot holds, by run count rather than layer
    index: layer i's run frees its slot for the layer `SLOTS` runs on, so the
    next forward's first layers load while this one's last run. A run that
    finds its slot holding another layer (a forward cut short) loads it there
    and then."""

    def __init__(self, n_layers: int, slots: int = SLOTS) -> None:
        self.n_layers, self.slots = n_layers, slots
        # The layer each slot holds or is loading, and the runs so far.
        self.pending: list[int | None] = [None] * slots
        self.runs = 0

    def claim(self, layer: int, slot: int) -> bool:
        """Whether `slot` must be (re)filled with `layer`, recording it."""
        if self.pending[slot] == layer:
            return False
        self.pending[slot] = layer
        return True

    def before(self, i: int) -> tuple[int, list[tuple[int, int]]]:
        """The slot run `i` uses, and the (layer, slot) loads to issue first:
        its own, then the next layer's into the other slot."""
        s = self.runs % self.slots
        loads = [((i + k) % self.n_layers, (s + k) % self.slots) for k in range(2)]
        return s, [(j, t) for j, t in loads if self.claim(j, t)]

    def after(self, i: int, s: int) -> tuple[int, int] | None:
        """The load slot `s` takes once run `i` let go of it, if any."""
        self.runs += 1
        j = (i + self.slots) % self.n_layers
        return (j, s) if self.claim(j, s) else None

    def forget(self) -> None:
        self.pending = [None] * self.slots


class DWDPRuntime:
    def __init__(self, layers, rank: int, world: int, device: torch.device, group):
        from torch.multiprocessing.reductions import reduce_tensor

        check_validated(layers)
        self.layers = layers
        self.rank, self.world, self.device = rank, world, device
        first = layers[0]
        self.local_experts = first.local_num_experts
        self.shared = first.num_fused_shared_experts
        self.per_rank = routed_slice(
            first.expert_layout.num_routed_physical,
            world,
            self.local_experts,
            self.shared,
        )
        self.names = staged_names(layers)
        for n in self.names:
            if getattr(first, n).shape[0] % self.local_experts:
                raise ValueError(
                    f"--enable-dwdp: {n} is not expert-major "
                    f"({tuple(getattr(first, n).shape)} over "
                    f"{self.local_experts} experts)"
                )
        self.rows = table_rows(self.per_rank, world, self.shared)

        # This rank's routed slice of every layer (its fused shared expert,
        # the table's tail, stays home), shared with the peers.
        own = []
        for i, layer in enumerate(layers):
            if layer.local_num_experts != self.local_experts:
                raise ValueError("DWDP shares one staging layout across MoE layers")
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
        self._share_input_scales(group, table)

        self.slots = []
        for _ in range(SLOTS):
            slot = {}
            for n in self.names:
                src = getattr(first, n)
                param = torch.nn.Parameter(
                    torch.empty(
                        (table * self._rows(n), *src.shape[1:]),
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
        # This rank's slice and shared tail, copied on the issuing stream.
        self.local_ready = [torch.cuda.Event() for _ in range(SLOTS)]
        self.consumed = [torch.cuda.Event() for _ in range(SLOTS)]
        self.schedule = SlotSchedule(len(layers))
        # (before, after) the compute stream's wait on a slot, recorded only
        # with ATOM_DWDP_STATS and read back when the log line is due: the time
        # the copies were not hidden.
        self.stats = envs.ATOM_DWDP_STATS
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
        return getattr(layer, name).narrow(0, 0, self.per_rank * self._rows(name))

    def _rows(self, name: str) -> int:
        return getattr(self.layers[0], name).shape[0] // self.local_experts

    def _share_input_scales(self, group, table: int) -> None:
        """Every rank's static activation scales become the max over all ranks',
        sized for the whole staged table (`whole_table_scale`)."""
        local = [
            [
                float(getattr(layer, n).max())
                for n in INPUT_SCALES
                if getattr(layer, n, None) is not None
            ]
            for layer in self.layers
        ]
        if not any(local):
            return
        every = [None] * self.world
        torch.distributed.all_gather_object(every, local, group=group)
        for i, layer in enumerate(self.layers):
            names = [n for n in INPUT_SCALES if getattr(layer, n, None) is not None]
            for k, n in enumerate(names):
                # In place: whatever holds the scale (a quant config built
                # before this runtime) sees the shared value too.
                scale = getattr(layer, n)
                scale.data = whole_table_scale(
                    scale.data, max(r[i][k] for r in every), self.local_experts, table
                )

    def issue(self, i: int, s: int) -> None:
        """Fill slot `s` with layer `i`'s table once its last user let go: the
        peers' slices over their streams, this rank's slice and shared tail on
        the compute stream."""
        layer = self.layers[i]
        for src, first, count in self.rows:
            if src < 0 or src == self.rank:
                continue
            stream = self.streams[src]
            stream.wait_event(self.consumed[s])
            with torch.cuda.stream(stream):
                for n, peer in zip(self.names, self.peers[src][i]):
                    rows = self._rows(n)
                    self.slots[s][n].narrow(0, first * rows, count * rows).copy_(
                        peer, non_blocking=True
                    )
            self.ready[s][src].record(stream)
        compute = torch.cuda.current_stream()
        compute.wait_event(self.consumed[s])
        for src, first, count in self.rows:
            if src not in (self.rank, -1):
                continue
            # This rank's slice is the head of its local table, the shared
            # experts its tail.
            local = 0 if src == self.rank else self.per_rank
            for n in self.names:
                rows = self._rows(n)
                self.slots[s][n].narrow(0, first * rows, count * rows).copy_(
                    getattr(layer, n).narrow(0, local * rows, count * rows),
                    non_blocking=True,
                )
        # `run` waits on it too: the load a forward's last layers issue is
        # consumed by the next forward, which need not be on this stream.
        self.local_ready[s].record(compute)

    def run(self, layer, fn, /, *args, **kwargs):
        i = getattr(layer, "_dwdp_index", None)
        if i is None:
            raise RuntimeError(
                "--enable-dwdp: a MoE layer outside the target model ran (a "
                "drafter's?); only the target's layers are staged"
            )
        s, loads = self.schedule.before(i)
        for j, t in loads:
            self.issue(j, t)
        compute = torch.cuda.current_stream()
        if self.stats:
            before = torch.cuda.Event(enable_timing=True)
            before.record(compute)
        for p in self.order:
            compute.wait_event(self.ready[s][p])
        compute.wait_event(self.local_ready[s])
        if self.stats:
            after = torch.cuda.Event(enable_timing=True)
            after.record(compute)
            self.waits.append((before, after))
        saved = {n: layer._parameters[n] for n in self.names}
        saved_buffers = {n: layer._buffers[n] for n in ("expert_mask", "expert_map")}
        try:
            layer._parameters.update(self.slots[s])
            layer._buffers.update(dict.fromkeys(saved_buffers))
            out = fn(*args, **kwargs)
        finally:
            layer._parameters.update(saved)
            layer._buffers.update(saved_buffers)
        self.consumed[s].record(compute)
        load = self.schedule.after(i, s)
        if load is not None:
            self.issue(*load)
        if self.stats and self.schedule.runs % (STATS_EVERY * len(self.layers)) == 0:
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
            self.schedule.forget()
            self.schedule.claim(i, s)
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
        self.schedule.forget()
        logger.info("DWDP verify: rank %d, %d mismatched blocks", self.rank, bad)
        if bad:
            raise RuntimeError(f"DWDP staging mismatch on rank {self.rank}")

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
    if envs.ATOM_DWDP_VERIFY:
        _RUNTIME.verify(group.cpu_group)


def dwdp_experts(layer, fn, /, *args, **kwargs):
    """`fn(*args, **kwargs)` (the layer's expert pass) on its whole staged
    expert table."""
    if _RUNTIME is None:
        raise RuntimeError("DWDP runtime not initialized")
    return _RUNTIME.run(layer, fn, *args, **kwargs)
