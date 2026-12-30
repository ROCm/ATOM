# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DWDP: every DP engine keeps its EP slice of each layer's routed experts and
fetches the other slices from its peers before the layer runs.

At startup each engine exports its slices over CUDA IPC and maps its peers'
(`init_dwdp_runtime`, one collective on the DP group's CPU group), then binds
each target MoE layer's expert pass (`FusedMoE.expert_pass`) to
`DWDPRuntime.run`. Every MoE layer then runs once on a staging slot holding
the layer's whole expert table in global order -- the peers' slices, its own
slice and its fused shared expert -- which the copy streams filled while the
layers before it ran: two slots, the copies of the layer two runs on issued
once a layer lets go of its slot, one stream per peer so the copies land on
all the links at once. The pass is then the unsharded expert pass, with no
mask and no expert map: an EP mask over a partial table does not map ids the
same way on every aiter MoE path.
"""

from __future__ import annotations

import logging
import os
import re
from functools import partial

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
# Whether ROCr takes the driver's recommended SDMA engine for a GPU-to-GPU
# copy, and how many hardware queues HIP spreads a process's streams over, both
# read once, as a process opens the GPU (`dwdp_worker_env`).
SDMA_ENGINE_ENV = "HSA_ENABLE_SDMA_RECOMMENDED_ENG"
HW_QUEUES_ENV = "GPU_MAX_HW_QUEUES"

# The decoder layer a MoE layer's prefix names (`model.layers.<i>.mlp.experts`).
_LAYER_INDEX = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def sdma_engine_default() -> str:
    """`HSA_ENABLE_SDMA_RECOMMENDED_ENG` for the expert pulls: `1` where HIP
    picks an SDMA engine for every GPU-to-GPU copy, `0` where a stream keeps its
    first one (HIP 7.2, ROCm 7.2.4, and older).

    With `0` a newer HIP (ROCm/rocm-systems#2559) takes, per copy, the lowest
    engine no stream holds, the copying stream's own counted as held. A layer's
    tensors alternate large and small, so the large ones of all the peers land
    on one engine and the pulls run one after another. `1` gives each peer the
    engine the driver recommends for that pair of GPUs. On HIP 7.2, `1` made two
    of four MI355X pull at about 60% of the speed of `0`. #2559 is in the HIP
    runtime (clr) that torch ships with, so torch's HIP version decides."""
    hip = tuple(int(v) for v in torch.version.hip.split(".")[:2])
    return "0" if hip <= (7, 2) else "1"


def dwdp_hw_queues(data_parallel_size: int) -> int:
    """The hardware queues a DWDP model runner needs: one per stream that waits
    on the expert pulls, the forward's and one per peer, plus one for any
    other. HIP in ROCm 10.3 gives high-priority streams no queues of their own
    (`DEBUG_HIP_IGNORE_STREAM_PRIORITY`); with fewer, a pull queues behind
    another peer's wait, and work on another stream behind the forward."""
    return data_parallel_size + 1


def dwdp_worker_env(data_parallel_size: int) -> dict[str, str]:
    """What a DWDP model runner starts with on top of
    `process_env.gpu_worker_env`: `sdma_engine_default`, and `dwdp_hw_queues` or
    HIP's own four if that is more. A launcher value is passed on unchanged."""
    queues = max(envs.HIP_DEFAULT_HW_QUEUES, dwdp_hw_queues(data_parallel_size))
    return {
        SDMA_ENGINE_ENV: os.environ.get(SDMA_ENGINE_ENV, sdma_engine_default()),
        HW_QUEUES_ENV: os.environ.get(HW_QUEUES_ENV, str(queues)),
    }


def _moe_layers(model) -> list:
    """`model`'s FusedMoE layers, in module order. By the attribute every
    FusedMoE sets, not `isinstance`: `FusedMoE` is the plugin-mode lazy
    wrapper, a subclass the built layers are not instances of."""
    return [m for m in model.modules() if hasattr(m, "expert_pass")]


def staged_layers(runner) -> list:
    """The target model's MoE layers in the order they run: by the decoder
    layer index each prefix names. A drafter's MoE layer is refused: it would
    hold one EP slice with nothing staging the rest."""
    layers = _moe_layers(runner.model)
    # Read plainly: called before the drafter is built, this fails rather
    # than skip the check.
    drafter = runner.drafter if runner.config.speculative_config else None
    if drafter is not None:
        target = set(map(id, layers))
        own = [m for m in _moe_layers(drafter.model) if id(m) not in target]
        if own:
            raise ValueError(
                f"--enable-dwdp: the drafter's MoE layer {own[0].prefix} would "
                "hold one EP slice with nothing staging the rest; only the "
                "target's MoE layers are staged"
            )
    if not layers:
        raise ValueError("--enable-dwdp: the model has no MoE layer to shard")

    def index(layer) -> int:
        found = _LAYER_INDEX.search(layer.prefix)
        if found is None:
            raise ValueError(
                f"--enable-dwdp: MoE layer {layer.prefix!r} names no decoder "
                "layer, so where it runs in the forward is unknown"
            )
        return int(found.group(1))

    return sorted(layers, key=index)


def _open_here(rebuild, args, device: torch.device) -> torch.Tensor:
    """Rebuild a peer's IPC tensor on `device` instead of the GPU it lives on:
    `reduce_tensor` returns torch's `rebuild_cuda_tensor` with its arguments
    in parameter order, the 7th its `storage_device`, the GPU the storage's
    IPC handle is opened on."""
    tensor_cls, size, stride, offset, storage_cls, dtype, _, *rest = args
    t = rebuild(
        tensor_cls, size, stride, offset, storage_cls, dtype, device.index, *rest
    )
    if t.device != device:
        raise RuntimeError(
            f"--enable-dwdp: a peer's expert slice opened on {t.device}, not "
            f"{device}; torch's rebuild_cuda_tensor no longer takes "
            "storage_device 7th"
        )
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
                f"--enable-dwdp: MoE layer {layer.prefix} holds expert tensors "
                f"{layout(layer)}, {layers[0].prefix} {first}; DWDP stages one "
                "layout for every layer"
            )
    return list(first)


def check_validated(layers) -> None:
    """DWDP is validated with MXFP4 experts only: another format's kernels may
    read tensors outside `EXPERT_TENSORS` or index them otherwise. The exact
    class: a subclass (e.g. the mega kernel's) may read other tensors."""
    from atom.model_ops.moe import Mxfp4MoEMethod

    for layer in layers:
        if type(layer.quant_method) is not Mxfp4MoEMethod:
            raise TypeError(
                f"--enable-dwdp: MoE layer {layer.prefix} uses "
                f"{type(layer.quant_method).__name__}; DWDP is validated with "
                "MXFP4 experts only"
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
        for layer in layers:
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
        the issuing (compute) stream. Every stream first waits for
        `consumed[s]`. The local copy stays in line with the compute: on its
        own stream it overlaps the expert GEMMs and slowed cold prefill ~9%."""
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

    def run(self, i: int, layer, fn, /, *args, **kwargs):
        """`fn(*args, **kwargs)`, layer `i`'s expert pass, on its whole staged
        table. Bound per layer by `init_dwdp_runtime`."""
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
        its owner's slice, and the shared tail against this rank's own (sums
        of the bytes), before serving."""

        def byte_sum(t: torch.Tensor) -> int:
            return t.view(torch.uint8).sum(dtype=torch.int64).item()

        own = [
            [byte_sum(self._routed(layer, n)) for n in self.names]
            for layer in self.layers
        ]
        sums = [None] * self.world
        torch.distributed.all_gather_object(sums, own, group=group)
        tail = self.per_rank * self.world
        bad = 0
        for i, layer in enumerate(self.layers):
            s = i % SLOTS
            self.schedule.forget()
            self.schedule.claim(i, s)
            self.issue(i, s)
            compute = torch.cuda.current_stream()
            for p in self.order:
                compute.wait_event(self.ready[s][p])
            compute.wait_event(self.local_ready[s])
            for k, n in enumerate(self.names):
                rows = self._rows(n)
                slot, width = self.slots[s][n], self.per_rank * rows
                for p in range(self.world):
                    bad += byte_sum(slot.narrow(0, p * width, width)) != sums[p][i][k]
                if self.shared:
                    count = self.shared * rows
                    staged = byte_sum(slot.narrow(0, tail * rows, count))
                    bad += staged != byte_sum(getattr(layer, n).narrow(0, width, count))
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


def init_dwdp_runtime(runner) -> DWDPRuntime:
    """Export this engine's expert slices, map its peers', allocate the
    staging slots and bind every target MoE layer's expert pass to the staged
    one: once the model and its drafter are built, before the warmup's memory
    profile, so the KV budget counts the slots. Every DP engine calls it at
    the same point of its startup."""
    from aiter.dist.parallel_state import get_dp_group

    layers = staged_layers(runner)
    for layer in layers:
        if layer.expert_pass != layer._run_experts:
            raise RuntimeError(
                f"--enable-dwdp: MoE layer {layer.prefix}'s expert pass is "
                "already rebound; the runtime is initialized once"
            )
    group = get_dp_group()
    runtime = DWDPRuntime(
        layers, group.rank_in_group, group.world_size, runner.device, group.cpu_group
    )
    for i, layer in enumerate(layers):
        layer.expert_pass = partial(runtime.run, i, layer, layer.expert_pass)
    torch.cuda.synchronize()
    if envs.ATOM_DWDP_VERIFY:
        runtime.verify(group.cpu_group)
    return runtime
