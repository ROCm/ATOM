# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CUDA-graph-safe MoE route capture indexed by physical KV slots.

Matches the vLLM ``enable_return_routed_experts`` contract: scatter logical
expert ids into ``buffer[slot, layer, :]`` in the forward's last MoE layer, one
write for all of them, then gather this step's slots back in batch token order and hand the scheduler one
``RoutedExpertsPatch`` per step. A prefix-cache hit adds the cached prefix's
slots to the first step that forwards the request.
"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Sequence as AbcSequence
from typing import Any, NamedTuple

import numpy as np
import torch

from atom.model_ops.attentions.token_layout.slots import slot_mapping
from atom.utils.forward_context import get_forward_context

# The FusedMoE attribute holding its `RoutesBinding`. Bound with the KV cache
# and cleared with it on sleep.
ROUTES_BINDING_ATTR = "routed_experts_binding"

# Missed captures read as this, never as a valid expert id.
UNCAPTURED = -1
# The GPU capture buffer's element type; the KV pool budget is sized from it.
# int32 on purpose: routing's `topk_ids` are int32, so each layer's capture is a
# plain scatter, where int16 would add a cast kernel per MoE layer per forward.
# The exported routes are int16: the gather casts before the copy to the host.
# The cost is `layers * top_k * 4` bytes per KV slot.
CAPTURE_DTYPE = torch.int32
# Rows gathered at once. A prefix-cache hit asks for its whole cached prefix in
# one step; this bounds the int32 temporary of casting it to int16.
GATHER_CHUNK_ROWS = 16384


class RoutedExpertsPatch(NamedTuple):
    """One step's routes for every request it forwarded.

    Segment ``j`` is request ``req_ids[j]``'s rows for token positions
    ``[starts[j], starts[j] + offsets[j+1] - offsets[j])``. Segments apply in
    order, so a prefix-hit segment precedes the same request's step segment.
    ``rows`` is the device gather until the token copy moves it to the host;
    the scheduler receives it as a numpy array. ``epochs[j]`` is the request's
    ``RequestRoutes.epoch`` when the step was scheduled; None means all 0.
    """

    req_ids: np.ndarray
    starts: np.ndarray
    offsets: np.ndarray
    rows: np.ndarray | torch.Tensor
    epochs: np.ndarray | None = None


def merge_routed_patches(patches: list[RoutedExpertsPatch]) -> RoutedExpertsPatch:
    """One host patch holding ``patches``' segments in order, oldest step first."""
    if len(patches) == 1:
        p = patches[0]
        return p._replace(rows=np.asarray(p.rows))
    offsets = [patches[0].offsets]
    for p in patches[1:]:
        offsets.append(p.offsets[1:] + offsets[-1][-1])
    epochs = None
    if any(p.epochs is not None for p in patches):
        epochs = np.concatenate(
            [
                np.zeros(len(p.req_ids), np.int64) if p.epochs is None else p.epochs
                for p in patches
            ]
        )
    return RoutedExpertsPatch(
        np.concatenate([p.req_ids for p in patches]),
        np.concatenate([p.starts for p in patches]),
        np.concatenate(offsets),
        np.concatenate([np.asarray(p.rows) for p in patches]),
        epochs,
    )


def is_fused_moe_module(module: Any) -> bool:
    """True for a real FusedMoE, including LazyMoEWrapper instances.

    ``FusedMoEDecoratorForPluginMode`` replaces ``FusedMoE``, in every mode, with
    a subclass whose ``__new__`` returns an *undecorated* instance. ``isinstance(m,
    FusedMoE)`` is then False, so callers must also accept the wrapper's base.
    """
    from atom.model_ops.moe import FusedMoE

    # An undecorated FusedMoE's base is nn.Module, which every module matches.
    types: tuple[type, ...] = (FusedMoE,) + tuple(
        b
        for b in FusedMoE.__bases__
        if isinstance(b, type) and b is not torch.nn.Module
    )
    return isinstance(module, types)


def fused_moe_modules(root: Any) -> list:
    return [m for m in root.modules() if is_fused_moe_module(m)]


def prefix_slots(block_table: AbcSequence[int], lo: int, hi: int, block_size: int):
    """KV slots of token positions ``[lo, hi)`` for one request."""
    n = int(hi) - int(lo)
    blocks = np.asarray(block_table[: (int(hi) - 1) // block_size + 1], np.int32)
    return slot_mapping(
        np.arange(lo, hi, dtype=np.int64),
        np.array([n], dtype=np.int64),
        blocks[None, :],
        block_size,
    )


def batch_prefix_slots(
    batch: Any, ranges: AbcSequence[tuple[int, int, int]], block_size: int
):
    """``(req_ids, starts, lens, slots)`` of the cached-prefix ``ranges``
    ``(batch index, lo, hi)`` of ``batch``'s requests."""
    if len(batch.block_tables) != len(batch.req_ids):
        # `ScheduledBatch` drops empty tables, so row i would be another
        # request's blocks and the prefix would read its routes.
        raise RuntimeError(
            f"{len(batch.block_tables)} block tables for "
            f"{len(batch.req_ids)} requests; cached-prefix routes are "
            "looked up by batch position"
        )
    req_ids = np.asarray([batch.req_ids[i] for i, _, _ in ranges], np.int64)
    starts = np.asarray([lo for _, lo, _ in ranges], np.int64)
    lens = np.asarray([hi - lo for _, lo, hi in ranges], np.int64)
    slots = np.concatenate(
        [
            prefix_slots(batch.block_tables[i], lo, hi, block_size)
            for i, lo, hi in ranges
        ]
    )
    return req_ids, starts, lens, slots


def current_slot_mapping() -> torch.Tensor:
    """This forward's per-token KV slots, from the target builder's metadata.

    A per-layer metadata dict (plugin backends) has no single slot space to
    pick, and a forward without slots would silently drop its routes; both
    raise instead.
    """
    md = get_forward_context().attn_metadata
    slots = None if isinstance(md, dict) else getattr(md, "slot_mapping", None)
    if isinstance(slots, torch.Tensor):
        return slots
    raise RuntimeError(
        "enable_return_routed_experts: this forward's attention metadata "
        f"({type(md).__name__}) carries no single per-token slot_mapping"
    )


def capture_row_bytes(num_layers: int, top_k: int) -> int:
    """One token slot's routes in the capture buffer."""
    return int(num_layers) * int(top_k) * CAPTURE_DTYPE.itemsize


def capture_bytes_per_kv_block(block_size: int, num_layers: int, top_k: int) -> int:
    """PAGE-pool surcharge: routes for every token slot in one KV block."""
    return int(block_size) * capture_row_bytes(num_layers, top_k)


class RoutesBinding(NamedTuple):
    """Where one FusedMoE's routes go."""

    capturer: RoutedExpertsCapturer
    layer_idx: int


class HostRoutesBinding(NamedTuple):
    """The host framework's collector of one FusedMoE's routes (plugin mode)."""

    capture_fn: Callable[[torch.Tensor], None]


def bind_host_capture(
    layer: Any, capture_fn: Callable[[torch.Tensor], None] | None
) -> None:
    """Have ``layer`` hand each forward's ``[num_tokens, top_k]`` logical expert
    ids to ``capture_fn``; None unbinds it."""
    if capture_fn is None:
        setattr(layer, ROUTES_BINDING_ATTR, None)
        return
    if layer.fused_route is not None:
        raise ValueError(
            f"enable_return_routed_experts: FusedMoE {layer.prefix!r} routes in "
            "its own launch (`fused_route`), not in `select_experts`, where the "
            "routes are captured"
        )
    # HERD drops one of K+1 candidates inside the kernel, so the ids it ran are
    # never seen here. A host binds every TP rank, so all run the same experts.
    layer.quant_method.use_flydsl_herd = False
    setattr(layer, ROUTES_BINDING_ATTR, HostRoutesBinding(capture_fn))
    _capture_on_select(layer.quant_method)


class RoutedExpertsCapturer:
    """Persistent GPU buffer: ``[num_kv_slots + 1, num_layers, top_k]``.

    The extra row is a sacrificial pad target: slots index the buffer directly,
    so a graph dummy slot (``PAD_SLOT_ID``, -1) wraps to it. ``bind`` points
    each target FusedMoE here; each step's rows are gathered in batch token
    order by ``gather_step``, which leaves them on the device for the step's
    token copy to carry to the host.

    A forward's layers are written together by its last bound layer: prefill
    runs eagerly, where a write per layer costs the host a launch per layer.
    The write is still inside the forward, so a CUDA graph records it.
    """

    def __init__(
        self,
        num_slots: int,
        num_layers: int,
        top_k: int,
        device: torch.device | str,
    ):
        if num_slots <= 0 or num_layers <= 0 or top_k <= 0:
            raise ValueError(
                f"invalid capturer shape slots={num_slots} layers={num_layers} "
                f"top_k={top_k}"
            )
        self.num_slots = int(num_slots)
        self.num_layers = int(num_layers)
        self.top_k = int(top_k)
        # Index -1 is this last row, so pad slots never alias physical slot 0.
        # Any other negative slot would land on a real row.
        self.buffer = torch.full(
            (self.num_slots + 1, self.num_layers, self.top_k),
            UNCAPTURED,
            dtype=CAPTURE_DTYPE,
            device=device,
        )
        self._bound_layers: dict[int, Any] = {}
        # The forwards under way: slots address -> layer -> its ids, None where
        # they are written already. Keyed by the slots because two TBO
        # micro-batches interleave their layers, each over its own slots.
        self._pending: dict[int, dict[int, torch.Tensor | None]] = {}

    def bind(self, layer: Any, layer_idx: int) -> None:
        """Have ``layer``'s MoE hook write ``buffer[:, layer_idx]``."""
        setattr(layer, ROUTES_BINDING_ATTR, RoutesBinding(self, layer_idx))
        self._bound_layers[layer_idx] = layer
        _capture_on_select(layer.quant_method)

    def unbind(self) -> None:
        """Take the bindings back, so that dropping this frees the buffer."""
        for layer in self._bound_layers.values():
            setattr(layer, ROUTES_BINDING_ATTR, None)
        self._bound_layers.clear()
        self._pending.clear()

    def capture(self, layer_idx: int, slots: torch.Tensor, ids: torch.Tensor) -> None:
        """Take one layer's ``[num_tokens, top_k]`` ids; the last bound layer
        writes the forward's.

        Ids viewing a larger allocation are written at once: the prefilled
        top-k rows of a fused shared expert are one buffer that every layer
        routes into (``topk_meta_rows``). Ids that own their storage are held,
        so nothing else is allocated there before the write.
        """
        key = slots.data_ptr()
        if layer_idx == min(self._bound_layers):
            # Also drops what a forward that raised midway left behind.
            self._pending[key] = {}
        pending = self._pending.setdefault(key, {})
        if ids.untyped_storage().nbytes() != ids.nbytes:
            self.buffer[:, layer_idx][slots] = ids
            pending[layer_idx] = None
        else:
            pending[layer_idx] = ids
        if layer_idx == max(self._bound_layers):
            del self._pending[key]
            self._write(slots, pending)

    def _write(
        self, slots: torch.Tensor, pending: dict[int, torch.Tensor | None]
    ) -> None:
        """Scatter a forward's held ids, one write per run of adjacent layers."""
        if pending.keys() != self._bound_layers.keys():
            missing = sorted(self._bound_layers.keys() - pending.keys())
            raise RuntimeError(
                f"routed-expert capture: MoE layers {missing} returned no routes "
                "in this forward"
            )
        held = {i: ids for i, ids in pending.items() if ids is not None}
        if len({ids.data_ptr() for ids in held.values()}) != len(held):
            raise RuntimeError(
                "routed-expert capture: MoE layers routed into one id buffer, so "
                "a later layer overwrote an earlier one's routes"
            )
        runs: list[list[int]] = []
        for i in sorted(held):
            if runs and runs[-1][-1] == i - 1:
                runs[-1].append(i)
            else:
                runs.append([i])
        for run in runs:
            layers = self.buffer[:, run[0] : run[-1] + 1]
            layers[slots] = torch.stack([held[i] for i in run], dim=1)

    def gather_step(
        self,
        step_slots: torch.Tensor,
        req_ids: AbcSequence[int],
        starts: AbcSequence[int],
        lens: AbcSequence[int],
        *,
        prefix: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
        epochs: AbcSequence[int] | None = None,
    ) -> RoutedExpertsPatch | None:
        """This step's rows in batch token order, still on the device.

        Request ``i`` forwarded ``lens[i]`` tokens from position ``starts[i]``.
        ``prefix`` is ``(req_ids, starts, lens, slots)`` for cached prefixes no
        earlier step returned; their rows go first. ``epochs[i]`` tags request
        ``i``'s segments (None: all 0). Returns None when the step forwarded
        nothing.

        The gather runs on the current stream: ``step_slots`` is the reused
        staging buffer, and the next forward rewrites it in order after this
        stream only.
        """
        if self._pending:
            raise RuntimeError(
                "routed-expert capture: the forward ended before its last MoE "
                "layer, so its routes were never written"
            )
        lens = np.asarray(lens, dtype=np.int64)
        total = int(lens.sum())
        if total == 0:
            return None
        req_ids = np.asarray(req_ids, dtype=np.int64)
        starts = np.asarray(starts, dtype=np.int64)
        if epochs is not None:
            epochs = np.asarray(epochs, dtype=np.int64)
        if int(step_slots.shape[0]) < total:
            raise RuntimeError(
                f"routed-expert capture: the step forwarded {total} tokens but "
                f"its slot_mapping has {int(step_slots.shape[0])} slots"
            )
        # Slots past `total` are graph padding.
        rows_at = step_slots.reshape(-1)[:total]
        if prefix is not None:
            prefix_req_ids, prefix_starts, prefix_lens, prefix_slots = prefix
            prefix_rows_at = torch.from_numpy(np.asarray(prefix_slots))
            if rows_at.is_cuda:
                prefix_rows_at = prefix_rows_at.pin_memory()
            prefix_rows_at = prefix_rows_at.to(
                rows_at.device, rows_at.dtype, non_blocking=True
            )
            rows_at = torch.cat([prefix_rows_at, rows_at])
            if epochs is not None:
                by_req = dict(zip(req_ids.tolist(), epochs.tolist()))
                prefix_epochs = [by_req[r] for r in np.asarray(prefix_req_ids).tolist()]
                epochs = np.concatenate([np.asarray(prefix_epochs, np.int64), epochs])
            req_ids = np.concatenate([prefix_req_ids, req_ids])
            starts = np.concatenate([prefix_starts, starts])
            lens = np.concatenate([prefix_lens, lens])
        rows = torch.empty(
            (int(rows_at.shape[0]), *self.buffer.shape[1:]),
            dtype=torch.int16,
            device=self.buffer.device,
        )
        for chunk, slots in zip(
            rows.split(GATHER_CHUNK_ROWS), rows_at.split(GATHER_CHUNK_ROWS)
        ):
            chunk.copy_(self.buffer[slots])
        offsets = np.zeros(len(lens) + 1, dtype=np.int64)
        np.cumsum(lens, out=offsets[1:])
        return RoutedExpertsPatch(req_ids, starts, offsets, rows, epochs)


def _capture_on_select(quant_method: Any) -> None:
    """Make ``quant_method.select_experts`` record its ids as it returns them.

    Installed on the bound layers' own method object, so a layer with replay
    off routes through the class's `select_experts` with nothing added. A
    second bind (a wake) finds the wrapper already there.
    """
    select = quant_method.select_experts
    if getattr(select, "captures_routes", False):
        return

    def select_and_capture(layer, x, router_logits):
        topk = select(layer, x, router_logits)
        maybe_capture_routed_experts(layer, topk[1])
        return topk

    select_and_capture.captures_routes = True
    quant_method.select_experts = select_and_capture


def maybe_capture_routed_experts(layer: Any, topk_ids: torch.Tensor) -> None:
    """Hand ``layer``'s logical expert ids to its capturer for this forward's
    slots.

    A no-op on an unbound layer: capture off, a TP rank other than
    0, a drafter's MoE (which must not write over the target's routes), or
    before the KV cache is bound. Pad slots (``-1``) write the pad row. Only
    the layer's first ``top_k`` columns are routes; the rest are fused shared
    experts.
    """
    binding = getattr(layer, ROUTES_BINDING_ATTR, None)
    if binding is None:
        return
    if isinstance(binding, HostRoutesBinding):
        # The host knows its batch's rows; ATOM's slots are not its.
        binding.capture_fn(topk_ids[:, : layer.top_k])
        return
    capturer = binding.capturer
    name = layer.prefix
    slots = current_slot_mapping()
    n = int(topk_ids.shape[0])
    if int(slots.shape[0]) != n:
        raise RuntimeError(
            f"routed-expert capture: {name} routed {n} tokens but this "
            f"forward's slot_mapping has {int(slots.shape[0])} slots"
        )
    width = capturer.top_k
    k = int(layer.top_k)
    if not 0 < k <= width or int(topk_ids.shape[-1]) < k:
        raise RuntimeError(
            f"routed-expert capture: {name} top_k={k} with "
            f"{int(topk_ids.shape[-1])} top-k columns does not fit the "
            f"buffer's top_k={width}"
        )
    if n == 0:
        return
    ids = topk_ids[:, :k].to(device=capturer.buffer.device, dtype=CAPTURE_DTYPE)
    if k < width:
        row = capturer.buffer.new_full((n, width), UNCAPTURED)
        row[:, :k] = ids
        ids = row
    capturer.capture(binding.layer_idx, slots.reshape(-1), ids)
