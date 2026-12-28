# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Mapped coherent host-ring helpers for Muse mono decode steps.

The verify head publishes each step's sampled ids and spec status into a
two-slot host ring mapped on the device, and the fused draft head publishes its
draft token ids into a second ring. These helpers give ATOM's native output
path (``output_transfer.attach_host_mirror``) CPU views over those rings and
``host_ready`` stand-ins whose ``synchronize()`` polls the ring once. A ring
that did not publish the step (or was closed) raises ``TimeoutError``: the GPU
buffers already hold later steps' data, so there is no copy to fall back to.
"""

from __future__ import annotations

import torch


def mapped_host_rings(verify_head):
    """The verify head's active mapped-host rings, or None (D2H path)."""
    if verify_head is None:
        return None
    rings = verify_head.mapped_rings
    if rings is None or rings.closed or not verify_head.mapped_rings_enabled:
        return None
    return rings


def ring_host_views(rings, cache):
    """Torch CPU views over both rings' two-slot payload buffers, cached in
    ``cache["views"]`` (``MappedHostRings.read_verify`` / ``read_draft`` fill
    the underlying numpy buffers in place, so readers see the payload without
    any copy)."""
    views = cache.get("views")
    if views is not None and cache.get("rings") is rings:
        return views
    verify = tuple(
        (torch.from_numpy(sampled), torch.from_numpy(spec))
        for sampled, spec in rings.verify_buffers
    )
    draft = tuple(torch.from_numpy(buf) for buf in rings.draft_buffers)
    views = (verify, draft)
    cache["rings"] = rings
    cache["views"] = views
    return views


def output_copy_needed(out: torch.Tensor, dst: torch.Tensor) -> bool:
    """Whether ``dst`` still needs a D2D copy of ``out``: false exactly when
    ``dst`` already is ``out``'s storage, shape, stride, dtype and device (a
    model whose forward writes ``forward_vars["outputs"]`` in place returns a
    view of it, so the captured graph records no copy node)."""
    return (
        out.device != dst.device
        or out.data_ptr() != dst.data_ptr()
        or out.shape != dst.shape
        or out.stride() != dst.stride()
        or out.dtype != dst.dtype
    )


def _ring_timeout(rings, kind: str, seq: int) -> TimeoutError:
    why = "ring closed" if rings is None or rings.closed else "timeout"
    return TimeoutError(
        f"muse_mono: mapped host {kind} ring read returned None at seq {seq} ({why})"
    )


class HostRingWait:
    """Wait handle for one mapped-host ring sequence number."""

    __slots__ = ("done", "kind", "reader", "rings", "seq")

    def __init__(self, rings, seq: int, reader, kind: str) -> None:
        self.rings = rings
        self.seq = int(seq)
        self.reader = reader
        self.kind = kind
        self.done = False

    def synchronize(self) -> None:
        if self.done:
            return
        if self.rings.closed or self.reader(self.seq) is None:
            raise _ring_timeout(self.rings, self.kind, self.seq)
        self.done = True


def ring_verify_slot(views, seq: int):
    return views[0][(int(seq) - 1) & 1]


def ring_draft_slot(views, seq: int):
    return views[1][(int(seq) - 1) & 1]


__all__ = [
    "HostRingWait",
    "mapped_host_rings",
    "output_copy_needed",
    "ring_draft_slot",
    "ring_host_views",
    "ring_verify_slot",
]
