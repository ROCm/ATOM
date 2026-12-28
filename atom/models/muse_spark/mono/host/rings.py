# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Mapped coherent host-ring helpers for Muse mono decode steps.

The verify head publishes each step's sampled ids and spec status into a
two-slot host ring mapped on the device, and the fused draft head publishes its
draft token ids into a second ring. These helpers give ATOM's native output
path (``output_transfer.attach_host_mirror``) CPU views over those rings and a
``host_ready`` stand-in whose ``synchronize()`` polls the ring once (falling
back to the GPU source on a timeout).
"""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger("atom")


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
        for sampled, spec in rings._verify_bufs
    )
    draft = tuple(torch.from_numpy(buf) for buf in rings._draft_bufs)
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


class VerifyHostWait:
    """``host_ready`` stand-in for a verify step's mapped host ring slot.

    ``D2HQueue._read`` / ``tokenIDProcessor.recv_async_output`` call
    ``synchronize()``; the wait polls the ring sequence once for both the
    sampled-id and spec-status mirrors and falls back to the GPU source on a
    ring timeout."""

    __slots__ = ("done", "parity", "rings", "seq", "spec_gpu", "token_gpu")

    def __init__(self, rings, seq, token_gpu, spec_gpu):
        self.rings = rings
        self.seq = int(seq)
        self.parity = (self.seq - 1) & 1
        self.token_gpu = token_gpu
        self.spec_gpu = spec_gpu
        self.done = False

    def synchronize(self):
        if self.done:
            return
        self.done = True
        rings = self.rings
        if rings is None:
            return
        res = None if rings.closed else rings.read_verify(self.seq)
        if res is None:
            logger.warning(
                "muse_mono: mapped host verify ring read returned None at seq %d "
                "(%s); falling back to GPU tensor copy",
                self.seq,
                "ring closed" if rings.closed else "timeout",
            )
            sampled, spec = rings._verify_bufs[self.parity]
            if self.token_gpu is not None:
                sampled[...] = self.token_gpu.detach().cpu().numpy()
            if self.spec_gpu is not None:
                spec[...] = self.spec_gpu[:2].detach().cpu().numpy()


class DraftHostWait:
    """``host_ready`` stand-in for a draft step's mapped host ring slot."""

    __slots__ = ("done", "draft_gpu", "parity", "rings", "seq")

    def __init__(self, rings, seq, draft_gpu):
        self.rings = rings
        self.seq = int(seq)
        self.parity = (self.seq - 1) & 1
        self.draft_gpu = draft_gpu
        self.done = False

    def synchronize(self):
        if self.done:
            return
        self.done = True
        rings = self.rings
        if rings is None:
            return
        res = None if rings.closed else rings.read_draft(self.seq)
        if res is None:
            logger.warning(
                "muse_mono: mapped host draft ring read returned None at seq %d "
                "(%s); falling back to GPU tensor copy",
                self.seq,
                "ring closed" if rings.closed else "timeout",
            )
            buf = rings._draft_bufs[self.parity]
            if self.draft_gpu is not None:
                buf[...] = self.draft_gpu.detach().cpu().numpy()


def ring_verify_slot(views, seq: int):
    return views[0][(int(seq) - 1) & 1]


def ring_draft_slot(views, seq: int):
    return views[1][(int(seq) - 1) & 1]


__all__ = [
    "DraftHostWait",
    "VerifyHostWait",
    "mapped_host_rings",
    "output_copy_needed",
    "ring_draft_slot",
    "ring_host_views",
    "ring_verify_slot",
]
