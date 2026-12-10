# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The registered memory every Store transfer of one worker goes through.

The store-agnostic :class:`~atom.kv_transfer.offload.kv_store.pool.TransferSlotPool`,
named for the Mooncake Store. Over RDMA the allocation sits on the worker's GPU:
the NIC reads and writes the HBM directly (GPUDirect RDMA). Over TCP
(:class:`PinnedTCPTransferSlotPool`) it is registered page-locked host memory,
because the socket path reads host addresses. Mooncake gives up on a
transfer without cancelling its RDMA work, held by a NIC whose completion
queue stalls, which is what quarantine is for. Mooncake splits a large
registration into pieces of at most ``MC_MAX_MR_SIZE``; the pool's page-aligned
slots on a huge-page-aligned base keep a split from cutting a slot.
"""

from __future__ import annotations

from typing import Any

import torch

from atom.kv_transfer.offload.kv_store import pool as _store_pool
from atom.kv_transfer.offload.kv_store.pool import (
    REGIONS,
    Slot,
    SlotPoolExhausted,
    pool_allocation_bytes,
)


class TransferSlotPool(_store_pool.TransferSlotPool):
    """The transfer slots of one Mooncake Store worker."""

    LABEL = "Mooncake Store offload"
    SETTING_PREFIX = "mooncake_store."


class PinnedTCPTransferSlotPool(TransferSlotPool):
    """Transfer slots in registered, page-locked host memory (``protocol=tcp``).

    Socket I/O reads and writes host addresses, so the slots are not in HBM: the
    GPU codec packs into the block GPU connector's staging buffer and a fenced
    copy moves the bytes to or from a slot. The configured pool sizes are upper
    bounds: each region is capped at eight 64 MiB windows, and a transfer window
    at 64 MiB (an object larger than a window still gets one slot).
    """

    PINNED_HOST = True
    # Bound a single native lease interval and one save's turn on the TCP owner.
    # Round down to whole objects. An indivisible larger object still needs one slot.
    _WINDOW_BYTES = 64 << 20
    # Eight windows of each kind leave room for concurrent/uncertain transfers.
    _REGION_BYTES = 8 * _WINDOW_BYTES

    def __init__(
        self,
        *,
        device: torch.device | str,
        chunk_bytes: int,
        save_bytes: int,
        load_bytes: int,
        client: Any,
    ) -> None:
        # The configured sizes remain upper bounds, including for small pools.
        # Preserve a whole page-aligned slot for a large, non-page-sized object.
        stride = ((chunk_bytes + 4095) // 4096) * 4096
        bound = max(self._REGION_BYTES, stride)
        super().__init__(
            device=device,
            chunk_bytes=chunk_bytes,
            save_bytes=min(save_bytes, bound),
            load_bytes=min(load_bytes, bound),
            client=client,
        )

    def window(self, region: str, n_threads: int) -> int:
        capacity = super().window(region, n_threads)
        return min(capacity, max(1, self._WINDOW_BYTES // self.chunk_bytes))


__all__ = [
    "REGIONS",
    "PinnedTCPTransferSlotPool",
    "Slot",
    "SlotPoolExhausted",
    "TransferSlotPool",
    "pool_allocation_bytes",
]
