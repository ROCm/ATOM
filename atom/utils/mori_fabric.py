# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Shared MoRI scale-up fabric allocation and backend helpers."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import torch
from mori.io import BackendType, FabricBackendConfig, fabric_alloc, fabric_free

logger = logging.getLogger("atom")


class ExternalPtrOwner:
    """Exposes a raw device pointer to PyTorch via ``__cuda_array_interface__``
    without copying and optionally invokes ``free_fn(ptr)`` on release / GC."""

    def __init__(
        self,
        ptr: int,
        nbytes: int,
        free_fn: Callable[[int], None] | None = None,
    ) -> None:
        self.ptr = int(ptr)
        self.nbytes = int(nbytes)
        self._free_fn = free_fn
        self.__cuda_array_interface__ = {
            "shape": (self.nbytes,),
            "typestr": "|u1",
            "data": (self.ptr, False),
            "version": 3,
            "strides": None,
        }

    def release(self) -> None:
        fn = self._free_fn
        self._free_fn = None
        if fn is not None and self.ptr:
            ptr, self.ptr = self.ptr, 0
            try:
                fn(ptr)
            except Exception:
                logger.exception("Failed to free fabric buffer at %#x", ptr)

    def __del__(self) -> None:
        self.release()


def wrap_device_ptr(
    ptr: int,
    nbytes: int,
    device: Any,
    *,
    free_fn: Callable[[int], None] | None = None,
) -> torch.Tensor:
    """Alias a raw device pointer as a 1-D ``uint8`` tensor on ``device``."""
    owner = ExternalPtrOwner(ptr, nbytes, free_fn=free_fn)
    try:
        return torch.as_tensor(owner, device=device)
    except BaseException:
        owner.release()
        raise


def allocate_fabric_buffer(nbytes: int, device: Any) -> tuple[int, torch.Tensor]:
    """Allocate a zeroed, fabric-exportable GPU buffer via ``mori.io.fabric_alloc``."""
    dev = torch.device(device)
    if dev.index is None:
        raise ValueError(f"fabric_alloc requires an indexed device, got {device!r}")
    index = dev.index
    with torch.cuda.device(index):
        ptr = fabric_alloc(nbytes, index)
        if not ptr:
            raise RuntimeError(
                f"mori fabric_alloc failed for {nbytes} B on device {index}: the "
                "device cannot create fabric-exportable memory"
            )
        tensor = wrap_device_ptr(ptr, nbytes, dev, free_fn=fabric_free)
        tensor.zero_()
    return ptr, tensor


def fabric_backend_config(
    num_streams: int = 64, num_events: int = 64
) -> tuple[Any, Any]:
    """Return ``(BackendType.FABRIC, FabricBackendConfig(...))``."""
    return BackendType.FABRIC, FabricBackendConfig(num_streams, num_events)
