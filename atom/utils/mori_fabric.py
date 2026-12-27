# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Shared MoRI scale-up fabric buffer allocation and pointer-wrapping helpers."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import torch
from mori.io import fabric_alloc, fabric_free

logger = logging.getLogger("atom")


class ExternalPtrOwner:
    """Exposes a raw device pointer to PyTorch via ``__cuda_array_interface__``
    without copying and optionally invokes ``free_fn(ptr)`` on release / GC."""

    def __init__(
        self,
        ptr: int,
        nbytes: int,
        free_fn: Callable[[int], None] | None = None,
        *,
        keepalive: Any = None,
    ) -> None:
        self.ptr = 0
        self._free_fn: Callable[[int], None] | None = None
        self._keepalive: Any = None
        size = int(nbytes)
        if size < 0:
            raise ValueError(f"Buffer size must be non-negative, got {size}")
        self.ptr = int(ptr)
        self.nbytes = size
        self._free_fn = free_fn
        self._keepalive = keepalive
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
        self._keepalive = None
        if fn is not None and self.ptr:
            ptr, self.ptr = self.ptr, 0
            try:
                fn(ptr)
            except Exception:
                logger.exception("Failed to free external buffer at %#x", ptr)

    def __del__(self) -> None:
        self.release()


def _require_cuda_device(device: Any) -> torch.device:
    dev = torch.device(device)
    if dev.type != "cuda" or dev.index is None:
        raise ValueError(f"Expected an indexed CUDA device, got {device!r}")
    return dev


def _wrap_owner(owner: ExternalPtrOwner, dev: torch.device) -> torch.Tensor:
    tensor = torch.as_tensor(owner, device=dev)
    if owner.nbytes > 0 and tensor.data_ptr() != owner.ptr:
        raise RuntimeError(
            f"Wrapping device pointer {owner.ptr:#x} copied instead of "
            f"aliasing ({tensor.data_ptr():#x} != {owner.ptr:#x})"
        )
    return tensor


def wrap_device_ptr(
    ptr: int,
    nbytes: int,
    device: Any,
    *,
    keepalive: Any = None,
) -> torch.Tensor:
    """Alias a raw CUDA device pointer as a non-owning 1-D ``uint8`` tensor."""
    dev = _require_cuda_device(device)
    owner = ExternalPtrOwner(ptr, nbytes, keepalive=keepalive)
    with torch.cuda.device(dev.index):
        return _wrap_owner(owner, dev)


def allocate_fabric_buffer(
    nbytes: int, device: Any
) -> tuple[ExternalPtrOwner, torch.Tensor]:
    """Allocate a zeroed, fabric-exportable GPU buffer via ``mori.io.fabric_alloc``."""
    size = int(nbytes)
    if size <= 0:
        raise ValueError(f"fabric_alloc requires a positive size, got {size}")
    dev = _require_cuda_device(device)
    index = dev.index
    with torch.cuda.device(index):
        ptr = fabric_alloc(size, index)
        if not ptr:
            raise RuntimeError(
                f"mori fabric_alloc failed for {size} B on device {index} "
                "(out of memory, invalid size, or device cannot export fabric "
                "memory; see MoRI logs)"
            )
        owner = ExternalPtrOwner(ptr, size, free_fn=fabric_free)
        try:
            tensor = _wrap_owner(owner, dev)
            tensor.zero_()
        except BaseException:
            owner.release()
            raise
    return owner, tensor
