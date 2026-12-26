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
                logger.exception("Failed to free external buffer at %#x", ptr)

    def __del__(self) -> None:
        self.release()


def _wrap_owner(owner: ExternalPtrOwner, device: Any) -> torch.Tensor:
    dev = torch.device(device)
    if dev.type != "cuda" or dev.index is None:
        owner.release()
        raise ValueError(f"Expected an indexed CUDA device, got {device!r}")
    try:
        with torch.cuda.device(dev.index):
            tensor = torch.as_tensor(owner, device=dev)
        if owner.nbytes > 0 and tensor.data_ptr() != owner.ptr:
            raise RuntimeError(
                f"Wrapping device pointer {owner.ptr:#x} copied instead of "
                f"aliasing ({tensor.data_ptr():#x} != {owner.ptr:#x})"
            )
    except BaseException:
        owner.release()
        raise
    return tensor


def wrap_device_ptr(
    ptr: int,
    nbytes: int,
    device: Any,
    *,
    free_fn: Callable[[int], None] | None = None,
) -> torch.Tensor:
    """Alias a raw CUDA device pointer as a 1-D ``uint8`` tensor on ``device``."""
    return _wrap_owner(ExternalPtrOwner(ptr, nbytes, free_fn=free_fn), device)


def allocate_fabric_buffer(
    nbytes: int, device: Any
) -> tuple[ExternalPtrOwner, torch.Tensor]:
    """Allocate a zeroed, fabric-exportable GPU buffer via ``mori.io.fabric_alloc``."""
    dev = torch.device(device)
    if dev.type != "cuda" or dev.index is None:
        raise ValueError(
            f"fabric_alloc requires an indexed CUDA device, got {device!r}"
        )
    index = dev.index
    with torch.cuda.device(index):
        ptr = fabric_alloc(nbytes, index)
        if not ptr:
            raise RuntimeError(
                f"mori fabric_alloc failed for {nbytes} B on device {index}: the "
                "device cannot create fabric-exportable memory"
            )
        owner = ExternalPtrOwner(ptr, nbytes, free_fn=fabric_free)
        try:
            tensor = _wrap_owner(owner, dev)
            tensor.zero_()
        except BaseException:
            owner.release()
            raise
    return owner, tensor
