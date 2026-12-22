# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""HIP VMM memory shared through fabric handles: peer memory across hosts.

Sequence: hipMemCreate (fabric) -> hipMemExportToShareableHandle (64 bytes, sent to every rank) ->
hipMemImportFromShareableHandle -> hipMemAddressReserve + hipMemMap + hipMemSetAccess.
Local allocations are kept for the process lifetime; only remote mappings are closed. ctypes only (no torch).
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass

FABRIC_HANDLE_BYTES = 64  # hipMemFabricHandle_t::data (HIP_IPC_HANDLE_SIZE)
HANDLE_TYPE_FABRIC = 0x8  # hipMemHandleTypeFabric
ALLOC_TYPE_PINNED = 0x1  # hipMemAllocationTypePinned (the type used for peer buffers)
ALLOC_TYPE_UNCACHED = 0x40000000  # hipMemAllocationTypeUncached (not used over fabric)
LOCATION_DEVICE = 1  # hipMemLocationTypeDevice
ACCESS_READ_WRITE = 3  # hipMemAccessFlagsProtReadWrite
GRANULARITY_RECOMMENDED = 1  # hipMemAllocationGranularityRecommended


class _Location(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _AllocFlags(ctypes.Structure):
    _fields_ = [
        ("compressionType", ctypes.c_ubyte),
        ("gpuDirectRDMACapable", ctypes.c_ubyte),
        ("usage", ctypes.c_ushort),
    ]


class _AllocProp(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("requestedHandleType", ctypes.c_int),
        ("location", _Location),
        ("win32HandleMetaData", ctypes.c_void_p),
        ("allocFlags", _AllocFlags),
    ]


class _AccessDesc(ctypes.Structure):
    _fields_ = [("location", _Location), ("flags", ctypes.c_int)]


class _FabricHandle(ctypes.Structure):
    _fields_ = [("data", ctypes.c_ubyte * FABRIC_HANDLE_BYTES)]


def host_id() -> str:
    """Identity of this host: hostname plus boot id (a container hostname alone can repeat across hosts)."""
    import socket

    try:
        with open("/proc/sys/kernel/random/boot_id") as f:
            boot = f.read().strip()
    except OSError:
        boot = ""
    return f"{socket.gethostname()}/{boot}"


def choose_transport(hosts, explicit: str | None = None) -> str:
    """``"ipc"`` if every rank's host id in ``hosts`` is the same, else ``"fabric"``; ``explicit`` overrides."""
    if explicit is not None:
        if explicit not in ("ipc", "fabric"):
            raise ValueError(
                f"peer transport must be 'ipc' or 'fabric', got {explicit!r}"
            )
        return explicit
    return "fabric" if len(set(hosts)) > 1 else "ipc"


def probe_transport(
    npes: int, group=None, explicit: str | None = None, gather=None
) -> str:
    """:func:`choose_transport` over the group's real host ids. Collective (one ``all_gather_object``) unless
    ``explicit`` is given or ``npes`` is 1. ``gather(out, obj, group=)`` defaults to ``torch.distributed``.
    """
    if explicit is not None or npes <= 1:
        return choose_transport((), explicit)
    if gather is None:
        import torch.distributed as dist

        gather = dist.all_gather_object
    hosts = [None] * npes
    gather(hosts, host_id(), group=group)
    return choose_transport(hosts)


def fabric_supported() -> bool:
    """Whether the HIP runtime has the VMM fabric-handle API (host-only check; a missing library or symbol is "no")."""
    try:
        from atom.mono.runtime.hip_ipc import HipRuntime

        lib = HipRuntime().library()
        return all(
            hasattr(lib, name)
            for name in (
                "hipMemCreate",
                "hipMemExportToShareableHandle",
                "hipMemImportFromShareableHandle",
                "hipMemAddressReserve",
                "hipMemMap",
                "hipMemSetAccess",
            )
        )
    except (RuntimeError, OSError, AttributeError):  # a CPU host without HIP
        return False


@dataclass
class FabricMapping:
    """One mapped fabric allocation: its virtual address range and the physical handle behind it."""

    va: int
    size: int
    mem_handle: int


class FabricRuntime:
    """The HIP VMM calls the peer buffers use, over a ctypes HIP library (``library`` is injectable for a CPU test)."""

    def __init__(self, library=None, device: int | None = None) -> None:
        self._library = library
        self._device = device
        self._configured = None

    # -- library ------------------------------------------------------------------------------------------------
    def library(self):
        if self._library is None:
            from atom.mono.runtime.hip_ipc import HipRuntime

            self._library = HipRuntime().library()
        if self._configured is not self._library:
            self._configure(self._library)
            self._configured = self._library
        return self._library

    @staticmethod
    def _configure(lib) -> None:
        vp, st, ull, ci = (
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_ulonglong,
            ctypes.c_int,
        )
        sig = {
            "hipMemGetAllocationGranularity": [
                ctypes.POINTER(st),
                ctypes.POINTER(_AllocProp),
                ci,
            ],
            "hipMemCreate": [ctypes.POINTER(vp), st, ctypes.POINTER(_AllocProp), ull],
            "hipMemExportToShareableHandle": [vp, vp, ci, ull],
            "hipMemImportFromShareableHandle": [ctypes.POINTER(vp), vp, ci],
            "hipMemAddressReserve": [ctypes.POINTER(vp), st, st, vp, ull],
            "hipMemMap": [vp, st, st, vp, ull],
            "hipMemSetAccess": [vp, st, ctypes.POINTER(_AccessDesc), st],
            "hipMemUnmap": [vp, st],
            "hipMemAddressFree": [vp, st],
            "hipMemRelease": [vp],
            "hipMemset": [vp, ci, st],
        }
        for name, argtypes in sig.items():
            fn = getattr(lib, name)
            fn.restype = ctypes.c_int
            fn.argtypes = argtypes

    def device(self) -> int:
        if self._device is None:
            import torch

            self._device = int(torch.cuda.current_device())
        return self._device

    def check(self, error: int, operation: str) -> None:
        if int(error) != 0:
            raise RuntimeError(f"{operation} failed: hipError({int(error)})")

    # -- operations -----------------------------------------------------------------------------------------------
    def _prop(self, alloc_type: int) -> _AllocProp:
        return _AllocProp(
            alloc_type,
            HANDLE_TYPE_FABRIC,
            _Location(LOCATION_DEVICE, self.device()),
            None,
            _AllocFlags(0, 0, 0),
        )

    def granularity(self, alloc_type: int = ALLOC_TYPE_PINNED) -> int:
        gran = ctypes.c_size_t(0)
        prop = self._prop(alloc_type)
        self.check(
            self.library().hipMemGetAllocationGranularity(
                ctypes.byref(gran), ctypes.byref(prop), GRANULARITY_RECOMMENDED
            ),
            "hipMemGetAllocationGranularity",
        )
        if gran.value <= 0:
            raise RuntimeError("hipMemGetAllocationGranularity returned 0")
        return int(gran.value)

    def _map(self, mem_handle: int, size: int, gran: int) -> int:
        lib = self.library()
        va = ctypes.c_void_p(0)
        self.check(
            lib.hipMemAddressReserve(ctypes.byref(va), size, gran, None, 0),
            "hipMemAddressReserve",
        )
        try:
            self.check(
                lib.hipMemMap(va, size, 0, ctypes.c_void_p(mem_handle), 0), "hipMemMap"
            )
            access = _AccessDesc(
                _Location(LOCATION_DEVICE, self.device()), ACCESS_READ_WRITE
            )
            self.check(
                lib.hipMemSetAccess(va, size, ctypes.byref(access), 1),
                "hipMemSetAccess",
            )
        except Exception:
            lib.hipMemUnmap(va, size)
            lib.hipMemAddressFree(va, size)
            raise
        return int(va.value)

    def allocate(
        self, nbytes: int, alloc_type: int = ALLOC_TYPE_PINNED
    ) -> FabricMapping:
        """``nbytes`` (rounded up to whole granules, at least one) of zeroed, exportable fabric memory, mapped here."""
        if nbytes <= 0:
            raise ValueError(f"allocation size must be positive, got {nbytes}")
        lib = self.library()
        gran = self.granularity(alloc_type)
        size = -(-int(nbytes) // gran) * gran
        prop = self._prop(alloc_type)
        mh = ctypes.c_void_p(0)
        self.check(
            lib.hipMemCreate(ctypes.byref(mh), size, ctypes.byref(prop), 0),
            "hipMemCreate(fabric)",
        )
        va = self._map(int(mh.value or 0), size, gran)
        self.check(lib.hipMemset(ctypes.c_void_p(va), 0, size), "hipMemset")
        return FabricMapping(va=va, size=size, mem_handle=int(mh.value or 0))

    def export_handle(self, mapping: FabricMapping) -> bytes:
        """The 64-byte fabric handle of a local allocation (what every other rank imports)."""
        fh = _FabricHandle()
        self.check(
            self.library().hipMemExportToShareableHandle(
                ctypes.byref(fh),
                ctypes.c_void_p(mapping.mem_handle),
                HANDLE_TYPE_FABRIC,
                0,
            ),
            "hipMemExportToShareableHandle(fabric)",
        )
        return bytes(bytearray(fh.data))

    def open_handle(
        self, handle: bytes, size: int, alloc_type: int = ALLOC_TYPE_PINNED
    ) -> FabricMapping:
        """Map a peer's allocation (its 64-byte handle and its size, both exchanged by the caller)."""
        if len(handle) != FABRIC_HANDLE_BYTES:
            raise ValueError(
                f"expected a {FABRIC_HANDLE_BYTES}-byte fabric handle, got {len(handle)} bytes"
            )
        fh = _FabricHandle()
        ctypes.memmove(ctypes.byref(fh), bytes(handle), FABRIC_HANDLE_BYTES)
        lib = self.library()
        mh = ctypes.c_void_p(0)
        self.check(
            lib.hipMemImportFromShareableHandle(
                ctypes.byref(mh), ctypes.byref(fh), HANDLE_TYPE_FABRIC
            ),
            "hipMemImportFromShareableHandle(fabric)",
        )
        try:
            va = self._map(int(mh.value or 0), int(size), self.granularity(alloc_type))
        except Exception:
            lib.hipMemRelease(mh)
            raise
        return FabricMapping(va=va, size=int(size), mem_handle=int(mh.value or 0))

    def close_mapping(self, mapping: FabricMapping) -> None:
        """Unmap a REMOTE mapping and release its imported handle (a local allocation is never closed)."""
        lib = self.library()
        self.check(
            lib.hipMemUnmap(ctypes.c_void_p(mapping.va), mapping.size), "hipMemUnmap"
        )
        self.check(
            lib.hipMemAddressFree(ctypes.c_void_p(mapping.va), mapping.size),
            "hipMemAddressFree",
        )
        self.check(
            lib.hipMemRelease(ctypes.c_void_p(mapping.mem_handle)), "hipMemRelease"
        )
