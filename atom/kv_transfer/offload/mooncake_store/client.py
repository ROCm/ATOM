# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A pure Mooncake Store client: no segment of its own, zero-copy calls only.

The owner processes hold the Store's memory; this client mounts nothing
(``global_segment_size=0``) and keeps no staging buffer (``local_buffer_size=0``)
-- every put and get moves bytes straight between a registered caller buffer
and an owner over RDMA (or TCP).

Mooncake facts this wrapper is shaped by (v0.3.14):

* Results are per key: 0 or the object size on success, a negative
  ``ErrorCode`` otherwise, and a batch can partly succeed. A put of a key that
  already exists returns 0.
* Keys inside one call must be unique: the transfer is planned per key, so a
  duplicate silently collapses onto one buffer while both report success.
* There is no per-call timeout. A key's transfer batch waits up to a hard-coded
  60 s after it was posted and then gives up *without cancelling* the RDMA
  work, so a buffer whose key failed that way may still be read or written by
  the transport. A status-query error or partially failed submission can
  also return before that deadline while work remains outstanding. Result
  codes determine buffer settlement (see :func:`buffer_settled`).
* The data, lookup, remove and ``setup`` calls release the GIL; ``close`` does
  not. A blocked call spins its thread's CPU core until the transfer is done.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import Counter
from typing import Any

from atom.kv_transfer.offload.kv_store.client import CallRefused

logger = logging.getLogger("atom")

# Mooncake Store ErrorCode values (mooncake-store/include/types.h, v0.3.14).
INTERNAL_ERROR = -1
NO_AVAILABLE_HANDLE = -200
INVALID_PARAMS = -600
REPLICA_IS_NOT_READY = -703
OBJECT_NOT_FOUND = -704
OBJECT_ALREADY_EXISTS = -705
OBJECT_HAS_LEASE = -706
LEASE_EXPIRED = -707
TRANSFER_FAIL = -800
RPC_FAIL = -900
RPC_TIMEOUT = -901

_ERROR_NAMES = {
    INTERNAL_ERROR: "INTERNAL_ERROR",
    NO_AVAILABLE_HANDLE: "NO_AVAILABLE_HANDLE",
    INVALID_PARAMS: "INVALID_PARAMS",
    REPLICA_IS_NOT_READY: "REPLICA_IS_NOT_READY",
    OBJECT_NOT_FOUND: "OBJECT_NOT_FOUND",
    OBJECT_ALREADY_EXISTS: "OBJECT_ALREADY_EXISTS",
    OBJECT_HAS_LEASE: "OBJECT_HAS_LEASE",
    LEASE_EXPIRED: "LEASE_EXPIRED",
    TRANSFER_FAIL: "TRANSFER_FAIL",
    RPC_FAIL: "RPC_FAIL",
    RPC_TIMEOUT: "RPC_TIMEOUT",
}

# Seconds after posting a key's transfer that Mooncake stops waiting for it,
# leaving the RDMA work it posted running (transfer_task.cpp,
# wait_for_completion; timed on the wall clock).
BATCH_WAIT_S = 60.0

# Most keys one `batch_is_exist` call carries.
_LOOKUP_BATCH_KEYS = 8192

# These result guarantees apply to this wrapper's memory-replica configuration.
# Failures after which Mooncake has no transfer outstanding on the key's
# buffer, however long the call took: it never issued one (no space, missing
# or unready object, bad arguments, a failed master RPC before the transfer),
# or the transfer finished and only its result was discarded (LEASE_EXPIRED is
# decided after the bytes arrived; a failed master RPC after it, as a put's
# BatchPutEnd, likewise).
_SETTLED_FAILURES = frozenset(
    {
        NO_AVAILABLE_HANDLE,
        INVALID_PARAMS,
        REPLICA_IS_NOT_READY,
        OBJECT_NOT_FOUND,
        OBJECT_ALREADY_EXISTS,
        OBJECT_HAS_LEASE,
        LEASE_EXPIRED,
        RPC_FAIL,
        RPC_TIMEOUT,
    }
)


def describe(rc: int) -> str:
    """A Mooncake result code by name, e.g. ``OBJECT_NOT_FOUND(-704)``."""
    rc = int(rc)
    name = _ERROR_NAMES.get(rc)
    return f"{name}({rc})" if name is not None else f"rc={rc}"


def buffer_settled(rc: int, call_seconds: float) -> bool:
    """Whether the result proves a buffer has no outstanding transport access.

    Success and the known failures in ``_SETTLED_FAILURES`` prove settlement.
    ``TRANSFER_FAIL``, ``INTERNAL_ERROR`` and unknown negative codes provide
    no such guarantee. A failed status query or partial submission may leave
    work outstanding even when the call returns before ``BATCH_WAIT_S``.

    ``call_seconds`` remains accepted for caller compatibility and diagnostics.
    Elapsed time alone supplies no completion evidence. ``CallRefused`` is
    handled separately by callers because native submission never started.
    """
    rc = int(rc)
    return rc >= 0 or rc in _SETTLED_FAILURES


class CallClock:
    """Times one Store call at least as long as Mooncake's batch wait counts it.

    Mooncake times that wait on the wall clock, which a clock step moves: the
    longer of the monotonic and the wall-clock span never comes out shorter.
    """

    __slots__ = ("_monotonic", "_wall")

    def __init__(self) -> None:
        self._monotonic = time.monotonic()
        self._wall = time.time()

    def seconds(self) -> float:
        """Seconds since the clock was made."""
        return max(time.monotonic() - self._monotonic, time.time() - self._wall)


def _new_distributed_store() -> Any:
    """A fresh ``MooncakeDistributedStore``; imported here, never at load time."""
    from mooncake.store import MooncakeDistributedStore

    return MooncakeDistributedStore()


def _alloc_pinned(nbytes: int) -> tuple[Any, int]:
    """``nbytes`` of page-locked host memory: the object keeping it alive and
    its address. Pinned, so a copy between it and HBM runs on the DMA engines
    at PCIe speed."""
    import torch

    buffer = torch.empty(int(nbytes), dtype=torch.uint8, pin_memory=True)
    return buffer, int(buffer.data_ptr())


def _new_replicate_config(group_ids: list[str]) -> Any:
    """A default ``ReplicateConfig`` (one replica) that groups each key."""
    from mooncake.store import ReplicateConfig

    config = ReplicateConfig()
    config.group_ids = list(group_ids)
    return config


def _new_marker_config(replicas: int) -> Any:
    """A ``ReplicateConfig`` for a marker: hard-pinned, up to ``replicas`` copies."""
    from mooncake.store import ReplicateConfig

    config = ReplicateConfig()
    config.replica_num = int(replicas)
    config.with_hard_pin = True
    return config


class MooncakeStoreClient:
    """One ``MooncakeDistributedStore`` set up as a pure, zero-copy client.

    Implements :class:`~atom.kv_transfer.offload.kv_store.client.KVStoreClient`
    with Mooncake's own per-key codes, plus ``put_marker`` and ``remove``.
    """

    def __init__(
        self,
        *,
        local_hostname: str,
        metadata_server: str,
        master_server_addr: str,
        protocol: str,
        rdma_devices: str,
        local_segment_bytes: int = 0,
        metrics_port: int | None = None,
    ) -> None:
        if metrics_port is not None and (
            type(metrics_port) is not int or not 1 <= metrics_port <= 65535
        ):
            raise ValueError(
                "Mooncake client metrics_port must be an integer in 1..65535"
            )
        self.master_server_addr = master_server_addr
        self.rdma_devices = rdma_devices
        # The segment this process mounts (`local_segment_bytes`): what keeps
        # its memory alive, its segment ids, and its name, which every put
        # prefers.
        self._local_segment: Any = None
        self._local_segment_ids: list[Any] = []
        self.preferred_segment: str | None = None
        if local_segment_bytes and "MC_STORE_MEMCPY" not in os.environ:
            # A replica in this process's own segment is a local copy only
            # with Mooncake's memcpy path on, which it turns off whenever a
            # transport besides tcp is installed (hip, rdma). Read at setup.
            os.environ["MC_STORE_MEMCPY"] = "1"
        self._stats_lock = threading.Lock()
        self._counts: Counter[str] = Counter()
        self._failures: Counter[str] = Counter()
        store = _new_distributed_store()
        metrics_options = (
            {"enable_client_http_server": True, "client_http_port": metrics_port}
            if metrics_port is not None
            else {}
        )
        # Positional: pybind requires all seven. global_segment_size=0 mounts
        # no segment, local_buffer_size=0 skips the copy-API staging buffer.
        rc = store.setup(
            local_hostname,
            metadata_server,
            0,
            0,
            protocol,
            rdma_devices,
            master_server_addr,
            **metrics_options,
        )
        if rc != 0:
            # The client exists from before `setup`, and so does whatever it
            # started; a caller that reconnects would leave one per attempt.
            try:
                store.close()
            except Exception:  # the setup failure is the error, not this
                logger.warning(
                    "Mooncake Store client close after a failed setup raised",
                    exc_info=True,
                )
            raise RuntimeError(
                f"Mooncake Store client setup failed ({describe(rc)}): master="
                f"{master_server_addr} metadata={metadata_server} "
                f"protocol={protocol} rdma_devices={rdma_devices or '-'} "
                f"local_hostname={local_hostname}"
            )
        self._store = store
        self._get_destination_ready_supported: bool | None = None
        if metrics_port is not None:
            logger.info(
                "Mooncake Store client requested native HTTP metrics on port %d "
                "for %s; check /metrics after startup",
                metrics_port,
                local_hostname,
            )
        if local_segment_bytes:
            self._mount_local_segment(int(local_segment_bytes), protocol)

    def _mount_local_segment(self, nbytes: int, protocol: str) -> None:
        """Mount ``nbytes`` of this process's pinned DRAM into the Store and
        prefer it for every put.

        Raises:
            RuntimeError: The memory or the mount was refused; the client is
                closed.
        """
        try:
            keep, ptr = _alloc_pinned(nbytes)
        except Exception as exc:
            self.close()
            raise RuntimeError(
                f"Mooncake Store: could not pin {nbytes} bytes of host memory "
                f"for the local segment (mooncake_store.local_segment_gib): {exc!r}"
            ) from exc
        result = self._store.mount_segment(ptr, nbytes, protocol)
        rc = int(result.get("ret", -1)) if isinstance(result, dict) else int(result)
        if rc != 0:
            self.close()
            raise RuntimeError(
                f"Mooncake Store could not mount the {nbytes}-byte local segment "
                f"at {ptr:#x} ({describe(rc)})"
            )
        self._local_segment = keep
        self._local_segment_ids = (
            list(result.get("segment_ids", [])) if isinstance(result, dict) else []
        )
        self.preferred_segment = str(self._store.get_hostname())
        logger.info(
            "Mooncake Store: mounted a %.1f GiB local segment at %#x as %s "
            "(puts prefer it; MC_STORE_MEMCPY=%s)",
            nbytes / (1 << 30),
            ptr,
            self.preferred_segment,
            os.environ.get("MC_STORE_MEMCPY", ""),
        )

    # -- memory registration ---------------------------------------------
    def register(self, ptr: int, nbytes: int) -> None:
        """Register a buffer the zero-copy calls may move bytes to or from.

        Raises:
            RuntimeError: Mooncake refused it; every later put of it would
                fail with an unregistered address.
        """
        rc = self._store.register_buffer(int(ptr), int(nbytes))
        if rc != 0:
            raise RuntimeError(
                f"Mooncake Store could not register {int(nbytes)} bytes at "
                f"{int(ptr):#x} ({describe(rc)}) on {self.rdma_devices or 'tcp'}. "
                "HBM needs amdgpu peer memory (MOONCAKE_DISABLE_HIP_DMABUF=1 "
                "without dmabuf support); MC_MAX_MR_SIZE splits large buffers into "
                "several MRs."
            )

    def unregister(self, ptr: int) -> None:
        rc = self._store.unregister_buffer(int(ptr))
        if rc != 0:
            logger.warning(
                "Mooncake Store: unregistering the buffer at %#x failed (%s)",
                int(ptr),
                describe(rc),
            )

    # -- data plane ------------------------------------------------------
    def exists(self, keys: list[str]) -> list[int]:
        """Per key: 1 present, 0 absent, negative on error; order kept.

        Split into calls of at most ``_LOOKUP_BATCH_KEYS`` keys. Every key found
        gets a read lease on the master (10 s by default), which keeps it from
        being evicted before a get that follows promptly.
        """
        results: list[int] = []
        for start in range(0, len(keys), _LOOKUP_BATCH_KEYS):
            batch = keys[start : start + _LOOKUP_BATCH_KEYS]
            codes = list(self._store.batch_is_exist(batch))
            self._check_length("batch_is_exist", codes, batch)
            results.extend(int(code) for code in codes)
            self._count("exists", batch, None, codes, failed=lambda code: code < 0)
        return results

    def put(
        self,
        keys: list[str],
        ptrs: list[int],
        sizes: list[int],
        *,
        group_ids: list[str] | None = None,
        _profile=None,
    ) -> list[int]:
        """Store each buffer under its key; per key 0 or a negative code.

        ``group_ids`` puts each key in that Mooncake group, which the master
        evicts whole. A key that already exists keeps the group it was put in.

        Raises:
            CallRefused: Before ``batch_put_from`` was called (duplicate keys,
                a ``ReplicateConfig`` the binding refuses): nothing is posted.
            Whatever ``batch_put_from`` raises, after which a transfer may
                still be.
        """
        self._check_unique(keys)
        args: list[Any] = [list(keys), [int(p) for p in ptrs], [int(s) for s in sizes]]
        if group_ids is not None:
            try:
                config = _new_replicate_config(group_ids)
                if self.preferred_segment:
                    config.preferred_segment = self.preferred_segment
                args.append(config)
            except Exception as exc:
                raise CallRefused(
                    f"Mooncake Store could not group a put's keys: {exc!r}"
                ) from exc
        if _profile is not None:
            return self._put_profiled(args, keys, sizes, _profile)
        codes = [int(code) for code in self._store.batch_put_from(*args)]
        self._check_length("batch_put_from", codes, keys)
        stored = sum(int(s) for s, code in zip(sizes, codes) if code == 0)
        self._count("put", keys, stored, codes, failed=lambda code: code != 0)
        return codes

    def _put_profiled(self, args, keys, sizes, profile):
        # The worker publishes after reading its buffer-safety clock.
        returned = False
        try:
            profile.start()
            try:
                raw = self._store.batch_put_from(*args)
                returned = True
            finally:
                profile.stop(returned)
            codes = [int(code) for code in raw]
            profile.codes(codes)
            self._check_length("batch_put_from", codes, keys)
            stored = sum(int(size) for size, code in zip(sizes, codes) if code == 0)
            self._count("put", keys, stored, codes, failed=lambda code: code != 0)
            return codes
        except BaseException as exc:
            profile.failed(exc, returned=returned)
            raise

    def supports_get_destination_ready(self) -> bool:
        """Check a capability without submitting data or probing a get call."""
        if self._get_destination_ready_supported is None:
            probe = getattr(self._store, "supports_get_destination_ready", None)
            self._get_destination_ready_supported = callable(probe) and probe() is True
        return self._get_destination_ready_supported

    def get(
        self,
        keys: list[str],
        ptrs: list[int],
        sizes: list[int],
        *,
        destination_ready: bool = False,
    ) -> list[int]:
        """Read each object into its buffer; per key its size or a negative code.

        With destination_ready, prior accesses to every destination have
        completed. The caller holds them exclusively writable through this
        call and retains or quarantines them if completion is uncertain.
        Only staged relay READ copy-out may use this guarantee.

        Raises:
            CallRefused: Before ``batch_get_into`` was called (duplicate
                keys): nothing is posted.
            Whatever ``batch_get_into`` raises, after which a transfer may
                still be.
        """
        self._check_unique(keys)
        if destination_ready and not self.supports_get_destination_ready():
            raise CallRefused(
                "Mooncake native client does not support destination_ready"
            )
        options = {"destination_ready": True} if destination_ready else {}
        # A native exception may follow submission. Never retry without the
        # keyword after TypeError or any other error.
        codes = [
            int(code)
            for code in self._store.batch_get_into(
                list(keys),
                [int(p) for p in ptrs],
                [int(s) for s in sizes],
                **options,
            )
        ]
        self._check_length("batch_get_into", codes, keys)
        read = sum(code for code in codes if code > 0)
        self._count("get", keys, read, codes, failed=lambda code: code < 0)
        return codes

    def put_marker(self, key: str, nbytes: int, *, replicas: int) -> int:
        """Create ``key`` as a hard-pinned object nothing writes; 0 or a negative code.

        Metadata only, through Mooncake's put session: the master reserves
        ``nbytes`` on up to ``replicas`` segments, one each (fewer when there
        are fewer), and commits the object as it is, with no transfer, so this
        works where the fabric does not. Eviction never takes a hard-pinned
        object; a remove does, and so does the loss of every segment holding a
        replica of it. A key that exists returns OBJECT_ALREADY_EXISTS.
        """
        config = _new_marker_config(replicas)
        [code] = self._store.batch_put_session_start([key], [int(nbytes)], config)
        if code == 0:
            [code] = self._store.batch_put_session_end([key])
        if code != 0:
            # Drops a session that could not end, here or in an earlier call,
            # which would refuse the next start (no RPC without one).
            self._store.batch_put_session_revoke([key])
        return int(code)

    def remove(self, key: str, *, force: bool = False) -> int:
        """Remove one object; ``force`` ignores the read leases lookups grant."""
        return int(self._store.remove(key, force))

    def close(self) -> None:
        store = self.__dict__.pop("_store", None)
        if store is None:
            return
        if self._local_segment_ids:
            # Before close: the master stops placing objects in it, and the
            # memory is released only after Mooncake let go of it.
            try:
                store.unmount_segment(self._local_segment_ids)
            except Exception:
                logger.warning(
                    "Mooncake Store: unmounting the local segment raised",
                    exc_info=True,
                )
            self._local_segment_ids = []
        rc = store.close()
        self._local_segment = None
        self.preferred_segment = None
        if rc not in (0, None):
            logger.warning("Mooncake Store client close returned %s", describe(rc))

    # -- accounting ------------------------------------------------------
    def stats(self) -> dict[str, Any]:
        """Cumulative calls, keys, bytes and failures by code, per operation."""
        with self._stats_lock:
            return {"counts": dict(self._counts), "failures": dict(self._failures)}

    def _count(self, op, keys, nbytes, codes, *, failed) -> None:
        """Tally one call; ``nbytes`` is what it moved, None for a lookup.

        For a put that is the chunks the Store holds once it returns: Mooncake
        answers 0 for a key it already had, without moving its bytes, and the
        answer does not tell the two apart.
        """
        bad = [code for code in codes if failed(int(code))]
        with self._stats_lock:
            self._counts[f"{op}_calls"] += 1
            self._counts[f"{op}_keys"] += len(keys)
            if nbytes is not None:
                self._counts[f"{op}_bytes"] += int(nbytes)
            for code in bad:
                self._failures[f"{op}:{describe(code)}"] += 1

    @staticmethod
    def _check_unique(keys: list[str]) -> None:
        if len(set(keys)) != len(keys):
            raise CallRefused(
                "Mooncake Store batch keys must be unique; a duplicate collapses "
                "onto one buffer while both report success"
            )

    @staticmethod
    def _check_length(call: str, codes: list, keys: list[str]) -> None:
        if len(codes) != len(keys):
            raise RuntimeError(
                f"Mooncake Store {call} returned {len(codes)} results for "
                f"{len(keys)} keys"
            )
