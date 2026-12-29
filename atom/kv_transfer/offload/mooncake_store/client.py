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
  the NIC. A failed status query, or a submission that failed after it posted
  part of its work, returns the same ``TRANSFER_FAIL`` within milliseconds, so
  only the result code tells whether a buffer is free (see
  :func:`buffer_settled`).
* The data, lookup, remove and ``setup`` calls release the GIL; ``close`` does
  not. A blocked call spins its thread's CPU core until the transfer is done.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from atom.kv_transfer.offload.kv_store.client import (
    CallRefused,
    CallStats,
    require_answer_per_key,
    require_unique_keys,
)

logger = logging.getLogger("atom")

# Mooncake Store ErrorCode values (mooncake-store/include/types.h, v0.3.14 and
# the commit the release image builds).
INTERNAL_ERROR = -1
BUFFER_OVERFLOW = -10
NO_AVAILABLE_HANDLE = -200
INVALID_KEY = -400
INVALID_PARAMS = -600
ILLEGAL_CLIENT = -601
INVALID_WRITE = -700
INVALID_REPLICA = -702
REPLICA_IS_NOT_READY = -703
OBJECT_NOT_FOUND = -704
OBJECT_ALREADY_EXISTS = -705
OBJECT_HAS_LEASE = -706
LEASE_EXPIRED = -707
TRANSFER_FAIL = -800
CHECKSUM_MISMATCH = -801
RPC_FAIL = -900
RPC_TIMEOUT = -901
UNAVAILABLE_IN_CURRENT_STATUS = -1010
BUCKET_NOT_FOUND = -1200
TASK_PENDING_LIMIT_EXCEEDED = -1401
TENANT_QUOTA_EXCEEDED = -1700
TENANT_NOT_REGISTERED = -1701

_ERROR_NAMES = {
    INTERNAL_ERROR: "INTERNAL_ERROR",
    BUFFER_OVERFLOW: "BUFFER_OVERFLOW",
    NO_AVAILABLE_HANDLE: "NO_AVAILABLE_HANDLE",
    INVALID_KEY: "INVALID_KEY",
    INVALID_PARAMS: "INVALID_PARAMS",
    ILLEGAL_CLIENT: "ILLEGAL_CLIENT",
    INVALID_WRITE: "INVALID_WRITE",
    INVALID_REPLICA: "INVALID_REPLICA",
    REPLICA_IS_NOT_READY: "REPLICA_IS_NOT_READY",
    OBJECT_NOT_FOUND: "OBJECT_NOT_FOUND",
    OBJECT_ALREADY_EXISTS: "OBJECT_ALREADY_EXISTS",
    OBJECT_HAS_LEASE: "OBJECT_HAS_LEASE",
    LEASE_EXPIRED: "LEASE_EXPIRED",
    TRANSFER_FAIL: "TRANSFER_FAIL",
    CHECKSUM_MISMATCH: "CHECKSUM_MISMATCH",
    RPC_FAIL: "RPC_FAIL",
    RPC_TIMEOUT: "RPC_TIMEOUT",
    UNAVAILABLE_IN_CURRENT_STATUS: "UNAVAILABLE_IN_CURRENT_STATUS",
    BUCKET_NOT_FOUND: "BUCKET_NOT_FOUND",
    TASK_PENDING_LIMIT_EXCEEDED: "TASK_PENDING_LIMIT_EXCEEDED",
    TENANT_QUOTA_EXCEEDED: "TENANT_QUOTA_EXCEEDED",
    TENANT_NOT_REGISTERED: "TENANT_NOT_REGISTERED",
}

# Most keys one `batch_is_exist` call carries.
_LOOKUP_BATCH_KEYS = 8192
# Why a batch must not name a key twice.
_DUPLICATE_KEYS = "a duplicate collapses onto one buffer while both report success"

# Failures after which Mooncake has no transfer outstanding on the key's
# buffer: every place a get or a put of one memory replica returns the code is
# before the transfer is submitted or after it completed. A put answers its
# BatchPutEnd's error only when the transfer succeeded: a failed one keeps its
# own code. Left out, so quarantined: TRANSFER_FAIL; INTERNAL_ERROR, the
# catch-all; and the file and DFS errors, which a direct DFS read returns too.
_SETTLED_FAILURES = frozenset(
    {
        # The master refused the put's start or the get's query.
        NO_AVAILABLE_HANDLE,
        OBJECT_ALREADY_EXISTS,
        REPLICA_IS_NOT_READY,
        TASK_PENDING_LIMIT_EXCEEDED,
        TENANT_QUOTA_EXCEEDED,
        TENANT_NOT_REGISTERED,
        # The client refused the call, or found no complete replica to read.
        INVALID_PARAMS,
        INVALID_REPLICA,
        # An owner could not bring an object back from its disk to be read.
        BUFFER_OVERFLOW,
        INVALID_KEY,
        BUCKET_NOT_FOUND,
        # The put's bytes arrived, but the master did not take its end: another
        # client had taken the key over, or it was no longer being written.
        ILLEGAL_CLIENT,
        INVALID_WRITE,
        # The get's bytes arrived, but too late, or not as they were stored.
        LEASE_EXPIRED,
        OBJECT_HAS_LEASE,
        CHECKSUM_MISMATCH,
        # The master, before the transfer or after it.
        OBJECT_NOT_FOUND,
        UNAVAILABLE_IN_CURRENT_STATUS,
        RPC_FAIL,
        RPC_TIMEOUT,
    }
)


def describe(rc: int) -> str:
    """A Mooncake result code by name, e.g. ``OBJECT_NOT_FOUND(-704)``."""
    rc = int(rc)
    name = _ERROR_NAMES.get(rc)
    return f"{name}({rc})" if name is not None else f"rc={rc}"


def buffer_settled(rc: int) -> bool:
    """Whether ``rc`` proves that no transfer can still reach the key's buffer.

    A success and the failures of ``_SETTLED_FAILURES`` do. TRANSFER_FAIL,
    INTERNAL_ERROR and any code this module does not know do not, however soon
    the call returned: Mooncake answers TRANSFER_FAIL for a transfer that ended
    in failure, but also for one it stopped watching -- its batch wait ran out,
    a status query failed, or a submission failed after posting part of the
    work -- and the code does not say which.
    """
    rc = int(rc)
    return rc >= 0 or rc in _SETTLED_FAILURES


class CallClock:
    """Times one Store call, for the messages about a transfer left unsettled.

    Mooncake times its batch wait on the wall clock, which a clock step moves:
    the longer of the monotonic and the wall-clock span never reads shorter
    than the wait that ran out.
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
    with Mooncake's own per-key codes, plus ``put_marker``, ``remove``,
    ``remove_many`` and the lease-free ``probe``.
    """

    def __init__(
        self,
        *,
        local_hostname: str,
        metadata_server: str,
        master_server_addr: str,
        protocol: str,
        rdma_devices: str,
    ) -> None:
        self.master_server_addr = master_server_addr
        self.rdma_devices = rdma_devices
        self._calls = CallStats()
        store = _new_distributed_store()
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
            require_answer_per_key("Mooncake Store", "batch_is_exist", codes, batch)
            results.extend(int(code) for code in codes)
            self._count("exists", batch, None, codes, failed=lambda code: code < 0)
        return results

    def probe(self, keys: list[str]) -> list[int]:
        """:meth:`exists` without the read lease: per key 1, 0 or negative.

        ``batch_probe_key(keys, "none")`` asks the master's ``BatchProbeKey``
        with no lease mode: a point-in-time answer that leaves every key's
        lease deadline, and with it its place in the eviction order, as it was.
        """
        results: list[int] = []
        for start in range(0, len(keys), _LOOKUP_BATCH_KEYS):
            batch = keys[start : start + _LOOKUP_BATCH_KEYS]
            codes = list(self._store.batch_probe_key(batch, "none", 1))
            require_answer_per_key("Mooncake Store", "batch_probe_key", codes, batch)
            results.extend(int(code) for code in codes)
            self._count("probe", batch, None, codes, failed=lambda code: code < 0)
        return results

    def put(
        self,
        keys: list[str],
        ptrs: list[int],
        sizes: list[int],
        *,
        group_ids: list[str] | None = None,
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
        require_unique_keys(keys, "Mooncake Store", _DUPLICATE_KEYS)
        args: list[Any] = [list(keys), [int(p) for p in ptrs], [int(s) for s in sizes]]
        if group_ids is not None:
            try:
                args.append(_new_replicate_config(group_ids))
            except Exception as exc:
                raise CallRefused(
                    f"Mooncake Store could not group a put's keys: {exc!r}"
                ) from exc
        codes = [int(code) for code in self._store.batch_put_from(*args)]
        require_answer_per_key("Mooncake Store", "batch_put_from", codes, keys)
        stored = sum(int(s) for s, code in zip(sizes, codes) if code == 0)
        self._count("put", keys, stored, codes, failed=lambda code: code != 0)
        return codes

    def get(self, keys: list[str], ptrs: list[int], sizes: list[int]) -> list[int]:
        """Read each object into its buffer; per key its size or a negative code.

        Raises:
            CallRefused: Before ``batch_get_into`` was called (duplicate
                keys): nothing is posted.
            Whatever ``batch_get_into`` raises, after which a transfer may
                still be.
        """
        require_unique_keys(keys, "Mooncake Store", _DUPLICATE_KEYS)
        codes = [
            int(code)
            for code in self._store.batch_get_into(
                list(keys), [int(p) for p in ptrs], [int(s) for s in sizes]
            )
        ]
        require_answer_per_key("Mooncake Store", "batch_get_into", codes, keys)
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

    def remove_many(self, keys: list[str], *, force: bool = False) -> list[int]:
        """Remove each key; per key 0 or a negative code, order kept.

        One ``batch_remove``. Without ``force`` a key under a read lease is
        refused (OBJECT_HAS_LEASE) and stays.
        """
        if not keys:
            return []
        codes = [int(code) for code in self._store.batch_remove(list(keys), force)]
        require_answer_per_key("Mooncake Store", "batch_remove", codes, keys)
        self._count("remove", keys, None, codes, failed=lambda code: code != 0)
        return codes

    def close(self) -> None:
        store = self.__dict__.pop("_store", None)
        if store is None:
            return
        rc = store.close()
        if rc not in (0, None):
            logger.warning("Mooncake Store client close returned %s", describe(rc))

    # -- accounting ------------------------------------------------------
    def stats(self) -> dict[str, Any]:
        """Cumulative calls, keys, bytes and failures by code, per operation."""
        return self._calls.snapshot()

    def _count(self, op, keys, nbytes, codes, *, failed) -> None:
        """Tally one call; ``nbytes`` is what it moved, None for a lookup.

        For a put that is the chunks the Store holds once it returns: Mooncake
        answers 0 for a key it already had, without moving its bytes, and the
        answer does not tell the two apart.
        """
        self._calls.count(
            op, keys, nbytes, [describe(code) for code in codes if failed(int(code))]
        )
