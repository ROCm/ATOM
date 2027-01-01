# SPDX-License-Identifier: MIT
"""Bounded, single-HCA Mooncake engines for a physically separated RDMA fabric."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable

from atom.process_env import memlock_hint

logger = logging.getLogger("atom")


class RailEnginePool:
    """Keep each engine on one rail; never mutate a shared engine per request.

    Memory belongs to the connector and must outlive this pool. All engines
    register exactly the same MR ranges, but own separate lkeys and metadata,
    using the RPC address supplied by local_ip_for_device. Multiple rails can
    share a reachable host address while retaining separate HCA filters.

    The connector calls initialize_rails() at startup, right after
    set_regions() and before the producer serves: every non-primary rail is
    created and registered in its own thread, in parallel, so startup grows
    by about the slowest rail and no registration runs on the transfer path.
    A ready rail is returned without taking any lock. get() still creates a
    rail under that rail's own lock if it is asked for one that is not ready
    (initialize_rails() not called yet); that request then holds its caller's
    thread until the rail is registered. Each rail is created at most once.
    A failed rail stays failed until restart rather than retrying registration
    on every request or silently falling back to an unreachable rail.
    """

    def __init__(
        self,
        factory,
        primary,
        primary_device,
        devices,
        local_ip_for_device: Callable[[str], str],
        thread_initializer: Callable[[], None] | None = None,
    ):
        self._factory = factory
        # Run first in each initialize_rails() thread, as the send workers'
        # executor initializer runs first in theirs (the connector passes
        # torch.cuda.set_device for its device).
        self._thread_initializer = thread_initializer
        self._primary_device = primary_device
        self._devices = frozenset(devices)
        if not primary_device or primary_device not in self._devices:
            raise ValueError("The primary HCA must be one of the configured rails")
        self._engines = {primary_device: primary}
        self._errors = {}
        self._local_ip_for_device = local_ip_for_device
        self._regions = None
        self._lock = threading.Lock()  # guards set_regions only
        # One lock per rail, created up front so no lock is created lazily.
        self._device_locks = {device: threading.Lock() for device in self._devices}

    def set_regions(self, ptrs, sizes):
        if len(ptrs) != len(sizes) or not ptrs:
            raise ValueError("Nonempty, aligned registration lists are required")
        with self._lock:
            if self._regions is not None:
                raise RuntimeError(
                    "Replacing live rail memory registrations is unsupported"
                )
            self._regions = tuple(zip(ptrs, sizes))

    def initialize_rails(self):
        """Create and register every non-primary rail, one thread per rail,
        and wait for all of them. A rail that fails is logged and stays
        failed (get() raises its cached error); the primary and the other
        rails are unaffected. Returns the sorted names of the failed rails."""
        if self._regions is None:
            raise RuntimeError("Rail memory regions are not ready")
        devices = sorted(self._devices - {self._primary_device})
        failed = []

        def init_one(device):
            try:
                if self._thread_initializer is not None:
                    try:
                        self._thread_initializer()
                    except Exception as exc:
                        # Cache it like a registration failure: no retry on
                        # the request path.
                        with self._device_locks[device]:
                            self._errors.setdefault(device, str(exc))
                        raise
                self._initialize(device)
            except Exception:
                logger.exception("PD_RAIL_INIT_FAILED device=%s", device)
                failed.append(device)

        started = time.monotonic()
        threads = [
            threading.Thread(
                target=init_one, args=(device,), name=f"rail-init-{device}", daemon=True
            )
            for device in devices
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        logger.info(
            "PD_RAILS_INITIALIZED rails=%d failed=%s elapsed_ms=%.3f",
            len(devices),
            ",".join(sorted(failed)) or "none",
            (time.monotonic() - started) * 1000,
        )
        return sorted(failed)

    def get(self, device):
        if not isinstance(device, str) or not device or device not in self._devices:
            raise ValueError(
                f"Consumer HCA {device!r} is not a configured matching rail"
            )
        # Fast path: an engine is published only after it is fully registered,
        # and a published engine is never replaced, so no lock is needed.
        if self._regions is not None:
            engine = self._engines.get(device)
            if engine is not None:
                return engine
        return self._initialize(device)

    def _initialize(self, device):
        with self._device_locks[device]:
            if self._regions is None:
                raise RuntimeError("Rail memory regions are not ready")
            if device in self._errors:
                raise RuntimeError(
                    f"Rail {device} initialization previously failed: {self._errors[device]}"
                )
            if device in self._engines:
                return self._engines[device]
            engine = None
            registered = []
            started = time.monotonic()
            try:
                # Resolve the control-plane RPC address independently of the
                # HCA filter used for RDMA transfers.
                local_ip = self._local_ip_for_device(device)
                if not isinstance(local_ip, str) or not local_ip:
                    raise ValueError(f"No local address resolved for rail {device}")
                engine = self._factory()
                ret = engine.initialize(local_ip, "P2PHANDSHAKE", "rdma", device)
                if ret != 0:
                    raise RuntimeError(
                        f"initialize({device}, {local_ip}) returned {ret}"
                    )
                # Individual registration makes rollback exact on partial failure.
                for ptr, size in self._regions:
                    ret = engine.register_memory(ptr, size)
                    if ret != 0:
                        raise RuntimeError(
                            f"register_memory({device}, {ptr:#x}, {size}) "
                            f"returned {ret}{memlock_hint()}"
                        )
                    registered.append(ptr)
                logger.info(
                    "PD_RAIL_READY device=%s local_ip=%s rpc_port=%d "
                    "chunks=%d elapsed_ms=%.3f",
                    device,
                    local_ip,
                    engine.get_rpc_port(),
                    len(registered),
                    (time.monotonic() - started) * 1000,
                )
                self._engines[device] = engine
                return engine
            except Exception as exc:
                self._errors[device] = str(exc)
                if engine is not None:
                    for ptr in reversed(registered):
                        try:
                            ret = engine.unregister_memory(ptr)
                            if ret != 0:
                                logger.error(
                                    "Rail rollback failed: device=%s ptr=%#x ret=%s",
                                    device,
                                    ptr,
                                    ret,
                                )
                        except Exception:
                            logger.exception(
                                "Rail rollback failed: device=%s ptr=%#x", device, ptr
                            )
                raise
