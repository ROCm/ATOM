# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Background poller for Mooncake Store master DRAM occupancy.

`mooncake_master` serves Prometheus metrics on its HTTP admin port
(`--metrics_port`, default 9003 in Mooncake, 26090 in ATOM launchers),
including `master_allocated_bytes` and `master_total_capacity_bytes`.

The API server's metrics refresh runs inline on the asyncio event loop, so
this poller runs on a single daemon thread per API hub and serves cached byte
totals via an O(1) lock-protected `snapshot()` call.
"""

from __future__ import annotations

import logging
import math
import re
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from atom.kv_transfer.offload.mooncake_store.config import (
    StorePool,
    parse_mooncake_store_config,
)

logger = logging.getLogger("atom")

# Mooncake `MetricsBootstrapConfig::kDefaultPort`.
_MOONCAKE_DEFAULT_METRICS_PORT = 9003
# ATOM `pd_server_atom.sh` default ports: rpc=26051, metadata=26080, metrics=26090.
_ATOM_DEFAULT_MASTER_PORT = 26051
_ATOM_DEFAULT_METADATA_PORT = 26080
_ATOM_DEFAULT_METRICS_PORT = 26090
_ATOM_METADATA_TO_METRICS_OFFSET = (
    _ATOM_DEFAULT_METRICS_PORT - _ATOM_DEFAULT_METADATA_PORT
)

_POLL_INTERVAL_S = 2.0
_BACKOFF_INTERVAL_S = 15.0
_HTTP_TIMEOUT_S = 1.0
_MAX_STALE_FAILURES = 3

# Unlabeled Prometheus gauge lines: `<name> <value>[ <timestamp>]`.
_ALLOCATED_RE = re.compile(
    r"^master_allocated_bytes[ \t]+([^\s]+)(?:[ \t]+[^\s]+)?$", re.MULTILINE
)
_CAPACITY_RE = re.compile(
    r"^master_total_capacity_bytes[ \t]+([^\s]+)(?:[ \t]+[^\s]+)?$", re.MULTILINE
)


def _parse_nonneg_int(match: re.Match[str]) -> int | None:
    try:
        value = float(match.group(1))
    except ValueError:
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return round(value)


def parse_master_capacity(text: str) -> tuple[int, int] | None:
    """Extract ``(allocated_bytes, total_capacity_bytes)`` from master ``/metrics``.

    Mooncake's `MasterMetricManager::serialize_metrics()` omits untouched
    zero-valued gauges, so a missing `master_allocated_bytes` alongside a
    positive `master_total_capacity_bytes` reads as 0 allocated bytes.
    Returns ``None`` when `master_total_capacity_bytes` is absent or <= 0.
    """
    cap_match = _CAPACITY_RE.search(text)
    if cap_match is None:
        return None
    total_bytes = _parse_nonneg_int(cap_match)
    if total_bytes is None or total_bytes <= 0:
        return None
    alloc_match = _ALLOCATED_RE.search(text)
    if alloc_match is None:
        used_bytes = 0
    else:
        used_bytes = _parse_nonneg_int(alloc_match)
        if used_bytes is None:
            return None
    return used_bytes, total_bytes


def _split_host_port(address: str) -> tuple[str, int]:
    host, _, port_str = address.rpartition(":")
    if not host or not port_str.isdigit():
        raise ValueError(f"Expected host:port address, got {address!r}")
    return host, int(port_str)


def _format_url(host: str, port: int) -> str:
    if ":" in host and not (host.startswith("[") and host.endswith("]")):
        host = f"[{host}]"
    return f"http://{host}:{port}/metrics"


def candidate_metrics_ports(
    pool: StorePool, explicit_port: int | None = None
) -> tuple[int, ...]:
    """Ordered HTTP ports to query for a Mooncake master's ``/metrics`` endpoint."""
    if explicit_port is not None:
        return (explicit_port,)

    _, rpc_port = _split_host_port(pool.master)
    ports: list[int] = []

    try:
        parsed = urllib.parse.urlparse(pool.metadata)
        meta_port = parsed.port if parsed.scheme in ("http", "https") else None
    except ValueError:
        meta_port = None

    if meta_port is not None and (
        meta_port == _ATOM_DEFAULT_METADATA_PORT
        or (
            rpc_port - _ATOM_DEFAULT_MASTER_PORT
            == meta_port - _ATOM_DEFAULT_METADATA_PORT
        )
    ):
        derived = meta_port + _ATOM_METADATA_TO_METRICS_OFFSET
        if 1 <= derived <= 65535:
            ports.append(derived)

    if (
        rpc_port == _ATOM_DEFAULT_MASTER_PORT
        and _ATOM_DEFAULT_METRICS_PORT not in ports
    ):
        ports.append(_ATOM_DEFAULT_METRICS_PORT)

    if _MOONCAKE_DEFAULT_METRICS_PORT not in ports:
        ports.append(_MOONCAKE_DEFAULT_METRICS_PORT)

    return tuple(ports)


def _default_fetch(url: str, timeout_s: float) -> str | None:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            if getattr(resp, "status", 200) != 200:
                return None
            return resp.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return None


@dataclass
class _TargetState:
    host: str
    candidates: tuple[int, ...]
    resolved_port: int | None = None
    last_reading: tuple[int, int] | None = None
    consecutive_failures: int = 0


class MasterCapacityPoller:
    """Periodically reads Mooncake master DRAM capacity without blocking callers."""

    def __init__(
        self,
        pools: Sequence[StorePool],
        *,
        metrics_ports: Mapping[str, int] | None = None,
        poll_interval_s: float = _POLL_INTERVAL_S,
        backoff_interval_s: float = _BACKOFF_INTERVAL_S,
        timeout_s: float = _HTTP_TIMEOUT_S,
        fetch: Callable[[str, float], str | None] = _default_fetch,
        auto_start: bool = True,
    ) -> None:
        self._targets: list[_TargetState] = []
        seen_masters: set[tuple[str, tuple[int, ...]]] = set()
        for pool in pools:
            host, _ = _split_host_port(pool.master)
            explicit = (
                metrics_ports.get(pool.master) if metrics_ports is not None else None
            )
            ports = candidate_metrics_ports(pool, explicit)
            key = (host, ports)
            if key not in seen_masters:
                seen_masters.add(key)
                self._targets.append(_TargetState(host=host, candidates=ports))

        self._poll_interval_s = poll_interval_s
        self._backoff_interval_s = backoff_interval_s
        self._timeout_s = timeout_s
        self._fetch = fetch

        self._lock = threading.Lock()
        self._snapshot: tuple[int, int] | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        if auto_start and self._targets:
            self.start()

    def start(self) -> None:
        if self._thread is not None or not self._targets:
            return
        self._thread = threading.Thread(
            target=self._run,
            name="mooncake-master-metrics",
            daemon=True,
        )
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        self._thread = None

    def snapshot(self) -> tuple[int, int] | None:
        """Latest ``(used_bytes, total_bytes)`` across all responding masters, or None."""
        with self._lock:
            return self._snapshot

    def poll_once(self) -> bool:
        """Fetch capacity once from every distinct master; returns True if all succeeded."""
        any_failed = False
        for target in self._targets:
            if self._stop.is_set():
                return False
            ports_to_try = (
                (target.resolved_port,)
                + tuple(p for p in target.candidates if p != target.resolved_port)
                if target.resolved_port is not None
                else target.candidates
            )
            reading: tuple[int, int] | None = None
            for port in ports_to_try:
                body = self._fetch(_format_url(target.host, port), self._timeout_s)
                if body is None:
                    continue
                parsed = parse_master_capacity(body)
                if parsed is None:
                    continue
                target.resolved_port = port
                reading = parsed
                break

            if reading is not None:
                target.last_reading = reading
                target.consecutive_failures = 0
            else:
                any_failed = True
                target.consecutive_failures += 1
                if target.consecutive_failures >= _MAX_STALE_FAILURES:
                    target.last_reading = None

        used_sum = 0
        total_sum = 0
        seen_endpoints: set[tuple[str, int]] = set()
        for target in self._targets:
            if target.last_reading is None:
                continue
            if target.resolved_port is not None:
                endpoint = (target.host, target.resolved_port)
                if endpoint in seen_endpoints:
                    continue
                seen_endpoints.add(endpoint)
            used_sum += target.last_reading[0]
            total_sum += target.last_reading[1]

        with self._lock:
            self._snapshot = (used_sum, total_sum) if total_sum > 0 else None
        return not any_failed and total_sum > 0

    def _run(self) -> None:
        while not self._stop.is_set():
            ok = False
            try:
                ok = self.poll_once()
            except Exception:
                logger.debug("Mooncake master metrics poll failed", exc_info=True)
            wait_s = self._poll_interval_s if ok else self._backoff_interval_s
            self._stop.wait(wait_s)


def create_poller(
    kv_transfer_config: Mapping[str, Any] | None,
) -> MasterCapacityPoller | None:
    """Factory hook registered on `KVConnectorFactory` for `mooncake_store`."""
    try:
        cfg = parse_mooncake_store_config(kv_transfer_config)
        pools = cfg.store_masters()
        metrics_ports = {
            pool.master: port
            for pool in pools
            if (port := cfg.metrics_port_for(pool.master)) is not None
        }
        return MasterCapacityPoller(pools, metrics_ports=metrics_ports)
    except Exception:
        logger.debug(
            "Skipping Mooncake master metrics poller: failed to initialize",
            exc_info=True,
        )
        return None
