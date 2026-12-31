# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Settings of the native Mooncake Store offload connector.

They come from the connector's ``kv_connector_extra_config`` -- the top-level
transfer config when it has none, as ``max_pending_saves`` is read -- under
keys prefixed ``mooncake_store.``. The scheduler and every worker parse the
same dict, so both sides agree on the chunk size and on the Store they address.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from numbers import Real
from typing import Any, NamedTuple

from atom.kv_transfer.offload import config as offcfg
from atom.kv_transfer.offload.kv_store.layouts import check_store_engine
from atom.kv_transfer.offload.mooncake_store.layouts import require_mooncake_layout
from atom.kv_transfer.offload.mooncake_store.nic import parse_device_list

KEY_PREFIX = "mooncake_store."
_MIB = 1 << 20
_PROTOCOLS = ("rdma", "tcp")


class StorePool(NamedTuple):
    """The master of one Store pool."""

    master: str
    metadata: str


@dataclass(frozen=True)
class MooncakeStoreOffloadConfig:
    """Parsed ``mooncake_store.*`` settings; see the offload README's table."""

    # One shared pool: its master's RPC address and metadata server. Both None
    # when `pools` is set.
    master: str | None
    metadata: str | None
    # Per-NIC pools keyed by RDMA device; empty for one shared pool.
    pools: Mapping[str, StorePool]
    # Without pools, a worker NIC in this list is refused.
    owner_rdma_devices: tuple[str, ...]
    # Override of the PCI-local NIC: one for every GPU, or one per GPU ordinal.
    rdma_devices: tuple[str, ...]
    # Worker transfer protocol. The scheduler's lookup client is always tcp.
    protocol: str
    local_hostname: str
    chunk_tokens: int
    load_pool_mib: int
    save_pool_mib: int
    save_abandon_timeout_s: float
    # With DP session affinity, a session moves off its owner once the owner
    # holds max(1, margin x mean) requests above the per-rank mean and another
    # rank is as far below it, and loads its history from the Store; None
    # keeps sessions pinned.
    session_migrate_margin: float | None = None
    # First port of the workers' Mooncake HTTP metrics (`worker_metrics_port`);
    # None serves none.
    worker_metrics_port_base: int | None = None
    # HTTP admin/metrics port of the shared Mooncake master (`--metrics_port`);
    # None auto-detects ATOM's default (26090 / metadata+10) and Mooncake's 9003.
    master_metrics_port: int | None = None
    # Per-master HTTP metrics ports declared inside `mooncake_store.pools`,
    # keyed by master RPC `host:port`. Derived from `pools`, not a top-level key.
    pool_metrics_ports: Mapping[str, int] = field(default_factory=dict)

    @property
    def load_pool_bytes(self) -> int:
        return self.load_pool_mib * _MIB

    @property
    def save_pool_bytes(self) -> int:
        return self.save_pool_mib * _MIB

    def store_masters(self) -> list[StorePool]:
        """Every distinct ``(master, metadata)`` a lookup must ask."""
        if not self.pools:
            return [self.pool_of(None)]
        return sorted(set(self.pools.values()))

    def metrics_port_for(self, master: str) -> int | None:
        """Explicit HTTP metrics port configured for ``master``, or None."""
        if self.pools:
            return self.pool_metrics_ports.get(master)
        return self.master_metrics_port

    def pool_of(self, nic: str | None) -> StorePool:
        """The pool of the worker whose Store client uses RDMA device ``nic``.

        Raises:
            ValueError: Per-NIC pools have none for ``nic``.
        """
        if not self.pools:
            return StorePool(str(self.master), str(self.metadata))
        pool = self.pools.get(nic)
        if pool is None:
            raise ValueError(
                f"mooncake_store.pools has no pool for RDMA device {nic!r} "
                f"(pools: {', '.join(sorted(self.pools))})"
            )
        return pool


# The known top-level setting names, after KEY_PREFIX.
_FIELDS = tuple(
    f.name for f in fields(MooncakeStoreOffloadConfig) if f.name != "pool_metrics_ports"
)


def store_chunk_tokens(kv_transfer_config: Mapping[str, Any] | None) -> int:
    """The transfer granularity shared by routing and the Store connector."""
    return offcfg.connector_integer(
        offcfg.connector_extras(kv_transfer_config), "mooncake_store.chunk_tokens", 256
    )


def parse_mooncake_store_config(
    kv_transfer_config: Mapping[str, Any] | None,
) -> MooncakeStoreOffloadConfig:
    """Parse and validate the ``mooncake_store.*`` keys of a transfer config.

    Keys outside that prefix belong to other parts of ATOM and are ignored.

    Raises:
        ValueError: An unknown ``mooncake_store.*`` key, a value of the wrong
            type or out of range, neither a shared master nor pools, or pools
            without rdma.
    """
    extra = offcfg.connector_extras(kv_transfer_config)
    values: dict[str, Any] = {}
    for key, value in extra.items():
        if not (isinstance(key, str) and key.startswith(KEY_PREFIX)):
            continue
        name = key[len(KEY_PREFIX) :]
        if name not in _FIELDS:
            raise ValueError(
                f"unknown Mooncake Store offload setting {key!r}; known: "
                f"{', '.join(KEY_PREFIX + field for field in _FIELDS)}"
            )
        values[name] = value

    protocol = _choice(
        "mooncake_store.protocol", values.get("protocol", "rdma"), _PROTOCOLS
    )
    pools, pool_metrics_ports = _pools(values.get("pools"))
    master = values.get("master")
    metadata = values.get("metadata")
    master_metrics_port = _optional_port(
        "mooncake_store.master_metrics_port", values.get("master_metrics_port")
    )
    if pools:
        if master is not None or metadata is not None:
            raise ValueError(
                "set either mooncake_store.master and mooncake_store.metadata "
                "(one shared pool) or mooncake_store.pools (one pool per NIC), "
                "not both"
            )
        if master_metrics_port is not None:
            raise ValueError(
                "set metrics_port per entry inside mooncake_store.pools "
                "instead of mooncake_store.master_metrics_port"
            )
        if protocol != "rdma":
            raise ValueError(
                "mooncake_store.pools keys the Store pools by RDMA device; a tcp "
                "Store client has none"
            )
    else:
        if master is None or metadata is None:
            raise ValueError(
                "the Mooncake Store offload needs mooncake_store.master and "
                "mooncake_store.metadata, or mooncake_store.pools"
            )
        master = _address("mooncake_store.master", master)
        metadata = offcfg._strict_text("mooncake_store.metadata", metadata)

    local_hostname = values.get("local_hostname")
    if local_hostname is None:
        from atom.utils.network import get_ip

        local_hostname = get_ip()

    return MooncakeStoreOffloadConfig(
        master=master,
        metadata=metadata,
        pools=pools,
        owner_rdma_devices=_devices(
            "mooncake_store.owner_rdma_devices", values.get("owner_rdma_devices", "")
        ),
        rdma_devices=_devices(
            "mooncake_store.rdma_devices", values.get("rdma_devices", "")
        ),
        protocol=protocol,
        local_hostname=offcfg._strict_text(
            "mooncake_store.local_hostname", local_hostname
        ),
        chunk_tokens=offcfg.connector_integer(
            extra, "mooncake_store.chunk_tokens", 256
        ),
        load_pool_mib=offcfg._strict_integer(
            "mooncake_store.load_pool_mib", values.get("load_pool_mib", 1024), minimum=1
        ),
        save_pool_mib=offcfg._strict_integer(
            "mooncake_store.save_pool_mib", values.get("save_pool_mib", 256), minimum=1
        ),
        save_abandon_timeout_s=offcfg._positive_seconds(
            "mooncake_store.save_abandon_timeout_s",
            values.get("save_abandon_timeout_s", 300.0),
        ),
        session_migrate_margin=_margin(
            "mooncake_store.session_migrate_margin",
            values.get("session_migrate_margin"),
        ),
        worker_metrics_port_base=(
            None
            if (port_base := values.get("worker_metrics_port_base")) is None
            else offcfg._strict_integer(
                "mooncake_store.worker_metrics_port_base", port_base, minimum=1
            )
        ),
        master_metrics_port=master_metrics_port,
        pool_metrics_ports=pool_metrics_ports,
    )


def pool_sharing(kv_transfer_config: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """What DP routing may count on (`KVConnectorFactory.pool_sharing`): every
    rank loads from the one Store, so a session may move off a crowded owner
    once a margin is set. None without one, which leaves routing as it was.
    The role and the shared pool are the factory's to check, as for any
    offload tier it loads from (`KVConnectorFactory.offload_tier`)."""
    margin = parse_mooncake_store_config(kv_transfer_config).session_migrate_margin
    if margin is None:
        return None
    return {
        "session_migrate_margin": margin,
        "margin_key": "mooncake_store.session_migrate_margin",
    }


def store_state_tier(config: Any) -> bool:
    """Whether this model's Store objects come with checkpoint images of its
    per-request state (`state_offload.STATE_TIER_LAYOUTS`)."""
    from atom.model_engine.state_offload import tier_keeps_state

    layout = offcfg.select_offload_layout(config)
    return tier_keeps_state("mooncake_store", layout, config)


def store_worker_class(config: Any) -> type:
    """The Store's worker connector class for `config`: the state tier's for a
    layout whose state the Store keeps. Muse Spark's hybrid KV layout
    (`model_engine/swa_window.py`) has its own, which also move the SWA tails
    (`offload/muse_swa.py`), with the state tier's where the Store keeps the
    draft's rings."""
    from atom.model_engine.swa_window import swa_hybrid_enabled

    if swa_hybrid_enabled(config):
        from atom.kv_transfer.offload.muse_swa import (
            MuseSwaMooncakeConnector,
            MuseSwaStateConnector,
        )

        return (
            MuseSwaStateConnector
            if store_state_tier(config)
            else MuseSwaMooncakeConnector
        )
    if store_state_tier(config):
        from atom.kv_transfer.offload.mooncake_store.state_tier import (
            MooncakeStoreStateConnector,
        )

        return MooncakeStoreStateConnector
    from atom.kv_transfer.offload.mooncake_store.worker import (
        MooncakeStoreOffloadConnector,
    )

    return MooncakeStoreOffloadConnector


def store_scheduler_class(config: Any) -> type:
    """The Store's scheduler connector class for `config`, as `store_worker_class`."""
    from atom.model_engine.swa_window import swa_hybrid_enabled

    if swa_hybrid_enabled(config):
        from atom.kv_transfer.offload.muse_swa import (
            MuseSwaScheduler,
            MuseSwaStateScheduler,
        )

        return MuseSwaStateScheduler if store_state_tier(config) else MuseSwaScheduler
    if store_state_tier(config):
        from atom.kv_transfer.offload.mooncake_store.state_tier import (
            MooncakeStoreStateScheduler,
        )

        return MooncakeStoreStateScheduler
    from atom.kv_transfer.offload.mooncake_store.scheduler import (
        MooncakeStoreOffloadScheduler,
    )

    return MooncakeStoreOffloadScheduler


def check_engine_compatibility(cfg: MooncakeStoreOffloadConfig, config: Any) -> None:
    """Accept dense, M3 PAGE, V4.1 replay PAGEs, Kimi-K3 and Muse Spark's draft
    ring; refuse other layouts and DCP.

    M3 uses complete PAGE regions, including its NSA index cache. V4.1's PAGE
    regions are stored the same way and its request state is rebuilt by replay.
    That V4.1 on the Store needs bounded replay is the model's own runtime gate
    (`deepseek_v41.config.validate_runtime_config`). Kimi-K3 stores its KDA
    state images beside its dense KV (`mooncake_store.state_tier`), and so does
    a Muse Spark draft ring beside the target's PAGEs. Other hybrid
    layouts need a state tier this connector does not carry. A DCP rank's pages
    cover a virtual block that the chunk keys do not name.

    Raises:
        ValueError: The model is not one of dense, M3, V4.1, Kimi-K3 or Muse
            Spark, DCP > 1, the chunk is not a whole number of KV blocks, or
            worker metrics ports are asked for with prefill context
            parallelism or would lie past 65535.
    """
    require_mooncake_layout(offcfg.select_offload_layout(config))
    check_store_engine(
        config,
        cfg.chunk_tokens,
        offload="the Mooncake Store offload",
        chunk_setting="mooncake_store.chunk_tokens",
    )
    if cfg.worker_metrics_port_base is not None:
        if config.prefill_context_parallel_size != 1:
            raise ValueError(
                "mooncake_store.worker_metrics_port_base does not support "
                "--prefill-context-parallel-size > 1: its workers share a Store "
                "rank, so they would ask for one port"
            )
        workers = (
            config.parallel_config.data_parallel_size
            * config.pipeline_parallel_size
            * config.tensor_parallel_size
        )
        last = cfg.worker_metrics_port_base + workers - 1
        if last > 65535:
            raise ValueError(
                f"mooncake_store.worker_metrics_port_base="
                f"{cfg.worker_metrics_port_base} gives the last of {workers} "
                f"workers port {last}, past 65535"
            )


def worker_metrics_port(
    cfg: MooncakeStoreOffloadConfig, config: Any, rank: int, world: int
) -> int | None:
    """The port one worker serves its Mooncake client's metrics on. `rank` of
    `world` is its Store rank, which the DP replicas share, so each replica
    takes the next `world` ports."""
    base = cfg.worker_metrics_port_base
    if base is None:
        return None
    return base + config.parallel_config.data_parallel_rank * world + rank


# Every bad setting is a ValueError, whatever is wrong with it, as
# `offcfg._strict_integer` raises them: a caller handling configuration errors
# should not need to know which of them were type errors.


def _address(name: str, value: Any) -> str:
    """A ``host:port`` RPC address."""
    text = offcfg._strict_text(name, value)
    host, _, port = text.rpartition(":")
    if not host or not port.isdigit() or not 0 < int(port) < 65536:
        raise ValueError(f"{name} must be host:port, got {value!r}")
    return text


def _devices(name: str, value: Any) -> tuple[str, ...]:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a comma-separated string")  # noqa: TRY004
    return tuple(parse_device_list(value))


def _pools(value: Any) -> tuple[dict[str, StorePool], dict[str, int]]:
    """``mooncake_store.pools``, RDMA device -> its pool plus per-master metrics ports."""
    if value is None:
        return {}, {}
    if not isinstance(value, Mapping) or not value:
        raise ValueError(
            "mooncake_store.pools must be a non-empty JSON object keyed by RDMA device"
        )
    pools: dict[str, StorePool] = {}
    metrics_ports: dict[str, int] = {}
    for device, pool in value.items():
        name = f"mooncake_store.pools[{device!r}]"
        if not isinstance(pool, Mapping):
            raise ValueError(  # noqa: TRY004
                f'{name} must be {{"master": "host:port", "metadata": "<url>"}}'
            )
        master_addr = _address(f"{name}.master", pool.get("master"))
        pools[offcfg._strict_text(name, device)] = StorePool(
            master_addr,
            offcfg._strict_text(f"{name}.metadata", pool.get("metadata")),
        )
        mport = _optional_port(f"{name}.metrics_port", pool.get("metrics_port"))
        if mport is not None:
            existing = metrics_ports.get(master_addr)
            if existing is not None and existing != mport:
                raise ValueError(
                    f"{name}.metrics_port={mport} conflicts with earlier "
                    f"metrics_port={existing} for master {master_addr!r}"
                )
            metrics_ports[master_addr] = mport
    return pools, metrics_ports


def _optional_port(name: str, value: Any) -> int | None:
    if value is None:
        return None
    port = offcfg._strict_integer(name, value, minimum=1)
    if port > 65535:
        raise ValueError(f"{name} must be <= 65535, got {port}")
    return port


def _choice(name: str, value: Any, choices: tuple[str, ...]) -> str:
    if value not in choices:
        raise ValueError(f"{name} must be one of {list(choices)}, got {value!r}")
    return value


def _margin(name: str, value: Any) -> float | None:
    if value is None:
        return None
    number = isinstance(value, Real) and not isinstance(value, bool)
    if not number:
        raise ValueError(f"{name} must be a number")
    margin = float(value)
    if not math.isfinite(margin) or margin < 0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return margin
