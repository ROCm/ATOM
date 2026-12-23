# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Settings of the native Mooncake Store offload connector.

They come from the connector's ``kv_connector_extra_config`` -- the top-level
transfer config when it has none, as ``max_pending_saves`` is read -- under
keys prefixed ``mooncake_store.``. The scheduler and every worker parse the
same dict, so both sides agree on the chunk size and on the Store they address.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any, NamedTuple

from atom.kv_transfer.offload import config as offcfg
from atom.kv_transfer.offload.kv_store.layouts import check_store_engine
from atom.kv_transfer.offload.mooncake_store.layouts import require_mooncake_layout
from atom.kv_transfer.offload.mooncake_store.nic import parse_device_list
from atom.utils import envs

KEY_PREFIX = "mooncake_store."
_MIB = 1 << 20
_PROTOCOLS = ("rdma", "tcp")
# Under --enable-dwdp, where the operator set none (tuned on
# MiniMax-M3.1-Flash DWDP4 over one shared Store, one model and one
# workload): save and load threads per worker, and the load region per
# worker, MiB.
DWDP_SAVE_WORKERS = 2
DWDP_LOAD_WORKERS = 4
DWDP_LOAD_POOL_MIB = 8192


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


# The known setting names, after KEY_PREFIX.
_FIELDS = tuple(field.name for field in fields(MooncakeStoreOffloadConfig))


def store_chunk_tokens(kv_transfer_config: Mapping[str, Any] | None) -> int:
    """The transfer granularity shared by routing and the Store connector."""
    return offcfg.connector_integer(
        offcfg.connector_extras(kv_transfer_config), "mooncake_store.chunk_tokens", 256
    )


def store_copy_widths(config: Any) -> tuple[int, int]:
    """Save and load threads per Store worker: OFFLOAD_COPY_WORKERS and
    OFFLOAD_LOAD_WORKERS, or under DWDP the DWDP width of one left unset."""
    save, load = envs.OFFLOAD_COPY_WORKERS, envs.OFFLOAD_LOAD_WORKERS
    if not config.enable_dwdp:
        return save, load
    # The batched save pipeline needs one save thread.
    batched = envs.ATOM_STORE_SAVE_BATCH_CHUNKS
    if not envs.is_set("OFFLOAD_COPY_WORKERS") and not batched:
        save = DWDP_SAVE_WORKERS
    if not envs.is_set("OFFLOAD_LOAD_WORKERS"):
        load = DWDP_LOAD_WORKERS
    return save, load


def apply_dwdp_defaults(config: Any) -> None:
    """Give every Mooncake Store connector of a DWDP `config` the DWDP load
    region unless its settings name one. Once, at config load
    (`Config._init_dwdp`), so the model runner's KV reserve and the worker's
    pool read one value."""
    from atom.kv_transfer.disaggregation.factory import KVConnectorFactory

    if not config.kv_transfer_config:
        return
    config.kv_transfer_config = copy.deepcopy(config.kv_transfer_config)
    for name, sub in KVConnectorFactory.leaf_connectors(config) or ():
        if name != "mooncake_store":
            continue
        kvc = sub.kv_transfer_config
        offcfg.connector_extras(kvc)  # the parser's error for a bad shape
        # Where `offcfg.connector_extras` reads the settings from.
        extra = kvc.get("kv_connector_extra_config", kvc)
        if extra is None:
            extra = kvc["kv_connector_extra_config"] = {}
        extra.setdefault(f"{KEY_PREFIX}load_pool_mib", DWDP_LOAD_POOL_MIB)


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
    pools = _pools(values.get("pools"))
    master = values.get("master")
    metadata = values.get("metadata")
    if pools:
        if master is not None or metadata is not None:
            raise ValueError(
                "set either mooncake_store.master and mooncake_store.metadata "
                "(one shared pool) or mooncake_store.pools (one pool per NIC), "
                "not both"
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
    )


def store_state_tier(config: Any) -> bool:
    """Whether this model's Store objects come with checkpoint images of its
    per-request state (`state_offload.STATE_TIER_LAYOUTS`)."""
    from atom.model_engine.state_offload import tier_keeps_state

    layout = offcfg.select_offload_layout(config)
    return tier_keeps_state("mooncake_store", layout, config)


def store_worker_class(config: Any) -> type:
    """The Store's worker connector class for `config`: the state tier's for a
    layout whose state the Store keeps."""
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
    """Accept dense, M3 PAGE, V4.1 replay PAGEs and Kimi-K3; refuse other
    layouts and DCP.

    M3 uses complete PAGE regions, including its NSA index cache. V4.1's PAGE
    regions are stored the same way and its request state is rebuilt by replay.
    That V4.1 on the Store needs bounded replay is the model's own runtime gate
    (`deepseek_v41.config.validate_runtime_config`). Kimi-K3 stores its KDA
    state images beside its dense KV (`mooncake_store.state_tier`). Other hybrid
    layouts need a state tier this connector does not carry. A DCP rank's pages
    cover a virtual block that the chunk keys do not name.

    Raises:
        ValueError: The model is not dense, M3, V4.1 or Kimi-K3, DCP > 1, or
            the chunk is not a whole number of KV blocks.
    """
    require_mooncake_layout(offcfg.select_offload_layout(config))
    check_store_engine(
        config,
        cfg.chunk_tokens,
        offload="the Mooncake Store offload",
        chunk_setting="mooncake_store.chunk_tokens",
    )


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


def _pools(value: Any) -> dict[str, StorePool]:
    """``mooncake_store.pools``, RDMA device -> its pool; empty when unset."""
    if value is None:
        return {}
    if not isinstance(value, Mapping) or not value:
        raise ValueError(
            "mooncake_store.pools must be a non-empty JSON object keyed by RDMA device"
        )
    pools = {}
    for device, pool in value.items():
        name = f"mooncake_store.pools[{device!r}]"
        if not isinstance(pool, Mapping):
            raise ValueError(  # noqa: TRY004
                f'{name} must be {{"master": "host:port", "metadata": "<url>"}}'
            )
        pools[offcfg._strict_text(name, device)] = StorePool(
            _address(f"{name}.master", pool.get("master")),
            offcfg._strict_text(f"{name}.metadata", pool.get("metadata")),
        )
    return pools


def _choice(name: str, value: Any, choices: tuple[str, ...]) -> str:
    if value not in choices:
        raise ValueError(f"{name} must be one of {list(choices)}, got {value!r}")
    return value
