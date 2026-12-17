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
from dataclasses import dataclass, fields
from numbers import Real
from typing import Any, NamedTuple

from atom.kv_transfer.offload import config as offcfg
from atom.kv_transfer.offload.mooncake_store.layouts import require_mooncake_layout
from atom.kv_transfer.offload.mooncake_store.nic import parse_device_list

KEY_PREFIX = "mooncake_store."
_MIB = 1 << 20
# "hip": Mooncake installs tcp and hip; with its device relay (Mooncake #6443 + the
# device-source relay) a worker's HBM pool reaches a DRAM owner on another tray of
# the same UALink vPOD through the owner's GPUs instead of the network.
_PROTOCOLS = ("rdma", "tcp", "hip")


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
    # Host DRAM (GiB) each worker mounts into the Store from its own process,
    # pinned, and puts its objects in first: a load of one is a copy within
    # the process (hipMemcpy over PCIe), not a transfer to another process.
    # The master places objects elsewhere once it is full. 0 mounts none.
    local_segment_gib: int = 0
    # Segments ("host:port") a put falls back to, in this order, after the
    # local segment: the decode tray's DRAM owners (`store_owner`), reached
    # through Mooncake's device relay (`relay_mib`), never the NIC.
    spill_segments: tuple[str, ...] = ()
    # Segments paired with the worker's GPU: entry i, one "host:port" or a
    # list of them, is the worker's on local GPU ordinal i (mod the entries).
    # HBM slices (`store_owner --hbm-device`) on the decode tray's GPUs or on
    # GPUs no instance uses, reached over UALink by the HIP transport, with no
    # relay. Tried before the local segment, or right after it with
    # `paired_first` off.
    paired_segments: tuple[tuple[str, ...], ...] = ()
    paired_first: bool = True
    # HBM (MiB) Mooncake's device relay stages in on the worker's own GPU;
    # 0 = off. Needs protocol "hip".
    relay_mib: int = 0
    # The most the relay moves in one round; the staging holds at least two.
    relay_slot_mib: int = 16

    @property
    def relay_bytes(self) -> int:
        return self.relay_mib * _MIB

    def placement(
        self, gpu_index: int | None
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """The segments a worker on local GPU ``gpu_index`` names before its
        local segment and after it, in order: its paired segments (entry 0
        without a GPU ordinal) first, or right after its local one with
        `paired_first` off, then the spill segments."""
        paired: tuple[str, ...] = ()
        if self.paired_segments:
            index = 0 if gpu_index is None else int(gpu_index)
            paired = self.paired_segments[index % len(self.paired_segments)]
        if self.paired_first:
            return paired, self.spill_segments
        return (), paired + self.spill_segments

    @property
    def load_pool_bytes(self) -> int:
        return self.load_pool_mib * _MIB

    @property
    def save_pool_bytes(self) -> int:
        return self.save_pool_mib * _MIB

    @property
    def local_segment_bytes(self) -> int:
        return self.local_segment_gib << 30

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
        metadata = _text("mooncake_store.metadata", metadata)

    local_hostname = values.get("local_hostname")
    if local_hostname is None:
        from atom.utils.network import get_ip

        local_hostname = get_ip()

    relay_mib = offcfg._strict_integer(
        "mooncake_store.relay_mib", values.get("relay_mib", 0), minimum=0
    )
    relay_slot_mib = offcfg._strict_integer(
        "mooncake_store.relay_slot_mib", values.get("relay_slot_mib", 16), minimum=1
    )
    if relay_mib:
        if protocol != "hip":
            raise ValueError(
                "mooncake_store.relay_mib needs mooncake_store.protocol 'hip': the "
                "relay's middle hop is a device-to-device transfer"
            )
        if relay_mib < 2 * relay_slot_mib:
            raise ValueError(
                f"mooncake_store.relay_mib={relay_mib} must hold two slots of "
                f"mooncake_store.relay_slot_mib={relay_slot_mib} (one per role)"
            )
    spill_segments = _segments(
        "mooncake_store.spill_segments", values.get("spill_segments", [])
    )
    if spill_segments and protocol != "rdma" and not relay_mib:
        raise ValueError(
            "mooncake_store.spill_segments puts keys on other hosts' DRAM; over "
            f"{protocol} that needs the device relay (mooncake_store.relay_mib), "
            "or the bytes would cross the NIC"
        )
    paired_segments = _paired_segments(
        "mooncake_store.paired_segments", values.get("paired_segments", [])
    )
    if paired_segments and protocol != "hip":
        raise ValueError(
            "mooncake_store.paired_segments are device segments on other GPUs, "
            "reached over UALink: they need mooncake_store.protocol 'hip' "
            f"(got {protocol!r})"
        )
    named = [name for entry in paired_segments for name in entry]
    both = sorted(set(named) & set(spill_segments))
    if both or len(set(named)) != len(named):
        raise ValueError(
            "mooncake_store.paired_segments and mooncake_store.spill_segments "
            f"name a segment twice: {both or named}"
        )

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
        local_hostname=_text("mooncake_store.local_hostname", local_hostname),
        chunk_tokens=offcfg.connector_integer(
            extra, "mooncake_store.chunk_tokens", 256
        ),
        load_pool_mib=offcfg._strict_integer(
            "mooncake_store.load_pool_mib", values.get("load_pool_mib", 1024), minimum=1
        ),
        save_pool_mib=offcfg._strict_integer(
            "mooncake_store.save_pool_mib", values.get("save_pool_mib", 256), minimum=1
        ),
        save_abandon_timeout_s=_positive_seconds(
            "mooncake_store.save_abandon_timeout_s",
            values.get("save_abandon_timeout_s", 300.0),
        ),
        local_segment_gib=offcfg._strict_integer(
            "mooncake_store.local_segment_gib",
            values.get("local_segment_gib", 0),
            minimum=0,
        ),
        spill_segments=spill_segments,
        paired_segments=paired_segments,
        paired_first=_flag(
            "mooncake_store.paired_first", values.get("paired_first", True)
        ),
        relay_mib=relay_mib,
        relay_slot_mib=relay_slot_mib,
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
    dcp = int(getattr(config, "decode_context_parallel_size", 1) or 1)
    if dcp > 1:
        raise ValueError(
            "the Mooncake Store offload does not support decode context "
            f"parallelism (decode_context_parallel_size={dcp})"
        )
    block_size = offcfg._strict_integer(
        "KV cache block size", config.kv_cache_block_size, minimum=1
    )
    if cfg.chunk_tokens % block_size:
        raise ValueError(
            f"mooncake_store.chunk_tokens={cfg.chunk_tokens} must be a multiple "
            f"of the KV cache block size {block_size}"
        )


# Every bad setting is a ValueError, whatever is wrong with it, as
# `offcfg._strict_integer` raises them: a caller handling configuration errors
# should not need to know which of them were type errors.


def _text(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{name} must be a non-empty string without spaces")
    return value


def _address(name: str, value: Any) -> str:
    """A ``host:port`` RPC address."""
    text = _text(name, value)
    host, _, port = text.rpartition(":")
    if not host or not port.isdigit() or not 0 < int(port) < 65536:
        raise ValueError(f"{name} must be host:port, got {value!r}")
    return text


def _devices(name: str, value: Any) -> tuple[str, ...]:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a comma-separated string")  # noqa: TRY004
    return tuple(parse_device_list(value))


def _flag(name: str, value: Any) -> bool:
    """A JSON boolean; 0 and 1 are refused like any other non-boolean."""
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be true or false, got {value!r}")  # noqa: TRY004
    return value


def _segments(name: str, value: Any) -> tuple[str, ...]:
    """A JSON list of distinct ``host:port`` segment names, in order."""
    if isinstance(value, str) or not isinstance(value, (list, tuple)):
        raise ValueError(f"{name} must be a JSON list of host:port")  # noqa: TRY004
    segments = tuple(_address(f"{name}[{i}]", item) for i, item in enumerate(value))
    if len(set(segments)) != len(segments):
        raise ValueError(f"{name} names a segment twice: {list(segments)}")
    return segments


def _paired_segments(name: str, value: Any) -> tuple[tuple[str, ...], ...]:
    """A JSON list, one entry per local GPU ordinal: a ``host:port`` or a
    non-empty list of them."""
    if isinstance(value, str) or not isinstance(value, (list, tuple)):
        raise ValueError(f"{name} must be a JSON list per GPU")  # noqa: TRY004
    entries = []
    for i, entry in enumerate(value):
        if isinstance(entry, str):
            entries.append((_address(f"{name}[{i}]", entry),))
        else:
            segments = _segments(f"{name}[{i}]", entry)
            if not segments:
                raise ValueError(f"{name}[{i}] names no segment")
            entries.append(segments)
    return tuple(entries)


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
        pools[_text(name, device)] = StorePool(
            _address(f"{name}.master", pool.get("master")),
            _text(f"{name}.metadata", pool.get("metadata")),
        )
    return pools


def _choice(name: str, value: Any, choices: tuple[str, ...]) -> str:
    if value not in choices:
        raise ValueError(f"{name} must be one of {list(choices)}, got {value!r}")
    return value


def _positive_seconds(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a number of seconds")  # noqa: TRY004
    seconds = float(value)
    # 0 would switch off every leak reclaimer of the engine, not just this one.
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return seconds
