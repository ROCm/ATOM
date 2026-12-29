# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The `umbp_pool` connector's settings, read off its `kv_transfer_config`.

Example::

    --kv-transfer-config '{"kv_connector": "umbp_pool",
                           "kv_connector_extra_config": {
                               "address": "unix:///tmp/umbp-l1/server.sock",
                               "share_ratio": 0.5}}'

`address`        gRPC address of the UMBP standalone server (required).
                 Both modes read it.
`namespace`      prefix of this engine's pool names; two engines on one
                 server need different ones. Default "atom".
`group`          share group; pools exchange blocks only within one. Derived
                 from the model and KV format when empty. Fabric requires an
                 explicit model/revision group and appends a KV-format digest.
`fetch`          copy prefixes in from the group's pools or the store under
                 them. Default true.
`store`          the backing store the UMBP server keeps under its L1 pools:
                 "dram" when it runs with `UMBP_L1_DRAM_STORE=1` (a Mori that
                 includes ROCm/mori#1107, which adds that store; an older
                 server keeps none) and writes what the pools hold to it
                 (`UMBP_L1_DRAM_WRITE=publish`, or the write at eviction, on
                 by default). The server's setting, repeated here because the
                 engine cannot read it: the rank then reports the store in
                 `/kv_event_sources`, and for a prompt without media reports
                 as removed from the `CPU` medium the first block of a probe
                 that no pool of its group could supply to it and the store
                 did not report holding, so that a router can count what the
                 store still holds. Empty (default): no store. Refused with
                 `transport` "fabric": that report rests on one UMBP server
                 counting the leading run of keys it could load for the rank;
                 a probe across peered services is put together from several
                 trays, and what its count covers there is not checked. The
                 setting changes what the rank reports, not what its server
                 stores or a fetch loads.
`share_ratio`    fraction of the paged blocks UMBP manages and shares, in
                 [0, 1]. This process always allocates the pool; UMBP adopts
                 that fraction of its blocks and the rest stays private. 1
                 (default): every block is UMBP's. 0: UMBP is handed no HBM,
                 and the connector is the host-memory offload tier instead:
                 a server-side cache of KV chunks that ranks on the node load
                 from, with the settings `chunk_tokens`, `load_pool_mib`,
                 `save_pool_mib`, `startup_timeout_ms`, `lookup_timeout_ms`
                 and `save_abandon_timeout_s`. A mode refuses the other's
                 settings: `namespace`, `group`, `fetch`, `store`,
                 `placement` and `session_migrate_margin` are the pool's;
                 the ones above are the offload's.
`placement`      below a share ratio of 1, where fresh content goes. "private"
                 (default): the private part first; content it is about to
                 lose moves into UMBP's part, where other ranks can load it.
                 "shared": UMBP's part first, so other ranks can load what was
                 just computed; content UMBP is about to reclaim from this
                 pool moves into the private part, for this rank alone.
                 "write_through": the private part first, and every block
                 computed there is also copied into UMBP's part, where other
                 ranks can load it; nothing moves when either part evicts.
`transport`      "ipc" (default) for local HIP IPC, or "fabric" for direct
                 cross-tray HBM sharing. Fabric requires the matching MORI
                 native L1 extension; it never falls back to staging memory.
`node_id`        required for fabric, unique per tray/ATOM instance. Fabric
                 also requires an explicit `group` shared by compatible peers.
`session_migrate_margin`
                 with session affinity, move a session off its owner once the
                 owner runs `max(1, margin * mean)` requests above the per-rank
                 mean and another rank is as far below it (its history follows
                 through the shared pool). Unset (default): no moves.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from atom.kv_transfer.offload.config import connector_extras

CONNECTOR = "umbp_pool"
# The backend share_ratio=0 runs as (registered with `internal_to`).
OFFLOAD_CONNECTOR = "umbp_offload"
# Settings that only the shared pool (share_ratio > 0) has a meaning for.
_POOL_ONLY = (
    "namespace",
    "group",
    "fetch",
    "store",
    "placement",
    "session_migrate_margin",
)
# The offload's own settings (`atom.kv_transfer.offload.umbp_store.config`);
# `address` is both modes'. Listed here so that importing this module does not
# pull in the offload package.
_OFFLOAD_ONLY = (
    "startup_timeout_ms",
    "lookup_timeout_ms",
    "chunk_tokens",
    "load_pool_mib",
    "save_pool_mib",
    "save_abandon_timeout_s",
)


def parse_share_ratio(extra: Mapping[str, Any]) -> float:
    """``share_ratio`` in [0, 1]; 0 hands UMBP no HBM (the offload tier)."""
    try:
        ratio = float(extra.get("share_ratio", 1.0))
    except (TypeError, ValueError):
        raise ValueError(
            f"umbp_pool share_ratio={extra.get('share_ratio')!r}: a share in [0, 1]"
        ) from None
    if not 0 <= ratio <= 1:
        raise ValueError(f"umbp_pool share_ratio={ratio}: a share in [0, 1]")
    return ratio


def resolve_backend(kv_transfer_config: Mapping[str, Any] | None) -> str:
    """The backend this ``umbp_pool`` config runs (`KVConnectorFactory`'s
    ``resolve_backend`` hook): the host-memory offload tier at a share ratio of
    0, else this pool. A mode refuses the other mode's settings."""
    extra = connector_extras(kv_transfer_config)
    ratio = parse_share_ratio(extra)
    prefixed = [key for key in extra if str(key).startswith("umbp_store.")]
    if prefixed:
        raise ValueError(
            f"{', '.join(prefixed)}: umbp_pool takes plain keys; "
            "the host-memory offload is share_ratio=0"
        )
    offload_keys = [key for key in _OFFLOAD_ONLY if key in extra]
    if ratio == 0:
        pool_keys = [key for key in _POOL_ONLY if key in extra]
        if pool_keys:
            raise ValueError(
                f"umbp_pool with share_ratio=0 is the host-memory offload; "
                f"{', '.join(pool_keys)} belong to the shared pool "
                "(share_ratio above 0)"
            )
        return OFFLOAD_CONNECTOR
    if offload_keys:
        raise ValueError(
            f"umbp_pool with share_ratio={ratio} is the shared pool; "
            f"{', '.join(offload_keys)} belong to the host-memory "
            "offload (share_ratio=0)"
        )
    return CONNECTOR


@dataclass(frozen=True)
class UmbpPoolSettings:
    address: str
    namespace: str = "atom"
    group: str = ""
    fetch: bool = True
    store: str = ""
    share_ratio: float = 1.0
    placement: str = "private"
    session_migrate_margin: float | None = None
    transport: str = "ipc"
    node_id: str = ""

    @property
    def has_store(self) -> bool:
        """Whether the connector names a backing store under the pools: the
        rank then reports it, and reports what its probes miss for prompts
        without media."""
        return bool(self.store)

    @classmethod
    def from_transfer_config(
        cls, kv_transfer_config: Mapping[str, Any] | None
    ) -> UmbpPoolSettings:
        extra = connector_extras(kv_transfer_config)
        address = str(extra.get("address", "") or "")
        if not address:
            raise ValueError(
                "the umbp_pool connector needs 'address', the gRPC address of the "
                "UMBP standalone server (e.g. unix:///tmp/umbp-l1/server.sock)"
            )
        ratio = parse_share_ratio(extra)
        if ratio == 0:
            raise ValueError(
                "umbp_pool share_ratio=0 is the host-memory offload, not the "
                "shared pool"
            )
        placement = str(extra.get("placement", "private") or "private").lower()
        if placement not in ("private", "shared", "write_through"):
            raise ValueError(
                f"umbp_pool placement={placement!r}: "
                "'private', 'shared' or 'write_through'"
            )
        margin = extra.get("session_migrate_margin")
        if margin is not None:
            margin = float(margin)
            if margin < 0:
                raise ValueError(f"umbp_pool session_migrate_margin={margin} < 0")
        fetch = extra.get("fetch", True)
        if isinstance(fetch, str):
            fetch = fetch.strip().lower() not in ("0", "false", "no", "off")
        store = str(extra.get("store", "") or "").strip().lower()
        if store not in ("", "dram"):
            raise ValueError(f"umbp_pool store={store!r}: 'dram' or empty")
        transport = str(extra.get("transport", "ipc")).strip().lower()
        if transport not in ("ipc", "fabric"):
            raise ValueError("umbp_pool transport must be 'ipc' or 'fabric'")
        node_id = str(extra.get("node_id", "") or "").strip()
        group = str(extra.get("group", "") or "").strip()
        if transport == "fabric" and (not node_id or not group):
            raise ValueError(
                "umbp_pool fabric requires a unique 'node_id' and an explicit "
                "'group' identifying the same model revision and KV format on peers"
            )
        settings = cls(
            address=address,
            namespace=str(extra.get("namespace", "atom") or "atom"),
            group=group,
            fetch=bool(fetch),
            store=store,
            share_ratio=ratio,
            placement=placement,
            session_migrate_margin=margin,
            transport=transport,
            node_id=node_id,
        )
        if settings.has_store and transport == "fabric":
            # The miss report (`UmbpL1Pool.fetch_async`) rests on one UMBP
            # server counting the leading run of keys it could load here: the
            # first key it does not count is a block no pool of the group
            # could supply to this rank and the store did not report holding.
            # Across peered services the count is put together from several
            # trays, and what it covers there is not checked.
            raise ValueError(
                f"umbp_pool store={store!r} is refused with transport 'fabric': "
                "the rank would report blocks as gone from the store by a "
                "probe's count, and what that count covers is checked for one "
                "UMBP server ('ipc') only. Leave 'store' unset with fabric: the "
                "setting changes what the rank reports, not what the server "
                "stores"
            )
        return settings
