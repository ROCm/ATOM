# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Classify P/D connectors without importing attention backends."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, NamedTuple

from atom.kv_transfer.disaggregation.factory import (
    _DEFAULT_BACKEND,
    PD_TRANSFER_BACKENDS,
    KVConnectorFactory,
)
from atom.kv_transfer.disaggregation.types import DEFAULT_SHARDED_STAGING_WORKERS
from atom.utils import envs

# Only Mooncake consumes staging callbacks / pool slots (DSA index and MLA).
_MOONCAKE_CONNECTORS = frozenset({"mooncake"})
# KV staging: one slot of this size per send worker, the pool capped in bytes
# so a large ``num_worker_threads`` makes workers share slots.
STAGING_SLOT_BYTES = 8 << 20
STAGING_POOL_BYTES = 256 << 20


def _canonical(connector: dict, *, path: str) -> str | None:
    try:
        return KVConnectorFactory.canonical_name(
            connector.get("kv_connector"), path=path
        )
    except (TypeError, ValueError):
        return None


def iter_connector_configs(
    transfer_config: Any,
) -> Iterator[tuple[dict, str]]:
    """Yield ``(connector_dict, path)`` for each real connector entry."""

    if not isinstance(transfer_config, dict) or not transfer_config:
        return
    name = _canonical(transfer_config, path="kv_transfer_config")
    if name is None:
        return
    if name == "multi":
        connectors = transfer_config.get("connectors")
        if not isinstance(connectors, (list, tuple)):
            return
        for index, connector in enumerate(connectors):
            if isinstance(connector, dict):
                yield connector, f"kv_transfer_config.connectors[{index}]"
        return
    yield transfer_config, "kv_transfer_config"


def _is_named_pd_producer(connector: dict, *, path: str, names: frozenset[str]) -> bool:
    name = _canonical(connector, path=path)
    if name not in names:
        return False
    return connector.get("kv_role", "kv_producer") == "kv_producer"


def _producer_connectors(config, names: frozenset[str]) -> tuple[dict, ...]:
    """Configured ``kv_producer`` entries whose connector name is in ``names``."""
    transfer_config = getattr(config, "kv_transfer_config", None)
    return tuple(
        connector
        for connector, path in iter_connector_configs(transfer_config)
        if _is_named_pd_producer(connector, path=path, names=names)
    )


def disaggregated_kv_role(config) -> str | None:
    """The P/D role this config puts the engine in, or ``None`` if it is not one.

    Three rules the obvious version gets wrong, each with a witness in
    ``factory.py``:

    * The connector NAME classifies, not ``kv_role``. An offload tier legally
      takes ``kv_producer`` (save only) and ``kv_consumer`` (load only) -- see
      ``_VALID_KV_ROLES`` in ``offload/_offload_common.py`` -- while running
      the ordinary engine loop.
    * A missing name is ``_DEFAULT_BACKEND``, not "no connector":
      ``create_connector`` builds moriio from a config that omits it, so
      reading the omission as absence classifies a real P/D node as ordinary.
    * ``multi`` carries its entries one level down.

    Both directions, unlike :func:`pd_producer_configured`. Tolerates any
    shape: the blob arrives as user-supplied CLI JSON, and a caller running at
    config time must degrade rather than take the process down.
    """
    transfer_config = getattr(config, "kv_transfer_config", None)
    if not isinstance(transfer_config, dict) or not transfer_config:
        return None
    entries = [transfer_config]
    nested = transfer_config.get("connectors")
    if isinstance(nested, (list, tuple)):
        entries += [entry for entry in nested if isinstance(entry, dict)]
    for entry in entries:
        name = entry.get("kv_connector", _DEFAULT_BACKEND)
        if not isinstance(name, str):
            continue
        if name.strip().casefold() not in PD_TRANSFER_BACKENDS:
            continue
        role = entry.get("kv_role", "kv_producer")
        if role in ("kv_producer", "kv_consumer"):
            return role
    return None


class PDRoles(NamedTuple):
    """The roles this config's P/D transports put the engine in (`pd_roles`)."""

    #: A P/D transport leaf on ``kv_producer`` (the default role): a prefill
    #: server.
    producer: bool
    #: A P/D transport leaf on any other role, ``kv_both`` included, as the
    #: transports build themselves (``is_consumer = not is_producer``): a
    #: decode instance.
    consumer: bool


def pd_roles(config) -> PDRoles:
    """The P/D roles of `config`: its P/D transport leaves (`multi` expanded,
    by canonical connector name) and their ``kv_role``. An offload tier's
    ``kv_producer`` / ``kv_consumer`` is not a P/D role."""
    producer = consumer = False
    for name, leaf in KVConnectorFactory.leaf_connectors(config) or ():
        if name not in PD_TRANSFER_BACKENDS:
            continue
        if leaf.kv_transfer_config.get("kv_role", "kv_producer") == "kv_producer":
            producer = True
        else:
            consumer = True
    return PDRoles(producer, consumer)


def pd_producer_configured(config) -> bool:
    """Whether any configured transport makes this a prefill-only producer."""
    return pd_roles(config).producer


def mooncake_pd_producer_configured(config) -> bool:
    return bool(mooncake_producer_connectors(config))


def mooncake_producer_connectors(config) -> tuple[dict, ...]:
    """Configured ``kv_producer`` entries of the Mooncake connector."""
    return _producer_connectors(config, _MOONCAKE_CONNECTORS)


def producer_chunked_transfer(connector: dict) -> bool:
    """Whether a ``kv_producer`` entry runs chunked transfer: configured, or
    turned on by ATOM_PD_EARLY_HANDOFF."""
    return bool(
        connector.get("enable_chunked_transfer", False) or envs.ATOM_PD_EARLY_HANDOFF
    )


def hands_over_last_pass(connector: dict) -> bool:
    """Whether a ``kv_producer`` entry hands an early request over from the pass on that
    ends its prompt (ATOM_PD_EARLY_HANDOFF_LAST_PASS), rather than from its first one.
    Not with ``enable_chunked_transfer``: P then has to keep room for requests whose
    decode is asked first, and the last pass pins a source without a room check."""
    return (
        envs.ATOM_PD_EARLY_HANDOFF
        and envs.ATOM_PD_EARLY_HANDOFF_LAST_PASS is not None
        and not connector.get("enable_chunked_transfer", False)
    )


def last_stage_notes_first_tokens(config) -> bool:
    """Whether a pipeline's last stage hands its sampled first tokens to its own
    connector, which ends a transfer with them."""
    return any(map(hands_over_last_pass, mooncake_producer_connectors(config)))


def index_staging_pool_size(config) -> int:
    """Slots for one Mooncake producer's send-worker concurrency.

    Multiple Mooncake producer connector entries in one process would share
    one ``KVTransferTensors`` buffer while maintaining independent free lists,
    so that local ``MultiConnector`` configuration is refused here. Independent
    producer server processes in a multi-P/one-D deployment remain supported.
    """

    connectors = _producer_connectors(config, _MOONCAKE_CONNECTORS)
    if len(connectors) > 1:
        raise ValueError(
            "DSA index staging cannot be shared by multiple Mooncake P/D producer "
            "connector entries in one process; list only one kv_producer mooncake "
            "connector per local MultiConnector configuration"
        )
    if not connectors:
        return 0
    return send_worker_count(connectors[0])


def send_worker_count(connector: dict) -> int:
    """A P/D producer connector entry's validated ``num_worker_threads``."""

    count = connector.get("num_worker_threads", DEFAULT_SHARDED_STAGING_WORKERS)
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ValueError(
            "P/D producer num_worker_threads must be a positive integer, "
            f"got {count!r}"
        )
    return count


def staging_pool_bytes(num_send_workers: int) -> int:
    """HBM one Mooncake producer holds back for its KV staging pool.

    One ``STAGING_SLOT_BYTES`` slot per send worker, capped at
    ``STAGING_POOL_BYTES``, so a large ``num_worker_threads`` makes
    workers share slots instead of growing HBM.
    """

    return min(num_send_workers * STAGING_SLOT_BYTES, STAGING_POOL_BYTES)


def staging_slot_count(
    num_send_workers: int, slot_bytes: int, *, reserve_bytes: int
) -> int:
    """KV staging slots for one producer: one per send worker, within its reserve.

    ``reserve_bytes`` is the connector's actual KV budget reservation. Wider
    slots get fewer slots, or none, rather than outgrow the reserved memory.
    """

    return min(num_send_workers, reserve_bytes // slot_bytes)
