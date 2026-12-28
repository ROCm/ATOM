# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The shared device pool a rank reports in `/kv_event_sources`.

The report carries the pool's backend, the UMBP server's address, the share
group, the `transport`, the rank's `share_ratio` and `fetch`, and the backing
`store` the server keeps under the pools, if the connector names one. With
the `ipc` transport, the ranks of one node whose pools are in one group of one
UMBP server copy the prefix they miss from each other's pools, then from that
store, before they compute it. With `fabric`, the group spans the trays whose
L1 services peer: their ranks report one group and each tray its own address,
and no store (the connector refuses the setting there).
"""

from __future__ import annotations

from typing import Any

from atom.kv_transfer.disaggregation.factory import KVConnectorFactory
from atom.kv_transfer.pool.umbp.settings import UmbpPoolSettings


def kv_pool_report(config: Any) -> dict[str, Any] | None:
    """The report of the `umbp_pool` connector `config` runs, on its own view
    of `config` (a `multi` entry's); None without one."""
    for name, leaf in KVConnectorFactory.leaf_connectors(config) or ():
        if name == "umbp_pool":
            return _umbp_pool_report(leaf)
    return None


def _umbp_pool_report(config: Any) -> dict[str, Any]:
    # `pool` imports the block pools it builds on: only a server that runs the
    # connector loads it.
    from atom.kv_transfer.pool.umbp.pool import share_group_for

    settings = UmbpPoolSettings.from_transfer_config(config.kv_transfer_config)
    report = {
        "backend": "umbp_pool",
        "address": settings.address,
        # As each rank's pool derives it. With `ipc`: the setting itself when
        # it is set, else derived, so that engines started alike on one server
        # report one group. With `fabric`: always derived, from the setting
        # and the KV format, alike on every tray of the group.
        "group": share_group_for(config, settings),
        "transport": settings.transport,
        "share_ratio": settings.share_ratio,
        "fetch": settings.fetch,
    }
    if settings.has_store:
        report["store"] = settings.store
    return report
