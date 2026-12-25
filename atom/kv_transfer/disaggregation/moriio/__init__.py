# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

__all__ = [
    "MoRIIOConnector",
    "MoRIIOConnectorScheduler",
]


def __getattr__(name: str):
    if name in ("MoRIIOConnector", "MoRIIOConnectorScheduler"):
        from atom.kv_transfer.disaggregation.moriio import moriio_connector

        return getattr(moriio_connector, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
