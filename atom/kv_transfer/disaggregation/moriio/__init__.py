# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

__all__ = [
    "MoRIIOConnector",
    "MoRIIOConnectorScheduler",
]

# Resolved on first attribute access: importing any submodule imports this
# package first, and the connector imports AITER, which the token landing
# modules beside it do not need.


def __getattr__(name: str):
    if name in __all__:
        from atom.kv_transfer.disaggregation.moriio import moriio_connector

        return getattr(moriio_connector, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
