# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

__all__ = [
    "MoRIIOConnector",
    "MoRIIOConnectorScheduler",
]


def __getattr__(name: str):
    # The connector classes load on first use: importing a light submodule
    # (`moriio_common`, whose `moves_draft_window_state` the connector factory
    # asks while a config is validated) must not load the connector and the
    # native stack it imports (AITER, MORI).
    if name in __all__:
        from atom.kv_transfer.disaggregation.moriio import moriio_connector

        return getattr(moriio_connector, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
