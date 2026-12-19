# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Collective helpers of the mono runtime."""


def custom_gather_ok(group) -> bool:
    """Whether ``group``'s custom all-gather can run: its communicator exists, is enabled and has the gather kernel."""
    communicator = group.device_communicator
    if communicator is None or communicator.ca_comm is None:
        return False
    ca = communicator.ca_comm
    return not ca.disabled and ca._has_gather_scatter_kernel()
