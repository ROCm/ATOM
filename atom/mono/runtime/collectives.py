# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Collective helpers of the mono runtime."""


def custom_gather_ok(group, tensor=None) -> bool:
    """Whether ``group``'s custom all-gather may take ``tensor``: its communicator
    exists, is enabled and (aiter's public ``should_custom_ag``) accepts the payload.
    Without ``tensor`` only the communicator's presence and enabled state are checked.
    """
    communicator = getattr(group, "device_communicator", None)
    ca = getattr(communicator, "ca_comm", None)
    if ca is None or ca.disabled:
        return False
    return tensor is None or bool(ca.should_custom_ag(tensor))
