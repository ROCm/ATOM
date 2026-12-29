# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The `RoutedExpertsPatch` builder the routed-expert replay tests share."""

import numpy as np

from atom.model_ops.fused_moe.routed_experts_capturer import RoutedExpertsPatch


def routes_patch(*segments, epochs=None, to_rows=lambda rows: rows):
    """One step's patch of ``(req_id, start, rows)`` segments, in order.
    ``to_rows`` makes the rows' tensor (a device one, for the token copy)."""
    offsets = np.cumsum([0] + [len(rows) for _, _, rows in segments])
    rows = np.concatenate([np.asarray(rows, np.int16) for _, _, rows in segments])
    return RoutedExpertsPatch(
        np.asarray([req_id for req_id, _, _ in segments], np.int64),
        np.asarray([start for _, start, _ in segments], np.int64),
        offsets.astype(np.int64),
        to_rows(rows),
        None if epochs is None else np.asarray(epochs, np.int64),
    )
