# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Shared CUDA stream fence helper for consumer KV writes."""

from __future__ import annotations

from typing import Any

import torch


def record_stream_fence(device: Any) -> Any:
    """Record a CUDA event on the current stream of ``device``.

    Orders a consumer KV write request after every GPU read and write already
    enqueued on the runner's compute stream (for example, an in-flight forward
    of a freed block or STATE slot).
    """
    event = torch.cuda.Event()
    event.record(torch.cuda.current_stream(device))
    return event
