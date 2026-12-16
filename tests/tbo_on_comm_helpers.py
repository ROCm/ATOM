# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors
"""A TBO ubatch whose stream switches and `record_stream` calls are logged:
shared by `test_tbo_on_comm` and `gpu.test_tbo_on_comm`."""

from types import SimpleNamespace

import torch

import atom.utils.tbo.ubatching as ub


def logged_tbo(monkeypatch) -> list:
    """Enter a TBO ubatch for the test; the log its stream switches and
    `record_stream` calls are appended to."""
    log = []
    monkeypatch.setattr(ub, "tbo_active", lambda: True)
    monkeypatch.setattr(
        ub, "_tbo_yield_and_switch_from_compute_to_comm", lambda: log.append("comm")
    )
    monkeypatch.setattr(ub, "tbo_switch_to_compute_sync", lambda: log.append("compute"))
    ctx = SimpleNamespace(compute_stream="compute stream")
    monkeypatch.setattr(ub, "_get_current_tbo_context", lambda: ctx)
    monkeypatch.setattr(
        torch.Tensor, "record_stream", lambda t, s: log.append((id(t), s))
    )
    return log
