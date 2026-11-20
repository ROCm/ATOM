# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3 independent shared/routed MoE stream contracts."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

pytest.importorskip("aiter")

from atom.models.minimax_m3 import model as m3_model


class _Stream:
    def __init__(self, name: str, log: list[str]) -> None:
        self.name = name
        self.log = log

    def wait_stream(self, other: "_Stream") -> None:
        self.log.append(f"{self.name} waits {other.name}")


def test_dual_stream_overlaps_shared_and_joins_before_add(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    log: list[str] = []
    main, alt = _Stream("main", log), _Stream("alt", log)

    @contextmanager
    def use_stream(stream: _Stream):
        log.append(f"enter {stream.name}")
        yield
        log.append(f"leave {stream.name}")

    monkeypatch.setattr(torch.cuda, "current_stream", lambda: main)
    monkeypatch.setattr(torch.cuda, "stream", use_stream)

    hidden = MagicMock()
    hidden.shape = (2, 64)
    flat = MagicMock()
    hidden.view.return_value = flat
    shared = MagicMock()
    shared.record_stream.side_effect = lambda stream: log.append(
        f"shared records {stream.name}"
    )
    routed = MagicMock()
    summed = MagicMock()
    result = object()
    routed.__add__.return_value = summed
    summed.view.return_value = result

    moe = SimpleNamespace(alt_stream=alt)
    moe.shared_experts = MagicMock(
        side_effect=lambda _: (log.append("shared"), shared)[1]
    )
    moe.routed_expert_forward = MagicMock(
        side_effect=lambda _: (log.append("routed"), routed)[1]
    )

    actual = m3_model.MiniMaxM3MoE.dual_stream_moe_forward(moe, hidden)

    assert actual is result
    assert log == [
        "alt waits main",
        "enter alt",
        "shared",
        "leave alt",
        "routed",
        "main waits alt",
        "shared records main",
    ]
    routed.__add__.assert_called_once_with(shared)
