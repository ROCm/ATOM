# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import pytest

from atomrl import _apply_fsdp_hw_queues


@pytest.mark.parametrize(
    "switch, existing, expected",
    [
        (None, None, None),
        ("0", None, None),
        ("1", None, "1"),
        ("true", None, "1"),
        ("2", None, "2"),
        ("1", "8", "8"),
    ],
)
def test_fsdp_hw_queues_switch(monkeypatch, switch, existing, expected):
    monkeypatch.delenv("ATOMRL_FSDP_HW_QUEUES", raising=False)
    monkeypatch.delenv("GPU_MAX_HW_QUEUES", raising=False)
    if switch is not None:
        monkeypatch.setenv("ATOMRL_FSDP_HW_QUEUES", switch)
    if existing is not None:
        monkeypatch.setenv("GPU_MAX_HW_QUEUES", existing)
    _apply_fsdp_hw_queues()
    import os

    assert os.environ.get("GPU_MAX_HW_QUEUES") == expected
