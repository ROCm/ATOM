# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import os
import types

import pytest
import torch
from atomrl.utils import fsdp_utils


@pytest.mark.parametrize(
    "world_size, arch, queues, warns",
    [
        (2, "gfx950:sramecc+:xnack-", None, True),
        (2, "gfx950:sramecc+:xnack-", "1", False),
        (4, "gfx950:sramecc+:xnack-", None, False),
        (2, "gfx942:sramecc+:xnack-", None, False),
    ],
)
def test_warn_hw_queues(monkeypatch, caplog, world_size, arch, queues, warns):
    monkeypatch.delenv("GPU_MAX_HW_QUEUES", raising=False)
    if queues is not None:
        monkeypatch.setenv("GPU_MAX_HW_QUEUES", queues)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: types.SimpleNamespace(gcnArchName=arch),
    )
    env = dict(os.environ)
    with caplog.at_level("WARNING", logger=fsdp_utils.__name__):
        fsdp_utils.warn_hw_queues(world_size, "cuda:0")
    assert any("GPU_MAX_HW_QUEUES" in r.message for r in caplog.records) == warns
    # it only logs
    assert dict(os.environ) == env
