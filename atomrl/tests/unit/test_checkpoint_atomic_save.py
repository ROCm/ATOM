# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Checkpoint metadata is written atomically; the GDN patch tolerates old transformers."""

from __future__ import annotations

import sys

import pytest
import torch
from atomrl.utils.checkpoint import CheckpointManager


def test_save_leaves_no_temporary_file(tmp_path) -> None:
    path = tmp_path / "checkpoint_1.pt"
    CheckpointManager.save({"a": 1}, path, step=1)

    assert CheckpointManager.load(path)["state_dict"] == {"a": 1}
    assert [p.name for p in tmp_path.iterdir()] == ["checkpoint_1.pt"]


def test_failed_save_keeps_the_previous_checkpoint(tmp_path, monkeypatch) -> None:
    path = tmp_path / "checkpoint_1.pt"
    CheckpointManager.save({"a": 1}, path, step=1)

    def torn_write(payload, target):
        with open(target, "wb") as handle:
            handle.write(b"truncated")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", torn_write)
    with pytest.raises(OSError):
        CheckpointManager.save({"a": 2}, path, step=2)

    assert CheckpointManager.load(path)["state_dict"] == {"a": 1}


def test_gdn_packing_patch_is_a_noop_without_qwen35(monkeypatch) -> None:
    from atomrl.engine.training.packing import patch_qwen35_gdn_for_packing

    # ``None`` in sys.modules makes the import raise ImportError.
    monkeypatch.setitem(sys.modules, "transformers.models.qwen3_5", None)
    monkeypatch.setitem(
        sys.modules, "transformers.models.qwen3_5.modeling_qwen3_5", None
    )
    patch_qwen35_gdn_for_packing()
