# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from __future__ import annotations

import contextlib
import multiprocessing.context
import signal

import pytest
import torch

if not hasattr(multiprocessing.context, "ForkContext"):
    multiprocessing.context.ForkContext = type("ForkContext", (), {})
if not hasattr(multiprocessing.context, "SpawnContext"):
    multiprocessing.context.SpawnContext = type("SpawnContext", (), {})
if not hasattr(signal, "SIGKILL"):
    signal.SIGKILL = signal.SIGTERM

from atomrl.engine.inference.bucketed_weight_transfer import BucketedWeightSender


def _atom_async_engine():
    # The AtomRL-only CPU job does not install ATOM's msgspec dependency.
    pytest.importorskip("msgspec")
    try:
        from atom.rollout import async_engine
    except ModuleNotFoundError as exc:
        pytest.skip(f"ATOM runtime dependency {exc.name!r} is unavailable")

    return async_engine


def test_sender_puts_scope_version_and_first_draft_manifest_on_control_messages():
    sender = BucketedWeightSender(
        "ipc:///unused",
        version=7,
        scope="draft",
        expected_names=["norm.weight", "layers.0.q_proj.weight"],
    )
    sender._first_bucket = True

    first = sender._control({"norm.weight": {}}, False)
    second = sender._control({"layers.0.q_proj.weight": {}}, True)

    assert first["scope"] == second["scope"] == "draft"
    assert first["version"] == second["version"] == 7
    assert first["expected_names"] == [
        "norm.weight",
        "layers.0.q_proj.weight",
    ]
    assert "expected_names" not in second
    assert list(first["bucket_meta"]) == ["norm.weight"]
    assert list(second["bucket_meta"]) == ["layers.0.q_proj.weight"]


class _Core:
    def __init__(self) -> None:
        self.calls = []

    @contextlib.contextmanager
    def weight_sync_session(self):
        yield

    def broadcast_utility_command_sync(self, command, **kwargs):
        self.calls.append((command, kwargs))
        return []

    def broadcast_utility_command(self, command, **kwargs):
        self.calls.append((command, kwargs))

    def claim_weight_sync_abort(self):
        return False


def test_async_engine_load_draft_weights_uses_scoped_shm_command_and_manifest():
    async_engine = _atom_async_engine()
    engine = object.__new__(async_engine.AsyncLLMEngine)
    engine.core_mgr = _Core()
    weights = [
        ("norm.weight", torch.ones(2, dtype=torch.bfloat16)),
        ("layers.0.q_proj.weight", torch.ones(2, 2, dtype=torch.bfloat16)),
    ]

    engine.load_draft_weights(
        weights,
        bucket_size_mb=1,
        mode="shm",
        expected_names=[name for name, _ in weights],
    )

    command, metadata = engine.core_mgr.calls[0]
    # One command for both scopes; ``scope`` says which weights it writes.
    assert command == "update_weights_shm"
    assert metadata["scope"] == "draft"
    assert metadata["expected_names"] == [name for name, _ in weights]
    assert metadata["is_last"] is True


def test_async_engine_load_draft_weights_uses_scoped_ipc_path(monkeypatch):
    async_engine = _atom_async_engine()
    engine = object.__new__(async_engine.AsyncLLMEngine)
    engine.core_mgr = object()
    calls = []
    monkeypatch.setattr(
        async_engine,
        "load_weights_via_ipc",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )

    engine.load_draft_weights(
        [("norm.weight", torch.ones(2))],
        expected_names=["norm.weight"],
        mode="ipc",
        bucket_size_mb=3,
        num_gpus=1,
    )

    assert calls[0][1] == {
        "num_gpus": 1,
        "scope": "draft",
        "expected_names": ["norm.weight"],
    }
    assert calls[0][0][2] == 3
