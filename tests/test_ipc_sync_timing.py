# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""A zero-copy IPC sync logs, with its last round, where its host time went:
opening the sender's handles, writing, closing them, completing."""

import logging
from types import SimpleNamespace

import torch
from torch import nn

from atom.rollout import weight_sync
from atom.rollout.memory_manager import MemoryManagerMixin
from atom.rollout.weight_updater import WeightUpdaterMixin


class _Runner(MemoryManagerMixin, WeightUpdaterMixin):
    label = "test"
    device = torch.device("cpu")
    enforce_eager = True

    def __init__(self):
        self._init_weight_updater()
        self._init_memory_manager()
        self.attn_metadata_builder = SimpleNamespace(has_private_kv_pools=False)
        self.config = SimpleNamespace(
            sleep_keep_params=(), sleep_keeps_memory_resident=False
        )
        self.model = nn.Module()
        self.model.a = nn.Linear(2, 2, bias=False)
        self.model.b = nn.Linear(2, 2, bias=False)
        self.model.c = nn.Linear(2, 2, bias=False)

    def _sync_target_model(self):
        return self.model

    def _reload_refusal(self):
        return None


def _handle(value, storage):
    # torch's reduce_tensor args carry the storage handle 8th; the rest is not read here
    return (lambda *args: torch.full((2, 2), value), (None,) * 7 + (storage,))


def test_the_last_round_logs_the_sync_by_phase(monkeypatch, caplog):
    monkeypatch.setattr(weight_sync, "device_key", lambda device: "gpu")
    monkeypatch.setattr(
        weight_sync, "rebuild_ipc_handle", lambda handle, device_id=None: handle[0]()
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    runner = _Runner()

    with caplog.at_level(logging.INFO, logger="atom"):
        runner.update_weights_from_ipc_tensors(
            {
                "gpu": [
                    ("a.weight", _handle(1.0, b"s1")),
                    ("b.weight", _handle(2.0, b"s1")),
                ]
            },
            is_last=False,
        )
        runner.update_weights_from_ipc_tensors(
            {"gpu": [("c.weight", _handle(3.0, b"s2"))]}, is_last=False
        )
        runner.update_weights_from_ipc_tensors({}, is_last=True)

    summary = [r.message for r in caplog.records if "IPC sync of" in r.message]
    assert len(summary) == 1
    assert "IPC sync of 3 tensors from 2 storages in 3 rounds" in summary[0]
    assert runner.model.c.weight.eq(3.0).all()


def test_handles_close_on_a_worker_after_the_round_synchronizes(monkeypatch, caplog):
    import threading
    import weakref

    monkeypatch.setattr(weight_sync, "device_key", lambda device: "gpu")
    synced = []

    class _Stream:
        def synchronize(self):
            synced.append(True)

    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: _Stream())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    released = []
    made = []

    def rebuild(handle, device_id=None):
        t = handle[0]()
        made.append(
            weakref.finalize(
                t, lambda: released.append(threading.current_thread().name)
            )
        )
        return t

    monkeypatch.setattr(weight_sync, "rebuild_ipc_handle", rebuild)
    runner = _Runner()
    runner.config.close_ipc_handles_in_background = True

    with caplog.at_level(logging.INFO, logger="atom"):
        runner.update_weights_from_ipc_tensors(
            {
                "gpu": [
                    ("a.weight", _handle(1.0, b"s1")),
                    ("b.weight", _handle(2.0, b"s1")),
                ]
            },
            is_last=False,
        )
        assert synced == [True]  # the round's copies are done before it returns
        runner.update_weights_from_ipc_tensors({}, is_last=True)
        runner.wait_for_ipc_closes()

    assert len(released) == 2 and all(
        name.startswith("atom-ipc-close") for name in released
    )
    assert any(
        "IPC handles closed in the background" in r.message for r in caplog.records
    )
    assert runner.model.a.weight.eq(1.0).all()


def test_off_by_default_the_round_closes_its_handles_itself(monkeypatch):
    import threading
    import weakref

    monkeypatch.setattr(weight_sync, "device_key", lambda device: "gpu")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    released = []
    made = []

    def rebuild(handle, device_id=None):
        t = handle[0]()
        made.append(
            weakref.finalize(
                t, lambda: released.append(threading.current_thread().name)
            )
        )
        return t

    monkeypatch.setattr(weight_sync, "rebuild_ipc_handle", rebuild)
    runner = _Runner()
    runner.update_weights_from_ipc_tensors(
        {"gpu": [("a.weight", _handle(1.0, b"s1"))]}, is_last=True
    )

    assert released == [threading.current_thread().name]
