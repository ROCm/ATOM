# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
import torch
from atomrl.trainer.callbacks import CheckpointCallback
from atomrl.utils.checkpoint import (
    CheckpointManager,
    capture_distributed_rng_state,
    capture_rng_state,
    checkpoint_rank_phases,
    create_checkpoint_control_group,
    preserved_rng_state,
    restore_distributed_rng_state,
    restore_rng_state,
    run_checkpoint_phase,
)


def _draw() -> tuple[float, float, torch.Tensor]:
    return random.random(), float(np.random.random()), torch.rand(4)


def _same_draws(left, right) -> bool:
    return (
        left[0] == right[0] and left[1] == right[1] and torch.equal(left[2], right[2])
    )


def test_rng_state_roundtrip() -> None:
    original = capture_rng_state()
    try:
        random.seed(11)
        np.random.seed(12)
        torch.manual_seed(13)
        captured = capture_rng_state()
        expected = _draw()

        random.seed(21)
        np.random.seed(22)
        torch.manual_seed(23)
        restore_rng_state(captured)

        assert _same_draws(_draw(), expected)
    finally:
        restore_rng_state(original)


def test_distributed_rng_state_requires_matching_world_size() -> None:
    bundle = capture_distributed_rng_state(distributed=False)
    assert bundle["version"] == 1
    assert bundle["world_size"] == 1
    assert len(bundle["states"]) == 1

    with pytest.raises(RuntimeError, match="topology mismatch"):
        restore_distributed_rng_state(bundle, rank=0, world_size=2)


def test_distributed_rng_state_restores_this_ranks_streams() -> None:
    original = capture_rng_state()
    try:
        torch.manual_seed(5)
        bundle = capture_distributed_rng_state(distributed=False)
        expected = torch.rand(3)
        torch.manual_seed(6)
        restore_distributed_rng_state(bundle, rank=0, world_size=1)
        assert torch.equal(torch.rand(3), expected)
    finally:
        restore_rng_state(original)


def test_preserved_rng_state_restores_every_rng() -> None:
    original = capture_rng_state()
    try:
        random.seed(1)
        np.random.seed(2)
        torch.manual_seed(3)
        before = capture_rng_state()
        expected = _draw()
        restore_rng_state(before)

        with preserved_rng_state():
            _draw()
            random.seed(99)

        assert _same_draws(_draw(), expected)
    finally:
        restore_rng_state(original)


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed + 1)
    torch.manual_seed(seed + 2)


def test_distributed_rng_state_restores_the_given_ranks_entry() -> None:
    original = capture_rng_state()
    try:
        states, draws = [], []
        for seed in (10, 20):
            _seed_all(seed)
            states.append(capture_rng_state())
            draws.append(_draw())
        bundle = {"version": 1, "world_size": 2, "states": states}
        rank0, rank1 = draws
        assert rank0[0] != rank1[0]
        assert rank0[1] != rank1[1]
        assert not torch.equal(rank0[2], rank1[2])

        _seed_all(30)
        restore_distributed_rng_state(bundle, rank=1, world_size=2)

        assert _same_draws(_draw(), rank1)
    finally:
        restore_rng_state(original)


def test_preserved_rng_state_restores_after_an_exception() -> None:
    original = capture_rng_state()
    try:
        _seed_all(1)
        before = capture_rng_state()
        expected = _draw()
        restore_rng_state(before)

        with pytest.raises(RuntimeError, match="eval failed"), preserved_rng_state():
            _draw()
            raise RuntimeError("eval failed")

        assert _same_draws(_draw(), expected)
    finally:
        restore_rng_state(original)


def test_save_and_load_roundtrip(tmp_path) -> None:
    path = tmp_path / "run.pt"
    state = {"w": torch.tensor([1.0, 2.0]), "n": 3}
    CheckpointManager.save(state, path, step=7)
    payload = CheckpointManager.load(path)
    assert payload["step"] == 7
    assert torch.equal(payload["state_dict"]["w"], state["w"])
    assert payload["state_dict"]["n"] == 3


def test_get_latest(tmp_path) -> None:
    CheckpointManager.save({"a": 1}, tmp_path / "checkpoint_5.pt", step=5)
    CheckpointManager.save({"a": 2}, tmp_path / "checkpoint_20.pt", step=20)
    latest = CheckpointManager.get_latest(tmp_path)
    assert latest is not None
    assert "checkpoint_20.pt" in latest
    loaded = CheckpointManager.load(latest)
    assert loaded["state_dict"]["a"] == 2


def test_save_leaves_no_checkpoint_when_writing_fails(tmp_path, monkeypatch) -> None:
    def fails_halfway(obj, f):
        Path(f).write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", fails_halfway)

    with pytest.raises(OSError, match="disk full"):
        CheckpointManager.save({"a": 1}, tmp_path / "checkpoint_5.pt", step=5)

    assert list(tmp_path.iterdir()) == []


def test_get_latest_ignores_an_incomplete_file(tmp_path) -> None:
    CheckpointManager.save({"a": 1}, tmp_path / "checkpoint_5.pt", step=5)
    (tmp_path / "checkpoint_9.pt.incomplete").write_bytes(b"partial")

    assert CheckpointManager.get_latest(tmp_path) == str(tmp_path / "checkpoint_5.pt")


def test_prune_ignores_an_incomplete_file(tmp_path) -> None:
    callback = CheckpointCallback(str(tmp_path), save_interval=1, save_total_limit=1)
    for step in (1, 2):
        CheckpointManager.save({}, tmp_path / f"checkpoint_{step}.pt", step=step)
    (tmp_path / "checkpoint_3.pt.incomplete").write_bytes(b"partial")

    callback._prune_old_checkpoints(tmp_path)

    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "checkpoint_2.pt",
        "checkpoint_3.pt.incomplete",
    ]


def test_checkpoint_phase_collectives_use_gloo_control_group(monkeypatch) -> None:
    control_group = object()
    new_group_calls = []
    collective_groups = []

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(
        torch.distributed,
        "new_group",
        lambda *, ranks, backend: (
            new_group_calls.append((ranks, backend)) or control_group
        ),
    )

    def all_gather_object(output, value, *, group=None):
        collective_groups.append(group)
        if isinstance(value, str):
            output[:] = ["trainer-a", "trainer-b"]
        else:
            output[:] = [None, None]

    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather_object)
    monkeypatch.setattr(
        "atomrl.utils.checkpoint.socket.gethostname", lambda: "trainer-a"
    )

    group = create_checkpoint_control_group(2)
    phases = checkpoint_rank_phases(0, 2, group=group)
    run_checkpoint_phase(0, 2, lambda: None, group=group)

    assert new_group_calls == [([0, 1], "gloo")]
    assert phases == [[0, 1]]
    assert collective_groups == [control_group, control_group]
