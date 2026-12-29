# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from __future__ import annotations

import random

import numpy as np
import pytest
import torch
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


def _draw() -> tuple[float, float, list[float]]:
    """One draw from each generator, as values ``==`` compares."""
    return random.random(), float(np.random.random()), torch.rand(4).tolist()


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed + 1)
    torch.manual_seed(seed + 2)


@pytest.fixture
def restored_rngs():
    """Leave the process's generators as the test found them."""
    original = capture_rng_state()
    yield
    restore_rng_state(original)


@pytest.mark.usefixtures("restored_rngs")
def test_rng_state_roundtrip() -> None:
    _seed_all(11)
    captured = capture_rng_state()
    expected = _draw()

    _seed_all(21)
    restore_rng_state(captured)

    assert _draw() == expected


def test_distributed_rng_state_requires_matching_world_size() -> None:
    bundle = capture_distributed_rng_state(distributed=False)
    assert bundle["version"] == 1
    assert bundle["world_size"] == 1
    assert len(bundle["states"]) == 1

    with pytest.raises(RuntimeError, match="topology mismatch"):
        restore_distributed_rng_state(bundle, rank=0, world_size=2)


@pytest.mark.usefixtures("restored_rngs")
def test_distributed_rng_state_restores_this_ranks_streams() -> None:
    torch.manual_seed(5)
    bundle = capture_distributed_rng_state(distributed=False)
    expected = torch.rand(3)
    torch.manual_seed(6)
    restore_distributed_rng_state(bundle, rank=0, world_size=1)
    assert torch.equal(torch.rand(3), expected)


@pytest.mark.usefixtures("restored_rngs")
def test_preserved_rng_state_restores_every_rng() -> None:
    _seed_all(1)
    before = capture_rng_state()
    expected = _draw()
    restore_rng_state(before)

    with preserved_rng_state():
        _draw()
        random.seed(99)

    assert _draw() == expected


@pytest.mark.usefixtures("restored_rngs")
def test_distributed_rng_state_restores_the_given_ranks_entry() -> None:
    states, draws = [], []
    for seed in (10, 20):
        _seed_all(seed)
        states.append(capture_rng_state())
        draws.append(_draw())
    bundle = {"version": 1, "world_size": 2, "states": states}
    rank0, rank1 = draws
    assert all(ours != theirs for ours, theirs in zip(rank0, rank1, strict=True))

    _seed_all(30)
    restore_distributed_rng_state(bundle, rank=1, world_size=2)

    assert _draw() == rank1


@pytest.mark.usefixtures("restored_rngs")
def test_preserved_rng_state_restores_after_an_exception() -> None:
    _seed_all(1)
    before = capture_rng_state()
    expected = _draw()
    restore_rng_state(before)

    with pytest.raises(RuntimeError, match="eval failed"), preserved_rng_state():
        _draw()
        raise RuntimeError("eval failed")

    assert _draw() == expected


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


@pytest.mark.parametrize("error_type", [ValueError, TypeError])
def test_checkpoint_phase_propagates_preflight_errors(monkeypatch, error_type) -> None:
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)

    def all_gather_object(output, value, *, group=None):
        del group
        output[:] = [value, None]

    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather_object)

    def fail() -> None:
        raise error_type("invalid draft checkpoint")

    with pytest.raises(RuntimeError, match=error_type.__name__) as excinfo:
        run_checkpoint_phase(0, 2, fail)

    assert isinstance(excinfo.value.__cause__, error_type)
    assert "invalid draft checkpoint" in str(excinfo.value)


def test_checkpoint_phase_propagates_eof_error(monkeypatch) -> None:
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)

    def all_gather_object(output, value, *, group=None):
        del group
        output[:] = [value, None]

    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather_object)

    def truncated_payload() -> None:
        raise EOFError("truncated draft payload")

    with pytest.raises(RuntimeError, match="EOFError") as excinfo:
        run_checkpoint_phase(0, 2, truncated_payload)

    assert isinstance(excinfo.value.__cause__, EOFError)
    assert "truncated draft payload" in str(excinfo.value)


@pytest.mark.parametrize("error_type", [KeyboardInterrupt, SystemExit])
def test_checkpoint_phase_does_not_catch_base_exceptions(
    monkeypatch, error_type
) -> None:
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(
        torch.distributed,
        "all_gather_object",
        lambda *_args, **_kwargs: pytest.fail(
            "BaseException must escape before the collective"
        ),
    )

    def stop() -> None:
        raise error_type("stop checkpointing")

    with pytest.raises(error_type, match="stop checkpointing"):
        run_checkpoint_phase(0, 2, stop)


@pytest.mark.parametrize("error_type", [ValueError, TypeError])
def test_checkpoint_phase_propagates_peer_preflight_errors(
    monkeypatch, error_type
) -> None:
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)

    def all_gather_object(output, value, *, group=None):
        del value, group
        output[:] = [
            None,
            {
                "rank": 1,
                "type": error_type.__name__,
                "message": "peer rejected manifest",
            },
        ]

    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather_object)

    with pytest.raises(RuntimeError, match=error_type.__name__) as excinfo:
        run_checkpoint_phase(0, 2, lambda: None)

    assert "rank 1" in str(excinfo.value)
    assert "peer rejected manifest" in str(excinfo.value)
