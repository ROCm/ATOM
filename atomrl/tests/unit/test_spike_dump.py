# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""dump_on_spike: a step past a threshold writes its batch, bounded; below, or off, nothing."""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import torch
from atomrl.core.config import AtomRLConfig, SpikeDumpConfig
from atomrl.trainer.rl_trainer import RLTrainer


def _trainer(**cfg) -> RLTrainer:
    trainer = object.__new__(RLTrainer)
    trainer.config = SimpleNamespace(dump_on_spike=SpikeDumpConfig(**cfg))
    trainer._dataset = list(range(10))
    trainer._prompt_perm = [3, 1, 4, 0, 5, 9, 2, 6, 8, 7]
    return trainer


def _batch() -> dict:
    """Four rows, two responses to a prompt, the step's prompts from cursor 8: three prompt tokens,
    then four response tokens (row 3 two). Row 2 gaps most (3.0), then row 3, which trains not,
    then row 0 (1.0), row 1 (0.2)."""
    seqs = torch.arange(28).view(4, 7) + 100
    response = torch.zeros(4, 6)
    response[:, 2:] = 1.0
    response[3, 4:] = 0.0
    old = torch.full((4, 6), -1.0)
    rollout = old.clone()
    rollout[2, 4] -= 3.0
    rollout[2, 2] += 0.5
    rollout[3, 2] -= 2.0
    rollout[0, 3] += 1.0
    rollout[1, 5] -= 0.2
    return {
        "sequences": seqs,
        "attention_mask": torch.ones(4, 7, dtype=torch.long),
        "prompt_lengths": [3, 3, 3, 3],
        "response_mask": response,
        "advantages": torch.tensor([0.5, -0.5, 1.0, 0.0]).unsqueeze(-1).expand(4, 6),
        "old_log_probs": old,
        "old_log_probs_rows": torch.tensor([True, True, True, False]),
        "rollout_log_probs": rollout,
        "rewards": torch.tensor([1.0, 0.0, 1.0, 0.0]),
        "ground_truths": ["a", "b", "c", "d"],
        "prompt_positions": [8, 8, 9, 9],
    }


def test_a_grad_norm_spike_writes_the_rows_with_the_largest_gaps(tmp_path) -> None:
    trainer = _trainer(dir=str(tmp_path), grad_norm=1.0, rows=2, tokens=2, max_dumps=1)
    batch = _batch()
    before = {k: v.clone() for k, v in batch.items() if isinstance(v, torch.Tensor)}
    metrics = {"grad_norm": 7.97, "mismatch/k3_kl": 0.001}
    assert trainer._spike_dump_on()

    path = trainer._write_spike_dump(7, metrics, batch)

    dump = torch.load(path, weights_only=False)
    assert path.endswith("spike_step00008.pt") and dump["reasons"] == {
        "grad_norm": 7.97
    }
    assert dump["batch_rows"] == 4 and [r["row"] for r in dump["rows"]] == [2, 0]
    top = dump["rows"][0]
    assert top["prompt_index"] == 7 and top["ground_truth"] == "c"
    assert top["prompt_tokens"].tolist() == [114, 115, 116]
    assert top["response_tokens"].tolist() == [117, 118, 119, 120]
    assert top["advantage"] == 1.0 and top["reward"] == 1.0
    assert top["gap_positions"].tolist() == [2, 0] and top["gap_tokens"].tolist() == [
        119,
        117,
    ]
    assert top["gap_old_log_probs"].tolist() == [-1.0, -1.0]
    assert top["gap_rollout_log_probs"].tolist() == [-4.0, -0.5]
    assert dump["rows"][1]["prompt_index"] == 8
    assert metrics == {"grad_norm": 7.97, "mismatch/k3_kl": 0.001}
    assert all(torch.equal(batch[k], v) for k, v in before.items())
    assert not trainer._spike_dump_on()  # max_dumps reached


def test_either_k3_past_its_threshold_writes_and_below_nothing_is_written(
    tmp_path,
) -> None:
    trainer = _trainer(dir=str(tmp_path), k3=0.05)
    quiet = {"grad_norm": 50.0, "mismatch/k3_kl": 0.01, "rollout_corr/k3_kl": 0.02}
    assert trainer._write_spike_dump(0, quiet, _batch()) is None
    assert list(tmp_path.iterdir()) == []

    path = trainer._write_spike_dump(
        1, {**quiet, "rollout_corr/k3_kl": 0.113}, _batch()
    )
    assert torch.load(path, weights_only=False)["reasons"] == {
        "rollout_corr/k3_kl": 0.113
    }


def test_the_switch_is_off_by_default_and_without_a_directory_or_a_threshold() -> None:
    assert AtomRLConfig().dump_on_spike.dir == ""
    trainer = object.__new__(RLTrainer)
    trainer.config = AtomRLConfig()
    assert not trainer._spike_dump_on()
    assert not _trainer(dir="", grad_norm=1.0)._spike_dump_on()
    assert not _trainer(dir="/tmp/x")._spike_dump_on()


def test_the_loop_takes_the_batch_and_writes_only_with_the_switch_on() -> None:
    """Off, a step does what it did: no reference to its tensors kept, nothing read or written."""
    source = inspect.getsource(RLTrainer._train_with_ray_controller)
    assert source.count("self._spike_dump_on()") == 1
    assert "spike_cursor = self._prompt_cursor if spike_on else None" in source
    assert "if spike_on:\n" in source and "spike_batch = None\n" in source
    assert (
        "if spike_batch is not None:\n                self._write_spike_dump(" in source
    )
