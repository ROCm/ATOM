# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The Ray path's log-prob pass under algorithm.skip_zero_advantage: pi_old for the rows that train
only, picked from advantages computed ahead of the pass from the rewards alone."""

from __future__ import annotations

import logging

import pytest
import torch
from atomrl.algorithms.dapo import DAPOAlgorithm
from atomrl.algorithms.grpo import GRPOAlgorithm
from atomrl.core.config import AtomRLConfig
from atomrl.core.protocol import DataProto
from atomrl.trainer.rl_trainer import RLTrainer


def _trainer(name: str, **algorithm) -> RLTrainer:
    config = AtomRLConfig()
    config.algorithm.name = name
    getattr(config.algorithm, name).num_generations = 4
    for key, value in algorithm.items():
        setattr(config.algorithm, key, value)
    trainer = object.__new__(RLTrainer)
    trainer.config = config
    trainer._algorithm = (DAPOAlgorithm if name == "dapo" else GRPOAlgorithm)(config)
    trainer._kl_ctrl = None
    return trainer


def _rollout():
    """Two groups of four, left-padded: the first all right (no advantage), the second mixed."""
    g = torch.Generator().manual_seed(11)
    rows, width = 8, 12
    sequences = torch.randint(1, 90, (rows, width), generator=g)
    mask = torch.ones(rows, width, dtype=torch.long)
    for r, pad in enumerate([0, 2, 1, 0, 3, 0, 1, 2]):
        mask[r, :pad] = 0
        sequences[r, :pad] = 0
    prompts = [3, 4, 3, 2, 3, 5, 4, 3]
    rewards = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0, 1.0])
    return sequences, mask, prompts, rewards


@pytest.mark.parametrize("name", ["dapo", "grpo"])
def test_the_advantages_ahead_of_the_log_prob_pass_are_the_batchs(name) -> None:
    """Computed from the rewards before pi_old exists, they are bit for bit the ones the batch gets
    afterwards with every tensor in it, so the rows picked are the rows the engine trains.
    """
    trainer = _trainer(name)
    sequences, mask, prompts, rewards = _rollout()
    ahead = trainer._advantages_from_rewards(sequences, mask, prompts, rewards)

    response_mask = trainer._build_response_mask(sequences, mask, prompts)
    width = response_mask.shape[-1]
    batch = DataProto(
        tensors={
            "input_ids": sequences,
            "attention_mask": mask,
            "ref_log_probs": torch.zeros(sequences.shape[0], width),
            "rewards": rewards,
            "response_mask": response_mask,
            "old_log_probs": torch.randn(sequences.shape[0], width),
            "rollout_log_probs": torch.randn(sequences.shape[0], width),
        },
        meta={
            "algorithm": name,
            "response_lengths": [int(r.sum()) for r in response_mask],
            "algo_config": trainer._to_plain_dict(trainer.config.algorithm),
            "temperature": 1.0,
        },
    )
    after = trainer._algorithm.compute_advantages(batch).tensors["advantages"]

    assert torch.equal(ahead, after)
    assert (
        trainer._rows_with_advantage(ahead, response_mask).tolist()
        == [False] * 4 + [True] * 4
    )


def test_a_row_trains_with_a_loss_token_of_nonzero_advantage() -> None:
    mask = torch.tensor([[0, 1, 1], [0, 0, 0], [1, 1, 0], [0, 1, 1]])
    scalar = torch.tensor([0.5, 0.5, 0.0, -1.0])
    per_token = torch.tensor([[2.0, 0, 0], [1.0, 1.0, 1.0], [0, -0.5, 0], [0, 0, 0]])
    assert RLTrainer._rows_with_advantage(scalar, mask).tolist() == [
        True,
        False,
        False,
        True,
    ]
    assert RLTrainer._rows_with_advantage(per_token, mask).tolist() == [
        False,
        False,
        True,
        False,
    ]


class _Workers:
    num_workers = 2


def _log_probs_of(trainer: RLTrainer) -> list[torch.Tensor]:
    """A worker group whose pi_old and entropy of a row depend on that row alone; records its calls."""
    calls = []

    def compute(
        wg,
        sequences,
        role,
        want_entropy=False,
        attention_mask=None,
        rollout_routing=None,
    ):
        calls.append(sequences)
        values = sequences[:, 1:].float() * 0.01 + attention_mask[:, 1:].float()
        return values, values * 2

    trainer._compute_log_probs_with_worker_group = compute
    return calls


def test_pi_old_is_computed_for_the_marked_rows_only() -> None:
    trainer = _trainer("dapo")
    calls = _log_probs_of(trainer)
    sequences, mask, _, _ = _rollout()
    rows = torch.tensor([False, True, False, False, True, False, True, False])
    full, _ = trainer._compute_log_probs_with_worker_group(
        None, sequences, "actor", True, mask
    )

    logp, ent, computed = trainer._compute_log_probs_on_rows(
        _Workers(), sequences, rows, attention_mask=mask
    )

    assert calls[-1].shape[0] == 3 and torch.equal(computed, rows)
    assert torch.equal(logp[rows], full[rows]) and torch.equal(
        ent[rows], 2 * full[rows]
    )
    assert not logp[~rows].any() and not ent[~rows].any()


def test_every_row_is_computed_when_the_marked_ones_are_fewer_than_the_workers() -> (
    None
):
    trainer = _trainer("dapo")
    calls = _log_probs_of(trainer)
    sequences, mask, _, _ = _rollout()
    rows = torch.zeros(sequences.shape[0], dtype=torch.bool)
    rows[3] = True

    full, _ = trainer._compute_log_probs_with_worker_group(
        None, sequences, "actor", True, mask
    )
    logp, _, computed = trainer._compute_log_probs_on_rows(
        _Workers(), sequences, rows, attention_mask=mask
    )

    assert calls[-1].shape[0] == sequences.shape[0] and bool(computed.all())
    assert torch.equal(logp, full)


def test_pi_old_is_left_out_only_where_nothing_reads_it_for_every_row(
    monkeypatch, caplog
) -> None:
    trainer = _trainer("dapo")
    monkeypatch.setattr(trainer, "_train_infer_dump_due", lambda step: False)
    assert not trainer._pi_old_only_where_it_trains(0, bypassed=False)

    trainer = _trainer("dapo", skip_zero_advantage=True)
    monkeypatch.setattr(trainer, "_train_infer_dump_due", lambda step: False)
    assert trainer._pi_old_only_where_it_trains(0, bypassed=False)
    assert not trainer._pi_old_only_where_it_trains(0, bypassed=True)

    trainer.config.algorithm.score_zero_advantage_rows = True
    assert not trainer._pi_old_only_where_it_trains(0, bypassed=False)

    trainer.config.algorithm.score_zero_advantage_rows = False
    trainer.config.quantization.rollout_correction.rollout_is = "token"
    with caplog.at_level(logging.WARNING):
        assert not trainer._pi_old_only_where_it_trains(0, bypassed=False)
    assert "rollout IS / RS" in caplog.text
