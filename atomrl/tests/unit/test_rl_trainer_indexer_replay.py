# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""What the trainer asks of the log-prob passes for DSV4 indexer replay.

Only the pass asked to keeps the indexer top-k, the rollout's rows go to the worker
with their samples, and the setup refuses the runs that cannot replay
(``option_paths``).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from atomrl.core.config import AtomRLConfig
from atomrl.core.protocol import DataProto
from atomrl.trainer.option_paths import TrainerPath, refuse_unhonoured
from atomrl.trainer.rl_trainer import RLTrainer


class _Workers:
    """Two ranks whose log-probs name the sample: its first token."""

    num_workers = 2
    request = None

    def dispatch_and_call(self, _method, data, **_kwargs):
        self.request = data
        ids = data["input_ids"]
        named = ids[:, :1].float().expand(-1, ids.shape[1] - 1)
        return DataProto(tensors={"log_probs": named.clone(), "entropy": named + 0.5})


def _trainer() -> RLTrainer:
    trainer = object.__new__(RLTrainer)
    trainer._device = torch.device("cpu")
    role_cfg = SimpleNamespace(dispatch_mode="dp_compute_proto", lazy_dispatch_key=None)
    trainer.config = SimpleNamespace(
        policy=SimpleNamespace(
            generation=SimpleNamespace(vllm_cfg=SimpleNamespace(temperature=1.0)),
            max_token_len_per_gpu=128,
        ),
        controller=SimpleNamespace(ray=SimpleNamespace(actor=role_cfg, ref=role_cfg)),
    )
    return trainer


def _rollout(lengths=(2, 6, 5, 3)):
    """Samples of these token counts, left-padded; the update's balancing moves the
    default four."""
    rows, width = len(lengths), max(lengths)
    sequences = torch.arange(1, rows + 1).view(rows, 1).repeat(1, width)
    mask = torch.zeros(rows, width, dtype=torch.long)
    for row, length in enumerate(lengths):
        mask[row, width - length :] = 1
    routing = [int(first) for first in sequences[:, 0]]
    return sequences, mask, routing


@pytest.mark.parametrize("record", [True, False])
def test_only_the_pass_asked_to_records_the_indexer_topk(record):
    sequences, mask, _ = _rollout()
    workers = _Workers()

    _trainer()._compute_log_probs_with_worker_group(
        workers,
        sequences,
        role="actor",
        attention_mask=mask,
        record_indexer_topk=record,
    )

    assert workers.request.meta.get("record_indexer_topk", False) is record


def test_the_rollouts_indexer_rows_follow_their_samples():
    """``use_rollout_indexer_replay``: a reference per sample, named here by its
    first token."""
    sequences, mask, references = _rollout()
    workers = _Workers()

    _trainer()._compute_log_probs_with_worker_group(
        workers,
        sequences,
        role="actor",
        attention_mask=mask,
        rollout_indexer_topk=references,
    )

    request = workers.request
    assert not torch.equal(request["input_ids"], sequences)
    assert request.ragged["rollout_indexer_topk"] == request["input_ids"][:, 0].tolist()


RAY_HTTP = TrainerPath("rl", rollout="ray_http")


@pytest.mark.parametrize("rollout_replay", [False, True])
def test_indexer_replay_needs_the_old_log_prob_forward(rollout_replay):
    """Unless the rows come from the rollout, bypass_mode leaves nothing to replay."""
    cfg = AtomRLConfig()
    cfg.policy.generation_backend = "atom"
    cfg.policy.training.megatron_cfg.use_indexer_replay = True
    cfg.policy.training.megatron_cfg.use_rollout_indexer_replay = rollout_replay
    cfg.quantization.rollout_correction.bypass_mode = True

    if rollout_replay:
        refuse_unhonoured(cfg, RAY_HTTP)
    else:
        with pytest.raises(ValueError, match="bypass_mode skips it"):
            refuse_unhonoured(cfg, RAY_HTTP)


@pytest.mark.parametrize(
    ("backend", "path", "honoured"),
    [
        ("atom", RAY_HTTP, True),
        ("atom", TrainerPath("rl", rollout="fifo"), False),
        ("vllm", RAY_HTTP, False),
        ("atom", TrainerPath("opd"), False),
    ],
)
def test_the_rollouts_rows_need_atom_over_ray_http(backend, path, honoured):
    cfg = AtomRLConfig()
    cfg.policy.generation_backend = backend
    cfg.policy.training.megatron_cfg.use_rollout_indexer_replay = True

    if honoured:
        refuse_unhonoured(cfg, path)
    else:
        with pytest.raises(ValueError, match="use_rollout_indexer_replay needs"):
            refuse_unhonoured(cfg, path)
