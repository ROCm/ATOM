# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Per-sample timing_s/agent_loop metrics on an ATOM rollout: each
completion's latency and preemptions reach the trainer, and the slowest
sample is the one that ran longest."""

from __future__ import annotations

import asyncio
import sys
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace

import pytest
import torch
from atomrl.core.protocol import DataProto
from atomrl.engine.inference.atom_ray_server import ATOMRayServer
from atomrl.trainer.rl_trainer import RLTrainer

PREFIX = "timing_s/agent_loop"


@dataclass
class _SamplingParams:
    temperature: float = 1.0
    top_k: int = -1
    top_p: float = 1.0
    max_tokens: int = 64
    ignore_eos: bool = False
    stop_strings: list[str] | None = None
    logprobs: bool | int | None = None
    n: int = 1


@pytest.fixture
def server(monkeypatch):
    atom = ModuleType("atom")
    sampling_params = ModuleType("atom.sampling_params")
    sampling_params.SamplingParams = _SamplingParams
    atom.sampling_params = sampling_params
    monkeypatch.setitem(sys.modules, "atom", atom)
    monkeypatch.setitem(sys.modules, "atom.sampling_params", sampling_params)
    return ATOMRayServer("model", {}, replica_rank=0)


OUTS = [
    {"text": "", "token_ids": [9], "latency": 3.5, "num_preempted": 2},
    {"text": "", "token_ids": [9], "latency": 1.25, "num_preempted": 0},
]


def test_a_batch_hands_back_each_completions_latency_and_preemptions(server):
    server.engine = SimpleNamespace(
        generate=lambda prompts, params, request_ids: OUTS,
        get_metrics_statistics=dict,
    )
    out = asyncio.run(server.generate_batch([[1, 2], [1, 2]], {"max_tokens": 2}))
    assert [(o["latency"], o["num_preempted"]) for o in out] == [(3.5, 2), (1.25, 0)]


def test_a_streamed_group_hands_them_back_too(server):
    async def submit(prompt_ids, sp, request_id):
        return OUTS

    server.engine = SimpleNamespace()
    server._pump = SimpleNamespace(submit=submit)
    out = asyncio.run(server.generate_group([1, 2], 2, {"max_tokens": 2}))
    assert [(o["latency"], o["num_preempted"]) for o in out] == [(3.5, 2), (1.25, 0)]


def test_atom_rows_carry_latency_and_preemptions_per_sample():
    trainer = object.__new__(RLTrainer)
    trainer.config = SimpleNamespace(
        policy=SimpleNamespace(
            generation=SimpleNamespace(
                vllm_cfg=SimpleNamespace(calculate_log_probs=False)
            )
        )
    )
    trainer._tokenizer = SimpleNamespace(pad_token_id=0)
    trainer._ray_use_atom = True
    trainer._device = torch.device("cpu")
    results = [
        {"prompt_token_ids": [1, 2], "token_ids": [7], "latency": 2.0},
        {"prompt_token_ids": [1], "token_ids": [7, 8], "num_preempted": 3},
    ]
    *_, ragged = trainer._assemble_ray_rollout(results)
    assert ragged["rollout_latency"] == [2.0, 0.0]
    assert ragged["rollout_num_preempted"] == [0, 3]


def _batch(rows: list[tuple[int, int, float, int]]) -> DataProto:
    """Left-padded rows of (prompt length, response length, latency, preemptions)."""
    width = max(p + r for p, r, _, _ in rows)
    mask = torch.zeros(len(rows), width, dtype=torch.long)
    for i, (p, r, _, _) in enumerate(rows):
        mask[i, width - p - r :] = 1
    return DataProto(
        tensors={"attention_mask": mask},
        meta={"response_lengths": [r for _, r, _, _ in rows]},
        ragged={
            "rollout_latency": [t for _, _, t, _ in rows],
            "rollout_num_preempted": [n for _, _, _, n in rows],
        },
    )


def test_the_slowest_sample_is_the_one_that_ran_longest_after_rebalancing():
    # The slowest sample waited in the queue: it is neither the longest
    # prompt nor the longest response.
    batch = _batch([(2, 6, 1.0, 0), (3, 1, 9.0, 2), (1, 4, 4.0, 1), (2, 2, 2.0, 0)])
    RLTrainer._balance_rows_across_workers(batch, 2)
    assert batch.ragged["rollout_latency"] != [1.0, 9.0, 4.0, 2.0]

    metrics = RLTrainer._agent_loop_sample_metrics(batch)

    assert metrics == {
        f"{PREFIX}/generate_sequences/max": 9.0,
        f"{PREFIX}/generate_sequences/mean": 4.0,
        f"{PREFIX}/generate_sequences/min": 1.0,
        f"{PREFIX}/slowest/generate_sequences": 9.0,
        f"{PREFIX}/num_preempted/max": 2.0,
        f"{PREFIX}/num_preempted/mean": 0.75,
        f"{PREFIX}/num_preempted/min": 0.0,
        f"{PREFIX}/slowest/num_preempted": 2.0,
        f"{PREFIX}/slowest/prompt_length": 3.0,
        f"{PREFIX}/slowest/response_length": 1.0,
    }


def test_without_per_sample_stats_the_phase_totals_stand():
    batch = DataProto(
        tensors={"attention_mask": torch.ones(2, 3, dtype=torch.long)},
        meta={"response_lengths": [1, 2]},
    )
    assert RLTrainer._agent_loop_sample_metrics(batch) == {}
