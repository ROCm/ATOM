# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU tests for the Megatron engine's GRPO policy loss and its ``actor/pg_clipfrac``."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest
import torch
from atomrl.algorithms.loss_functions import asymmetric_clip_loss
from atomrl.core.protocol import DataProto
from atomrl.engine.training.megatron_engine import MegatronEngine

_AGG = {
    "rollout_is_weights": None,
    "batch_num_tokens": None,
    "dp_size": 1,
    "loss_agg_mode": "seq-mean-token-mean",
    "global_batch_size": 2,
}


def _cfg(**values):
    """The engine's ``_cfg`` lookup over a flat ``algo_config``."""
    return lambda key, default: default if values.get(key) is None else values[key]


def _inputs():
    gen = torch.Generator().manual_seed(0)
    logp = (-torch.rand(2, 3, generator=gen)).requires_grad_(True)
    old_logp = logp.detach() + 0.3 * torch.randn(2, 3, generator=gen)
    adv = torch.tensor([[1.0], [-1.0]]).expand(-1, 3)
    mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
    return logp, old_logp, adv, mask


def test_grpo_counts_the_tokens_its_token_level_clip_takes() -> None:
    logp, old_logp, adv, mask = _inputs()

    loss, clipped = MegatronEngine._row_policy_loss(
        "grpo", _cfg(), logp, old_logp, adv, mask=mask, ref_lp=None, **_AGG
    )

    expected = asymmetric_clip_loss(
        logp,
        old_logp,
        adv,
        0.2,
        0.28,
        mask=mask,
        loss_agg_mode="seq-mean-token-mean",
        global_batch_size=2,
    )
    torch.testing.assert_close(loss, expected)
    ratio = torch.exp(logp.detach() - old_logp)
    assert torch.equal(
        clipped, ((adv > 0) & (ratio > 1.28)) | ((adv < 0) & (ratio < 0.8))
    )
    assert clipped.any()


class _FakeDDP:
    """Batch-one pipeline model whose logits are a trainable table, one row per position."""

    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits

    def __call__(self, *, input_ids, position_ids, attention_mask):
        return self.logits[: input_ids.shape[-1]].unsqueeze(0)

    def zero_grad_buffer(self) -> None:
        pass


def _install_pipeline(monkeypatch) -> None:
    def forward_backward(
        *, forward_step_func, data_iterator, model, num_microbatches, **_
    ):
        for _ in range(num_microbatches):
            output, loss_func = forward_step_func(data_iterator, model[0])
            loss, _ = loss_func(output)
            (loss / num_microbatches).backward()

    parallel_state = types.ModuleType("megatron.core.parallel_state")
    parallel_state.is_pipeline_last_stage = lambda: True
    schedules = types.ModuleType("megatron.core.pipeline_parallel.schedules")
    schedules.get_forward_backward_func = lambda: forward_backward
    core = types.ModuleType("megatron.core")
    core.parallel_state = parallel_state
    monkeypatch.setitem(sys.modules, "megatron", types.ModuleType("megatron"))
    monkeypatch.setitem(sys.modules, "megatron.core", core)
    monkeypatch.setitem(sys.modules, "megatron.core.parallel_state", parallel_state)
    monkeypatch.setitem(
        sys.modules, "megatron.core.pipeline_parallel.schedules", schedules
    )

    original_to = torch.Tensor.to

    def _cpu_cuda_to(tensor, *args, **kwargs):
        if args and args[0] == "cuda":
            return tensor
        return original_to(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", _cpu_cuda_to)


def _pp_engine(logits: torch.Tensor) -> MegatronEngine:
    engine = MegatronEngine.__new__(MegatronEngine)
    engine._pp_size = 4
    engine._tp_size = 1
    engine._input_sequence_alignment = 1
    engine._r3_enabled = False
    engine._logprob_chunk_size = 0
    engine._tfcfg = SimpleNamespace(timers=None)
    engine._ddp = _FakeDDP(logits)
    engine.module = SimpleNamespace(train=lambda: None)
    engine.optimizer = SimpleNamespace(zero_grad=lambda: None)
    engine.get_data_parallel_size = lambda: 1
    engine._optimizer_step = lambda: 1.0
    engine._sched_step = lambda: 1e-6
    return engine


def _token_logprobs(logits: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    lp = torch.log_softmax(logits[: ids.numel() - 1], dim=-1)
    return lp.gather(-1, ids[1:].view(-1, 1)).squeeze(-1)


def test_pp_grpo_matches_the_token_level_clip_on_the_whole_batch(monkeypatch) -> None:
    _install_pipeline(monkeypatch)
    torch.manual_seed(0)
    logits = torch.randn(5, 8, requires_grad=True)
    input_ids = torch.tensor([[1, 2, 3, 4, 5], [0, 3, 1, 4, 1]])
    attention_mask = torch.tensor([[1, 1, 1, 1, 1], [0, 1, 1, 1, 1]])

    # Log-prob columns [B, S-1]; row 1 is left-padded by one column.
    lp = torch.zeros(2, 4)
    with torch.no_grad():
        lp[0] = _token_logprobs(logits, input_ids[0])
        lp[1, 1:] = _token_logprobs(logits, input_ids[1, 1:])
    mask = torch.tensor([[0.0, 1.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0]])
    # With bounds [0.9, 1.15], one token per row clips: exp(0.2) above with A > 0,
    # exp(-0.2) below with A < 0. Neither would at the default [0.8, 1.28].
    log_ratio = torch.tensor([[0.5, 0.2, 1e-3, 0.0], [0.0, 0.0, -0.2, 1e-4]])
    old_lp = lp - log_ratio
    weights = 0.5 + torch.rand(2, 4)
    advantages = torch.tensor([1.0, -1.0])
    batch = DataProto(
        tensors={
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "old_log_probs": old_lp,
            "response_mask": mask,
            "rollout_is_weights": weights,
            "advantages": advantages,
        },
        meta={
            "algorithm": "grpo",
            "temperature": 1.0,
            "dp_size": 1,
            "global_batch_size": 2,
            "algo_config": {
                "clip_ratio_high": 0.15,
                "loss_agg_mode": "seq-mean-token-mean",
                "grpo": {"clip_ratio": 0.1},
            },
        },
    )

    metrics = _pp_engine(logits).engine_update_policy(batch)

    reference = logits.detach().clone().requires_grad_(True)
    ref_lp = torch.zeros(2, 4)
    ref_lp[0] = _token_logprobs(reference, input_ids[0])
    ref_lp[1, 1:] = _token_logprobs(reference, input_ids[1, 1:])
    expected = asymmetric_clip_loss(
        ref_lp,
        old_lp,
        advantages.view(-1, 1).expand(-1, 4),
        0.1,
        0.15,
        mask=mask,
        rollout_is_weights=weights,
        loss_agg_mode="seq-mean-token-mean",
        global_batch_size=2,
    )
    expected.backward()

    assert metrics["loss"] == pytest.approx(expected.item())
    torch.testing.assert_close(logits.grad, reference.grad)
    assert reference.grad.abs().sum() > 0
    assert metrics["actor/pg_clipfrac"] == pytest.approx(2 / 5)
    assert metrics["actor/pg_clipfrac_lower"] == 0.0
