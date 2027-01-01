# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU tests for the Megatron engine's clipped policy loss, its ``actor/pg_clipfrac``
and the pipeline schedule of its PP passes."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest
import torch
from atomrl.algorithms.loss_functions import asymmetric_clip_loss, policy_gradient_loss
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

    loss = MegatronEngine._row_policy_loss(
        "grpo", _cfg(), logp, old_logp, adv, mask=mask, ref_lp=None, **_AGG
    )
    unclipped, clipped_term = MegatronEngine._policy_gradient_terms(
        "grpo", _cfg(), logp.detach(), old_logp, adv
    )
    clipped = clipped_term > unclipped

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


# Each algorithm's algo_config and the tokens its loss clips. DAPO reads
# clip_ratio_low, GRPO clip_ratio with clip_ratio_high, any other algorithm
# clip_ratio both ways. The other keys hold decoys: reading one of them instead
# clips a different set of tokens.
_CLIP_CASES = {
    "dapo": (
        {"clip_ratio": 0.5, "clip_ratio_low": 0.1, "clip_ratio_high": 0.15},
        [[False, True, True], [False, True, True]],
    ),
    "grpo": (
        {"clip_ratio": 0.1, "clip_ratio_low": 0.5, "clip_ratio_high": 0.15},
        [[False, True, True], [False, True, True]],
    ),
    "ppo": (
        {"clip_ratio": 0.1, "clip_ratio_low": 0.5, "clip_ratio_high": 0.5},
        [[True, True, True], [False, True, True]],
    ),
}


@pytest.mark.parametrize("algo_name", sorted(_CLIP_CASES))
def test_clip_fraction_counts_the_tokens_the_loss_clips(algo_name) -> None:
    values, expected_clipped = _CLIP_CASES[algo_name]
    cfg = _cfg(**values)
    # Ratios above one where the advantage is positive, below one where negative.
    ratio = torch.tensor([[1.12, 1.2, 1.4], [0.95, 0.85, 0.6]])
    logp = torch.full((2, 3), -1.0, requires_grad=True)
    old_logp = logp.detach() - torch.log(ratio)
    adv = torch.tensor([[1.0], [-1.0]]).expand(-1, 3)
    mask = torch.ones(2, 3)
    clip_low, clip_high = MegatronEngine._clip_ratio_bounds(algo_name, cfg)

    loss = MegatronEngine._row_policy_loss(
        algo_name, cfg, logp, old_logp, adv, mask=mask, ref_lp=None, **_AGG
    )
    unclipped, clipped_term = MegatronEngine._policy_gradient_terms(
        algo_name, cfg, logp.detach(), old_logp, adv
    )

    assert torch.equal(clipped_term > unclipped, torch.tensor(expected_clipped))
    if algo_name == "ppo":
        expected = policy_gradient_loss(logp, old_logp, adv, clip_low, mask=mask)
        assert clip_low == clip_high
    else:
        expected = asymmetric_clip_loss(
            logp,
            old_logp,
            adv,
            clip_low,
            clip_high,
            mask=mask,
            **(
                {"loss_agg_mode": "seq-mean-token-mean", "global_batch_size": 2}
                if algo_name == "grpo"
                else {}
            ),
        )
    torch.testing.assert_close(loss, expected)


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
        *, forward_step_func, data_iterator, model, num_microbatches, forward_only, **_
    ):
        for _ in range(num_microbatches):
            output, loss_func = forward_step_func(data_iterator, model[0])
            loss, _ = loss_func(output)
            if not forward_only:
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

    original_tensor = torch.tensor

    def _cpu_tensor(*args, device=None, **kwargs):
        if device != "cuda":
            kwargs["device"] = device
        return original_tensor(*args, **kwargs)

    monkeypatch.setattr(torch, "tensor", _cpu_tensor)


def _pp_engine(logits: torch.Tensor) -> MegatronEngine:
    engine = MegatronEngine.__new__(MegatronEngine)
    engine._pp_size = 4
    engine._tp_size = 1
    engine._input_sequence_alignment = 1
    engine._r3_enabled = False
    engine._ep_size = 1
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


@pytest.mark.parametrize("pp_size", [1, 4], ids=["packed", "pipeline"])
def test_ray_clip_fraction_weights_response_tokens_across_dp(monkeypatch, pp_size):
    from atomrl.trainer.rl_trainer import RLTrainer

    _install_pipeline(monkeypatch)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    fake_ray = SimpleNamespace(put=lambda value: value, get=lambda refs: refs)
    monkeypatch.setitem(sys.modules, "ray", fake_ray)

    def update(rank, method, batch):
        assert method == "update_policy"
        logits = torch.zeros(10, 8, requires_grad=True)
        engine = _pp_engine(logits)
        engine._pp_size = pp_size
        engine._use_packed_sequences = True
        engine._attention_backend = "flash"
        engine._forward_logits_packed = lambda packed, model: logits
        return engine.engine_update_policy(batch)

    trainer = RLTrainer.__new__(RLTrainer)
    trainer._actor_wg = SimpleNamespace(
        num_workers=2,
        dp_rank_mapping=[0, 1],
        call_single_async=update,
        _collect_mask=None,
    )
    trainer.config = SimpleNamespace(
        controller=SimpleNamespace(ray=SimpleNamespace(actor=SimpleNamespace()))
    )
    mask = torch.ones(2, 9)
    mask[0, :-1] = 0
    old_lp = torch.log_softmax(torch.zeros(2, 9, 8), dim=-1)[..., 0].clone()
    old_lp[0, -1] += 0.5
    batch = DataProto(
        tensors={
            "input_ids": torch.ones(2, 10, dtype=torch.long),
            "old_log_probs": old_lp,
            "response_mask": mask,
            "advantages": -torch.ones(2),
        },
        meta={
            "algorithm": "grpo",
            "dp_size": 2,
            "batch_num_tokens": 10,
            "algo_config": {"clip_ratio_low": 0.8, "grpo": {"clip_ratio": 0.2}},
        },
    )
    # One clipped token on a shard of one and none on a shard of nine.
    metrics = trainer._update_actor_with_ray(batch)
    assert metrics["actor/pg_clipfrac"] == pytest.approx(0.1)


_INVALID_EP_SCHEDULES = [([], [3]), ([3], [3, 3]), ([3, 1], [3, 3]), ([3, 0], [3])]


@pytest.mark.parametrize(
    ("training", "lengths", "peer_lengths"),
    [
        pytest.param(
            training, lengths, peer_lengths, id=f"{kind}-{lengths}-{peer_lengths}"
        )
        for training, kind in ((False, "r3_log_probs"), (True, "update"))
        for lengths, peer_lengths in _INVALID_EP_SCHEDULES
        # An empty update shard never reaches the engine: the actor returns first.
        if not (training and not lengths)
    ],
)
def test_pp_rejects_invalid_ep_schedule_on_both_peers(
    monkeypatch, training, lengths, peer_lengths
):
    _install_pipeline(monkeypatch)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    parallel = sys.modules["megatron.core.parallel_state"]
    parallel.get_expert_model_parallel_group = lambda: "ep"
    for local, remote in ((lengths, peer_lengths), (peer_lengths, lengths)):
        calls = []
        peer_count = sum(length >= 2 for length in remote)

        def reduce(tensor, op, group=None, peer=peer_count, other=remote, log=calls):
            assert op == torch.distributed.ReduceOp.MAX
            log.append(group)
            if group == "ep":
                tensor.copy_(torch.maximum(tensor, torch.tensor([peer, -peer])))
            elif not peer or peer != len(other):
                tensor.fill_(1)

        monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
        engine = _pp_engine(torch.zeros(3, 8))
        engine._attention_backend = "flash"
        engine._ep_size = 2
        engine._r3_enabled = not training
        engine._tfcfg.timers = "unchanged"
        mask = torch.arange(3) < torch.tensor(local).view(-1, 1)
        batch = DataProto(
            tensors={"input_ids": mask.long(), "attention_mask": mask.long()}
        )
        with pytest.raises(RuntimeError, match="same microbatch count"):
            if training:
                engine.engine_update_policy(batch)
            else:
                engine.engine_compute_log_probs(batch)
        assert calls == ["ep", None]
        assert engine._tfcfg.timers == "unchanged"


@pytest.mark.parametrize("training", [False, True], ids=["r3_log_probs", "update"])
@pytest.mark.parametrize(
    ("lengths", "is_peer_invalid"),
    [([3, 3], True), ([3, 1], False)],
    ids=["valid_rank", "invalid_rank"],
)
def test_pp_without_ep_rejects_an_invalid_schedule_on_every_rank(
    monkeypatch, training, lengths, is_peer_invalid
):
    """Without EP a strict pass still all-reduces its verdict over all ranks: a
    valid rank whose peer is invalid raises instead of entering the schedule."""
    _install_pipeline(monkeypatch)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    calls = []

    def reduce(tensor, op, group=None):
        assert op == torch.distributed.ReduceOp.MAX
        calls.append(group)
        if is_peer_invalid:
            tensor.fill_(1)

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    engine = _pp_engine(torch.zeros(3, 8))
    engine._attention_backend = "flash"
    engine._r3_enabled = not training
    mask = torch.arange(3) < torch.tensor(lengths).view(-1, 1)
    batch = DataProto(tensors={"input_ids": mask.long(), "attention_mask": mask.long()})
    with pytest.raises(RuntimeError, match="same microbatch count"):
        if training:
            engine.engine_update_policy(batch)
        else:
            engine.engine_compute_log_probs(batch)
    assert calls == [None]


@pytest.mark.parametrize("lengths", [[], [0, 1], [1, 3]])
def test_non_replay_eval_runs_real_forwards_for_short_ep_peers(monkeypatch, lengths):
    _install_pipeline(monkeypatch)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(
        torch.distributed, "all_reduce", lambda tensor, op: tensor.fill_(2)
    )
    calls = []

    class Model(torch.nn.Module):
        def forward(self, input_ids, **kwargs):
            calls.append(input_ids)
            return torch.zeros(1, 3, 8)

    engine = _pp_engine(torch.zeros(3, 8))
    engine.module = Model()
    engine._ep_size = 2
    engine._attention_backend = "flash"
    mask = torch.arange(3) < torch.tensor(lengths).view(-1, 1)
    batch = DataProto(tensors={"input_ids": mask.long(), "attention_mask": mask.long()})
    result = engine.engine_compute_log_probs(batch)
    assert len(calls) == 2
    assert result["log_probs"].shape == (len(lengths), 2)
    assert result["log_probs"].count_nonzero() == sum(max(0, n - 1) for n in lengths)


def test_pp_log_probs_without_ep_or_rows_run_no_schedule(monkeypatch):
    _install_pipeline(monkeypatch)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)

    def no_collective(*args, **kwargs):
        raise AssertionError("a non-replay pass without EP issues no collective")

    def no_schedule():
        raise AssertionError("no microbatch to schedule")

    monkeypatch.setattr(torch.distributed, "all_reduce", no_collective)
    schedules = sys.modules["megatron.core.pipeline_parallel.schedules"]
    monkeypatch.setattr(schedules, "get_forward_backward_func", no_schedule)
    engine = _pp_engine(torch.zeros(3, 8))
    engine._attention_backend = "flash"
    # One row of one token and one empty row: nothing to run.
    mask = torch.tensor([[0, 0, 1], [0, 0, 0]])
    batch = DataProto(tensors={"input_ids": mask, "attention_mask": mask})

    result = engine.engine_compute_log_probs(batch)

    assert result["log_probs"].shape == (2, 2)
    assert not result["log_probs"].any()
