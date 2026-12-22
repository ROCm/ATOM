# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Unit tests for the shared Megatron-Native engine helpers."""

from __future__ import annotations

import inspect
import math
import os
import sys
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace

import pytest
import torch

try:
    import resource  # noqa: F401
except ModuleNotFoundError:
    sys.modules["resource"] = SimpleNamespace(
        RUSAGE_SELF=0,
        getrusage=lambda _: SimpleNamespace(ru_maxrss=0),
    )

import atomrl.engine.training  # noqa: F401 - populate EngineRegistry
from atomrl.algorithms.loss_functions import asymmetric_clip_loss
from atomrl.algorithms.rollout_correction import rollout_is_weights
from atomrl.core.config import OptimizerConfig
from atomrl.core.protocol import DataProto
from atomrl.engine.training import (
    megatron_base_engine,
    megatron_engine,
    megatron_lumen_dsv4_engine,
)
from atomrl.engine.training.base_engine import EngineRegistry
from atomrl.engine.training.megatron_base_engine import (
    MegatronBaseEngine,
    moe_dispatcher_kwargs,
)
from atomrl.engine.training.megatron_native_engine import MegatronNativeEngine
from atomrl.engine.training.model_registry import ModelCaps
from atomrl.insight.api import markers
from atomrl.insight.api.stages import STAGE_OLD_LOG_PROB, STAGE_REF
from atomrl.trainer.rl_trainer import RLTrainer
from atomrl.workers.actor_worker import AtomActorWorker


def test_megatron_base_grpo_applies_rollout_importance_weights() -> None:
    engine = object.__new__(MegatronBaseEngine)
    engine.engine_config = {}

    def loss(ris):
        tensors = {
            "old_log_probs": torch.zeros(1, 2),
            "response_mask": torch.ones(1, 2),
            "advantages": torch.ones(1),
        }
        if ris is not None:
            tensors["rollout_is_weights"] = torch.full((1, 2), ris)
        out, _ = engine._row_policy_loss(
            tensors,
            r=0,
            start=0,
            token_lp=torch.zeros(1, 2),
            algo_name="grpo",
            cfg_fn=lambda name, default: default,
            bnt=None,
            dp=1,
            loss_agg_mode="token-mean",
            global_batch_size=1,
        )
        return float(out)

    assert loss(0.5) == pytest.approx(0.5 * loss(None))


def test_megatron_backends_are_registered_for_existing_configs() -> None:
    language_backends = EngineRegistry._engines["language_model"]
    value_backends = EngineRegistry._engines["value_model"]

    assert "cuda" in language_backends["megatron"]
    assert "cuda" in value_backends["megatron"]
    assert "megatron_native" in language_backends
    assert "megatron_native" in value_backends


def test_native_engine_uses_shared_base() -> None:
    assert issubclass(MegatronNativeEngine, MegatronBaseEngine)


def test_megatron_engine_checkpoint_uses_hdo_compatible_optimizer_state() -> None:
    model_state = {"model": object()}
    optimizer_state = {"optimizer": object()}

    class ModuleStub:
        def sharded_state_dict(self):
            return model_state

    class OptimizerStub:
        def sharded_state_dict(self, state, *, is_loading, metadata):
            assert state is model_state
            assert is_loading is False
            assert metadata == {"distrib_optim_sharding_type": "dp_zero_gather_scatter"}
            return optimizer_state

    engine = megatron_engine.MegatronEngine.__new__(megatron_engine.MegatronEngine)
    engine.module = ModuleStub()
    engine.optimizer = OptimizerStub()

    assert engine._dist_sharded_state_dict(False) == {
        "model": model_state,
        "optimizer": optimizer_state,
    }


def test_checkpoint_fingerprints_detect_tensor_data_mismatch() -> None:
    class ShardedTensorStub:
        def __init__(self, data):
            self.data = data

    saved = {
        "model": {"weight": ShardedTensorStub(torch.tensor([1.0, 2.0]))},
        "optimizer": {"exp_avg": torch.tensor([3.0, 4.0])},
    }
    restored = {
        "model": {"weight": ShardedTensorStub(torch.tensor([1.0, 2.0]))},
        "optimizer": {"exp_avg": torch.tensor([3.0, 5.0])},
    }

    expected = megatron_engine._checkpoint_tensor_fingerprints(saved)
    actual = megatron_engine._checkpoint_tensor_fingerprints(restored)

    with pytest.raises(RuntimeError, match=r"optimizer\.exp_avg"):
        megatron_engine._verify_checkpoint_tensor_fingerprints(
            expected,
            actual,
            stage="post-load",
        )


def test_checkpoint_fingerprints_hash_noncontiguous_tensors_in_bounded_chunks() -> None:
    contiguous = torch.arange(48, dtype=torch.float32).reshape(6, 8)
    noncontiguous = contiguous.t()

    expected = megatron_engine._checkpoint_tensor_fingerprints(
        {"weight": noncontiguous.contiguous()},
        chunk_bytes=16,
    )
    actual = megatron_engine._checkpoint_tensor_fingerprints(
        {"weight": noncontiguous},
        chunk_bytes=16,
    )

    assert not noncontiguous.is_contiguous()
    assert actual == expected


def test_checkpoint_fingerprint_manifest_round_trip(tmp_path) -> None:
    saved = {
        "model": {"weight": torch.tensor([1.0, 2.0])},
        "optimizer": {"exp_avg": torch.tensor([3.0, 4.0])},
    }
    restored = {
        "model": {"weight": torch.tensor([1.0, 2.0])},
        "optimizer": {"exp_avg": torch.tensor([3.0, 4.0])},
    }

    manifest = megatron_engine._save_checkpoint_fingerprint_manifest(
        tmp_path,
        saved,
        rank=7,
    )

    assert manifest.name == "tensor_fingerprints_rank_00007.json"
    megatron_engine._verify_checkpoint_fingerprint_manifest(
        tmp_path,
        restored,
        rank=7,
        stage="post-load",
    )


def test_dist_checkpoint_save_writes_verification_manifest(
    monkeypatch,
    tmp_path,
) -> None:
    state = {"model": {"weight": torch.tensor([1.0])}, "optimizer": {}}
    fake_megatron = ModuleType("megatron")
    fake_megatron.__path__ = []
    fake_core = ModuleType("megatron.core")
    fake_core.__path__ = []
    fake_dc = ModuleType("megatron.core.dist_checkpointing")
    fake_dc.save = lambda saved, path: None
    fake_core.dist_checkpointing = fake_dc
    fake_megatron.core = fake_core
    monkeypatch.setitem(sys.modules, "megatron", fake_megatron)
    monkeypatch.setitem(sys.modules, "megatron.core", fake_core)
    monkeypatch.setitem(
        sys.modules,
        "megatron.core.dist_checkpointing",
        fake_dc,
    )
    monkeypatch.setenv("ATOMRL_VERIFY_CHECKPOINT_ROUNDTRIP", "1")
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

    engine = megatron_engine.MegatronEngine.__new__(megatron_engine.MegatronEngine)
    engine.lr_scheduler = None
    engine._dist_sharded_state_dict = lambda is_loading: state
    # The save forces the dp_zero optimizer-state gather onto gloo (RCCL truncates it
    # above ~256 MiB), so it needs the optimizer this stub stands in for.
    engine.optimizer = SimpleNamespace(get_parameter_state_dp_zero=lambda **kw: {})

    assert engine.save_dist_checkpoint(str(tmp_path), global_step=1)
    assert (tmp_path / "tensor_fingerprints_rank_00000.json").is_file()
    assert engine.optimizer.get_parameter_state_dp_zero._atomrl_gloo is True


@pytest.mark.parametrize("engine_type", ["native", "megatron"])
def test_a_model_only_dist_checkpoint_never_builds_the_optimizer_state(
    monkeypatch,
    tmp_path,
    engine_type,
) -> None:
    """Full-parameter Adam streamed to disk has no optimizer state a save could gather."""
    from atomrl.engine.training.megatron_native_engine import MegatronNativeEngine

    saved = {}
    fake_megatron = ModuleType("megatron")
    fake_megatron.__path__ = []
    fake_core = ModuleType("megatron.core")
    fake_core.__path__ = []
    fake_dc = ModuleType("megatron.core.dist_checkpointing")
    fake_dc.save = lambda state, path: saved.update(state)
    fake_core.dist_checkpointing = fake_dc
    fake_megatron.core = fake_core
    monkeypatch.setitem(sys.modules, "megatron", fake_megatron)
    monkeypatch.setitem(sys.modules, "megatron.core", fake_core)
    monkeypatch.setitem(sys.modules, "megatron.core.dist_checkpointing", fake_dc)
    monkeypatch.delenv("ATOMRL_VERIFY_CHECKPOINT_ROUNDTRIP", raising=False)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

    cls = (
        MegatronNativeEngine
        if engine_type == "native"
        else megatron_engine.MegatronEngine
    )
    engine = cls.__new__(cls)
    engine.module = SimpleNamespace(
        sharded_state_dict=lambda: {"weight": torch.tensor([1.0])}
    )
    engine.optimizer = SimpleNamespace(
        sharded_state_dict=lambda *a, **k: pytest.fail(
            "built the optimizer's sharded state"
        ),
    )
    engine._dist_sharded_state_dict = lambda is_loading: pytest.fail(
        "built the optimizer's sharded state"
    )
    engine.lr_scheduler = None

    assert engine.save_dist_checkpoint(str(tmp_path), global_step=4, model_only=True)
    assert set(saved) == {"model", "global_step"}
    assert saved["global_step"] == 4


def test_r3_validation_accepts_uint8_ids_for_256_experts() -> None:
    engine = object.__new__(megatron_engine.MegatronEngine)
    engine._dims = SimpleNamespace(num_experts=256)

    engine._r3_validate_expert_ids(torch.tensor([0, 1, 254, 255], dtype=torch.uint8))


def test_row_policy_loss_aligns_pre_shifted_response_mask_after_left_padding() -> None:
    engine = object.__new__(MegatronBaseEngine)
    engine.engine_config = {}
    engine._vocab_size = None  # set by initialize()
    token_log_probs = torch.zeros(1, 3, requires_grad=True)
    tensors = {
        # Global shifted-token columns.  The real sequence starts at column 2;
        # its three transitions are prompt, response, response.
        "old_log_probs": torch.zeros(1, 5),
        "response_mask": torch.tensor([[0, 0, 0, 1, 1]]),
        "advantages": torch.ones(1),
    }

    loss, _ = engine._row_policy_loss(
        tensors,
        r=0,
        start=2,
        token_lp=token_log_probs,
        algo_name="grpo",
        cfg_fn=lambda name, default: default,
        bnt=None,
        dp=1,
        loss_agg_mode="token-mean",
        global_batch_size=1,
    )
    assert loss is not None
    loss.backward()

    assert token_log_probs.grad is not None
    assert token_log_probs.grad[0, 0].item() == 0.0
    assert token_log_probs.grad[0, 1].item() != 0.0
    assert token_log_probs.grad[0, 2].item() != 0.0


def test_row_policy_loss_reports_the_train_rollout_gap_a_signed_mean_cancels() -> None:
    engine = object.__new__(MegatronBaseEngine)
    tensors = {
        "old_log_probs": torch.zeros(1, 5),
        "response_mask": torch.tensor([[0, 0, 0, 1, 1]]),
        "advantages": torch.ones(1),
        "rollout_log_probs": torch.tensor([[0.0, 0.0, 0.0, 0.2, -0.2]]),
    }

    _, stats = engine._row_policy_loss(
        tensors,
        r=0,
        start=2,
        token_lp=torch.zeros(1, 3),
        algo_name="grpo",
        cfg_fn=lambda name, default: default,
        bnt=None,
        dp=1,
        loss_agg_mode="token-mean",
        global_batch_size=1,
    )

    assert abs(stats["rc_kl_sum"]) < 1e-6
    assert abs(stats["mismatch_abs_sum"] - 0.4) < 1e-6 and stats["mismatch_tok"] == 2


def _dapo_row_loss(tensors, token_lp, from_update):
    engine = object.__new__(MegatronBaseEngine)
    settings = {"old_log_prob_from_update": from_update, "clip_ratio_c": 10.0}
    return engine._row_policy_loss(
        tensors,
        r=0,
        start=0,
        token_lp=token_lp,
        algo_name="dapo",
        cfg_fn=lambda name, default: settings.get(name, default),
        bnt=6,
        dp=1,
        loss_agg_mode="token-mean",
        global_batch_size=1,
    )


def _policy_case(seed):
    g = torch.Generator().manual_seed(seed)
    current = torch.randn(1, 6, generator=g) - 2.0
    tensors = {
        "response_mask": torch.tensor([[0, 1, 1, 1, 1, 1]]),
        "advantages": torch.tensor([[0.0, 1.5, -0.7, 0.3, -2.0, 0.9]]),
        "rollout_log_probs": current + 0.01 * torch.randn(1, 6, generator=g),
    }
    return current, tensors


def test_pi_old_from_the_update_gives_the_loss_and_gradient_of_a_separate_pass_of_the_same_policy() -> (
    None
):
    """With one optimizer step a batch, a separate log-prob pass computes the policy being updated;
    taking pi_old from the update's own forward is that pass with no forward-to-forward noise.
    """
    current, tensors = _policy_case(0)
    runs = []
    for from_update in (False, True):
        token_lp = current.clone().requires_grad_()
        t = (
            dict(tensors)
            if from_update
            else {**tensors, "old_log_probs": current.clone()}
        )
        loss, stats = _dapo_row_loss(t, token_lp, from_update)
        loss.backward()
        runs.append((loss.detach(), token_lp.grad, stats))
    (want, want_grad, want_stats), (got, got_grad, got_stats) = runs

    assert torch.equal(got, want) and torch.equal(
        got_grad, want_grad
    )  # same values: exactly
    assert (
        got_stats["ppo_kl_sum"] == 0.0
        and got_stats["rc_kl_sum"] == want_stats["rc_kl_sum"]
    )


def test_pi_old_from_the_update_matches_a_separate_pass_to_within_its_noise() -> None:
    """A separate pass in another microbatch layout differs from the update's forward by noise
    (|d log p| <= 1e-3 here, ppo_kl <= 2e-4 on V4.1); the gradients then differ by about that
    much, relatively: the ratio exp(d log p) scales each token's term."""
    current, tensors = _policy_case(1)
    noise = 1e-3 * (
        2 * torch.rand(1, 6, generator=torch.Generator().manual_seed(2)) - 1
    )
    grads = []
    for t, from_update in (
        ({**tensors, "old_log_probs": current + noise}, False),
        (dict(tensors), True),
    ):
        token_lp = current.clone().requires_grad_()
        _dapo_row_loss(t, token_lp, from_update)[0].backward()
        grads.append(token_lp.grad)

    torch.testing.assert_close(grads[1], grads[0], rtol=2e-3, atol=0)


def test_the_clipped_tokens_are_counted_as_verl_counts_pg_clipfrac() -> None:
    current, tensors = _policy_case(
        6
    )  # advantages [0, 1.5, -0.7, 0.3, -2.0, 0.9], token 0 masked
    old = current.clone()
    old[0, 1] -= 1.0  # ratio e > 1 + 0.28 on a positive advantage: clipped
    old[0, 2] -= 1.0  # ratio e on a negative advantage: only a low ratio clips there
    old[0, 4] += 1.0  # ratio 1/e < 1 - 0.2 on a negative advantage: clipped
    old[0, 0] -= 1.0  # outside the response
    _, stats = _dapo_row_loss(
        {**tensors, "old_log_probs": old}, current.clone().requires_grad_(), False
    )
    assert stats["clip_sum"] == 2.0 and stats["ppo_kl_tok"] == 5.0


def test_without_pi_old_and_without_the_switch_a_row_has_no_loss() -> None:
    current, tensors = _policy_case(3)
    assert _dapo_row_loss(dict(tensors), current.clone().requires_grad_(), False) == (
        None,
        None,
    )


def test_row_policy_loss_aligns_token_indexed_response_mask_after_left_padding() -> (
    None
):
    engine = object.__new__(MegatronBaseEngine)
    engine.engine_config = {}
    engine._vocab_size = None  # set by initialize()
    token_log_probs = torch.zeros(1, 3, requires_grad=True)
    tensors = {
        "input_ids": torch.tensor([[0, 0, 11, 12, 21, 22]]),
        # Token-indexed width S: response tokens occupy input positions 4 and 5.
        "response_mask": torch.tensor([[0, 0, 0, 0, 1, 1]]),
        "old_log_probs": torch.zeros(1, 5),
        "advantages": torch.ones(1),
    }

    loss, _ = engine._row_policy_loss(
        tensors,
        r=0,
        start=2,
        token_lp=token_log_probs,
        algo_name="grpo",
        cfg_fn=lambda name, default: default,
        bnt=None,
        dp=1,
        loss_agg_mode="token-mean",
        global_batch_size=1,
    )
    assert loss is not None
    loss.backward()

    assert token_log_probs.grad is not None
    assert token_log_probs.grad[0, 0].item() == 0.0
    assert token_log_probs.grad[0, 1].item() != 0.0
    assert token_log_probs.grad[0, 2].item() != 0.0


# One left-padded row: shifted-token columns of width 6, the real block starts
# at column 2, its first transition is prompt and the next three are response.
_TRAIN_LP = torch.tensor([[-0.7, -1.2, -0.3, -2.0]])
_ON_POLICY_ROW = {
    "response_mask": torch.tensor([[0, 0, 0, 1, 1, 1]]),
    "advantages": torch.tensor([0.8]),
    "rollout_log_probs": torch.tensor([[0.0, 0.0, -0.9, -1.1, -0.2, -2.3]]),
}


def _grpo_row_loss(tensors, token_lp, *, force, token_ent=None, in_loss_is=None, **cfg):
    cfg = {"force_on_policy_ratio": force, "clip_ratio_high": 0.2, **cfg}
    return object.__new__(MegatronBaseEngine)._row_policy_loss(
        tensors,
        r=0,
        start=2,
        token_lp=token_lp,
        algo_name="grpo",
        cfg_fn=lambda name, default: cfg.get(name, default),
        bnt=3,
        dp=1,
        loss_agg_mode="token-mean",
        global_batch_size=1,
        token_ent=token_ent,
        in_loss_is=in_loss_is,
    )


_IN_LOSS_IS = {"rollout_is": "token", "rollout_is_threshold": "1e9"}


def test_force_on_policy_ratio_forms_rollout_is_weights_in_the_loss() -> None:
    """NeMo-RL's force_on_policy_ratio with IS correction: weights
    exp(train_logp.detach() - rollout_logp) from the training forward equal the
    ones the controller forms from a separate old-log-prob pass."""
    old = torch.cat([torch.zeros(1, 2), _TRAIN_LP], dim=1)
    ris, _ = rollout_is_weights(
        old - _ON_POLICY_ROW["rollout_log_probs"],
        _ON_POLICY_ROW["response_mask"].float(),
        **_IN_LOSS_IS,
    )
    two_pass_lp = _TRAIN_LP.clone().requires_grad_(True)
    loss_a, _ = _grpo_row_loss(
        {**_ON_POLICY_ROW, "old_log_probs": old, "rollout_is_weights": ris},
        two_pass_lp,
        force=False,
    )
    loss_a.backward()

    reuse_lp = _TRAIN_LP.clone().requires_grad_(True)
    loss_b, stats = _grpo_row_loss(
        _ON_POLICY_ROW, reuse_lp, force=True, in_loss_is=_IN_LOSS_IS
    )
    loss_b.backward()

    unweighted, _ = _grpo_row_loss(
        _ON_POLICY_ROW, _TRAIN_LP.clone().requires_grad_(True), force=True
    )
    assert not torch.allclose(unweighted.detach(), loss_b.detach())
    assert torch.allclose(loss_a.detach(), loss_b.detach(), rtol=1e-6)
    assert torch.allclose(two_pass_lp.grad, reuse_lp.grad, rtol=1e-6)
    assert stats["ris_tok"] == 3.0
    assert stats["ris_sum"] == pytest.approx(float(ris[0, 3:].sum()), rel=1e-6)


def test_in_loss_rollout_is_fills_positions_the_rollout_did_not_report() -> None:
    """A response position the engine never reported is 0.0 in
    rollout_log_probs. Read literally, it weights the token by its own
    probability. As in the trainer-side correction, the forward's own log-prob
    stands in, so the loss, the gradient, the IS weights and the rollout KL
    equal those of a rollout that reported the policy's value there. The fill
    is reported, and token_mult_prob_error still reads the 0.0 as reported,
    as the controller's does."""
    gap = _ON_POLICY_ROW["rollout_log_probs"].clone()
    gap[0, 4] = 0.0
    filled = gap.clone()
    filled[0, 4] = _TRAIN_LP[0, 2]
    runs = []
    for rollout in (gap, filled):
        lp = _TRAIN_LP.clone().requires_grad_(True)
        loss, stats = _grpo_row_loss(
            {**_ON_POLICY_ROW, "rollout_log_probs": rollout},
            lp,
            force=True,
            in_loss_is=_IN_LOSS_IS,
        )
        loss.backward()
        runs.append((loss.detach(), lp.grad, stats))
    (loss_gap, grad_gap, stats_gap), (loss_filled, grad_filled, stats_filled) = runs
    assert torch.equal(loss_gap, loss_filled)
    assert torch.equal(grad_gap, grad_filled)
    for key in ("ris_sum", "rc_kl_sum"):
        assert stats_gap[key] == stats_filled[key], key
    assert stats_gap["tmpe_sum"] > stats_filled["tmpe_sum"]
    assert (stats_gap["unrep_sum"], stats_gap["unrep_tok"]) == (1.0, 3.0)
    assert stats_gap["unreplp_tok"] == 1.0
    assert stats_gap["unreplp_sum"] == pytest.approx(float(_TRAIN_LP[0, 2]))
    assert (stats_filled["unrep_sum"], stats_filled["unreplp_tok"]) == (0.0, 0.0)
    controller = RLTrainer._token_mult_prob_error(
        torch.cat([torch.zeros(1, 2), _TRAIN_LP], dim=1),
        gap,
        _ON_POLICY_ROW["response_mask"],
    )["rollout_corr/token_mult_prob_error"]
    assert stats_gap["tmpe_sum"] / stats_gap["tmpe_tok"] == pytest.approx(
        controller, rel=1e-6
    )


def test_without_in_loss_is_the_rollout_kl_is_left_unfilled() -> None:
    """main fills unreported positions only where its correction forms the IS
    weights; without in-loss IS the force path leaves the rollout as reported."""
    gap = _ON_POLICY_ROW["rollout_log_probs"].clone()
    gap[0, 4] = 0.0
    row = {**_ON_POLICY_ROW, "rollout_log_probs": gap}
    _, forced = _grpo_row_loss(row, _TRAIN_LP.clone().requires_grad_(True), force=True)
    old = torch.cat([torch.zeros(1, 2), _TRAIN_LP], dim=1)
    _, plain = _grpo_row_loss(
        {**row, "old_log_probs": old},
        _TRAIN_LP.clone().requires_grad_(True),
        force=False,
    )
    assert forced["rc_kl_sum"] == plain["rc_kl_sum"]
    assert forced["unrep_tok"] == 0.0


def test_token_mult_prob_error_ignores_a_masked_position_however_far_off() -> None:
    """exp(|gap|) overflows float32 above ~88.7 and inf * 0 is NaN, so a
    prompt position must not reach the exp; the controller indexes by the mask."""
    lp = _TRAIN_LP.clone()
    lp[0, 0] = -90.0
    rollout = _ON_POLICY_ROW["rollout_log_probs"].clone()
    rollout[0, 2] = 0.0
    _, stats = _grpo_row_loss(
        {**_ON_POLICY_ROW, "rollout_log_probs": rollout},
        lp.clone().requires_grad_(True),
        force=True,
    )
    expected = RLTrainer._token_mult_prob_error(
        torch.cat([torch.zeros(1, 2), lp], dim=1),
        rollout,
        _ON_POLICY_ROW["response_mask"],
    )["rollout_corr/token_mult_prob_error"]
    assert math.isfinite(stats["tmpe_sum"])
    assert stats["tmpe_sum"] / stats["tmpe_tok"] == pytest.approx(expected, rel=1e-6)


def test_in_loss_rollout_is_without_rollout_log_probs_is_an_error() -> None:
    """Asked for IS and given no rollout log-probs, the loss used to run
    uncorrected and say nothing."""
    row = {k: v for k, v in _ON_POLICY_ROW.items() if k != "rollout_log_probs"}
    with pytest.raises(RuntimeError, match="rollout_log_probs"):
        _grpo_row_loss(
            row,
            _TRAIN_LP.clone().requires_grad_(True),
            force=True,
            in_loss_is=_IN_LOSS_IS,
        )


def test_row_policy_loss_adds_the_reference_kl_under_the_global_token_count() -> None:
    """kl_coeff * k3 KL, normalized by the batch's token count (bnt=3) as the
    PG term is, and its per-token mean reported for the controller."""
    old = torch.cat([torch.zeros(1, 2), _TRAIN_LP], dim=1)
    ref = torch.tensor([[0.0, 0.0, -0.5, -1.0, -0.6, -1.5]])
    base = {**_ON_POLICY_ROW, "old_log_probs": old, "ref_log_probs": ref}
    plain, _ = _grpo_row_loss(base, _TRAIN_LP.clone(), force=False)
    with_kl, stats = _grpo_row_loss(
        base, _TRAIN_LP.clone(), force=False, kl_coeff=0.01, kl_penalty="k3"
    )
    logr = ref[:, 3:] - _TRAIN_LP[:, 1:]
    k3 = torch.exp(logr) - 1 - logr
    # A difference of two float32 losses: relative error ~1e-5.
    assert float(with_kl - plain) == pytest.approx(0.01 * float(k3.sum()) / 3, rel=1e-4)
    assert stats["refkl_tok"] == 3.0
    assert stats["refkl_sum"] == pytest.approx(float(k3.sum()), rel=1e-6)


def test_dapo_reduces_the_reference_kl_as_its_policy_loss() -> None:
    """DAPO's policy loss is a token mean whatever loss_agg_mode says, so its
    reference KL is one too; it used to follow loss_agg_mode."""
    old = torch.cat([torch.zeros(1, 2), _TRAIN_LP], dim=1)
    ref = torch.tensor([[0.0, 0.0, -0.5, -1.0, -0.6, -1.5]])
    row = {**_ON_POLICY_ROW, "old_log_probs": old, "ref_log_probs": ref}
    cfg = {"kl_coeff": 0.01, "kl_penalty": "k3"}

    def dapo_loss(mode):
        loss, _ = object.__new__(MegatronBaseEngine)._row_policy_loss(
            row,
            r=0,
            start=2,
            token_lp=_TRAIN_LP.clone(),
            algo_name="dapo",
            cfg_fn=lambda name, default: cfg.get(name, default),
            bnt=10,
            dp=1,
            loss_agg_mode=mode,
            global_batch_size=2,
            token_ent=None,
            in_loss_is=None,
        )
        return loss

    assert torch.equal(dapo_loss("seq-mean-token-mean"), dapo_loss("token-mean"))


def test_the_reference_kl_defaults_to_the_configs_estimator() -> None:
    """Without ``kl_penalty`` the loss forms the estimator the config defaults
    to; it used to fall back to k3 while the config's default is kl."""
    from atomrl.core.config import AtomRLConfig

    old = torch.cat([torch.zeros(1, 2), _TRAIN_LP], dim=1)
    ref = torch.tensor([[0.0, 0.0, -0.5, -1.0, -0.6, -1.5]])
    base = {**_ON_POLICY_ROW, "old_log_probs": old, "ref_log_probs": ref}
    unset, _ = _grpo_row_loss(base, _TRAIN_LP.clone(), force=False, kl_coeff=0.01)
    configured, _ = _grpo_row_loss(
        base,
        _TRAIN_LP.clone(),
        force=False,
        kl_coeff=0.01,
        kl_penalty=AtomRLConfig().algorithm.kl_penalty,
    )
    assert torch.equal(unset, configured)


def test_reference_weights_swap_in_and_back_bit_for_bit() -> None:
    engine = object.__new__(MegatronBaseEngine)
    engine.engine_config = {}
    engine.module = torch.nn.Linear(4, 3)
    initial = {k: v.clone() for k, v in engine.module.state_dict().items()}
    engine.snapshot_reference_weights()
    with torch.no_grad():
        for p in engine.module.parameters():
            p.add_(torch.randn_like(p))
    trained = {k: v.clone() for k, v in engine.module.state_dict().items()}
    storage = [p.data_ptr() for p in engine.module.parameters()]

    with engine.reference_weights():
        for k, v in engine.module.state_dict().items():
            assert torch.equal(v, initial[k])
    for k, v in engine.module.state_dict().items():
        assert torch.equal(v, trained[k])
    assert [p.data_ptr() for p in engine.module.parameters()] == storage
    with engine.reference_weights():
        for k, v in engine.module.state_dict().items():
            assert torch.equal(v, initial[k])


def test_reference_weights_carry_the_routers_expert_bias() -> None:
    """With moe_router_enable_expert_bias (DeepSeek's noaux_tc) the router's
    bias is a buffer that moves every step and the top-k reads, so the
    reference has to keep the initial one; other buffers stay as they are."""
    engine = object.__new__(MegatronBaseEngine)
    engine.engine_config = {}
    engine.module = torch.nn.Module()
    engine.module.mlp = torch.nn.Module()
    engine.module.mlp.router = torch.nn.Linear(3, 4, bias=False)
    engine.module.mlp.router.register_buffer("expert_bias", torch.zeros(4))
    engine.module.register_buffer("rope_cache", torch.ones(2))
    initial = {k: v.clone() for k, v in engine.module.state_dict().items()}
    engine.snapshot_reference_weights()
    with torch.no_grad():
        engine.module.mlp.router.weight.add_(1.0)
        engine.module.mlp.router.expert_bias.add_(torch.arange(4.0))
        engine.module.rope_cache.mul_(2.0)
    trained = {k: v.clone() for k, v in engine.module.state_dict().items()}

    with engine.reference_weights():
        state = engine.module.state_dict()
        assert torch.equal(state["mlp.router.weight"], initial["mlp.router.weight"])
        assert torch.equal(
            state["mlp.router.expert_bias"], initial["mlp.router.expert_bias"]
        )
        assert torch.equal(state["rope_cache"], trained["rope_cache"])
    for k, v in engine.module.state_dict().items():
        assert torch.equal(v, trained[k])


def test_reference_weights_on_the_host_are_pinned_next_to_a_gpu(monkeypatch) -> None:
    pinned = []

    class _Torch:
        # The engine module's own `torch`, so no other caller of torch.empty counts.
        cuda = SimpleNamespace(is_available=lambda: True)

        def __getattr__(self, name):
            return getattr(torch, name)

        @staticmethod
        def empty(*args, pin_memory=False, **kwargs):
            pinned.append(pin_memory)
            return torch.empty(*args, **kwargs)

    monkeypatch.setattr(megatron_base_engine, "torch", _Torch())
    engine = object.__new__(MegatronBaseEngine)
    engine.engine_config = {"reference_weights_on_cpu": True}
    engine.module = torch.nn.Linear(4, 3)
    engine.snapshot_reference_weights()

    assert pinned == [True, True]


def test_reference_weights_on_the_host_swap_in_and_back_bit_for_bit() -> None:
    engine = object.__new__(MegatronBaseEngine)
    engine.engine_config = {"reference_weights_on_cpu": True}
    engine.module = torch.nn.Linear(4, 3)
    initial = {k: v.clone() for k, v in engine.module.state_dict().items()}
    engine.snapshot_reference_weights()
    held = list(engine._reference_weights.values())
    assert all(t.device.type == "cpu" for t in held)
    assert not {t.data_ptr() for t in held} & {
        p.data_ptr() for p in engine.module.parameters()
    }
    with torch.no_grad():
        for p in engine.module.parameters():
            p.add_(torch.randn_like(p))
    trained = {k: v.clone() for k, v in engine.module.state_dict().items()}

    with engine.reference_weights():
        for k, v in engine.module.state_dict().items():
            assert torch.equal(v, initial[k])
    for k, v in engine.module.state_dict().items():
        assert torch.equal(v, trained[k])


def _engine_with_grad_buffers(release: bool):
    engine = object.__new__(MegatronBaseEngine)
    engine.engine_config = {"release_grads_between_updates": release}
    grad_data = torch.arange(12, dtype=torch.float32)
    buf = SimpleNamespace(grad_data=grad_data)
    engine._ddp = SimpleNamespace(buffers=[buf], expert_parallel_buffers=[])
    main_grad = grad_data[4:10].view(2, 3)  # a parameter's view, as DDP hands it out
    return engine, grad_data, main_grad


def test_grad_buffers_are_released_and_restored_zeroed_under_their_views() -> None:
    engine, grad_data, main_grad = _engine_with_grad_buffers(release=True)
    engine.release_grad_buffers()
    assert grad_data.untyped_storage().nbytes() == 0
    engine.release_grad_buffers()  # idempotent
    engine.restore_grad_buffers()
    assert grad_data.untyped_storage().nbytes() == 12 * 4
    assert torch.equal(grad_data, torch.zeros(12))
    main_grad.add_(1.0)  # the view writes the restored storage
    assert float(grad_data[4:10].sum()) == 6.0
    assert float(grad_data.sum()) == 6.0


def test_grad_buffers_stay_without_the_option() -> None:
    engine, grad_data, _ = _engine_with_grad_buffers(release=False)
    engine.release_grad_buffers()
    engine.restore_grad_buffers()
    assert torch.equal(grad_data, torch.arange(12, dtype=torch.float32))


def _stepping_engine(skip: bool, grad: torch.Tensor):
    engine = object.__new__(MegatronBaseEngine)
    engine.engine_config = {"skip_nonfinite_grad": skip}
    engine._ddp = SimpleNamespace(
        buffers=[SimpleNamespace(grad_data=grad)], expert_parallel_buffers=[]
    )
    steps, sched = [], []
    engine.optimizer = SimpleNamespace(
        step=lambda: steps.append(1) or (True, 0.5, 0), param_groups=[{"lr": 1e-6}]
    )
    engine.lr_scheduler = SimpleNamespace(
        step=lambda increment: sched.append(increment)
    )
    return engine, steps, sched


def test_a_nonfinite_gradient_skips_the_update_and_holds_the_schedule() -> None:
    engine, steps, sched = _stepping_engine(True, torch.tensor([0.1, float("nan")]))
    ok, grad_norm, _ = engine._step_optimizer()
    engine._sched_step()
    assert (ok, steps, sched) == (False, [], [])
    assert torch.isnan(torch.tensor(grad_norm))
    assert engine._skip_metrics() == {"nonfinite_update_skipped": 1.0}

    engine._ddp.buffers[0].grad_data = torch.tensor([0.1, float("inf")])
    assert engine._step_optimizer()[0] is False

    engine._ddp.buffers[0].grad_data = torch.tensor([0.1, 0.2])
    assert engine._step_optimizer() == (True, 0.5, 0)
    engine._sched_step()
    assert (steps, sched) == ([1], [1])
    assert engine._skip_metrics() == {"nonfinite_update_skipped": 0.0}
    assert engine._nonfinite_updates_skipped == 2


def test_the_finite_check_reads_the_buffers_a_chunk_at_a_time(monkeypatch) -> None:
    # A whole-buffer torch.isfinite adds temporaries the size of the buffer
    # right before the optimizer step; the check must hold one chunk's.
    import atomrl.engine.training.megatron_base_engine as base

    monkeypatch.setattr(base, "_FINITE_CHECK_CHUNK", 4)
    masked, isfinite = [], torch.isfinite
    monkeypatch.setattr(
        base.torch, "isfinite", lambda t: masked.append(t.numel()) or isfinite(t)
    )
    grad = torch.zeros(10)
    engine, _, _ = _stepping_engine(True, grad)
    engine._ddp.expert_parallel_buffers = [SimpleNamespace(grad_data=torch.zeros(3))]
    assert engine._grads_finite()
    assert masked == [4, 4, 2, 3]
    for i in (0, 9):  # a non-finite element in the first and in the last chunk
        grad.zero_()
        grad[i] = float("inf") if i else float("nan")
        assert not engine._grads_finite()
    grad.zero_()
    engine._ddp.expert_parallel_buffers[0].grad_data[2] = float("nan")
    assert not engine._grads_finite()


def test_a_skipped_update_is_not_reported_as_a_failed_step(monkeypatch, caplog):
    monkeypatch.setitem(
        sys.modules,
        "megatron.core.distributed",
        SimpleNamespace(finalize_model_grads=lambda ddps: None),
    )
    engine, _, _ = _stepping_engine(True, torch.tensor([float("nan")]))
    with caplog.at_level("WARNING"):
        assert math.isnan(engine._optimizer_step())
    assert "update skipped" in caplog.text
    assert "update_successful=False" not in caplog.text

    caplog.clear()
    engine.optimizer.step = lambda: (False, 0.5, 0)
    engine._ddp.buffers[0].grad_data = torch.tensor([0.5])
    with caplog.at_level("WARNING"):
        engine._optimizer_step()
    assert "update_successful=False" in caplog.text


def _distributed_gradient_guard(rank, init_method):
    from datetime import timedelta

    import torch.distributed as dist

    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=init_method,
        timeout=timedelta(seconds=20),
    )
    try:
        grad = torch.tensor([float("nan") if rank else 0.5])
        engine, steps, sched = _stepping_engine(True, grad)
        assert engine._step_optimizer()[0] is False
        engine._sched_step()
        assert (steps, sched) == ([], [])
        grad.fill_(0.5)
        assert engine._step_optimizer()[0] is True
        engine._sched_step()
        assert (steps, sched) == ([1], [1])
        assert engine._nonfinite_updates_skipped == 1
    finally:
        dist.destroy_process_group()


def test_nonfinite_gradient_holds_all_ranks_and_resumes(tmp_path):
    torch.multiprocessing.spawn(
        _distributed_gradient_guard,
        args=((tmp_path / "grad-sync").as_uri(),),
        nprocs=2,
        join=True,
    )


def test_without_the_option_a_nonfinite_gradient_is_applied() -> None:
    engine, steps, sched = _stepping_engine(False, torch.tensor([float("nan")]))
    assert engine._step_optimizer() == (True, 0.5, 0)
    engine._sched_step()
    assert (steps, sched) == ([1], [1])
    assert engine._skip_metrics() == {}


@pytest.mark.parametrize("last", [True, False])
def test_the_pipeline_update_steps_through_the_guard(monkeypatch, caplog, last):
    grad = torch.zeros(1)
    base, steps, sched = _stepping_engine(True, grad)
    engine = object.__new__(MegatronNativeEngine)
    engine.__dict__.update(vars(base))
    engine._pp_cfg_ready = True
    engine._r3_enabled = False
    engine._is_last_stage = last
    engine._is_moe = False
    engine._cp = 1
    engine.module = torch.nn.Linear(1, 1)
    engine._ddp.zero_grad_buffer = lambda: grad.zero_()
    engine.optimizer.zero_grad = lambda: None
    engine.get_data_parallel_size = lambda: 1
    engine._collect_rows = lambda *args: [(0, 0, 2)]
    engine._build_microbatches = lambda *args: [{}]
    engine._pad_mbs_for_ep = lambda mbs: mbs
    engine._nan_scan = lambda losses: None
    values = iter([float("nan"), 0.25])

    def schedule(**kwargs):
        grad.fill_(next(values))
        return []

    monkeypatch.setitem(
        sys.modules,
        "megatron.core.pipeline_parallel",
        SimpleNamespace(get_forward_backward_func=lambda: schedule),
    )
    batch = SimpleNamespace(
        batch_size=1, meta={}, tensors={"input_ids": torch.ones(1, 2)}
    )
    with caplog.at_level("WARNING"):
        assert engine._pp_update_policy(batch)["nonfinite_update_skipped"] == 1.0
    assert "update_successful=False" not in caplog.text
    assert (steps, sched) == ([], [])
    assert engine._pp_update_policy(batch)["nonfinite_update_skipped"] == 0.0
    assert (steps, sched) == ([1], [1])


def test_reference_forward_needs_a_snapshot() -> None:
    engine = object.__new__(MegatronBaseEngine)
    engine.module = torch.nn.Linear(2, 2)
    with (
        pytest.raises(RuntimeError, match="snapshot_reference_weights"),
        engine.reference_weights(),
    ):
        pass


def test_overlap_param_gather_is_refused_at_the_snapshot() -> None:
    """At setup, not after the first rollout: the reference forward would
    otherwise fail only once a whole rollout had been spent."""
    engine = object.__new__(MegatronBaseEngine)
    engine.engine_config = {}
    engine.module = torch.nn.Linear(2, 2)
    engine._overlap_param_gather = True
    with pytest.raises(NotImplementedError, match="overlap_param_gather"):
        engine.snapshot_reference_weights()


def test_the_in_actor_reference_forward_is_its_own_stage(monkeypatch) -> None:
    """With ``controller.ray.ref_in_actor`` the trainer's reference request runs
    under the reference weights and an annotation backend records it as
    ``rl.stage.ref``; the policy request stays ``rl.stage.old_log_prob``."""
    seen, regions = [], []

    class _Engine:
        in_reference = False

        def engine_compute_log_probs(self, batch):
            seen.append(self.in_reference)
            return DataProto(tensors={"log_probs": torch.zeros(1, 2)})

        @contextmanager
        def reference_weights(self):
            self.in_reference = True
            try:
                yield
            finally:
                self.in_reference = False

    class _Backend:
        def push(self, name):
            regions.append(name)

        def pop(self):
            pass

    class _ActorGroup:
        num_workers = 1

        def __init__(self, actor):
            self.actor = actor

        def dispatch_and_call(self, method, data, **_kwargs):
            return getattr(self.actor, method)(data)

    module = ModuleType("ref_in_actor_annotations")
    module.create_backend = _Backend
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setenv(markers.ANNOTATIONS_ENV, module.__name__)
    actor = object.__new__(AtomActorWorker)
    actor._engine = _Engine()
    trainer = object.__new__(RLTrainer)
    trainer._device = torch.device("cpu")
    role = SimpleNamespace(dispatch_mode="dp_compute_proto", lazy_dispatch_key=None)
    trainer.config = SimpleNamespace(
        policy=SimpleNamespace(
            generation=SimpleNamespace(vllm_cfg=SimpleNamespace(temperature=1.0)),
            max_token_len_per_gpu=4096,
        ),
        controller=SimpleNamespace(ray=SimpleNamespace(actor=role, ref=role)),
    )
    ids = torch.ones(1, 3, dtype=torch.long)
    markers.reset_backend()
    try:
        for reference in (True, False):
            trainer._compute_log_probs_with_worker_group(
                _ActorGroup(actor), ids, role="actor", reference=reference
            )
    finally:
        markers.reset_backend()
    assert seen == [True, False]
    assert regions == [STAGE_REF, STAGE_OLD_LOG_PROB]


def test_force_on_policy_ratio_matches_a_separate_old_log_prob_pass() -> None:
    """Old log-probs from a separate pass over the same weights equal the
    training forward's; taking them detached from that forward instead must not
    change the loss or the gradient."""
    two_pass_lp = _TRAIN_LP.clone().requires_grad_(True)
    old = torch.cat([torch.zeros(1, 2), _TRAIN_LP], dim=1)
    loss_a, stats_a = _grpo_row_loss(
        {**_ON_POLICY_ROW, "old_log_probs": old}, two_pass_lp, force=False
    )
    loss_a.backward()

    reuse_lp = _TRAIN_LP.clone().requires_grad_(True)
    loss_b, stats_b = _grpo_row_loss(_ON_POLICY_ROW, reuse_lp, force=True)
    loss_b.backward()

    assert torch.equal(loss_a.detach(), loss_b.detach())
    assert torch.equal(two_pass_lp.grad, reuse_lp.grad)
    assert stats_b["ppo_kl_sum"] == 0.0
    assert stats_a["tmpe_tok"] == 0.0


def test_force_on_policy_ratio_reports_what_the_skipped_pass_did() -> None:
    """token_mult_prob_error and entropy move into the training forward with the
    controller's definitions."""
    entropy = torch.tensor([[0.5, 1.0, 1.5, 2.0]])
    _, stats = _grpo_row_loss(
        _ON_POLICY_ROW,
        _TRAIN_LP.clone().requires_grad_(True),
        force=True,
        token_ent=entropy,
    )
    old = torch.cat([torch.zeros(1, 2), _TRAIN_LP], dim=1)
    expected = RLTrainer._token_mult_prob_error(
        old,
        _ON_POLICY_ROW["rollout_log_probs"],
        _ON_POLICY_ROW["response_mask"],
    )["rollout_corr/token_mult_prob_error"]

    assert stats["tmpe_tok"] == 3.0
    assert stats["tmpe_sum"] / stats["tmpe_tok"] == pytest.approx(expected, rel=1e-6)
    assert stats["ent_sum"] / stats["ent_tok"] == pytest.approx(1.5)


def test_the_force_path_entropy_is_taken_at_the_sampling_temperature() -> None:
    """The old-log-prob pass reports the entropy of softmax(logits / T); with
    force_on_policy_ratio the training forward reports it instead, from the raw
    logits the packed and per-row paths hold, so it divides by the same T."""
    engine = object.__new__(MegatronBaseEngine)
    engine._logprob_chunk_size = 0
    logits = torch.randn(4, 7)
    targets = torch.randint(0, 7, (4,))
    _, want = engine._logprob_entropy_nograd(logits, targets, True, 2.0)
    assert torch.allclose(engine._row_entropy_nograd(logits, targets, 2.0)[0], want)
    calls = inspect.getsource(MegatronBaseEngine.engine_update_policy).split(
        "self._row_entropy_nograd("
    )[1:]
    assert len(calls) == 2
    assert all("temperature" in call.split("if force_on_policy")[0] for call in calls)


def test_row_policy_loss_still_needs_old_log_probs_without_the_flag() -> None:
    assert _grpo_row_loss(
        _ON_POLICY_ROW, _TRAIN_LP.clone().requires_grad_(True), force=False
    ) == (None, None)


def test_native_pp_grpo_passes_sequence_normalization_under_dp_cp(
    monkeypatch,
) -> None:
    log_probs = torch.zeros(2, 2, requires_grad=True)
    scheduled_losses = []

    def get_forward_backward_func():
        def forward_backward(
            *,
            forward_step_func,
            data_iterator,
            model,
            num_microbatches,
            **_,
        ):
            output, loss_func = forward_step_func(data_iterator, model)
            scaled_loss, metrics = loss_func(output)
            scheduled_loss = scaled_loss * 2 / num_microbatches
            scheduled_losses.append(float(scheduled_loss.detach()))
            scheduled_loss.backward()
            return [metrics]

        return forward_backward

    megatron = ModuleType("megatron")
    megatron_core = ModuleType("megatron.core")
    pipeline_parallel = ModuleType("megatron.core.pipeline_parallel")
    pipeline_parallel.get_forward_backward_func = get_forward_backward_func
    megatron.core = megatron_core
    megatron_core.pipeline_parallel = pipeline_parallel
    monkeypatch.setitem(sys.modules, "megatron", megatron)
    monkeypatch.setitem(sys.modules, "megatron.core", megatron_core)
    monkeypatch.setitem(
        sys.modules, "megatron.core.pipeline_parallel", pipeline_parallel
    )

    class FakeModule:
        @staticmethod
        def train():
            return None

    class FakeDDP:
        @staticmethod
        def zero_grad_buffer():
            return None

    class FakeOptimizer:
        @staticmethod
        def zero_grad():
            return None

        @staticmethod
        def step():
            return True, torch.tensor(1.0), None

    engine = object.__new__(MegatronNativeEngine)
    engine.engine_config = {}

    engine._vocab_size = None  # set by initialize()
    engine._pp = 2
    engine._cp = 2
    engine._ep = 1
    engine._is_moe = False
    engine._is_last_stage = True
    engine._r3_enabled = False
    engine._r3_store = None
    engine.module = FakeModule()
    engine._ddp = FakeDDP()
    engine.optimizer = FakeOptimizer()
    engine._pp_setup_config = lambda: None
    engine.get_data_parallel_size = lambda: 2
    engine._collect_rows = lambda seqs, am: [(0, 0, 3), (1, 0, 3)]
    engine._build_microbatches = lambda seqs, rows: [
        {
            "rows": rows,
            "ids_list": [seqs[0], seqs[1]],
        }
    ]
    engine._pad_mbs_for_ep = lambda mbs: mbs
    engine._pp_forward_model = lambda model, ids: (
        torch.zeros(1, 1, requires_grad=True),
        [0, 1],
    )

    def cp_log_probs(logits, ids, row, **_):
        # Preserve the forward value while emulating CP all-reduce's backward SUM.
        return log_probs[row] * engine._cp, None

    engine._cp_row_logprob_entropy = cp_log_probs
    engine._sched_step = lambda: 1.0e-6
    engine._cur_lr = lambda: 1.0e-6
    batch = DataProto(
        tensors={
            "input_ids": torch.ones(2, 3, dtype=torch.long),
            "attention_mask": torch.ones(2, 3, dtype=torch.long),
            "old_log_probs": torch.zeros(2, 2),
            "advantages": torch.ones(2),
            "response_mask": torch.tensor([[0, 1, 1], [0, 1, 1]]),
        },
        meta={
            "algorithm": "grpo",
            "dp_size": 2,
            "algo_config": {
                "loss_agg_mode": "seq-mean-token-mean",
                "clip_ratio_high": 0.28,
                "grpo": {"clip_ratio": 0.2},
            },
        },
    )

    engine._pp_update_policy(batch)

    # Fallback global B is local_B * DP = 4. Two local sequence means each
    # contribute -1 * DP/global_B = -0.5; PP scheduling preserves their sum.
    assert scheduled_losses == pytest.approx([-1.0])
    torch.testing.assert_close(log_probs.grad, torch.full_like(log_probs, -0.5))


def _native_pp_update(monkeypatch, per_schedule):
    """One `_pp_update_policy` of three one-row microbatches through a schedule that runs
    each microbatch and scales its loss by 1/num_microbatches, as Megatron's does; returns
    the log-prob gradient and, per schedule, (microbatches, finalize hook it saw)."""
    log_probs = torch.tensor([[0.1, -0.2], [0.3, 0.0], [-0.4, 0.2]], requires_grad=True)
    calls = []
    engine = object.__new__(MegatronNativeEngine)

    def forward_backward(
        *, forward_step_func, data_iterator, model, num_microbatches, **_
    ):
        calls.append((num_microbatches, engine._tfcfg.finalize_model_grads_func))
        out = []
        for _ in range(num_microbatches):
            output, loss_func = forward_step_func(data_iterator, model)
            scaled, metrics = loss_func(output)
            (scaled / num_microbatches).backward()
            out.append(metrics)
        return out

    pipeline_parallel = ModuleType("megatron.core.pipeline_parallel")
    pipeline_parallel.get_forward_backward_func = lambda: forward_backward
    megatron, megatron_core = ModuleType("megatron"), ModuleType("megatron.core")
    megatron.core, megatron_core.pipeline_parallel = megatron_core, pipeline_parallel
    monkeypatch.setitem(sys.modules, "megatron", megatron)
    monkeypatch.setitem(sys.modules, "megatron.core", megatron_core)
    monkeypatch.setitem(
        sys.modules, "megatron.core.pipeline_parallel", pipeline_parallel
    )

    def finalize(*_):
        return None

    engine.engine_config = {"microbatches_per_schedule": per_schedule}
    engine._tfcfg = SimpleNamespace(finalize_model_grads_func=finalize)
    engine._pp, engine._cp, engine._ep = 2, 1, 1
    engine._is_moe, engine._is_last_stage = False, True
    engine._r3_enabled, engine._r3_store = False, None
    engine.module = SimpleNamespace(train=lambda: None)
    engine._ddp = SimpleNamespace(zero_grad_buffer=lambda: None)
    engine.optimizer = SimpleNamespace(
        zero_grad=lambda: None, step=lambda: (True, torch.tensor(1.0), None)
    )
    engine._pp_setup_config = lambda: None
    engine.get_data_parallel_size = lambda: 1
    engine._collect_rows = lambda seqs, am: [(i, 0, 3) for i in range(3)]
    engine._build_microbatches = lambda seqs, rows: [
        {"rows": [r], "ids_list": [seqs[r[0]]]} for r in rows
    ]
    engine._pad_mbs_for_ep = lambda mbs: mbs
    engine._pp_forward_model = lambda model, mb: (
        torch.zeros(1, 1, requires_grad=True),
        [mb["rows"][0][0]],
    )
    engine._cp_row_logprob_entropy = lambda logits, ids, row, **_: (
        log_probs[row],
        None,
    )
    engine._sched_step = engine._cur_lr = lambda: 1.0e-6
    batch = DataProto(
        tensors={
            "input_ids": torch.ones(3, 3, dtype=torch.long),
            "attention_mask": torch.ones(3, 3, dtype=torch.long),
            "old_log_probs": torch.zeros(3, 2),
            "advantages": torch.tensor([1.0, -0.5, 2.0]),
            "response_mask": torch.tensor([[0, 1, 1]] * 3),
        },
        meta={
            "algorithm": "grpo",
            "dp_size": 1,
            "algo_config": {"loss_agg_mode": "token-mean", "grpo": {"clip_ratio": 0.2}},
        },
    )

    engine._pp_update_policy(batch)

    assert engine._tfcfg.finalize_model_grads_func is finalize
    return log_probs.grad, calls, finalize


def test_native_pp_update_can_run_one_microbatch_per_schedule(monkeypatch) -> None:
    """What keeps the first stage to one microbatch's activations: one schedule per
    microbatch, the gradients finalized once, by the last, and summing to the same."""
    whole, whole_calls, finalize = _native_pp_update(monkeypatch, None)
    split, split_calls, finalize = _native_pp_update(monkeypatch, 1)

    assert [n for n, _ in whole_calls] == [3]
    assert [n for n, _ in split_calls] == [1, 1, 1]
    assert [f is finalize for _, f in split_calls] == [False, False, True]
    torch.testing.assert_close(split, whole)


def test_actor_optimizer_config_propagates_optimizer_type() -> None:
    actor = AtomActorWorker(rank=0, world_size=1, config={})

    config = actor._build_optimizer_config(
        {"optimizer_type": "sgd", "sgd_momentum": 0.0, "lr_warmup_init": 3e-8}
    )

    assert config["optimizer_type"] == "sgd"
    assert config["sgd_momentum"] == 0.0
    assert config["lr_warmup_init"] == 3e-8

    # The same dict is what the FSDP2 engine builds its OptimizerConfig from, so
    # every key in it has to be a field on that dataclass.
    assert OptimizerConfig(**config).optimizer_type == "sgd"


def test_rdma_weight_sync_releases_cuda_cache_before_gather(monkeypatch) -> None:
    events = []

    class FakeEngine:
        @staticmethod
        def get_per_tensor_param():
            assert events == ["synchronize", "empty_cache"]
            return iter(()), None

    actor = AtomActorWorker(rank=1, world_size=2, config={})
    actor._engine = FakeEngine()
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: events.append("synchronize"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty_cache"))

    result = actor.send_weights_rdma(version=1, bucket_size_mb=1)

    assert result == {"writer": False}


def test_safetensors_export_can_select_diagnostic_weights(
    monkeypatch, tmp_path
) -> None:
    class FakeEngine:
        @staticmethod
        def get_per_tensor_param():
            return (
                iter(
                    [
                        ("embed.weight", torch.ones(2, 3)),
                        ("layers.0.ffn.gate.weight", torch.full((2, 3), 2.0)),
                        ("layers.0.ffn.experts.0.w1.weight", torch.full((2, 3), 3.0)),
                    ]
                ),
                None,
            )

    actor = AtomActorWorker(rank=0, world_size=1, config={})
    actor._engine = FakeEngine()
    monkeypatch.setattr(actor, "_ensure_weight_http_server", lambda _path: "")

    result = actor.export_state_dict_safetensors(
        str(tmp_path),
        include_names=["embed.weight", "layers.0.ffn.gate.weight"],
    )

    import json

    index = json.loads((tmp_path / "model.safetensors.index.json").read_text())
    assert set(index["weight_map"]) == {
        "embed.weight",
        "layers.0.ffn.gate.weight",
    }
    assert result["num_params"] == 2


def test_token_log_prob_train_matches_reference_value_and_gradient() -> None:
    torch.manual_seed(7)
    target = torch.tensor([0, 3, 1, 4, 2], dtype=torch.long)
    weight = torch.randn(target.numel())

    fused_logits = torch.randn(target.numel(), 7, requires_grad=True)
    reference_logits = fused_logits.detach().clone().requires_grad_(True)

    engine = object.__new__(MegatronBaseEngine)

    engine._vocab_size = None  # set by initialize()
    engine._logprob_chunk_size = 2
    fused, _ = engine._token_logprob_train(fused_logits, target)
    reference = (
        torch.log_softmax(reference_logits, dim=-1)
        .gather(-1, target.unsqueeze(-1))
        .squeeze(-1)
    )

    torch.testing.assert_close(fused, reference)

    (fused * weight).sum().backward()
    (reference * weight).sum().backward()
    torch.testing.assert_close(fused_logits.grad, reference_logits.grad)


def test_pipeline_tokens_are_padded_to_tensor_parallel_alignment() -> None:
    token_ids = torch.tensor([11, 12, 13, 14, 15, 16])

    assert hasattr(megatron_engine, "_pad_token_ids_for_sequence_parallel")
    padded = megatron_engine._pad_token_ids_for_sequence_parallel(
        token_ids, tensor_parallel_size=4
    )

    assert padded.tolist() == [11, 12, 13, 14, 15, 16, 0, 0]
    assert padded.numel() % 4 == 0


def test_pipeline_tokens_are_padded_to_fixed_schedule_length() -> None:
    token_ids = torch.tensor([11, 12, 13, 14])

    assert hasattr(megatron_engine, "_pad_token_ids_to_pipeline_length")
    padded = megatron_engine._pad_token_ids_to_pipeline_length(
        token_ids, pipeline_sequence_length=8
    )

    assert padded.tolist() == [11, 12, 13, 14, 0, 0, 0, 0]


def test_fixed_pipeline_shapes_restore_dynamic_shape_config_on_error() -> None:
    config = SimpleNamespace(variable_seq_lengths=True)

    with (
        pytest.raises(RuntimeError, match="schedule failed"),
        megatron_engine._fixed_pipeline_shapes(config),
    ):
        assert config.variable_seq_lengths is False
        raise RuntimeError("schedule failed")

    assert config.variable_seq_lengths is True


def test_dsv4_pipeline_shape_adjuster_preserves_hyper_connection_streams() -> None:
    config = SimpleNamespace(dsv4_mode=True, dsv4_hc_mult=4)

    adjust = megatron_engine._pipeline_shape_adjuster(config)
    recv_shapes, send_shapes = adjust(
        [(1152, 1, 4096)],
        [(1152, 1, 4096)],
    )

    assert recv_shapes == [(1152, 1, 4, 4096)]
    assert send_shapes == [(1152, 1, 4, 4096)]


def test_pp_logprob_and_update_wire_dsv4_shape_adjuster() -> None:
    for method in (
        megatron_engine.MegatronEngine._engine_compute_log_probs_pp,
        megatron_engine.MegatronEngine._engine_update_policy_pp,
    ):
        source = inspect.getsource(method)
        assert "adjust_tensor_shapes_fn=_pipeline_shape_adjuster(config)" in source


def test_pipeline_logits_discard_sequence_parallel_padding() -> None:
    logits = torch.arange(8 * 3).reshape(8, 1, 3)

    assert hasattr(megatron_engine, "_flatten_pipeline_logits")
    flattened = megatron_engine._flatten_pipeline_logits(logits, unpadded_length=6)

    assert flattened.shape == (6, 3)
    torch.testing.assert_close(flattened, logits[:6, 0])


def test_grpo_rowwise_packed_and_pipeline_scaling_match() -> None:
    advantages = torch.tensor([[1.0, 3.0, 100.0], [2.0, 4.0, 6.0]])
    mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])

    packed_logp = torch.zeros(2, 3, requires_grad=True)
    packed_loss = asymmetric_clip_loss(
        packed_logp,
        torch.zeros_like(packed_logp),
        advantages,
        0.2,
        0.28,
        mask=mask,
        loss_agg_mode="seq-mean-token-mean",
        global_batch_size=2,
    )
    packed_loss.backward()

    rowwise_logp = torch.zeros(2, 3, requires_grad=True)
    row_losses = [
        asymmetric_clip_loss(
            rowwise_logp[row : row + 1],
            torch.zeros_like(rowwise_logp[row : row + 1]),
            advantages[row : row + 1],
            0.2,
            0.28,
            mask=mask[row : row + 1],
            loss_agg_mode="seq-mean-token-mean",
            global_batch_size=2,
        )
        for row in range(2)
    ]
    rowwise_loss = sum(row_losses)
    rowwise_loss.backward()

    pipeline_logp = torch.zeros(2, 3, requires_grad=True)
    pipeline_rows = [
        asymmetric_clip_loss(
            pipeline_logp[row : row + 1],
            torch.zeros_like(pipeline_logp[row : row + 1]),
            advantages[row : row + 1],
            0.2,
            0.28,
            mask=mask[row : row + 1],
            loss_agg_mode="seq-mean-token-mean",
            global_batch_size=2,
        )
        for row in range(2)
    ]
    # Megatron divides each returned microbatch loss by num_microbatches.
    pipeline_loss = (
        sum(megatron_engine._pipeline_schedule_loss(loss, 2) for loss in pipeline_rows)
        / 2
    )
    pipeline_loss.backward()

    torch.testing.assert_close(rowwise_loss, packed_loss)
    torch.testing.assert_close(pipeline_loss, packed_loss)
    torch.testing.assert_close(rowwise_logp.grad, packed_logp.grad)
    torch.testing.assert_close(pipeline_logp.grad, packed_logp.grad)


def test_dsv4_indexer_tuning_preserves_aiter_default(monkeypatch) -> None:
    monkeypatch.delenv("V4_INDEXER_BLOCK_N", raising=False)
    monkeypatch.delenv("V4_INDEXER_NUM_STAGES", raising=False)
    monkeypatch.delenv("V4_INDEXER_IMPL", raising=False)

    assert hasattr(megatron_lumen_dsv4_engine, "_configure_dsv4_indexer_environment")
    megatron_lumen_dsv4_engine._configure_dsv4_indexer_environment(
        {"v4_indexer_block_n": 64, "v4_indexer_num_stages": 1}
    )

    assert os.environ["V4_INDEXER_BLOCK_N"] == "64"
    assert os.environ["V4_INDEXER_NUM_STAGES"] == "1"
    assert "V4_INDEXER_IMPL" not in os.environ


def test_dsv4_sequence_alignment_includes_compressor_ratios() -> None:
    assert hasattr(megatron_lumen_dsv4_engine, "_dsv4_sequence_alignment")
    assert (
        megatron_lumen_dsv4_engine._dsv4_sequence_alignment(
            tensor_parallel_size=4, compress_ratios=[0, 4, 128]
        )
        == 128
    )


def test_shared_packing_helpers() -> None:
    engine = MegatronBaseEngine({}, {}, {}, "")

    bins = engine._build_bins([7, 5, 4, 2], budget=9)
    assert sorted(index for group in bins for index in group) == [0, 1, 2, 3]
    assert all(sum([7, 5, 4, 2][index] for index in group) <= 9 for group in bins)

    start, length = engine._real_block(torch.tensor([0, 0, 1, 1, 1, 0]))
    assert (start, length) == (2, 3)
    assert engine._real_block(torch.zeros(4, dtype=torch.long)) == (0, 0)


def test_moe_dispatcher_kwargs_alltoall_default() -> None:
    assert moe_dispatcher_kwargs({}, tp=1, cp=1, sp=False) == {
        "moe_token_dispatcher_type": "alltoall",
    }


def test_moe_dispatcher_kwargs_mori_auto_derives_heap() -> None:
    kwargs = moe_dispatcher_kwargs(
        {
            "moe_token_dispatcher_type": "flex",
            "moe_flex_dispatcher_backend": "mori",
        },
        tp=1,
        cp=1,
        sp=False,
        max_tokens_per_gpu=2048,
    )
    assert kwargs["moe_token_dispatcher_type"] == "flex"
    assert kwargs["moe_flex_dispatcher_backend"] == "mori"
    assert kwargs["moe_mori_max_tokens_per_rank"] == 2048


def test_moe_dispatcher_kwargs_mori_scales_for_cp_and_sp() -> None:
    kwargs = moe_dispatcher_kwargs(
        {
            "moe_token_dispatcher_type": "flex",
            "moe_flex_dispatcher_backend": "mori",
        },
        tp=2,
        cp=2,
        sp=True,
        max_tokens_per_gpu=2048,
    )
    # ceil(2048/2)=1024 for CP, then ceil(1024/2)=512 for SP.
    assert kwargs["moe_mori_max_tokens_per_rank"] == 512


def test_moe_dispatcher_kwargs_mori_explicit_heap_and_kernel() -> None:
    kwargs = moe_dispatcher_kwargs(
        {
            "moe_token_dispatcher_type": "flex",
            "moe_flex_dispatcher_backend": "mori",
            "moe_mori_max_tokens_per_rank": 4096,
            "moe_mori_kernel_type": "intranode",
        },
        tp=2,
        cp=2,
        sp=True,
        max_tokens_per_gpu=2048,
    )
    assert kwargs["moe_mori_max_tokens_per_rank"] == 4096
    assert kwargs["moe_mori_kernel_type"] == "intranode"


def test_dense_optimizer_checks_expert_grads_and_restores_both_buffers(monkeypatch):
    from atomrl.workers.actor_worker import AtomActorWorker

    actor = object.__new__(AtomActorWorker)
    actor.config = {}
    options = {"skip_nonfinite_grad": True, "release_grads_between_updates": True}
    dense, expert = torch.ones(3), torch.ones(2)
    engine, steps, sched = _stepping_engine(False, dense)
    engine.engine_config = actor._build_engine_config(
        "megatron_native", {"megatron_cfg": options}, {}
    )
    engine._ddp.expert_parallel_buffers = [SimpleNamespace(grad_data=expert)]
    engine._nan_scan = lambda _: None
    reduced = []

    def finalize(ddps):
        assert ddps == [engine._ddp]
        if not reduced:
            expert[0] = float("inf")
        reduced.append(True)

    monkeypatch.setitem(
        sys.modules,
        "megatron.core.distributed",
        SimpleNamespace(finalize_model_grads=finalize),
    )
    assert torch.isnan(torch.tensor(engine._optimizer_step()))
    engine._sched_step()
    assert not steps and not sched
    engine.release_grad_buffers()
    assert all(t.untyped_storage().nbytes() == 0 for t in (dense, expert))
    engine.restore_grad_buffers()
    for t in (dense, expert):
        assert t.untyped_storage().nbytes() == t.numel() * t.element_size()
        assert not t.any()
    assert engine._optimizer_step() == 0.5
    engine._sched_step()
    assert (len(reduced), steps, sched) == (2, [1], [1])


def test_drop_rope_tables_empties_megatrons_rope_cache(monkeypatch):
    rope_mod = pytest.importorskip(
        "megatron.core.models.common.embeddings.rotary_pos_embedding"
    )
    from atomrl.engine.training.megatron_base_engine import drop_rope_tables

    rope = rope_mod.RotaryEmbedding(
        kv_channels=8, rotary_percent=1.0, use_cpu_initialization=True
    )
    # The real table moves to the GPU on first use; the cache is what is tested.
    monkeypatch.setattr(rope, "get_emb", lambda n, offset=0: torch.zeros(n, 1, 1, 8))
    for n in (4, 8):
        rope(n)
    info = rope_mod.RotaryEmbedding.forward.cache_info
    assert info().currsize >= 2
    drop_rope_tables()
    assert info().currsize == 0


def test_drop_rope_tables_empties_yarn_rope_cache(monkeypatch):
    # MLA models (DeepSeek-V3, Kimi-K2) build YarnRotaryEmbedding, whose
    # forward carries its own LRU cache, separate from the base class's.
    yarn_mod = pytest.importorskip(
        "megatron.core.models.common.embeddings.yarn_rotary_pos_embedding"
    )
    from atomrl.engine.training.megatron_base_engine import drop_rope_tables

    # The real table is built on the GPU (also in __init__); the cache is
    # what is tested.
    monkeypatch.setattr(
        yarn_mod.YarnRotaryEmbedding,
        "get_emb",
        lambda self, n, offset=0: (torch.zeros(n, 1, 1, 8), 1.0),
    )
    rope = yarn_mod.YarnRotaryEmbedding(
        kv_channels=8,
        rotary_percent=1.0,
        use_cpu_initialization=True,
        scaling_factor=4.0,
        original_max_position_embeddings=16,
    )
    for n in (4, 8):
        rope(n)
    info = yarn_mod.YarnRotaryEmbedding.forward.cache_info
    assert info().currsize >= 2
    drop_rope_tables()
    assert info().currsize == 0


def _engine():
    return object.__new__(MegatronBaseEngine)


def test_a_row_without_advantage_adds_exactly_zero_to_the_gradient() -> None:
    """What lets algorithm.skip_zero_advantage leave such a row out of the update: with no KL or
    entropy term its loss has no gradient, the dual clip included."""
    current, tensors = _policy_case(4)
    tensors["advantages"] = torch.zeros(1, 6)
    old = current + 0.3 * torch.randn(1, 6, generator=torch.Generator().manual_seed(5))
    token_lp = current.clone().requires_grad_()
    loss, _ = _dapo_row_loss({**tensors, "old_log_probs": old}, token_lp, False)
    loss.backward()

    assert torch.equal(token_lp.grad, torch.zeros(1, 6))


def test_a_row_trains_only_with_a_loss_token_of_nonzero_advantage() -> None:
    mask = torch.tensor([[0, 1, 1, 1, 1, 1]])
    cases = [
        (
            {"advantages": torch.tensor([[2.0, 0, 0, 0, 0, 0]]), "response_mask": mask},
            False,
        ),
        (
            {
                "advantages": torch.tensor([[0, 0, 0, 0, -0.5, 0]]),
                "response_mask": mask,
            },
            True,
        ),
        (
            {
                "advantages": torch.tensor([[0, 1.0, 1.0, 1.0, 1.0, 1.0]]),
                "response_mask": torch.zeros(1, 6),
            },
            False,
        ),
        ({"advantages": torch.zeros(1), "response_mask": mask}, False),
        ({"advantages": torch.tensor([0.25]), "response_mask": mask}, True),
        ({"response_mask": mask}, False),
    ]
    for tensors, trains in cases:
        assert _engine()._row_trains(tensors, 0, 0, 7) is trains, tensors


def test_a_skipped_row_counts_in_pg_clipfrac_and_the_train_rollout_gap_as_a_trained_one() -> (
    None
):
    """A row without advantage left out of the update keeps the statistics the update would have
    given it: pi_old is the policy being updated, so its log-probs stand in for the forward.
    """
    current, tensors = _policy_case(7)
    tensors = {**tensors, "advantages": torch.zeros(1, 6), "old_log_probs": current}
    _, trained = _dapo_row_loss(tensors, current.clone().requires_grad_(), False)
    skipped = _engine()._skipped_row_stats(tensors, 0, 0, 7)

    assert skipped["n"] == 1 and skipped["loss"] == 0.0
    for key in ("ppo_kl_sum", "ppo_kl_tok", "clip_sum", "rc_kl_sum", "rc_kl_tok"):
        assert skipped[key] == pytest.approx(trained[key], abs=1e-6), key
    assert {k for k in skipped if k.startswith("mismatch_")} == {
        k for k in trained if k.startswith("mismatch_")
    }
    for key in (k for k in trained if k.startswith("mismatch_")):
        assert skipped[key] == pytest.approx(trained[key], abs=1e-6), key


def test_without_pi_old_a_skipped_row_counts_its_tokens_but_no_gap() -> None:
    _, tensors = _policy_case(8)
    tensors["advantages"] = torch.zeros(1, 6)
    stats = _engine()._skipped_row_stats(tensors, 0, 0, 7)
    assert (
        stats["ppo_kl_tok"] == 5.0
        and stats["rc_kl_tok"] == 0.0
        and stats["clip_sum"] == 0.0
    )


def test_skipping_rows_without_advantage_is_refused_off_the_native_engine() -> None:
    from atomrl.trainer.rl_trainer import RLTrainer

    trainer = object.__new__(RLTrainer)
    trainer.config = SimpleNamespace(policy=SimpleNamespace(training_backend="fsdp"))
    with pytest.raises(ValueError, match="megatron_native"):
        trainer._check_skip_zero_advantage()
    trainer.config.policy.training_backend = "megatron_native"
    trainer._check_skip_zero_advantage()


def _zero_advantage_batch(algorithm, loss_agg_mode, skip):
    """Six rows, one left-padded, three without advantage; the whole batch's normalizers in meta."""
    g = torch.Generator().manual_seed(9)
    rows, width = 6, 9
    ids = torch.randint(1, 50, (rows, width), generator=g)
    attention = torch.ones(rows, width, dtype=torch.long)
    attention[0, :2] = 0
    response = torch.zeros(rows, width - 1)
    response[:, 3:] = 1.0
    advantages = torch.tensor([1.0, 0.0, -0.5, 0.0, 0.0, 0.7], dtype=torch.float64)
    old = torch.randn(rows, width - 1, generator=g, dtype=torch.float64) - 2.0
    meta = {
        "algorithm": algorithm,
        "batch_num_tokens": int(response.sum()),
        "dp_size": 1,
        "global_batch_size": rows,
        "algo_config": {
            "skip_zero_advantage": skip,
            algorithm: {"loss_agg_mode": loss_agg_mode, "clip_ratio_c": 10.0},
        },
    }
    tensors = {
        "input_ids": ids,
        "attention_mask": attention,
        "response_mask": response,
        "advantages": advantages,
        "old_log_probs": old,
    }
    return DataProto(tensors=tensors, meta=meta)


def _update_loss_and_grads(batch):
    """The update's loss and each row's gradient through `_update_plan` and `_bin_policy_loss`, two
    rows a microbatch, each microbatch's loss divided by their count as Megatron's schedule does.
    """
    engine = object.__new__(MegatronNativeEngine)
    engine._cp, engine._r3_enabled = 1, False
    plan = engine._update_plan(batch)
    seqs, mask = batch.tensors["input_ids"], batch.tensors["attention_mask"]
    token_lp = {}
    for row in engine._collect_rows(seqs, mask):
        g = torch.Generator().manual_seed(100 + row[0])
        token_lp[row] = (
            torch.randn(1, row[2] - 1, generator=g, dtype=torch.float64) - 2.0
        ).requires_grad_()
    bins = [plan.rows[i : i + 2] for i in range(0, len(plan.rows), 2)]
    total = 0.0
    for rows in bins:
        loss, _ = engine._bin_policy_loss(
            plan, rows, [token_lp[r] for r in rows], len(bins)
        )
        if loss is not None:
            total = total + loss / len(bins)
    leaves = list(token_lp.values())
    grads = torch.autograd.grad(total, leaves, allow_unused=True)
    return plan, total, dict(zip(token_lp, grads))


@pytest.mark.parametrize(
    ("algorithm", "loss_agg_mode"),
    [("dapo", "token-mean"), ("grpo", "seq-mean-token-mean")],
)
def test_leaving_out_rows_without_advantage_keeps_the_loss_and_gradient(
    algorithm, loss_agg_mode
) -> None:
    """The rows without advantage leave the update, the normalizers stay the whole batch's (token
    count for token-mean, row count for seq-mean-token-mean), so the loss agrees to rounding (1e-12
    relative, float64; the microbatches differ) and every trained row's gradient bit for bit. An
    update that normalized by the rows it trains would scale both up and fail here."""
    full_plan, full, full_grads = _update_loss_and_grads(
        _zero_advantage_batch(algorithm, loss_agg_mode, skip=False)
    )
    plan, loss, grads = _update_loss_and_grads(
        _zero_advantage_batch(algorithm, loss_agg_mode, skip=True)
    )

    assert [r[0] for r in plan.skipped] == [1, 3, 4] and not full_plan.skipped
    assert (plan.bnt, plan.global_batch_size) == (
        full_plan.bnt,
        full_plan.global_batch_size,
    )
    torch.testing.assert_close(loss, full, rtol=1e-12, atol=0)
    for row, grad in full_grads.items():
        if row in plan.skipped:
            assert grads[row] is None and torch.equal(grad, torch.zeros_like(grad))
        else:
            assert torch.equal(grads[row], grad), row


def test_skipping_rows_without_advantage_is_refused_where_the_router_counts_every_token() -> (
    None
):
    class TopKRouter(torch.nn.Module):
        def __init__(self, **config):
            super().__init__()
            base = {
                "moe_router_enable_expert_bias": True,
                "moe_router_bias_update_rate": 0.0,
                "moe_aux_loss_coeff": 0.0,
                "moe_z_loss_coeff": None,
            }
            self.config = SimpleNamespace(**{**base, **config})

    engine = object.__new__(MegatronNativeEngine)
    engine._r3_enabled = False
    batch = _zero_advantage_batch("dapo", "token-mean", skip=True)
    for config, refused in (
        ({}, None),
        ({"moe_router_bias_update_rate": 1e-3}, "expert-bias update"),
        ({"moe_aux_loss_coeff": [0.0, 1e-4]}, "auxiliary loss"),
        ({"moe_z_loss_coeff": 1e-3}, "z-loss"),
    ):
        engine.module = torch.nn.Sequential(TopKRouter(**config))
        if refused is None:
            assert [r[0] for r in engine._update_plan(batch).skipped] == [1, 3, 4]
        else:
            with pytest.raises(ValueError, match=refused):
                engine._update_plan(batch)


def test_skipping_rows_without_advantage_is_allowed_under_routing_replay() -> None:
    """moe.r3 takes each row's routes by its batch row index, so it leaves the same rows out."""
    engine = object.__new__(MegatronNativeEngine)
    engine._cp, engine._r3_enabled = 1, True
    plan = engine._update_plan(_zero_advantage_batch("dapo", "token-mean", skip=True))
    assert [r[0] for r in plan.skipped] == [1, 3, 4]
    assert [r[0] for r in plan.rows] == [0, 2, 5]


class _ReplayedRouter(torch.nn.Module):
    def __init__(self, layer_number, router_replay):
        super().__init__()
        self.layer_number = layer_number
        self.router_replay = router_replay.RouterReplay()


class _ReplayedMoE(torch.nn.Module):
    """Token by token: an embedding as wide as the vocabulary, then on each layer a mix of the
    experts the token's router replays (elementwise scales, weighted by the router's scores of
    them). With no matmul a token's logits do not depend on what else its microbatch packs.
    """

    num_experts, topk, layers = 8, 2, 2

    def __init__(self, router_replay, vocab=50):
        super().__init__()
        g = torch.Generator().manual_seed(3)
        self.embed = torch.randn(vocab, vocab, generator=g, dtype=torch.float64)
        self.scales = torch.randn(
            self.layers, self.num_experts, vocab, generator=g, dtype=torch.float64
        )
        self.routers = torch.nn.ModuleList(
            _ReplayedRouter(layer + 1, router_replay) for layer in range(self.layers)
        )

    def forward(self, input_ids, routes=None, **_):
        h = self.embed[input_ids[0]]
        for layer, router in enumerate(self.routers):
            if routes is None:
                scores, experts = router.router_replay.get_replay_topk(
                    h[:, : self.num_experts], self.topk
                )
            else:
                experts = routes[0, :, layer]
                scores = h[:, : self.num_experts].gather(1, experts)
            weights = scores.softmax(-1).unsqueeze(-1)
            h = h + (weights * self.scales[layer][experts]).sum(1) * h
        return h.unsqueeze(0)


@pytest.mark.parametrize(
    ("dynamic_batch", "caps"),
    [
        (False, None),
        (True, None),
        (  # DSv4.1's: routes passed to the forward, bins padded to their longest row
            True,
            ModelCaps(
                packed_stream_is_single_sequence=True,
                replays_routes_in_forward=True,
                pads_packed_sequences=True,
            ),
        ),
    ],
)
def test_under_routing_replay_a_kept_row_has_the_same_log_probs_bit_for_bit(
    monkeypatch, dynamic_batch, caps
) -> None:
    """Leaving the rows without advantage out under moe.r3 changes which rows each microbatch
    packs, and where; a kept row still replays its own routes, so its log-probs through
    `_pp_forward_model` are bit for bit the whole batch's. Routes taken by a row's place in the
    microbatches would replay another row's and fail here, as replaying shifted routes does.
    """
    router_replay = pytest.importorskip("megatron.core.transformer.moe.router_replay")
    pytest.importorskip("megatron.core.packed_seq_params")
    from atomrl.engine.training.megatron_r3_replay import (
        clear_replay,
        clear_stale_instances,
        routes_from_batch,
    )
    from megatron.core import parallel_state

    monkeypatch.setattr(parallel_state, "get_context_parallel_rank", lambda: 0)
    monkeypatch.setattr(parallel_state, "get_tensor_model_parallel_rank", lambda: 0)
    to = torch.Tensor.to
    # `_build_microbatches` moves each row's ids to "cuda".
    monkeypatch.setattr(
        torch.Tensor,
        "to",
        lambda self, *a, **k: self if a == ("cuda",) and not k else to(self, *a, **k),
    )
    clear_stale_instances()
    model = _ReplayedMoE(router_replay)

    def log_probs(skip, shift=0):
        batch = _zero_advantage_batch("dapo", "token-mean", skip=skip)
        rows, width = batch.tensors["input_ids"].shape
        g = torch.Generator().manual_seed(11)
        picks = [
            torch.randperm(model.num_experts, generator=g)[: model.topk]
            for _ in range(rows * (width - 1) * model.layers)
        ]
        routes = torch.stack(picks).view(rows, width - 1, model.layers, model.topk)
        batch.tensors["rollout_routed_experts"] = routes.roll(shift, dims=0)
        engine = object.__new__(MegatronNativeEngine)
        engine._cp = engine._tp = 1
        engine._sp = False
        engine._spec = caps and SimpleNamespace(
            caps=caps, sequence_alignment=None, output_head=None
        )
        engine._tfcfg = SimpleNamespace(fp8=None)
        engine._dynamic_batch, engine._max_tokens_per_gpu = dynamic_batch, 20
        engine._logprob_chunk_size = 0
        engine._vocab_size = None  # set by initialize()
        engine._r3_enabled, engine._r3_append, engine._r3_layer_indices = (
            True,
            True,
            None,
        )
        engine._num_experts, engine.module = model.num_experts, model
        plan = engine._update_plan(batch)
        engine._r3_batch_routes = routes_from_batch(batch)
        clear_replay()
        mbs = engine._build_microbatches(plan.seqs, plan.rows)
        out = {}
        for mb in mbs:
            output, layouts = engine._pp_forward_model(model, mb)
            logits = engine._packed_logits(output, plan.temperature)
            for k, row in enumerate(mb["rows"]):
                out[row[0]] = engine._cp_row_logprob_entropy(
                    logits,
                    mb["ids_list"][k],
                    layouts[k],
                    training=True,
                    want_entropy=False,
                )[0]
        clear_replay()
        return plan, [[r[0] for r in mb["rows"]] for mb in mbs], out

    try:
        full_plan, full_bins, full = log_probs(skip=False)
        plan, bins, kept = log_probs(skip=True)
        _, _, shifted = log_probs(skip=False, shift=1)
    finally:
        clear_stale_instances()

    assert not full_plan.skipped and [r[0] for r in plan.skipped] == [1, 3, 4]
    assert sorted(kept) == [0, 2, 5] and bins != full_bins
    for row, lp in kept.items():
        assert torch.equal(lp, full[row]), row
        assert not torch.equal(shifted[row], full[row]), row


def test_a_row_that_trains_without_pi_old_is_refused() -> None:
    """The rows the log-prob pass leaves out must be ones without advantage; a row with advantage
    there would train against a pi_old that was never computed."""
    current, tensors = _policy_case(10)
    tensors = {
        **tensors,
        "old_log_probs": current,
        "old_log_probs_rows": torch.tensor([False]),
    }
    with pytest.raises(RuntimeError, match="left it out of the log-prob pass"):
        _dapo_row_loss(tensors, current.clone().requires_grad_(), False)


def test_a_row_without_pi_old_counts_its_tokens_but_not_a_train_rollout_gap() -> None:
    _, tensors = _policy_case(12)
    tensors = {
        **tensors,
        "advantages": torch.zeros(1, 6),
        "old_log_probs": torch.zeros(1, 6),
        "old_log_probs_rows": torch.tensor([False]),
    }
    stats = _engine()._skipped_row_stats(tensors, 0, 0, 7)
    assert stats["ppo_kl_tok"] == 5.0 and stats["rc_kl_tok"] == 0.0
    assert not any(k.startswith("mismatch_") for k in stats)


def test_the_update_never_reads_pi_old_of_the_rows_it_leaves_out() -> None:
    """With the log-prob pass leaving out the rows without advantage, their old_log_probs are
    filler: the loss and every trained row's gradient are bit for bit those with their real pi_old.
    """
    batch = _zero_advantage_batch("dapo", "token-mean", skip=True)
    _, loss, grads = _update_loss_and_grads(batch)
    filler = _zero_advantage_batch("dapo", "token-mean", skip=True)
    rows = torch.ones(filler.batch_size, dtype=torch.bool)
    rows[[1, 3, 4]] = False
    filler.tensors["old_log_probs"][~rows] = 0.0
    filler.tensors["old_log_probs_rows"] = rows
    plan, filler_loss, filler_grads = _update_loss_and_grads(filler)

    assert [r[0] for r in plan.skipped] == [1, 3, 4]
    assert torch.equal(filler_loss, loss)
    for row, grad in grads.items():
        assert (grad is None and filler_grads[row] is None) or torch.equal(
            filler_grads[row], grad
        )


class _AdamWStep:
    """The Megatron optimizer `_pp_update_policy` steps, as torch's AdamW."""

    def __init__(self, param):
        self.param = param
        self.adam = torch.optim.AdamW([param], lr=0.01, weight_decay=0.1)
        self.param_groups = self.adam.param_groups

    def zero_grad(self):
        self.adam.zero_grad(set_to_none=False)

    def step(self):
        norm = self.param.grad.norm()
        self.adam.step()
        return True, norm, None


class _Scheduler:
    def __init__(self):
        self.steps = 0

    def step(self, increment):
        self.steps += increment


def _zero_advantage_update(monkeypatch, skip, pad_to, seen=None, finalize=None):
    """One `_pp_update_policy` of three rows, none with advantage, after an AdamW step that left
    momentum. With `skip` the rows leave the update, and the EP lockstep pads the rank to
    `pad_to` microbatches of no row (0: no peer has any). `seen` collects the microbatches the
    model runs; `finalize` stands for Megatron's gradient finalize. Returns the parameter, its
    optimizer state, the scheduler's steps and the metrics."""
    w = torch.nn.Parameter(
        torch.tensor([[0.1, -0.2], [0.3, 0.0], [-0.4, 0.2]], dtype=torch.float64)
    )
    optimizer = _AdamWStep(w)
    w.grad = torch.full_like(w, 0.5)
    optimizer.adam.step()

    def forward_backward(
        *, forward_step_func, data_iterator, model, num_microbatches, **_
    ):
        out = []
        for _ in range(num_microbatches):
            output, loss_func = forward_step_func(data_iterator, model)
            scaled, metrics = loss_func(output)
            (scaled / num_microbatches).backward()
            out.append(metrics)
        return out

    pipeline_parallel = ModuleType("megatron.core.pipeline_parallel")
    pipeline_parallel.get_forward_backward_func = lambda: forward_backward
    megatron, megatron_core = ModuleType("megatron"), ModuleType("megatron.core")
    megatron.core, megatron_core.pipeline_parallel = megatron_core, pipeline_parallel
    monkeypatch.setitem(sys.modules, "megatron", megatron)
    monkeypatch.setitem(sys.modules, "megatron.core", megatron_core)
    monkeypatch.setitem(
        sys.modules, "megatron.core.pipeline_parallel", pipeline_parallel
    )

    engine = object.__new__(MegatronNativeEngine)
    engine.engine_config = {}
    engine._tfcfg = SimpleNamespace(finalize_model_grads_func=finalize)
    engine._pp, engine._cp, engine._ep = 1, 1, 1
    engine._is_moe, engine._is_last_stage = False, True
    engine._r3_enabled, engine._r3_store = False, None
    engine.module = torch.nn.Module()
    engine.module.w = w
    engine._ddp = SimpleNamespace(zero_grad_buffer=lambda: None)
    engine.optimizer, engine.lr_scheduler = optimizer, _Scheduler()
    engine._pp_setup_config = lambda: None
    engine.get_data_parallel_size = lambda: 1
    engine._collect_rows = lambda seqs, am: [(i, 0, 3) for i in range(3)]
    engine._build_microbatches = lambda seqs, rows: [
        {"rows": [r], "ids_list": [seqs[r[0]]]} for r in rows
    ]
    engine._dummy_microbatch = lambda: {
        "rows": [],
        "ids_list": [torch.zeros(2, dtype=torch.long)],
    }
    engine._pad_mbs_for_ep = lambda mbs: mbs + [
        engine._dummy_microbatch() for _ in range(pad_to - len(mbs))
    ]

    def forward_model(model, mb):
        if seen is not None:
            seen.append(mb)
        return w * 1.0, [r[0] for r in mb["rows"]]

    engine._pp_forward_model = forward_model
    engine._cp_row_logprob_entropy = lambda logits, ids, row, **_: (
        w[row] - 1.0,
        None,
    )
    batch = DataProto(
        tensors={
            "input_ids": torch.ones(3, 3, dtype=torch.long),
            "attention_mask": torch.ones(3, 3, dtype=torch.long),
            "old_log_probs": torch.full((3, 2), -1.0, dtype=torch.float64),
            "advantages": torch.zeros(3),
            "response_mask": torch.tensor([[0, 1, 1]] * 3),
        },
        meta={
            "algorithm": "grpo",
            "dp_size": 1,
            "algo_config": {
                "loss_agg_mode": "token-mean",
                "skip_zero_advantage": skip,
                "grpo": {"clip_ratio": 0.2},
            },
        },
    )

    metrics = engine._pp_update_policy(batch)

    return (
        w.detach().clone(),
        optimizer.adam.state[w],
        engine.lr_scheduler.steps,
        metrics,
    )


@pytest.mark.parametrize("pad_to", [0, 3])
def test_a_rank_without_rows_to_train_steps_the_optimizer_as_without_the_skip(
    monkeypatch, pad_to
) -> None:
    """A batch whose rows all lack advantage has a zero gradient, and still an optimizer step:
    AdamW moves the parameter by its momentum and weight decay, counts the step, and the
    schedule steps. Left out under skip_zero_advantage, the rows give way to microbatches of no
    row -- one when the whole batch is out (0), the EP lockstep's when peers have rows (3) --
    and the parameter, both moments and the step count come out bit for bit as without the
    skip."""
    w_full, state_full, steps_full, metrics_full = _zero_advantage_update(
        monkeypatch, skip=False, pad_to=pad_to
    )
    w_skip, state_skip, steps_skip, metrics_skip = _zero_advantage_update(
        monkeypatch, skip=True, pad_to=pad_to
    )

    assert metrics_skip["zero_adv/skipped_rows"] == 3.0
    assert metrics_skip["grad_norm"] == metrics_full["grad_norm"] == 0.0
    assert torch.equal(w_skip, w_full)
    for key in ("exp_avg", "exp_avg_sq", "step"):
        assert torch.equal(state_skip[key], state_full[key]), key
    assert int(state_skip["step"]) == 2 and steps_skip == steps_full == 1


def test_with_no_row_on_any_rank_no_microbatch_runs_and_the_optimizer_still_steps(
    monkeypatch,
) -> None:
    """When skip_zero_advantage leaves the whole batch out on every rank, no microbatch reaches
    the model: fillers alone route too few tokens to give every expert group one, and TE's
    Triton grouped GEMM refuses an empty group (`M must be positive`, a full-parameter run's
    step 48). The zeroed gradient is finalized once and the optimizer steps on it as without
    the skip."""
    w_full, state_full, steps_full, _ = _zero_advantage_update(
        monkeypatch, skip=False, pad_to=0
    )
    seen, finalized = [], []
    w_skip, state_skip, steps_skip, metrics = _zero_advantage_update(
        monkeypatch, skip=True, pad_to=0, seen=seen, finalize=finalized.append
    )

    assert seen == [] and len(finalized) == 1
    assert metrics["zero_adv/skipped_rows"] == 3.0 and metrics["grad_norm"] == 0.0
    assert torch.equal(w_skip, w_full)
    for key in ("exp_avg", "exp_avg_sq", "step"):
        assert torch.equal(state_skip[key], state_full[key]), key
    assert steps_skip == steps_full == 1
