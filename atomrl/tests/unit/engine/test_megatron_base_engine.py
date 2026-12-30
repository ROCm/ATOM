# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Unit tests for the shared Megatron-Native engine helpers."""

from __future__ import annotations

import inspect
import math
import os
import sys
from contextlib import contextmanager, nullcontext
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
    engine.engine_config = {}
    engine.lr_scheduler = None
    engine._dist_sharded_state_dict = lambda is_loading: state
    # The save forces the dp_zero optimizer-state gather onto gloo (RCCL truncates it
    # above ~256 MiB), so it needs the optimizer this stub stands in for.
    engine.optimizer = SimpleNamespace(get_parameter_state_dp_zero=lambda **kw: {})

    assert engine.save_dist_checkpoint(str(tmp_path), global_step=1)
    assert (tmp_path / "tensor_fingerprints_rank_00000.json").is_file()
    assert engine.optimizer.get_parameter_state_dp_zero._atomrl_gloo is True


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


_IN_LOSS_IS = {
    "rollout_is": "token",
    "rollout_is_threshold": "1e9",
    "has_complete_rollout_log_probs": False,
}


@pytest.mark.parametrize("has_complete_rollout_log_probs", [False, True])
def test_force_on_policy_ratio_forms_rollout_is_weights_in_the_loss(
    has_complete_rollout_log_probs,
) -> None:
    """NeMo-RL's force_on_policy_ratio with IS correction: weights
    exp(train_logp.detach() - rollout_logp) from the training forward equal the
    ones the controller forms from a separate old-log-prob pass. In a batch
    whose rollout log-probs are known complete, a reported 0.0 (probability 1)
    stays, so its IS weight is the forward's probability, not 1."""
    row = dict(_ON_POLICY_ROW)
    settings = dict(_IN_LOSS_IS)
    if has_complete_rollout_log_probs:
        row["rollout_log_probs"] = row["rollout_log_probs"].clone()
        row["rollout_log_probs"][0, 4] = 0.0
        settings["has_complete_rollout_log_probs"] = True
    old = torch.cat([torch.zeros(1, 2), _TRAIN_LP], dim=1)
    ris, _ = rollout_is_weights(
        old - row["rollout_log_probs"],
        row["response_mask"].float(),
        _IN_LOSS_IS["rollout_is"],
        _IN_LOSS_IS["rollout_is_threshold"],
    )
    two_pass_lp = _TRAIN_LP.clone().requires_grad_(True)
    loss_a, _ = _grpo_row_loss(
        {**row, "old_log_probs": old, "rollout_is_weights": ris},
        two_pass_lp,
        force=False,
    )
    loss_a.backward()

    reuse_lp = _TRAIN_LP.clone().requires_grad_(True)
    loss_b, stats = _grpo_row_loss(row, reuse_lp, force=True, in_loss_is=settings)
    loss_b.backward()

    unweighted, _ = _grpo_row_loss(
        row, _TRAIN_LP.clone().requires_grad_(True), force=True
    )
    assert not torch.allclose(unweighted.detach(), loss_b.detach())
    assert torch.allclose(loss_a.detach(), loss_b.detach(), rtol=1e-6)
    assert torch.allclose(two_pass_lp.grad, reuse_lp.grad, rtol=1e-6)
    assert stats["ris_tok"] == 3.0
    assert stats["ris_sum"] == pytest.approx(float(ris[0, 3:].sum()), rel=1e-6)
    assert stats["unrep_sum"] == 0.0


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

        def eval_mode(self):
            return nullcontext()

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
        is_param_offload_enabled = False

        @staticmethod
        def offload_exported_params():
            pass

        @staticmethod
        def get_per_tensor_param(*, sink_rank):
            assert sink_rank == 0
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
        is_param_offload_enabled = False

        @staticmethod
        def offload_exported_params():
            pass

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


def test_state_dict_export_offloads_params_once_the_stream_is_consumed() -> None:
    events = []

    class FakeEngine:
        is_param_offload_enabled = True

        @staticmethod
        def get_per_tensor_param():
            def stream():
                for name in ("embed.weight", "lm_head.weight"):
                    events.append(name)
                    yield name, torch.ones(2)

            return stream(), None

        @staticmethod
        def offload_exported_params():
            events.append("offload")

    actor = AtomActorWorker(rank=0, world_size=1, config={})
    actor._engine = FakeEngine()

    assert set(actor.get_state_dict()) == {"embed.weight", "lm_head.weight"}
    assert events == ["embed.weight", "lm_head.weight", "offload"]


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


@pytest.mark.parametrize("chunk_size", [0, 3])
@pytest.mark.parametrize("want_entropy", [False, True])
def test_old_log_prob_is_the_updates_bit_for_bit(chunk_size, want_entropy) -> None:
    # Wide enough that log_softmax and the fused log-prob round differently.
    torch.manual_seed(11)
    logits = torch.randn(8, 4096) * 5
    target = torch.randint(0, 4096, (8,))
    engine = object.__new__(megatron_engine.MegatronEngine)
    engine._logprob_chunk_size = chunk_size

    with torch.no_grad():
        old, entropy = engine._logprob_entropy_nograd(logits, target, want_entropy)
    update = engine._token_logprob_train(logits.clone().requires_grad_(True), target)

    assert torch.equal(old, update.detach())
    if want_entropy:
        log_p = torch.log_softmax(logits, dim=-1)
        torch.testing.assert_close(entropy, -(log_p.exp() * log_p).sum(-1))
    else:
        assert entropy is None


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
