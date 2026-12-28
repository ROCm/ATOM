# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Every loss site adds the reference KL through reference_kl_penalty: the
configured estimator, reduced as that algorithm's policy loss is."""

from __future__ import annotations

import inspect

import pytest
import torch
from atomrl.algorithms.dapo import DAPOAlgorithm
from atomrl.algorithms.grpo import GRPOAlgorithm
from atomrl.algorithms.loss_functions import (
    reference_kl_loss,
    reference_kl_penalty,
    reference_kl_tokens,
)
from atomrl.algorithms.ppo import PPOAlgorithm
from atomrl.core.config import AtomRLConfig
from atomrl.core.protocol import DataProto
from atomrl.engine.training.megatron_base_engine import MegatronBaseEngine
from atomrl.engine.training.megatron_engine import MegatronEngine
from atomrl.workers.actor_worker import AtomActorWorker

COEFF = 0.05
# Reductions that disagree with each other: two rows of unequal length, and a
# global token count and batch size that are not this batch's.
MODE, DP, BNT, GBS = "seq-mean-token-mean", 2, 10, 4
LOGP = torch.tensor([[-1.0, -0.5, -2.0, -0.3], [-0.7, -1.2, -0.4, -0.9]])
REF = LOGP + torch.tensor([[0.3, -0.2, 0.5, 0.1], [-0.4, 0.2, 0.6, -0.1]])
MASK = torch.tensor([[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.0]])
ALGOS = ["grpo", "dapo", "ppo"]
ESTIMATORS = ["kl", "k3"]


def _expected(algo, logp, ref, mask, kl_type):
    """The KL reduced as ``algo``'s policy loss is."""
    if algo == "grpo":
        return reference_kl_loss(
            logp,
            ref,
            mask=mask,
            kl_type=kl_type,
            loss_agg_mode=MODE,
            dp_size=DP,
            batch_num_tokens=BNT,
            global_batch_size=GBS,
        )
    if algo == "dapo":
        return reference_kl_loss(
            logp, ref, mask=mask, kl_type=kl_type, dp_size=DP, batch_num_tokens=BNT
        )
    return reference_kl_loss(logp, ref, mask=mask, kl_type=kl_type)


def _settings(coeff, kl_type):
    return lambda name, default: {"kl_coeff": coeff, "kl_penalty": kl_type}.get(
        name, default
    )


@pytest.mark.parametrize("algo", ALGOS)
@pytest.mark.parametrize("kl_type", ESTIMATORS)
def test_the_helper_reduces_as_the_algorithms_policy_loss(algo, kl_type) -> None:
    ref_kl = reference_kl_penalty(
        algo,
        _settings(COEFF, kl_type),
        LOGP,
        REF,
        mask=MASK,
        loss_agg_mode=MODE,
        dp_size=DP,
        batch_num_tokens=BNT,
        global_batch_size=GBS,
    )
    assert ref_kl.coeff == COEFF and ref_kl.kl_type == kl_type
    assert torch.allclose(ref_kl.value, _expected(algo, LOGP, REF, MASK, kl_type))


def test_the_helper_adds_nothing_without_a_coefficient_or_a_reference() -> None:
    assert (
        reference_kl_penalty("grpo", _settings(0.0, "k3"), LOGP, REF, mask=MASK) is None
    )
    assert (
        reference_kl_penalty("grpo", _settings(COEFF, "k3"), LOGP, None, mask=MASK)
        is None
    )


def _kl_term(loss_fn, algo, kl_type):
    """kl_coeff * KL as the caller adds it: its loss with and without it."""
    with_kl = loss_fn(algo, COEFF, kl_type)
    without = loss_fn(algo, 0.0, kl_type)
    return (with_kl - without) / COEFF


def _algorithm_loss(algo, coeff, kl_type):
    cfg = AtomRLConfig()
    cfg.algorithm.name = algo
    cfg.algorithm.kl_penalty = kl_type
    cfg.algorithm.loss_agg_mode = MODE
    getattr(cfg.algorithm, algo).kl_coeff = coeff
    tensors = {
        "log_probs": LOGP.clone(),
        "old_log_probs": LOGP.clone(),
        "ref_log_probs": REF.clone(),
    }
    if algo == "ppo":
        tensors |= {
            "advantages": torch.zeros_like(LOGP),
            "values": torch.zeros_like(LOGP),
            "returns": torch.zeros_like(LOGP),
            "attention_mask": MASK.clone(),
        }
        cls = PPOAlgorithm
    else:
        tensors |= {"advantages": torch.zeros(2), "response_mask": MASK.clone()}
        cls = GRPOAlgorithm if algo == "grpo" else DAPOAlgorithm
    batch = DataProto(
        tensors=tensors,
        meta={"dp_size": DP, "batch_num_tokens": BNT, "global_batch_size": GBS},
    )
    loss, _ = cls(cfg).compute_loss(batch)
    return loss


@pytest.mark.parametrize("empty_row", [False, True], ids=["full", "one-row-rejected"])
@pytest.mark.parametrize(
    "dapo", [{"token_level_pg": False}, {"loss_mode": "gmpo"}], ids=["sequence", "gmpo"]
)
@pytest.mark.parametrize("kl_type", ESTIMATORS)
def test_dapos_row_level_losses_reduce_the_kl_as_they_do(
    dapo, kl_type, empty_row
) -> None:
    """Its sequence-level and GMPO losses average each row's mean over every
    row, so a long row's KL weighs as much as a short one's, and a row that
    rejection emptied counts as zero, not out."""
    mask = MASK.clone()
    if empty_row:
        mask[1] = 0.0

    def loss(coeff):
        cfg = AtomRLConfig()
        cfg.algorithm.name = "dapo"
        cfg.algorithm.kl_penalty = kl_type
        cfg.algorithm.dapo.kl_coeff = coeff
        for key, value in dapo.items():
            setattr(cfg.algorithm.dapo, key, value)
        batch = DataProto(
            tensors={
                "log_probs": LOGP.clone(),
                "old_log_probs": LOGP.clone(),
                "ref_log_probs": REF.clone(),
                "advantages": torch.zeros(2),
                "response_mask": mask.clone(),
            },
            meta={"dp_size": DP, "batch_num_tokens": BNT},
        )
        return DAPOAlgorithm(cfg).compute_loss(batch)[0]

    kl = reference_kl_tokens(LOGP, REF, kl_type)
    want = ((kl * mask).sum(-1) / mask.sum(-1).clamp(min=1.0)).mean()
    assert torch.allclose((loss(COEFF) - loss(0.0)) / COEFF, want)


@pytest.mark.parametrize(
    "dapo",
    [{}, {"token_level_pg": False}, {"loss_mode": "gmpo"}],
    ids=["token", "sequence", "gmpo"],
)
def test_dapos_kl_leaves_out_a_row_dynamic_sampling_dropped(dapo) -> None:
    """A row dropped by dynamic sampling (``dapo_sample_mask``) is out of the
    policy loss, so it is out of the reference KL too."""

    def loss(coeff, sample_mask):
        cfg = AtomRLConfig()
        cfg.algorithm.name = "dapo"
        cfg.algorithm.kl_penalty = "k3"
        cfg.algorithm.dapo.kl_coeff = coeff
        for key, value in dapo.items():
            setattr(cfg.algorithm.dapo, key, value)
        batch = DataProto(
            tensors={
                "log_probs": LOGP.clone(),
                "old_log_probs": LOGP.clone(),
                "ref_log_probs": REF.clone(),
                "advantages": torch.zeros(2),
                "response_mask": MASK.clone(),
                "dapo_sample_mask": sample_mask,
            },
            meta={"dp_size": DP, "batch_num_tokens": BNT},
        )
        return DAPOAlgorithm(cfg).compute_loss(batch)[0]

    def kl(sample_mask):
        return (loss(COEFF, sample_mask) - loss(0.0, sample_mask)) / COEFF

    dropped, kept = torch.tensor([1.0, 0.0]), torch.ones(2)
    rows = MASK.clone()
    rows[1] = 0.0
    want = reference_kl_penalty(
        "dapo",
        _settings(COEFF, "k3"),
        LOGP,
        REF,
        mask=rows,
        dp_size=DP,
        batch_num_tokens=BNT,
        row_mean=bool(dapo),
    ).value
    assert torch.allclose(kl(dropped), want, atol=1e-6)
    assert not torch.allclose(kl(dropped), kl(kept), atol=1e-6)


def _actor_loss(algo, coeff, kl_type):
    worker = object.__new__(AtomActorWorker)
    worker._engine = None
    worker._pol_meta = {
        "algorithm": algo,
        "algo_config": {
            "kl_coeff": coeff,
            "kl_penalty": kl_type,
            "loss_agg_mode": MODE,
        },
        "dp_size": DP,
        "batch_num_tokens": BNT,
        "global_batch_size": GBS,
    }
    data = {
        "old_log_probs": LOGP.clone(),
        "advantages": torch.zeros(2),
        "response_mask": MASK.clone(),
        "ref_log_probs": REF.clone(),
    }
    loss, _ = worker._policy_loss_fn({"log_probs": LOGP.clone()}, data)
    return loss


def _megatron_native_loss(algo, coeff, kl_type):
    # One row of the packed batch: its log-probs start at column 1 of the row.
    cfg = {"kl_coeff": coeff, "kl_penalty": kl_type, "clip_ratio_high": 0.2}
    row = {
        "response_mask": torch.cat([torch.zeros(1, 1), MASK[:1]], dim=1),
        "advantages": torch.zeros(1),
        "old_log_probs": torch.cat([torch.zeros(1, 1), LOGP[:1]], dim=1),
        "ref_log_probs": torch.cat([torch.zeros(1, 1), REF[:1]], dim=1),
    }
    loss, _ = object.__new__(MegatronBaseEngine)._row_policy_loss(
        row,
        r=0,
        start=1,
        token_lp=LOGP[:1].clone(),
        algo_name=algo,
        cfg_fn=lambda name, default: cfg.get(name, default),
        bnt=BNT,
        dp=DP,
        loss_agg_mode=MODE,
        global_batch_size=GBS,
        token_ent=None,
        in_loss_is=None,
    )
    return loss


@pytest.mark.parametrize("algo", ALGOS)
@pytest.mark.parametrize("kl_type", ESTIMATORS)
def test_the_algorithm_losses_add_the_configured_reference_kl(algo, kl_type) -> None:
    term = _kl_term(_algorithm_loss, algo, kl_type)
    mask = MASK if algo == "ppo" else MASK.bool()
    assert torch.allclose(term, _expected(algo, LOGP, REF, mask, kl_type), atol=1e-6)


@pytest.mark.parametrize("algo", ALGOS)
@pytest.mark.parametrize("kl_type", ESTIMATORS)
def test_the_fsdp_actor_adds_the_configured_reference_kl(algo, kl_type) -> None:
    term = _kl_term(_actor_loss, algo, kl_type)
    assert torch.allclose(term, _expected(algo, LOGP, REF, MASK, kl_type), atol=1e-6)


@pytest.mark.parametrize("algo", ALGOS)
@pytest.mark.parametrize("kl_type", ESTIMATORS)
def test_megatron_native_adds_the_configured_reference_kl(algo, kl_type) -> None:
    term = _kl_term(_megatron_native_loss, algo, kl_type)
    expected = _expected(algo, LOGP[:1], REF[:1], MASK[:1], kl_type)
    assert torch.allclose(term, expected, atol=1e-6)


def _megatron_engine_loss(algo, coeff, kl_type):
    return MegatronEngine._row_policy_loss(
        algo,
        _settings(coeff, kl_type),
        LOGP.clone(),
        LOGP.clone(),
        torch.zeros_like(LOGP),
        mask=MASK.clone(),
        rollout_is_weights=None,
        ref_lp=REF.clone(),
        batch_num_tokens=BNT,
        dp_size=DP,
        loss_agg_mode=MODE,
        global_batch_size=GBS,
    )


@pytest.mark.parametrize("algo", ALGOS)
@pytest.mark.parametrize("kl_type", ESTIMATORS)
def test_the_megatron_engine_row_loss_adds_the_configured_reference_kl(
    algo, kl_type
) -> None:
    term = _kl_term(_megatron_engine_loss, algo, kl_type)
    assert torch.allclose(term, _expected(algo, LOGP, REF, MASK, kl_type), atol=1e-6)


@pytest.mark.parametrize(
    ("update", "logprobs"),
    [
        ("_engine_update_policy_rowwise", "token_lp"),
        ("_engine_update_policy_packed", "row_lp_t"),
        ("_engine_update_policy_pp", "token_lp"),
    ],
)
def test_each_megatron_update_forms_its_row_loss_in_one_method(
    update, logprobs
) -> None:
    """These loops run only inside a Megatron update step, which the CPU does
    not build; each forms its loss through ``_row_policy_loss`` (tested above),
    with every tensor it needs: the grad-carrying log-probs, the reference
    log-probs and the mask."""
    source = " ".join(inspect.getsource(getattr(MegatronEngine, update)).split())
    call = (
        f"self._row_policy_loss( algo_name, _cfg, {logprobs}, old_lp, adv, gspo_metrics=gspo_metrics, "
        "mask=mask, rollout_is_weights=ris, ref_lp=ref_lp, batch_num_tokens=bnt, "
        "dp_size=dp, loss_agg_mode=loss_agg_mode, "
        "global_batch_size=global_batch_size, )"
    )
    assert source.count(call) == 1
    assert "reference_kl_penalty" not in source
