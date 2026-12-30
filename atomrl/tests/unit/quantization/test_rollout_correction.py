# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from __future__ import annotations

import math

import pytest
import torch
from atomrl.algorithms.rollout_correction import (
    compute_offpolicy_metrics,
    compute_rollout_correction_and_add_to_batch,
)
from atomrl.core.config import RolloutCorrectionConfig
from atomrl.core.protocol import DataProto
from atomrl.quantization.rollout_correction import (
    apply_rollout_correction,
    token_level_mis,
    token_level_tis,
)


def test_tis_clipping() -> None:
    bf16 = torch.zeros(2, 4)
    fp8 = torch.full((2, 4), -50.0)
    adv = torch.ones_like(bf16)
    out = token_level_tis(bf16, fp8, adv, clip=1.5)
    ratio = torch.exp(torch.clamp(bf16 - fp8, min=-20.0, max=20.0))
    clipped = torch.clamp(ratio, 1.0 / 1.5, 1.5)
    assert torch.allclose(out, clipped * adv)


def test_mis_normalization() -> None:
    bsz, tok = 3, 5
    bf16 = torch.randn(bsz, tok)
    fp8 = bf16.clone()
    adv = torch.ones(bsz, tok)
    out = token_level_mis(bf16, fp8, adv)
    assert torch.allclose(out, adv)
    assert out.sum().item() == pytest.approx(float(bsz * tok))


def test_mis_self_normalizing() -> None:
    """MIS ratio weights should average to ~1 after mean normalization."""
    bsz, tok = 4, 10
    bf16 = torch.randn(bsz, tok)
    fp8 = bf16 + 0.5 * torch.randn(bsz, tok)
    adv = torch.ones(bsz, tok)
    out = token_level_mis(bf16, fp8, adv)
    ratio = torch.exp(torch.clamp(bf16 - fp8, min=-20.0, max=20.0))
    normalized = ratio / ratio.mean().clamp(min=1e-8)
    assert torch.allclose(out, normalized * adv)
    assert normalized.mean().item() == pytest.approx(1.0, abs=1e-5)


def test_tis_with_known_values() -> None:
    bf16 = torch.tensor([[math.log(10.0)]])
    fp8 = torch.zeros(1, 1)
    adv = torch.tensor([[1.0]])
    clip = 2.0
    out = token_level_tis(bf16, fp8, adv, clip=clip)
    log_ratio = torch.clamp(bf16 - fp8, min=-20.0, max=20.0)
    ratio = torch.exp(log_ratio)
    clipped = torch.clamp(ratio, 1.0 / clip, clip)
    expected = clipped * adv
    assert torch.allclose(out, expected)
    assert float(out.item()) == pytest.approx(2.0)


def test_mis_with_known_values() -> None:
    bf16 = torch.tensor([[0.0, math.log(2.0)]])
    fp8 = torch.tensor([[0.0, 0.0]])
    adv = torch.tensor([[3.0, 5.0]])
    out = token_level_mis(bf16, fp8, adv)
    r = torch.exp(torch.clamp(bf16 - fp8, min=-20.0, max=20.0))
    normalized = r / r.mean().clamp(min=1e-8)
    assert torch.allclose(out, normalized * adv)
    mean_ratio = (1.0 + 2.0) / 2.0  # raw ratios: 1.0, 2.0
    assert float(out[0, 0].item()) == pytest.approx(3.0 * (1.0 / mean_ratio))
    assert float(out[0, 1].item()) == pytest.approx(5.0 * (2.0 / mean_ratio))


def test_apply_rollout_correction_on_dataproto() -> None:
    batch = DataProto(
        tensors={
            "bf16_logprobs": torch.tensor([[0.0, 1.0]]),
            "fp8_logprobs": torch.tensor([[0.0, 0.0]]),
            "advantages": torch.tensor([[2.0, 3.0]]),
        }
    )
    rcfg = RolloutCorrectionConfig(enabled=True, method="tis", clip=2.0)
    out = apply_rollout_correction(batch, rcfg)
    expected_adv = token_level_tis(
        batch["bf16_logprobs"],
        batch["fp8_logprobs"],
        batch["advantages"],
        clip=2.0,
    )
    assert torch.allclose(out["advantages"], expected_adv)
    assert out.meta.get("rollout_correction", {}).get("method") == "tis"

    disabled = RolloutCorrectionConfig(enabled=False)
    passthrough = apply_rollout_correction(batch, disabled)
    assert passthrough is batch


def test_trainer_side_is_fills_positions_the_rollout_did_not_report() -> None:
    """Without ``has_complete_rollout_log_probs``, an exact 0.0 inside the
    response mask takes old_log_probs, so its IS weight is 1; a 0.0 outside the
    mask stays."""
    batch = DataProto(
        tensors={
            "old_log_probs": torch.tensor([[-0.5, -0.4, -0.3]]),
            "rollout_log_probs": torch.tensor([[0.0, 0.0, -0.1]]),
            "response_mask": torch.tensor([[0, 1, 1]]),
        }
    )
    rcfg = RolloutCorrectionConfig(rollout_is="token", rollout_is_threshold="1e9")
    batch, _ = compute_rollout_correction_and_add_to_batch(batch, rcfg)
    assert torch.equal(
        batch.tensors["rollout_log_probs"], torch.tensor([[0.0, -0.4, -0.1]])
    )
    weights = batch.tensors["rollout_is_weights"]
    assert weights[0, 1].item() == pytest.approx(1.0)
    assert weights[0, 2].item() == pytest.approx(math.exp(-0.2), rel=1e-6)


@pytest.mark.parametrize("level", ["token", "sequence"])
@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("reject_all", [False, True])
def test_icepop_ess_requires_a_surviving_weight(level, normalize, reject_all) -> None:
    # The first ratio exceeds the upper bound. The second is below the
    # lower bound or exactly one. Both response tokens stay in the mask.
    mask = torch.ones(2, 1, dtype=torch.long)
    batch = DataProto(
        tensors={
            "old_log_probs": torch.tensor([[-1.0], [-3.0]]),
            "rollout_log_probs": torch.tensor([[-3.0], [-1.0 if reject_all else -3.0]]),
            "response_mask": mask.clone(),
        }
    )
    config = RolloutCorrectionConfig(
        rollout_is=level,
        rollout_is_threshold="0.5_2.0",
        rollout_is_batch_normalize=normalize,
    )
    batch, metrics = compute_rollout_correction_and_add_to_batch(batch, config)

    assert torch.equal(batch["response_mask"], mask)
    assert all(math.isfinite(value) for value in metrics.values())
    ess = "rollout_corr/rollout_is_eff_sample_size"
    oob = "rollout_corr/rollout_is_oob_ratio"
    if reject_all:
        assert torch.count_nonzero(batch["rollout_is_weights"]) == 0
        assert ess not in metrics
        assert metrics[oob] == 1.0
        assert metrics["rollout_corr/rollout_is_mean"] == 0.0
    else:
        assert metrics[ess] == pytest.approx(0.5)
        assert metrics[oob] == 0.5


@pytest.mark.parametrize("length", [256, 1024])
def test_large_sequence_weights_have_finite_ordered_extrema(length) -> None:
    # Both log ratios exceed the safety bound. The longer case overflows exp.
    mask = torch.ones(2, length, dtype=torch.long)
    batch = DataProto(
        tensors={
            "old_log_probs": torch.full(mask.shape, -1.0),
            "rollout_log_probs": torch.tensor([[-1.1], [-1.2]]).expand_as(mask),
            "response_mask": mask,
        }
    )
    config = RolloutCorrectionConfig(
        rollout_is="sequence", rollout_is_threshold="0.5_2.0"
    )
    batch, metrics = compute_rollout_correction_and_add_to_batch(batch, config)

    assert torch.count_nonzero(batch["rollout_is_weights"]) == 0
    assert "rollout_corr/rollout_is_eff_sample_size" not in metrics
    maximum = metrics["rollout_corr/rollout_is_max"]
    assert math.isfinite(maximum)
    assert metrics["rollout_corr/rollout_is_min"] == maximum


@pytest.mark.parametrize("rs", ["token_k1", "seq_sum_k1", "token_k1,seq_sum_k1"])
def test_offpolicy_metrics_ignore_empty_rows(rs) -> None:
    from atomrl.algorithms.rollout_correction import (
        compute_rollout_correction_and_rejection_mask,
    )

    def compute(mask):
        old = torch.full_like(mask, -1.0)
        return compute_rollout_correction_and_rejection_mask(
            old, old - 2.0, mask, rollout_rs=rs, rollout_rs_threshold=2.0
        )

    _, kept, got = compute(torch.tensor([[0.0], [1.0]]))
    _, _, expected = compute(torch.ones(1, 1))
    assert torch.count_nonzero(kept) == 0
    assert got == pytest.approx(expected)
    assert got["rollout_corr/rollout_rs_seq_masked_fraction"] == 1.0


def test_offpolicy_metrics_omit_undefined_empty_diagnostics() -> None:
    from atomrl.algorithms.rollout_correction import compute_offpolicy_metrics

    old = torch.zeros(2, 1)
    empty = torch.zeros_like(old)
    assert compute_offpolicy_metrics(old, None, empty) == {}
    assert compute_offpolicy_metrics(old, old, empty) == {}


@pytest.mark.parametrize("rs", ["token_k1", "seq_sum_k1", "token_k1,seq_sum_k1"])
def test_a_shard_without_response_tokens_reports_no_rejection(rs) -> None:
    from atomrl.algorithms.rollout_correction import compute_rollout_rejection_mask

    empty = torch.zeros(2, 3)
    kept, metrics = compute_rollout_rejection_mask(
        torch.full((2, 3), -5.0), empty, rollout_rs=rs, rollout_rs_threshold=2.0
    )
    assert metrics == {}
    assert torch.count_nonzero(kept) == 0


@pytest.mark.parametrize("length", [256, 2048])
def test_small_sequence_extrema_match_untruncated_training_weights(length):
    mask = torch.ones(2, length, dtype=torch.long)
    batch = DataProto(
        tensors={
            "old_log_probs": torch.tensor([[-1.1], [-1.2]]).expand_as(mask),
            "rollout_log_probs": torch.full(mask.shape, -1.0),
            "response_mask": mask,
        }
    )
    batch, metrics = compute_rollout_correction_and_add_to_batch(
        batch, RolloutCorrectionConfig(rollout_is="sequence", rollout_is_threshold=2.0)
    )
    weights = batch["rollout_is_weights"]
    assert weights.min().item() > 0
    assert metrics["rollout_corr/rollout_is_min"] == weights.min().item()
    assert metrics["rollout_corr/rollout_is_max"] == weights.max().item()


@pytest.mark.parametrize("level", ["token", "sequence"])
def test_weights_for_a_shard_without_response_tokens(level) -> None:
    from atomrl.algorithms.rollout_correction import compute_rollout_correction_weights

    ratios = torch.full((2, 3), -0.5)
    weights, metrics = compute_rollout_correction_weights(
        ratios, torch.zeros_like(ratios), rollout_is=level
    )
    assert metrics == {}
    assert weights.shape == ratios.shape and not weights.any()


def test_complete_rollout_log_probs_keep_a_reported_zero() -> None:
    """With ``has_complete_rollout_log_probs`` a 0.0 inside the response mask is
    a reported probability of 1: it stays in the batch, its IS weight is the
    trainer's probability, and the probability gap reads it."""
    batch = DataProto(
        tensors={
            "old_log_probs": torch.tensor([[-2.0, math.log(0.5), -0.3, 0.0]]),
            "rollout_log_probs": torch.tensor([[0.0, 0.0, -0.3]]),
            "response_mask": torch.tensor([[0, 1, 1]]),
        },
        meta={"has_complete_rollout_log_probs": True},
    )
    batch, metrics = compute_rollout_correction_and_add_to_batch(
        batch, RolloutCorrectionConfig(rollout_is="token")
    )
    assert batch["rollout_log_probs"][0, 1].item() == 0.0
    torch.testing.assert_close(
        batch["rollout_is_weights"], torch.tensor([[0.0, 0.5, 1.0]])
    )
    assert metrics["rollout_corr/probs_diff_max"] == pytest.approx(0.5)
    assert metrics["rollout_corr/probs_diff_mean"] == pytest.approx(0.25)


def test_offpolicy_metrics_report_the_token_probability_gap() -> None:
    old = torch.log(torch.tensor([[0.9, 0.5, 1e-6, 0.2]]))
    rollout = torch.log(torch.tensor([[0.8, 0.5, 1e-4, 0.9]]))
    mask = torch.tensor([[1.0, 1.0, 1.0, 0.0]])

    metrics = compute_offpolicy_metrics(old, rollout, mask)

    assert metrics["probs_diff_max"] == pytest.approx(0.1, rel=1e-5)
    assert metrics["probs_diff_mean"] == pytest.approx(
        (0.1 + 0.0 + (1e-4 - 1e-6)) / 3, rel=1e-5
    )
