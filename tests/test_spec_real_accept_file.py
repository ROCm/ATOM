# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_SPEC_REAL_ACCEPT_FILE: a server with forced acceptance verifies for real while the file exists."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture
def sampler_module():
    with atom_without_aiter() as load:
        yield load("atom.model_ops.rejection_sampler")


def test_file_switches_forced_acceptance(sampler_module, monkeypatch, tmp_path):
    seen = []

    def verify(*args, synthetic_acceptance_rates, synthetic_step, **kwargs):
        seen.append((synthetic_acceptance_rates, synthetic_step))

    monkeypatch.setattr(sampler_module, "rejection_sample", verify)
    flag = tmp_path / "real"
    monkeypatch.setenv("ATOM_SPEC_REAL_ACCEPT_FILE", str(flag))
    step = SimpleNamespace(
        input_ids=None,
        target_logits_indices=None,
        num_spec_steps=3,
        cu_num_draft_tokens=None,
        bonus_logits_indices=None,
    )
    logits = torch.zeros(2, 4)
    forced = sampler_module.RejectionSampler([1.0, 1.0, 0.8])
    forced(step, logits, None)
    flag.touch()
    forced(step, logits, None)
    flag.unlink()
    forced(step, logits, None)
    assert [rates for rates, _ in seen] == [(1.0, 1.0, 0.8), None, (1.0, 1.0, 0.8)]
    # The step count goes on meanwhile: every rank's stays the same.
    assert [n for _, n in seen] == [0, 1, 2]
    monkeypatch.delenv("ATOM_SPEC_REAL_ACCEPT_FILE")
    flag.touch()
    forced(step, logits, None)
    assert seen[-1][0] == (1.0, 1.0, 0.8)


@pytest.mark.parametrize(
    "rates, path, refused",
    [
        ([1.0, 0.8], "/somewhere/real", True),
        ([1.0, 0.8], "", False),
        (None, "/somewhere/real", False),
    ],
)
def test_a_sampled_drafts_verify_refuses_the_file(
    sampler_module, monkeypatch, rates, path, refused
):
    """The probability-ratio verify is built with its forced rates: the file cannot
    switch them off, so such a server does not start with one named."""
    built = []
    monkeypatch.setattr(sampler_module, "ratio_verify_scratch", lambda *a: "scratch")
    monkeypatch.setattr(sampler_module, "num_q_candidates_for", lambda vocab: 64)
    monkeypatch.setattr(
        sampler_module, "warmup_ratio_verify", lambda *a: built.append(a[-1])
    )
    monkeypatch.setenv("ATOM_SPEC_REAL_ACCEPT_FILE", path)
    sampler = sampler_module.RejectionSampler(rates)
    if refused:
        with pytest.raises(ValueError, match="ATOM_SPEC_REAL_ACCEPT_FILE"):
            sampler.arm_ratio(4, 3, 100, None, "cpu")
        assert not built
    else:
        sampler.arm_ratio(4, 3, 100, None, "cpu")
        assert len(built) == 1
