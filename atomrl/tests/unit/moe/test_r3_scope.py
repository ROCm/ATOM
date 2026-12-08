# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Which rollout backends and replay modes an enabled R3 job may use."""

import pytest
from atomrl.core.config import AtomRLConfig
from atomrl.moe.r3_scope import assert_supported_r3


@pytest.mark.parametrize("backend", ["vllm", "atom", "ATOM"])
def test_vllm_and_atom_rollouts_are_supported(backend):
    assert_supported_r3(replay_mode="hard_assignment", generation_backend=backend)


@pytest.mark.parametrize("backend", ["sglang", ""])
def test_other_rollout_backends_are_refused(backend):
    with pytest.raises(RuntimeError, match="generation_backend"):
        assert_supported_r3(replay_mode="hard_assignment", generation_backend=backend)


def test_distribution_replay_is_refused():
    with pytest.raises(RuntimeError, match="hard_assignment"):
        assert_supported_r3(replay_mode="distribution", generation_backend="atom")


def test_config_admits_r3_with_an_atom_rollout():
    cfg = AtomRLConfig()
    cfg.policy.generation_backend = "atom"
    cfg.moe.r3.enabled = True
    cfg.__post_init__()
