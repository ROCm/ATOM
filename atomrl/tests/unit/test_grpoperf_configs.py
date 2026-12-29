# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Every GRPOPerf case that trains with Megatron native sets TE's attention
backend: unset, TE's auto takes flash_attn's backend on ROCm, about half as fast
(atomrl/release/VALIDATION.md). And every case passes the checks RLTrainer's
setup() makes before a model loads."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

_DIR = Path(__file__).resolve().parents[2] / "examples" / "GRPOPerf" / "configs"
_CONFIGS = sorted(_DIR.glob("*.yaml"))


def test_the_cases_are_found() -> None:
    assert _CONFIGS, _DIR


@pytest.mark.parametrize("path", _CONFIGS, ids=lambda p: p.name)
def test_a_megatron_native_case_sets_te_fused_attention(path) -> None:
    policy = yaml.safe_load(path.read_text())["policy"]
    if str(policy.get("training_backend", "")).replace("-", "_") != "megatron_native":
        pytest.skip("not trained with Megatron native")
    assert policy["training"]["megatron_cfg"].get("te_attention_backend") == "fused"


@pytest.mark.parametrize("path", _CONFIGS, ids=lambda p: p.name)
def test_a_case_passes_the_setup_checks_on_the_ray_path(path, monkeypatch) -> None:
    """GRPOPerf runs every case on RLTrainer's Ray controller; an option that
    path does not honour, or a kl_penalty the loss cannot form, stops it in
    setup()."""
    from atomrl.core.config import AtomRLConfig
    from atomrl.trainer.option_paths import check_setup
    from atomrl.trainer.rl_trainer import RLTrainer

    monkeypatch.setenv("DATA_ROOT", "/data")
    trainer = object.__new__(RLTrainer)
    trainer.config = AtomRLConfig.from_yaml(path)
    trainer._use_ray_controller = True
    check_setup(trainer.config, trainer._trainer_path)
