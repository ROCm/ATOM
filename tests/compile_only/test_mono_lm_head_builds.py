# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Every build of the shared mono LM head a DeepSeek-V4.1 deployment
launches, as its target plan lists them (``StepPlan.lm_head_keys`` and
``lm_head_ratio_keys``: the CI deployment at each TP the head serves, its
DSpark drafter lossless, by that drafter's block rule), compiled for the
head's GPU (``serves.ARCH``) and held to the mono build gate there
(``code_objects.gate_refusal``: no scratch), as ``MonoLmHead.prepare`` holds
them before any step. No GPU; a build a test, so the suite's workers share
them.

The block rule is ``DeepseekV41DSpark.lossless_block_verify``, which
tests/gpu/models/deepseek_v41/test_dspark.py holds set: the draft model needs
a GPU at import, so this suite names its rule rather than imports it."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from models.deepseek_v41 import ci_deploy

from atom.config import get_hf_config
from atom.model_ops.deepseek_v41.index_plane import FP4_MFMA
from atom.model_ops.spec_sampling.verify.race_plan import race_unsupported_reason
from atom.model_ops.spec_sampling.verify.ratio_verify import RatioVerifySpec
from atom.models.deepseek_v41.mono import build_plan as bp
from atom.mono.device import target
from atom.mono.lm_head import ratio_plan, serves
from atom.mono.lm_head.kernel import PicksBuild
from atom.mono.lm_head.ratio_launch import RatioHeadBuild
from atom.mono.runtime.code_objects import gate_refusal

# DeepSeek-V4.1-Flash's config.json, committed with the V4.1 test fixtures.
FLASH_CONFIG_DIR = Path(__file__).parents[1] / "models" / "deepseek_v41" / "fixtures"


def _plans(num_spec_steps=None, rates=None):
    config = get_hf_config(str(FLASH_CONFIG_DIR))
    m = SimpleNamespace(bp=bp, fp4_mfma=FP4_MFMA, config=config)
    for tp_size in serves.SERVED_TPS:
        deploy = ci_deploy.deploy(m, {"tp": tp_size})
        if num_spec_steps is not None:
            deploy = replace(deploy, num_speculative_tokens=num_spec_steps)
        supported = (
            race_unsupported_reason(
                tp_size,
                False,
                serves.ARCH,
                deploy.num_speculative_tokens,
                config.vocab_size,
            )
            is None
        )
        for armed in ((False, True) if supported else (False,)):
            spec = RatioVerifySpec(True, True, synthetic_rates=rates, race_armed=armed)
            plan = bp.of_target_config(config, replace(deploy, ratio_spec=spec))
            assert plan.lm_head_keys and plan.lm_head_ratio_keys, tp_size
            yield plan


def _planned_keys() -> list:
    keys = []
    for plan in _plans():
        keys += [*plan.lm_head_keys, *plan.lm_head_ratio_keys]
    return list(dict.fromkeys(keys))


def _build_id(key) -> str:
    if isinstance(key, PicksBuild):
        return f"tp{key.tp_size}-rows{key.num_tokens}-picks"
    build = key.ratio
    variant = (build.filtered, build.has_per_req_top_k, build.has_per_req_top_p)
    return (
        f"tp{key.tp_size}-rows{key.num_tokens}-ratio"
        f"{''.join(str(int(v)) for v in variant)}"
        f"-block{int(build.block_verification)}-race-{build.race.value}"
    )


@pytest.mark.parametrize("key", _planned_keys(), ids=_build_id)
def test_every_planned_build_compiles_within_the_gate(key):
    assert target.arch() == serves.ARCH, target.arch()
    assert gate_refusal(key) is None


def _forced_keys():
    seen = set()
    for key in _planned_keys():
        if isinstance(key, RatioHeadBuild):
            variant = key.tp_size, key.ratio.race, key.ratio.filters
            if variant not in seen:
                seen.add(variant)
                rates = (0.5,) * (key.ratio.slots_per_req - 1)
                yield replace(key, ratio=replace(key.ratio, synthetic_rates=rates))


@pytest.mark.parametrize("key", list(_forced_keys()), ids=_build_id)
def test_forced_acceptance_compiles_within_the_gate(key):
    assert key.ratio.block_verification
    assert gate_refusal(key) is None


@pytest.mark.parametrize("forced", [False, True])
def test_anchor_after_eight_drafts_compiles_within_the_gate(forced):
    rates = (0.5,) * 8 if forced else None
    keys = [
        key
        for plan in _plans(8, rates)
        for key in plan.lm_head_ratio_keys
        if key.ratio.race is ratio_plan.RaceMode.ANCHOR and key.num_tokens == 9
    ]
    assert keys
    for key in keys:
        assert gate_refusal(key) is None
