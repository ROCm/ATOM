# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Which V4.1 mono target widths run token parallel and which shard: at TP4
the 12-row width runs token parallel, as 24-48 rows do. Sharded, its K1 alone
spills scratch, which no lean rebuild leaves out, so the width was refused and
two-request steps took the original path."""

import os

import pytest
from conftest import require_gpu_stack

require_gpu_stack("flydsl")

from atom.config import get_hf_config
from atom.models.deepseek_v41.mono import build_plan as bp

FLASH = "/mnt/DeepSeek-V4.1-Flash"
# target verify widths: 1-8 requests of 6 rows (5 draft tokens + 1)
TARGET_WIDTHS = [6 * n for n in range(1, 9)]


@pytest.fixture(scope="module")
def flash_config():
    if not os.path.exists(os.path.join(FLASH, "config.json")):
        pytest.skip(f"{FLASH}/config.json not readable")
    return get_hf_config(FLASH)


def _plan(config, tp: int) -> bp.StepPlan:
    return bp.of_target_config(config, bp.Deploy(tp=tp, max_model_len=65536))


def test_tp4_layer_kernel_12_rows_run_token_parallel(flash_config):
    plan = _plan(flash_config, 4)
    assert plan.tok_par(12)
    # and so do not shard: the sharded 12-row K1 is the build that spills
    assert not plan.shard(12)


@pytest.mark.parametrize("s", TARGET_WIDTHS)
def test_tp4_layer_kernel_widths(flash_config, s):
    # one request (6 rows) stays sharded; every other width a multiple of
    # the TP size runs token parallel (18, 30, 42 rows are not)
    assert _plan(flash_config, 4).tok_par(s) == (s >= 12 and s % 4 == 0)


def test_tp2_never_runs_token_parallel(flash_config):
    # token parallel never paid at TP2
    assert 2 not in bp.LAYER_TOK_PAR_FROM
    plan = _plan(flash_config, 2)
    assert not any(plan.tok_par(s) for s in TARGET_WIDTHS if s <= plan.max_rows)


@pytest.mark.parametrize("s", range(1, 49))
def test_tp8_token_parallel_from_its_threshold(flash_config, s):
    # a multiple of the TP size from the threshold runs token parallel and so
    # does not shard; of the served widths only 48 rows
    plan = _plan(flash_config, 8)
    want = s >= bp.LAYER_TOK_PAR_FROM[8] and s % 8 == 0
    assert plan.tok_par(s) == want
    assert plan.shard(s) == (not want)
