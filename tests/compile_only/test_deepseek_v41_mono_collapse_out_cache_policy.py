# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""DeepSeek-V4.1 mono's ``collapse_out`` loads the rows its own launch wrote
at device scope: the DSpark draft's one-request step at TP4 on the CI
deployment (``ci_deploy``), its builds as the plan keys them
(``StepPlan.collapse_out``), traced for gfx950 with no GPU, each 16-byte load
``ops.words4`` issues recorded with the functions it was called from. The
last stage's reduce (``layer_post.collapse_loads``) reloads the residual
streams and, through ``mhc_cols.seam_mixes``, the mixes other CTAs of the
launch wrote; a CU that read those lines earlier in the launch may hold them
stale, so each load is at the device policy (sc1 on gfx950). The step's
column gather reads the same rows a launch later: its ``seam_mixes`` and
``mhc_cols.settled8`` loads stay at the default policy."""

import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
from aiter.ops.flydsl.kernels import buffer_ops
from models.deepseek_v41 import ci_deploy

from atom.config import get_hf_config
from atom.model_ops.deepseek_v41.index_plane import FP4_MFMA
from atom.models.deepseek_v41.mono import build_plan as bp
from atom.models.deepseek_v41.mono.kernels import col_gather as cg
from atom.models.deepseek_v41.mono.kernels import layer as kl
from atom.models.deepseek_v41.mono.kernels import layer_post, mhc_cols
from atom.mono.device import ops
from atom.mono.runtime.compile import compile_kernels
from atom.mono.runtime.kernels import abi, launcher

# DeepSeek-V4.1-Flash's config.json, committed with the V4.1 test fixtures.
FLASH_CONFIG_DIR = Path(__file__).parents[1] / "models" / "deepseek_v41" / "fixtures"
# the functions a load's callers are told apart by (``watched_callers``)
WATCHED = (layer_post.collapse_loads, mhc_cols.seam_mixes, mhc_cols.settled8)
COLLAPSE_STREAMS = frozenset({"collapse_loads"})
COLLAPSE_MIXES = frozenset({"collapse_loads", "seam_mixes"})
GATHER_STREAMS = frozenset({"settled8"})
GATHER_MIXES = frozenset({"seam_mixes"})
LOAD_SIGNATURE = inspect.signature(buffer_ops.buffer_load)


def watched_callers(frame) -> frozenset:
    """The names of ``WATCHED``' functions on the stack from ``frame`` out."""
    codes = set()
    while frame is not None:
        codes.add(frame.f_code)
        frame = frame.f_back
    return frozenset(fn.__name__ for fn in WATCHED if fn.__code__ in codes)


@pytest.fixture
def words4_policies(monkeypatch):
    """The cache modifiers of the buffer loads ``ops.words4`` issues while a
    build traces, by the watched functions it was called from
    (``watched_callers``)."""
    policies = {}
    load = buffer_ops.buffer_load

    def record(*args, **kwargs):
        caller = inspect.currentframe().f_back
        if caller.f_code is ops.words4.__code__:
            bound = LOAD_SIGNATURE.bind(*args, **kwargs)
            bound.apply_defaults()
            policies.setdefault(watched_callers(caller), set()).add(
                bound.arguments["cache_modifier"]
            )
        return load(*args, **kwargs)

    monkeypatch.setattr(buffer_ops, "buffer_load", record)
    return policies


@pytest.fixture(scope="module")
def plan():
    """The DSpark draft's plan at TP4 on the CI deployment."""
    m = SimpleNamespace(
        bp=bp, fp4_mfma=FP4_MFMA, config=get_hf_config(str(FLASH_CONFIG_DIR))
    )
    return ci_deploy.plan(m, ci_deploy.DEPLOYS["tp4"], draft=True)


def traced(key):
    """``key``'s build compiled without a launch: FlyDSL traces every
    request before it looks the build up, a cached one too."""
    compile_kernels([(launcher(key), abi(key))])


def test_collapse_out_loads_its_launch_rows_at_device_scope(plan, words4_policies):
    """The build the step launches over its last stage's K2 (the layer kernel
    over it, or that K2 alone) loads the residual streams and the mixes at
    the device policy alone."""
    num_tokens = plan.block_rows
    assert plan.collapse_out(num_tokens)
    post = plan.stage_post_keys(num_tokens)[-1]
    (build,) = [
        key
        for key in plan.kernels(num_tokens)
        if key == post or (isinstance(key, kl.LayerBuild) and key.post == post)
    ]
    traced(build)
    assert words4_policies.get(COLLAPSE_STREAMS) == {ops.CM_DEV}
    assert words4_policies.get(COLLAPSE_MIXES) == {ops.CM_DEV}


def test_the_column_gather_loads_the_rows_at_the_default_policy(plan, words4_policies):
    """The same step's column gather (``col_gathers``) collapses the rows an
    earlier launch wrote: its streams and mixes at the default policy, none
    loaded by ``collapse_loads``."""
    num_tokens = plan.block_rows
    gather = plan.col_gathers(num_tokens)[cg.State.COLLAPSE]
    assert gather in plan.kernels(num_tokens)
    traced(gather)
    assert words4_policies.get(GATHER_STREAMS) == {0}
    assert words4_policies.get(GATHER_MIXES) == {0}
    assert not any("collapse_loads" in callers for callers in words4_policies)
