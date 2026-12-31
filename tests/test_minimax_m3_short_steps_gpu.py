# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_M3_INDEX_SCORE_FLYDSL_STEP_ROWS on gfx1250 with a plan of the scores
(ATOM_MINIMAX_M3_SCORE_PLAN): a step of short requests selects the blocks, in their order,
and writes the block table that it does without both, where aiter has workgroups of 128
rows by those too. And the start's launches (`short_steps.warm_up`) leave such steps no
kernel to compile, and the caches as they were."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("runs gfx1250 kernels; needs a GPU", allow_module_level=True)

from aiter.jit.utils.chip_info import get_gfx_runtime

if get_gfx_runtime() != "gfx1250":
    pytest.skip("the short steps' kernels are gfx1250's", allow_module_level=True)

import flydsl.compiler as flyc
from test_minimax_m3_block_topk_gpu import wide_prefill
from test_minimax_m3_last_layer_rows_gpu import SERVED, Rig

from atom.extensions import load_extensions
from atom.model_ops.minimax_m3 import index_topk, short_steps, sparse_attn_nvfp4
from atom.model_ops.minimax_m3.score_plan import score_planner

load_extensions()  # ATOM_EXTENSIONS names the extension, if one provides the scorer

pytestmark = pytest.mark.arch("gfx1250")

# [(new tokens, blocks of context)]
STEPS = {
    "one": [(1000, 1100)],  # an even number of 128-row tiles: on the grid
    "odd": [(300, 1300)],
    "several": [(128, 900), (64, 40), (300, 2000), (1, 700), (260, 1300)],
    "padded": [(341, 300 + 100 * i) for i in range(12)],
    "beside_a_long_one": [(2048, 1500), *[(128, 200 * i) for i in range(1, 8)]],
}


@pytest.fixture(autouse=True)
def switches(monkeypatch):
    for name, value in SERVED.items():
        monkeypatch.setenv(name, value)
    for name in (
        "TOPK_FLYDSL_PREFILL",
        "SCORE_FLYDSL_PREFILL",
        "SCORE_FLYDSL_MIN_ROWS",
    ):
        monkeypatch.delenv(f"ATOM_M3_INDEX_{name}", raising=False)
    monkeypatch.setenv("ATOM_MINIMAX_M3_SCORE_PLAN", "1")
    monkeypatch.setenv("ATOM_M3_INDEX_SCORE_FLYDSL_STEP_ROWS", "128")
    cached = (sparse_attn_nvfp4._prefill_reuse_impl, index_topk._fly_block_topk)
    for choice in cached:
        choice.cache_clear()
    yield
    for choice in cached:
        choice.cache_clear()


def planner():
    plan = score_planner("v4g_fp4", 4, torch.device("cuda"))
    return plan or pytest.skip("this aiter has no index_score_prefill_plan")


@pytest.mark.parametrize("step", STEPS)
@pytest.mark.parametrize("pages", [8192, 40])  # 40: ties at nearly every 16th place
def test_the_same_blocks(monkeypatch, step, pages):
    requests = STEPS[step]
    g = torch.Generator(device="cuda").manual_seed(len(requests))
    args, kw = wide_prefill(requests, pages, g)
    new, blocks = zip(*requests)
    plan = planner()(np.array(new), np.array(blocks) * 128 - 5)  # as wide_prefill's

    def run(**planned):
        out = index_topk.minimax_m3_index_topk(
            *args,
            emit_sparse_block_table=True,
            pages_per_block=1,
            block_page_stride=1,
            **kw,
            **planned,
        )
        torch.cuda.synchronize()
        return out

    got = run(score_plan=plan)
    monkeypatch.setenv("ATOM_M3_INDEX_SCORE_FLYDSL_STEP_ROWS", "0")
    for a, b in zip(got, run()):
        assert torch.equal(a, b)


@pytest.mark.parametrize("mxfp8", [True, False])
def test_nothing_left_to_compile(monkeypatch, mxfp8):
    built, compile_ = [], flyc.compile
    monkeypatch.setattr(
        flyc, "compile", lambda *a, **k: built.append(a) or compile_(*a, **k)
    )
    rig = Rig(pages=2)
    module = SimpleNamespace(impl=rig.impl, **vars(rig.cache["layer_0"]))
    pools = [plane.clone() for plane in rig.pools]
    short_steps.warm_up(module, planner(), mxfp8)
    assert all(torch.equal(a, b) for a, b in zip(pools, rig.pools))
    built.clear()
    others = [((300,), 120), ((700, 90), 640), ((1000,), 1490), ((130, 5, 260), 900)]
    monkeypatch.setattr(
        short_steps, "STEPS", [*others, ((2100,), 1101), ((4000,), 333)]
    )
    short_steps.warm_up(module, planner(), mxfp8)
    assert not built
