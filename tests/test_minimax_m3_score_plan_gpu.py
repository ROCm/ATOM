# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_MINIMAX_M3_SCORE_PLAN on gfx1250, where aiter's scorer or an extension's takes a plan: launched
by the step's plan the prefill index scorer leaves the bytes it leaves on its grid in the
whole score buffer, those no request owns included, and the indexer behind it selects the
same blocks in the same order and writes the same block table and token counts. On steps of
requests of very different lengths, down to 2048 queries and up to 1M tokens of context.
"""

import itertools

import numpy as np
import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("runs the gfx1250 index scorer; needs a GPU", allow_module_level=True)

from aiter.jit.utils.chip_info import get_gfx_runtime

if get_gfx_runtime() != "gfx1250":
    pytest.skip("the planned scorer is gfx1250's", allow_module_level=True)

from atom.extensions import load_extensions
from atom.model_ops import ext_kernels
from atom.model_ops.minimax_m3 import index_topk
from atom.model_ops.minimax_m3.score_plan import score_planner

load_extensions()  # ATOM_EXTENSIONS names the extension, if one provides the scorer
index_score_prefill = ext_kernels.aiter("ops.flydsl.index_score_prefill")

pytestmark = pytest.mark.arch("gfx1250")

UNWRITTEN = 0x7FC12345  # a NaN no score is
# [(new tokens, tokens before them)]
STEPS = {
    "one_of_nine_tiles": [(2200, 70000)],
    "two": [(4096, 128), (300, 200000)],
    # The scorer runs for these where aiter would take its fused scorer + top-16.
    "small_and_long": [(2100, 300000), (700, 20000)],
    "past_512K_tokens": [(2200, 560000), (900, 1000), (2048, 90000)],
    "1M_tokens": [(2048, 1046528), (1800, 100)],
    "seven": [
        (3000, 25000),
        (37, 66000),
        (0, 500),
        (2816, 0),
        (255, 144000),
        (1, 9),
        (5000, 38000),
    ],
    "sixteen": [(37 + 401 * i, 8000 * (i * 5 % 16)) for i in range(16)],
}


@pytest.fixture(autouse=True)
def switches(monkeypatch):
    """The plan and the one-wave-a-row selector on, the rest of the indexer at its
    defaults."""
    monkeypatch.setenv("ATOM_MINIMAX_M3_SCORE_PLAN", "1")
    monkeypatch.setenv("ATOM_MINIMAX_M3_FLY_BLOCK_TOPK", "1")
    for name in (
        "TOPK_FLYDSL_PREFILL",
        "SCORE_FLYDSL_PREFILL",
        "SCORE_FLYDSL_MIN_ROWS",
    ):
        monkeypatch.delenv(f"ATOM_M3_INDEX_{name}", raising=False)
    index_topk._fly_block_topk.cache_clear()
    yield
    index_topk._fly_block_topk.cache_clear()


@pytest.mark.parametrize(
    "step, heads",  # one index head: a rank of TP4
    [*((step, 4) for step in STEPS), ("seven", 1), ("sixteen", 1)],
)
def test_the_same_scores_and_selection(monkeypatch, step, heads):
    new, before = zip(*STEPS[step])
    seq = [n + b for n, b in zip(new, before)]
    planner = score_planner("v4g_fp4", heads, torch.device("cuda"))
    assert planner, "this aiter has no index_score_prefill_plan"
    plan = planner(np.array(new), np.array(seq))
    assert plan is not None

    g = torch.Generator(device="cuda").manual_seed(len(new))

    def ints(values):
        return torch.tensor(values, dtype=torch.int32, device="cuda")

    def codes(low, high, *shape):
        return torch.randint(low, high, shape, generator=g, device="cuda").byte()

    pages, blocks = 5000, -(-max(seq) // 128)
    table = torch.randint(0, pages, (len(new), blocks), generator=g, device="cuda")
    query = torch.randn(sum(new), heads, 128, generator=g, device="cuda").bfloat16()
    lens = [
        (b + torch.arange(n, device="cuda")) // 128 + 1 for n, b in zip(new, before)
    ]
    starts = ints([0, *itertools.accumulate(new)])
    args = (query, codes(0, 256, pages, 128, 64), table.int(), starts, ints(seq))
    args += (ints(before), max(new), max(seq), 16, 0, 1, heads, 128**-0.5)
    kw = {
        "emit_sparse_block_table": True,
        "pages_per_block": 1,
        "block_page_stride": 1,
        "n_valid_column_per_row": torch.cat(lens * heads).int(),
        "index_kv_scale": codes(0x20, 0x40, pages, 128, 8),
    }
    launch, runs = index_score_prefill.index_score_prefill_nvfp4, []

    def scorer(*a, plan=None):
        """aiter's, over a buffer that shows what it does not write."""
        scores = a[3].view(torch.int32)
        scores.fill_(UNWRITTEN)
        launch(*a, plan=plan)
        runs.append((plan, scores.clone()))

    monkeypatch.setattr(index_score_prefill, "index_score_prefill_nvfp4", scorer)
    got = index_topk.minimax_m3_index_topk(*args, **kw, score_plan=plan)
    want = index_topk.minimax_m3_index_topk(*args, **kw)
    (used, planned), (none, on_grid) = runs
    assert used is plan and none is None
    assert torch.equal(planned, on_grid) and (planned != UNWRITTEN).any()
    for a, b in zip(got, want):
        assert torch.equal(a, b)
