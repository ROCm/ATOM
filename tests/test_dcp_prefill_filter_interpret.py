# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The DCP sparse-prefill owned-slot filter (both passes and the scan) under
the Triton interpreter, on CPU tensors: a host with Triton and no GPU runs the
production kernels. The expected slots are the write side's placement as
test_dcp_sparse_filter.py's vectorized reference states it (that file checks
the formula against `_dcp_round_robin_slot` on a GPU)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("triton", reason="the filter kernels need Triton")

ROOT = Path(__file__).resolve().parents[1]
WORLD, PAGE, TOPK, INTERLEAVE = 4, 16, 96, 2  # TOPK is not a power of two

CHILD = """
import json, sys
import numpy as np, torch
from atom.model_ops.dcp_ops import triton_filter_and_convert_dcp_index_prefill
case = json.loads(sys.stdin.read())
bid = torch.tensor(case["bid"], dtype=torch.int32)
topk = torch.tensor(case["topk"], dtype=torch.int32)
bt = torch.tensor(case["block_table"], dtype=torch.int32)
n = len(case["bid"])
res = {}
for rank in range(case["world"]):
    out = torch.full((n * case["topk_width"],), -7, dtype=torch.int32)
    indptr = torch.full((n + 1,), -7, dtype=torch.int32)
    counts = torch.full((n,), -7, dtype=torch.int32)
    triton_filter_and_convert_dcp_index_prefill(
        n, bid, topk, bt, rank, case["world"], case["page"],
        out_kv_indptr=indptr, owned_counts=counts,
        NUM_TOPK_TOKENS=case["topk_width"], out=out,
        cp_kv_cache_interleave_size=case["interleave"],
    )
    res[rank] = [indptr.tolist(), counts.tolist(), out.tolist()]
print(json.dumps(res))
"""


def _case(seed=3):
    rng = np.random.default_rng(seed)
    bid = np.array([0] * 9 + [1] * 14 + [-1] * 3, dtype=np.int32)  # 3 pad rows
    ctx = 600
    topk = rng.integers(0, ctx, size=(bid.size, TOPK), dtype=np.int32)
    tail = rng.integers(0, TOPK, size=bid.size)
    topk[np.arange(TOPK)[None, :] >= tail[:, None]] = -1  # -1 tails, some empty
    blocks = ctx // (PAGE * WORLD) + 1
    block_table = rng.permutation(2 * blocks).reshape(2, blocks).astype(np.int32)
    return bid, topk, block_table


def _expected(bid, topk, block_table, rank):
    valid = (topk >= 0) & (bid[:, None] >= 0)
    pos = np.where(valid, topk, 0).astype(np.int64)
    owned = valid & ((pos // INTERLEAVE) % WORLD == rank)
    local = (pos // (INTERLEAVE * WORLD)) * INTERLEAVE + pos % INTERLEAVE
    req = np.maximum(bid, 0)[:, None]
    slot = block_table[req, pos // (PAGE * WORLD)] * PAGE + local % PAGE
    return [slot[t][owned[t]].tolist() for t in range(bid.size)]


def test_filter_under_the_interpreter():
    bid, topk, block_table = _case()
    case = {
        "bid": bid.tolist(),
        "topk": topk.tolist(),
        "block_table": block_table.tolist(),
        "world": WORLD,
        "page": PAGE,
        "topk_width": TOPK,
        "interleave": INTERLEAVE,
    }
    run = subprocess.run(
        [sys.executable, "-c", CHILD],
        input=json.dumps(case),
        env={
            **os.environ,
            "TRITON_INTERPRET": "1",
            "HIP_VISIBLE_DEVICES": "",
            "PYTHONPATH": f"{ROOT}{os.pathsep}{os.environ.get('PYTHONPATH', '')}",
        },
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-4000:]
    res = json.loads(run.stdout.strip().splitlines()[-1])
    claimed = np.zeros(bid.size, dtype=np.int64)
    for rank in range(WORLD):
        indptr, counts, out = res[str(rank)]
        want = _expected(bid, topk, block_table, rank)
        assert counts == [len(w) for w in want]
        # A row this rank owns nothing of keeps one dummy slot (count 0).
        assert (
            indptr
            == np.concatenate([[0], np.cumsum([max(len(w), 1) for w in want])]).tolist()
        )
        for t, w in enumerate(want):
            assert out[indptr[t] : indptr[t + 1]] == (w or [0]), (rank, t)
        claimed += np.asarray(counts)
    # The ranks partition each row's valid candidates.
    assert claimed.tolist() == (
        ((topk >= 0) & (bid[:, None] >= 0)).sum(axis=1).tolist()
    )
