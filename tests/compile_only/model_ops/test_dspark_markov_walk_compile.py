# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`dspark_markov_walk._markov_walk_kernel` compiled for gfx950 with no GPU,
at the Kimi-K3.1 DSpark draft's shapes (vocab 163840 over TP8, Markov rank
512, 7 positions) with the arguments plugin_poc's k3-markov-shard-provider
launches it with (option ``draft_markov_walk``): one request and
``MAX_ROWS``, both wait arms, both W2 arms and the clock stamps. Nothing in
ATOM launches the kernel; its ids are checked against the per-position chain
on one GPU by tests/gpu/model_ops/test_dspark_markov_walk.py, and across 8
GPUs by plugin_poc's op test (``op_tests/test_k3_markov_walk.py``)."""

import pytest
import torch

from compile_only.test_deepseek_v41_mono_step_meta_compile import _compile

VOCAB_SIZE, MARKOV_RANK, TP_SIZE, NUM_DRAFT = 163840, 512, 8, 7


@pytest.fixture(autouse=True)
def _own_cache(monkeypatch, tmp_path):
    # a cached code object would hide what the compiler says today
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))


@pytest.mark.parametrize(
    "num_rows, poll_loads, resident, trace",
    [
        (1, False, True, False),
        (4, False, True, False),
        (1, True, True, False),
        (4, True, True, False),
        (4, True, False, False),  # W2 streamed per position (`markov_logits_tile_of`)
        (1, True, True, True),  # the clock stamps
    ],
)
def test_walk_compiles_at_the_k3_draft_shapes(num_rows, poll_loads, resident, trace):
    import triton

    from atom.model_ops import dspark_markov_walk as walk
    from atom.model_ops.dspark_markov_stage1 import (
        BLOCK_K,
        BLOCK_V,
        markov_launch_geometry,
    )

    assert num_rows <= walk.MAX_ROWS
    shard_size = VOCAB_SIZE // TP_SIZE
    num_tiles = triton.cdiv(shard_size, BLOCK_V)
    # rank 3's slice of the gathered logits, as the provider walks it
    logits = torch.empty(num_rows, NUM_DRAFT, VOCAB_SIZE, dtype=torch.bfloat16)
    base = logits[..., 3 * shard_size : 4 * shard_size]
    anchors = torch.zeros(num_rows, dtype=torch.int64)
    out = torch.empty(num_rows, NUM_DRAFT + 1, dtype=torch.int64)
    # only the vocab stride of the Markov weights reaches the kernel
    w1 = torch.empty(16, MARKOV_RANK, dtype=torch.bfloat16)
    w2 = torch.empty(16, MARKOV_RANK, dtype=torch.bfloat16)
    addresses = torch.zeros(TP_SIZE, dtype=torch.int64)
    geometry = markov_launch_geometry(num_rows, shard_size)
    args = (
        base,
        anchors,
        out,
        w1,
        w2,
        addresses,
        addresses,
        3,
        num_rows,
        NUM_DRAFT,
        shard_size,
        MARKOV_RANK,
        num_tiles,
        base.stride(0),
        base.stride(1),
        anchors.stride(0),
        out.stride(0),
        w1.stride(0),
        w2.stride(0),
        3 * shard_size,
    )
    kwargs = {
        "MBOX": walk._HEAD_WORDS,
        "NR": TP_SIZE,
        "NR_P2": TP_SIZE,
        "MAXR": walk.MAX_ROWS,
        "ROWS": triton.next_power_of_2(num_rows),
        "BLOCK_ROW": geometry.block_row,
        "BLOCK_V": BLOCK_V,
        "BLOCK_K": BLOCK_K,
        "BLOCK_TILE": triton.next_power_of_2(num_tiles),
        "RANK_P2": MARKOV_RANK,
        "W2_RESIDENT": resident,
        "TRACE": trace,
        "POLL_LOADS": poll_loads,
        "num_warps": geometry.num_warps,
        "num_stages": 2,
    }
    compiled = _compile(walk._markov_walk_kernel, args, kwargs)
    assert compiled.asm["hsaco"]
