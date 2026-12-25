# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`dspark_markov_walk._markov_walk_kernel` compiled for gfx950 with no GPU,
at the Kimi-K3.1 DSpark draft's shapes (vocab 163840 over TP8, Markov rank
512, 7 positions) with the arguments plugin_poc's k3-markov-shard-provider
launches it with (option ``draft_markov_walk``), as `markov_walk` builds the
launch: one request and ``MAX_ROWS``, both W2 arms and the clock stamps; and
`walk_refusal`'s limits. Nothing in ATOM launches the kernel; its ids are
checked against the per-position chain on one and four GPUs by
tests/gpu/model_ops/test_dspark_markov_walk.py, and across 8 GPUs by
plugin_poc's op test (``op_tests/test_k3_markov_walk.py``)."""

import pytest
import torch

from compile_only.test_deepseek_v41_mono_step_meta_compile import _compile

VOCAB_SIZE, MARKOV_RANK, TP_SIZE, NUM_DRAFT = 163840, 512, 8, 7


@pytest.fixture(autouse=True)
def _own_cache(monkeypatch, tmp_path):
    # a cached code object would hide what the compiler says today
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))


@pytest.mark.parametrize(
    "num_rows, resident, trace",
    [
        (1, True, False),
        (4, True, False),
        (4, False, False),  # W2 streamed per position (`markov_logits_tile_of`)
        (1, True, True),  # the clock stamps
    ],
)
def test_walk_compiles_at_the_k3_draft_shapes(num_rows, resident, trace):
    from atom.model_ops import dspark_markov_walk as walk

    shard_size = VOCAB_SIZE // TP_SIZE
    # rank 3's slice of the gathered logits, as the provider walks it
    logits = torch.empty(num_rows, NUM_DRAFT, VOCAB_SIZE, dtype=torch.bfloat16)
    base = logits[..., 3 * shard_size : 4 * shard_size]
    anchors = torch.zeros(num_rows, dtype=torch.int64)
    out = torch.empty(num_rows, NUM_DRAFT + 1, dtype=torch.int64)
    # only the vocab stride of the Markov weights reaches the kernel
    w1 = torch.empty(16, MARKOV_RANK, dtype=torch.bfloat16)
    w2 = torch.empty(16, MARKOV_RANK, dtype=torch.bfloat16)
    addresses = torch.zeros(TP_SIZE, dtype=torch.int64)
    stamps = torch.zeros(1, dtype=torch.int64) if trace else None
    _, args, kwargs = walk._launch(
        base, anchors, out, w1, w2, 3 * shard_size, addresses, 3, resident, stamps
    )
    compiled = _compile(walk._markov_walk_kernel, args, kwargs)
    assert compiled.asm["hsaco"]


def test_walk_refuses_launches_past_its_limits():
    import triton

    from atom.model_ops import dspark_markov_walk as walk
    from atom.model_ops.dspark_markov_stage1 import BLOCK_V

    shard_size = VOCAB_SIZE // TP_SIZE
    tiles = triton.cdiv(shard_size, BLOCK_V)  # 160
    # the K3.1 draft's last rank on MI355X (256 CUs)
    assert walk.walk_refusal(walk.MAX_ROWS, VOCAB_SIZE, tiles, 256) is None
    assert "rows" in walk.walk_refusal(0, VOCAB_SIZE, tiles, 256)
    assert "rows" in walk.walk_refusal(walk.MAX_ROWS + 1, VOCAB_SIZE, tiles, 256)
    # ids stay below the no-hit code 2**18 - 1
    assert walk.walk_refusal(1, (1 << 18) - 1, tiles, 256) is None
    assert "ids" in walk.walk_refusal(1, 1 << 18, tiles, 256)
    assert "resident" in walk.walk_refusal(1, VOCAB_SIZE, tiles, tiles - 1)
    assert "resident" in walk.walk_refusal(1, VOCAB_SIZE, tiles, 0)  # a CU mask
    # the 128 KiB W2 tile at rank 512: gfx950's LDS holds it, gfx942's does not
    assert walk.walk_refusal(1, VOCAB_SIZE, tiles, 256, 128 << 10, 160 << 10) is None
    assert "LDS" in walk.walk_refusal(1, VOCAB_SIZE, tiles, 304, 128 << 10, 64 << 10)
    # out without the anchor column
    base = torch.empty(1, NUM_DRAFT, shard_size, dtype=torch.bfloat16)
    w = torch.empty(16, MARKOV_RANK, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="out"):
        walk._launch(
            base,
            torch.zeros(1, dtype=torch.int64),
            torch.empty(1, NUM_DRAFT, dtype=torch.int64),
            w,
            w,
            0,
            torch.zeros(TP_SIZE, dtype=torch.int64),
            0,
            True,
            None,
        )


def test_markov_walk_refuses_before_it_launches(monkeypatch):
    """`markov_walk`'s own checks, on CPU tensors: a CU mask refuses before
    any device query, and the ids end at the shard's ``vocab_start``."""
    from atom.model_ops import dspark_markov_walk as walk

    monkeypatch.setenv("HSA_CU_MASK", "0:0-15")
    shard_size = VOCAB_SIZE // TP_SIZE
    base = torch.empty(1, NUM_DRAFT, shard_size, dtype=torch.bfloat16)
    anchors = torch.zeros(1, dtype=torch.int64)
    out = torch.empty(1, NUM_DRAFT + 1, dtype=torch.int64)
    w = torch.empty(16, MARKOV_RANK, dtype=torch.bfloat16)
    addresses = torch.zeros(TP_SIZE, dtype=torch.int64)

    def walk_from(vocab_start):
        walk.markov_walk(
            base, anchors, out, w, w, vocab_start, addresses, 0, w2_resident=False
        )

    with pytest.raises(ValueError, match="usable CUs"):
        walk_from(7 * shard_size)
    # a shard of 20480 ids starting past 2**18 - 1 - 20480
    with pytest.raises(ValueError, match="ids"):
        walk_from((1 << 18) - shard_size)
