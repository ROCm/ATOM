# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Paged attention over a step's padded height keeps every padded row: the
GPU half of ``tests/test_model_runner_decode_padding.py``."""

import aiter
import pytest
import torch


@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize(
    "query_lens", [(1,), (1, 1), (1, 1, 1), (3,), (3, 3, 3), (1, 3)]
)
def test_pa_preserves_complete_padded_layout(query_lens, capture):
    """Zero-context rows belong to the output; the guard starts after them."""
    # base_attention imports attention_mla, whose Triton kernels probe the GPU
    # arch at import: imported here so the module collects without a GPU.
    from atom.model_ops.base_attention import run_pa_fwd_asm

    padded = 4
    scheduled = sum(query_lens)
    max_qlen = max(query_lens)
    running = 9 if query_lens == (1, 3) else padded * max_qlen
    q = torch.zeros((running, 32, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.ones((32, 8, 8, 16, 16), device="cuda", dtype=aiter.dtypes.fp8)
    v = torch.ones((32, 8, 1, 128, 16), device="cuda", dtype=aiter.dtypes.fp8)
    scale = torch.ones((32, 8, 16), device="cuda")
    blocks = torch.arange(32, device="cuda", dtype=torch.int32).repeat(padded, 1)
    lengths = torch.tensor(
        [284] * len(query_lens) + [0] * (padded - len(query_lens)),
        device="cuda",
        dtype=torch.int32,
    )
    cu = torch.tensor(
        [0, *query_lens, *([0] * (padded - len(query_lens)))],
        device="cuda",
        dtype=torch.int32,
    ).cumsum(0, dtype=torch.int32)
    storage = torch.full((running + 1, 32, 128), 123, device="cuda", dtype=q.dtype)
    output = storage[:running]

    def run():
        return run_pa_fwd_asm(
            q,
            k,
            v,
            blocks,
            lengths,
            scale,
            scale,
            out=output,
            qo_indptr=cu,
            max_qlen=max_qlen,
        )

    run()
    if capture:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        storage.fill_(123)
        graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(output[:scheduled], torch.ones_like(output[:scheduled]))
    assert torch.all(storage[running:] == 123)
    assert blocks.shape[0] == lengths.shape[0] == padded
    assert cu.shape[0] == padded + 1
