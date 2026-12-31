# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""What short MiniMax-M3 prefill steps launch, launched once when the server starts
(ATOM_M3_INDEX_SCORE_FLYDSL_STEP_ROWS).

FlyDSL compiles a kernel at its first launch: some 0.4 s each on a machine that has not
run it before, less where its cache on disk has it. The forwards of a start skip the
attention (a dummy run, `PagedAttentionImpl.forward_impl`), so the first short requests
would wait for the kernels of theirs.
"""

import functools
import itertools
import logging
import time
from types import SimpleNamespace

import numpy as np
import torch

from atom.model_ops.minimax_m3.index_topk import SPARSE_BLOCK_SIZE
from atom.model_ops.minimax_m3.sparse_attn import make_sparse_prefill_metadata

logger = logging.getLogger("atom")

#: The steps: each request's new tokens, and the blocks of every request's context. Among
#: them the scorer runs on its grid and by a plan, with workgroups of 128 rows and of 256,
#: the selector at each of its window widths, and the attention below and above the grid
#: from which aiter gives it v3.
STEPS = (
    ((256,), 250),
    ((128, 128, 128), 500),
    ((512,), 750),
    ((2048,), 1000),
    ((2304,), 1250),
    ((3072,), 1500),
)


@torch.inference_mode()
def warm_up(module, plan_scores, mxfp8_out: bool) -> None:
    """Run the attention of `STEPS` on ``module``, an indexed sparse attention whose
    caches are bound. Every block is the caches' first page, whatever that holds; only
    buffers of this call are written. ``plan_scores``: the builder's planner
    (`score_plan.score_planner`) or None; ``mxfp8_out``: the attention writes o_proj's
    MXFP8 input."""
    impl, began, device = module.impl, time.perf_counter(), module.k_cache.device
    ints = functools.partial(torch.tensor, dtype=torch.int32, device=device)
    zeros = functools.partial(torch.zeros, device=device)
    empty = functools.partial(torch.empty, device=device)
    for new, blocks in STEPS:
        rows, length = sum(new), blocks * SPARSE_BLOCK_SIZE
        lengths = [length] * len(new)
        step = make_sparse_prefill_metadata(
            cu_seqlens_q=ints([0, *itertools.accumulate(new)]),
            seq_lens=ints(lengths),
            block_table=zeros((len(new), blocks), dtype=torch.int32),
            slot_mapping=None,
            max_query_len=max(new),
            max_seq_len=length,
            num_prefills=len(new),
            num_prefill_tokens=rows,
            num_idx_heads=impl.num_kv_heads,
            score_plan=(
                plan_scores(np.array(new), np.array(lengths)) if plan_scores else None
            ),
        )
        heads = impl.num_heads
        out = {}
        if mxfp8_out:
            out["quantized_output"] = empty(
                (rows, heads, impl.head_dim), dtype=torch.float8_e4m3fn
            )
            out["output_scale"] = empty(
                (rows, heads * impl.head_dim // 32), dtype=torch.float8_e8m0fnu
            )
        impl._index_q = zeros(
            (rows, impl.num_kv_heads, impl.index_head_dim), dtype=torch.bfloat16
        )
        try:
            impl._sparse_prefill(
                zeros((rows, heads, impl.head_dim), dtype=torch.bfloat16),
                None,
                None,
                module.k_cache,
                module.v_cache,
                module.k_scale,
                module.v_scale,
                SimpleNamespace(
                    attn_metadata=SimpleNamespace(sparse_attention_metadata=step)
                ),
                **out,
            )
        finally:
            impl._index_q = None
    torch.cuda.synchronize()
    logger.info(
        "MiniMax-M3 short prefill steps: the attention of %d of them launched in %.1f s, "
        "none left to compile in a request (ATOM_M3_INDEX_SCORE_FLYDSL_STEP_ROWS)",
        len(STEPS),
        time.perf_counter() - began,
    )
