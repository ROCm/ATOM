# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""`EngramOp.forward` on 2 and 4 TP ranks: a step of up to
`ROW_SHARD_MAX_TOKENS` tokens computes each rank's rows of `wkv` and
all-gathers them, and its output equals the full `wkv` projection's. A larger
step keeps the full GEMM. Needs 2+ GPUs."""

import multiprocessing as mp
import time

import pytest
import torch

pytest.importorskip(
    "atom.model_ops.engram.device.layer",
    reason="EngramOp builds an AITER-backed layer",
    exc_type=ImportError,
)

_HIDDEN, _ENGRAM_HIDDEN, _HC = 64, 96, 3  # wkv: 96 -> 256 rows


def _forward_matches_full_wkv(rank, world):
    from atom.model_ops.engram.device.gate import engram_post_wkv
    from atom.model_ops.engram.device.layer import ROW_SHARD_MAX_TOKENS, EngramOp

    torch.manual_seed(0)  # the same weights and inputs on every rank
    op = EngramOp(
        layer_id=1, hidden_size=_HIDDEN, engram_hidden_size=_ENGRAM_HIDDEN, hc_mult=_HC
    ).cuda()
    op.wkv.weight.data.normal_(std=0.1)
    op.process_weights_after_loading()
    took = []  # whether each step's kv came from the gathered row slices
    sharded_wkv = op._row_sharded_wkv

    def spy(embeddings):
        kv = sharded_wkv(embeddings)
        took.append(kv is not None)
        return kv

    op._row_sharded_wkv = spy
    rows = []
    for tokens in (1, 7, ROW_SHARD_MAX_TOKENS, ROW_SHARD_MAX_TOKENS + 1):
        h = torch.randn(tokens, _HC, _HIDDEN, device="cuda")
        e = torch.randn(tokens, _ENGRAM_HIDDEN, dtype=torch.bfloat16, device="cuda")
        got = op(h, e)
        want = engram_post_wkv(h, op.wkv(e), op.gate_weight, None, op.norm_eps)
        rows.append((tokens, took[-1], torch.equal(got, want)))
    # This rank's view holds its 1/world of the rows.
    share = op.wkv.weight.shape[0] // world
    mine = torch.equal(
        op._wkv_local.weight, op.wkv.weight[rank * share : (rank + 1) * share]
    )
    return rows, mine


def _rank(rank, world, init_method, results):
    from aiter.dist.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        ensure_model_parallel_initialized,
        get_tp_group,
        init_distributed_environment,
    )

    torch.cuda.set_device(rank)
    init_distributed_environment(
        world_size=world, rank=rank, distributed_init_method=init_method
    )
    ensure_model_parallel_initialized(world, 1)
    try:
        results[rank] = _forward_matches_full_wkv(rank, world)
    finally:
        torch.cuda.synchronize()
        get_tp_group().barrier()
        destroy_model_parallel()
        destroy_distributed_environment()


@pytest.mark.parametrize("world", [2, 4])
def test_small_steps_gather_wkv_rows_across_ranks(world):
    if not torch.cuda.is_available() or torch.cuda.device_count() < world:
        pytest.skip(f"needs {world} GPUs")
    from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port

    from atom.model_ops.engram.device.layer import ROW_SHARD_MAX_TOKENS

    init_method = get_distributed_init_method(get_ip(), get_open_port())
    ctx = mp.get_context("spawn")
    with ctx.Manager() as manager:
        results = manager.dict()
        procs = [
            ctx.Process(target=_rank, args=(r, world, init_method, results))
            for r in range(world)
        ]
        for p in procs:
            p.start()
        deadline = time.monotonic() + 300
        for p in procs:
            p.join(timeout=max(0.0, deadline - time.monotonic()))
        hung = [p for p in procs if p.is_alive()]
        for p in hung:  # never leave a rank behind for interpreter exit to join
            p.terminate()
            p.join(timeout=10)
            if p.is_alive():
                p.kill()
        assert not hung and all(p.exitcode == 0 for p in procs)
        # (tokens, took the gathered rows, output == the full wkv's) per step,
        # and whether each rank's view holds its own rows.
        steps = [(n, True, True) for n in (1, 7, ROW_SHARD_MAX_TOKENS)]
        steps.append((ROW_SHARD_MAX_TOKENS + 1, False, True))
        assert dict(results) == {r: (steps, True) for r in range(world)}
