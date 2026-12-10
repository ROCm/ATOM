# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""`TpRowShard.scatter_on` against `TpRowShard.scatter` at TP8, at Kimi-K3.1's
hidden width (7168 bf16) and row-tail step sizes: the same bits on every rank,
with GEMMs and a second reduce-scatter on the same communicator (as the routed
one in the row tail) running on the current stream meanwhile.

The input is dropped right after the call and the current stream then
allocates and fills same-sized blocks, so a block handed back to the
allocator before the wait would be overwritten. Requires 8 GPUs.
"""

import multiprocessing as mp
import time

import pytest
import torch

pytest.importorskip(
    "aiter.dist.parallel_state", reason="needs aiter", exc_type=ImportError
)

_WORLD = 8
_DIM = 7168
# The row floor, a padded step and a full 16K chunk.
_ROWS = (4096, 4101, 16384)


def _checks(rank):
    from atom.distributed.tp_rows import TpRowShard

    side = torch.cuda.Stream()
    weight = torch.randn(_DIM, _DIM, device="cuda", dtype=torch.bfloat16)
    differ = []
    for i, rows in enumerate(_ROWS):
        gen = torch.Generator(device="cuda").manual_seed(i * _WORLD + rank)
        x, y = torch.randn(2, rows, _DIM, generator=gen, device="cuda").bfloat16()
        shard = TpRowShard(rows, _WORLD, rank)
        want, want_y = shard.scatter(x.clone()), shard.scatter(y.clone())
        wait = shard.scatter_on(x, side)
        del x
        for _ in range(4):  # busy the current stream and churn its pool
            busy = torch.empty(rows, _DIM, device="cuda", dtype=torch.bfloat16)
            busy.fill_(float("nan"))
            busy = busy @ weight
            torch.empty_like(want).fill_(float("nan"))
        got_y = shard.scatter(y)
        got = wait()
        torch.cuda.synchronize()
        differ.append(
            sum(
                int((a.view(torch.int16) != b.view(torch.int16)).sum())
                for a, b in ((got, want), (got_y, want_y))
            )
        )
    return differ


def _rank(rank, init_method, results):
    from aiter.dist.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        ensure_model_parallel_initialized,
        get_tp_group,
        init_distributed_environment,
    )

    torch.cuda.set_device(rank)
    init_distributed_environment(
        world_size=_WORLD, rank=rank, distributed_init_method=init_method
    )
    ensure_model_parallel_initialized(_WORLD, 1)
    try:
        comm = get_tp_group().device_communicator
        nccl = None if comm is None else comm.pynccl_comm
        if nccl is None or nccl.disabled:
            results[rank] = "the TP group has no PyNccl communicator"
        else:
            results[rank] = _checks(rank)
    finally:
        torch.cuda.synchronize()
        get_tp_group().barrier()
        destroy_model_parallel()
        destroy_distributed_environment()


def test_scatter_on_side_stream_matches_scatter():
    if not torch.cuda.is_available() or torch.cuda.device_count() < _WORLD:
        pytest.skip(f"needs {_WORLD} GPUs")
    from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port

    init_method = get_distributed_init_method(get_ip(), get_open_port())
    ctx = mp.get_context("spawn")
    with ctx.Manager() as manager:
        results = manager.dict()
        procs = [
            ctx.Process(target=_rank, args=(r, init_method, results))
            for r in range(_WORLD)
        ]
        for proc in procs:
            proc.start()
        deadline = time.monotonic() + 300
        for proc in procs:
            proc.join(timeout=max(0.0, deadline - time.monotonic()))
        hung = [proc for proc in procs if proc.is_alive()]
        for proc in hung:  # never leave a rank behind for interpreter exit to join
            proc.terminate()
            proc.join(timeout=10)
            if proc.is_alive():
                proc.kill()
        assert not hung and all(proc.exitcode == 0 for proc in procs)
        for rank in range(_WORLD):
            assert results[rank] == [0] * len(_ROWS), (rank, results[rank])
