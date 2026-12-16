# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Simulated TP ranks for the Qwen3.8-Flash-Next sequence-parallel tests: one
thread per rank in this process, their collectives meeting at a barrier
(tests/test_qwen4_exp_sequence_parallel.py on the CPU, and
tests/gpu/test_qwen4_exp_sequence_parallel.py, every rank on one GPU)."""

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import torch


class _Collectives:
    """In-process TP group: one thread per rank, collectives meet at a barrier.
    A rank that raises breaks the barrier (`simulated_ranks`), so the others stop
    waiting for it; no rank waits on a clock, which a slow first JIT would miss."""

    def __init__(self, world: int) -> None:
        self.world = world
        self.barrier = threading.Barrier(world)
        self.slots = [None] * world

    def _exchange(self, rank: int, x: torch.Tensor) -> list[torch.Tensor]:
        self.slots[rank] = x
        self.barrier.wait()
        inputs = list(self.slots)
        self.barrier.wait()
        return inputs

    def group(self, rank: int):
        """aiter's GroupCoordinator for `rank`; SP must ask for its custom
        collectives."""

        def all_gather(x, use_custom=False, dim=0):
            assert use_custom and dim == 0 and x.is_contiguous()
            return torch.cat(self._exchange(rank, x))

        def reduce_scatter_tensor(x, use_custom=True, dim=0):
            assert use_custom and dim == 0 and x.shape[0] % self.world == 0
            total = torch.stack(self._exchange(rank, x)).sum(0)
            return total.chunk(self.world)[rank].clone()

        return SimpleNamespace(
            all_gather=all_gather,
            reduce_scatter_tensor=reduce_scatter_tensor,
            device_communicator=SimpleNamespace(
                ca_comm=SimpleNamespace(
                    disabled=False,
                    should_custom_ag=lambda x: True,
                    should_custom_rs=lambda x, dim: True,
                )
            ),
        )


def simulated_ranks(monkeypatch, qwen4_exp, tp_rows):
    """`run(world, fn)` runs `fn(rank)` on `world` simulated TP ranks of the
    given `atom.models.qwen4_exp` and `atom.distributed.tp_rows` modules;
    outside `run` the TP world size is 1."""
    monkeypatch.setenv("ATOM_USE_CUSTOM_ALL_GATHER", "1")
    local = threading.local()
    monkeypatch.setattr(tp_rows, "get_tp_group", lambda: local.group)
    monkeypatch.setattr(qwen4_exp, "get_tensor_model_parallel_rank", lambda: local.rank)
    monkeypatch.setattr(
        qwen4_exp,
        "get_tensor_model_parallel_world_size",
        lambda: getattr(local, "world", 1),
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    def run(world, fn):
        collectives = _Collectives(world)

        def on_rank(rank):
            local.rank, local.world = rank, world
            local.group = collectives.group(rank)
            try:
                return fn(rank)
            except BaseException:
                collectives.barrier.abort()
                raise

        with ThreadPoolExecutor(world) as pool:
            return list(pool.map(on_rank, range(world)))

    return run
