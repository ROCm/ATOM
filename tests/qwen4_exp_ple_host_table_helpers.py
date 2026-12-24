# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The PLE n-gram table both halves of its tests load, address and sync
(tests/test_qwen4_exp_ple_host_table.py on the CPU, and
tests/gpu/test_qwen4_exp_ple_host_table.py against the kernel): its shape,
`PleHostTable` as the shard loader fills it, and the runner and the weight
updater that release, resume and sync it."""

import torch
from conftest import atom_config_double

from atom.model_ops.qwen4_exp.ple_host_table import PleHostTable
from atom.rollout.memory_manager import MemoryManagerMixin
from atom.rollout.weight_updater import WeightUpdaterMixin
from atom.utils.selector import Family

DIM = 160
SHARD_ROWS = 37
NUM_SHARDS = 6
# The last shard is short, like a checkpoint whose padded table is not a
# multiple of the shard width.
TABLE_ROWS = SHARD_ROWS * NUM_SHARDS - 5


def _table(dtype=torch.bfloat16, rows=TABLE_ROWS):
    gen = torch.Generator().manual_seed(0)
    return torch.randn(rows, DIM, generator=gen).to(dtype)


def _shards(table):
    return list(table.split(SHARD_ROWS))


def _probe_ids(rows, count=512):
    """Random ids plus every edge: first/last row, each side of every shard
    boundary, and the padded tail."""
    gen = torch.Generator().manual_seed(1)
    edges = {0, rows - 1, rows - 2}
    for shard in range(1, -(-rows // SHARD_ROWS)):
        edges |= {shard * SHARD_ROWS - 1, shard * SHARD_ROWS}
    ids = torch.cat(
        [torch.tensor(sorted(edges)), torch.randint(0, rows, (count,), generator=gen)]
    )
    return ids.to(torch.int64)


def _bitwise_equal(a, b):
    return torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def _load(table, host, start=0, end=TABLE_ROWS, shards=None):
    """What the shard loader hands over: each shard's overlap with the rank."""
    for index, shard in enumerate(_shards(table) if shards is None else shards):
        first = index * SHARD_ROWS
        lo, hi = max(first, start), min(first + shard.shape[0], end)
        if lo < hi:
            host.load_rows(index, lo, shard[lo - first : hi - first])


def _weight(dtype=torch.bfloat16):
    """The module's placeholder parameter: `[0, dim]`, on the CPU."""
    return torch.nn.Parameter(torch.empty(0, DIM, dtype=dtype), requires_grad=False)


def _host(start=0, end=TABLE_ROWS, dtype=torch.bfloat16, device="cpu"):
    return PleHostTable(
        start, end, _weight(dtype), SHARD_ROWS, torch.device(device), "ple"
    )


def _runner(model, device="cpu"):
    class _Runner(MemoryManagerMixin, WeightUpdaterMixin):
        pass

    runner = _Runner()
    runner._init_memory_manager()
    runner._init_weight_updater()
    runner.model, runner.device, runner.label = model, torch.device(device), "ple"
    runner.enforce_eager = True
    return runner


def _updater(model, device="cpu"):
    class _Updater(WeightUpdaterMixin):
        label, rank, world_size = "ple", 0, 1
        config = atom_config_double()
        attn_family = Family.MHA

        def clear_kv_cache(self):
            pass

    updater = _Updater()
    updater.model, updater.device = model, torch.device(device)
    updater._init_weight_updater()
    return updater
