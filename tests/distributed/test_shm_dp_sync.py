# SPDX-License-Identifier: MIT
"""Unit tests for lock-free /dev/shm and 2-level hierarchical DP metadata sync."""

from __future__ import annotations

import glob
import os
import socket

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from atom.distributed.shm_dp_sync import (
    MAX_RANKS,
    ShmDPChannel,
    _build_shm_path,
    is_real_process_group,
    try_get_shm_dp_channel,
)
from atom.utils import envs
from atom.utils.distributed.utils import (
    stateless_destroy_torch_distributed_process_group,
    stateless_init_torch_distributed_process_group,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _worker_parity(rank: int, world_size: int, port: int, force_hier_nodes: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        cpu_pg = dist.new_group(list(range(world_size)), backend="gloo")
        tag = f"dp{world_size}_h{force_hier_nodes}"
        ch_ag = ShmDPChannel(f"{tag}_ag", cpu_pg, force_hier_nodes=force_hier_nodes)
        ch_max = ShmDPChannel(f"{tag}_max", cpu_pg, force_hier_nodes=force_hier_nodes)
        ch_sum = ShmDPChannel(f"{tag}_sum", cpu_pg, force_hier_nodes=force_hier_nodes)

        assert ch_ag.hierarchical == (force_hier_nodes > 1)

        # Wait for every rank (including all node leaders in hier mode) to finish
        # post-init os.unlink before inspecting /dev/shm.
        dist.barrier(group=cpu_pg)
        if rank == 0:
            leftover = glob.glob(f"/dev/shm/atom_dp*{tag}*mp{port}*")
            assert leftover == [], f"Leaked /dev/shm files after init: {leftover}"

        for step in range(1, 51):
            for n_fields in (5, 6, 9, 10):
                loc_i32 = np.array(
                    [
                        step * 17 + rank,
                        (rank + step) % 64,
                        (rank + step) % 2,
                        1 if (rank == 0 and step % 5 == 0) else 0,
                        rank * 3 + (step % 3),
                        step % 2,
                        1,
                        100 + rank,
                        200 + step,
                        rank + 1,
                    ][:n_fields],
                    dtype=np.int32,
                )
                t_i32 = torch.from_numpy(loc_i32.copy())
                gathered = [torch.empty_like(t_i32) for _ in range(world_size)]
                dist.all_gather(gathered, t_i32, group=cpu_pg)
                ref_ag = torch.stack(gathered, dim=1).numpy()
                got_ag = ch_ag.all_gather_i32_colmajor(loc_i32, n_fields)
                assert np.array_equal(ref_ag, got_ag), f"AG mismatch at step={step}"

            loc_max = np.array(
                [
                    (rank + step) % 2,
                    1 if (step == 13 and rank == world_size - 1) else 0,
                    0,
                    rank % 2,
                    -(step + rank),
                    rank * 100 - step,
                    7,
                    (1 << 40) + rank,
                ],
                dtype=np.int64,
            )
            for n_elems in (5, 8):
                t_max = torch.from_numpy(loc_max[:n_elems].copy())
                dist.all_reduce(t_max, op=dist.ReduceOp.MAX, group=cpu_pg)
                got_max = ch_max.all_reduce_max_i64(loc_max[:n_elems], n_elems)
                assert np.array_equal(t_max.numpy(), got_max), f"MAX mismatch at step={step}"

            loc_sum = (torch.arange(32, dtype=torch.int64) - 10) * (rank + 1) + step
            ref_sum = loc_sum.clone()
            dist.all_reduce(ref_sum, op=dist.ReduceOp.SUM, group=cpu_pg)
            ch_sum.all_reduce_sum_i64_inplace(loc_sum)
            assert torch.equal(ref_sum, loc_sum), f"SUM mismatch at step={step}"

        ch_ag.close()
        ch_max.close()
        ch_sum.close()
        dist.barrier(group=cpu_pg)
        if rank == 0:
            leftover = glob.glob(f"/dev/shm/atom_dp*{tag}*mp{port}*")
            assert leftover == [], f"Leaked /dev/shm files after close: {leftover}"
    finally:
        dist.destroy_process_group()


def _worker_stateless(rank: int, world_size: int, port: int, base_val: int) -> None:
    os.environ["MASTER_PORT"] = str(port)
    pg = stateless_init_torch_distributed_process_group(
        "127.0.0.1", port, rank, world_size, backend="gloo"
    )
    try:
        assert is_real_process_group(pg)
        ch = ShmDPChannel("stateless_shared", pg)
        for s in range(1, 21):
            loc = np.array([base_val + rank + s, rank * 2, s % 2, 0, 1], dtype=np.int32)
            out = ch.all_gather_i32_colmajor(loc, 5)
            expected = np.array([base_val + r + s for r in range(world_size)], dtype=np.int32)
            assert np.array_equal(out[0], expected), f"Expected {expected}, got {out[0]}"
        ch.close()
    finally:
        stateless_destroy_torch_distributed_process_group(pg)


def test_shm_dp2_parity_and_cleanup() -> None:
    port = _free_port()
    mp.spawn(_worker_parity, args=(2, port, 0), nprocs=2, join=True)
    assert glob.glob(f"/dev/shm/atom_dp*mp{port}*") == []


def test_shm_dp4_parity_and_cleanup() -> None:
    port = _free_port()
    mp.spawn(_worker_parity, args=(4, port, 0), nprocs=4, join=True)
    assert glob.glob(f"/dev/shm/atom_dp*mp{port}*") == []


def test_hier_dp16_4x4_parity_and_cleanup() -> None:
    port = _free_port()
    mp.spawn(_worker_parity, args=(16, port, 4), nprocs=16, join=True)
    assert glob.glob(f"/dev/shm/atom_dp*mp{port}*") == []


def test_multi_instance_non_collision() -> None:
    port_a = _free_port()
    port_b = _free_port()
    while port_b == port_a:
        port_b = _free_port()
    p_a = mp.spawn(_worker_stateless, args=(2, port_a, 1000), nprocs=2, join=False)
    p_b = mp.spawn(_worker_stateless, args=(2, port_b, 5000), nprocs=2, join=False)
    while not p_a.join(timeout=60):
        pass
    while not p_b.join(timeout=60):
        pass
    assert glob.glob(f"/dev/shm/atom_dp*mp{port_a}*") == []
    assert glob.glob(f"/dev/shm/atom_dp*mp{port_b}*") == []


def test_shm_path_isolation_tags(monkeypatch: pytest.MonkeyPatch) -> None:
    class _StubPG:
        group_name = "dp_group:0"

    monkeypatch.setenv("MASTER_PORT", "30400")
    p1 = _build_shm_path("ubatch_meta", _StubPG())
    monkeypatch.setenv("MASTER_PORT", "30401")
    p2 = _build_shm_path("ubatch_meta", _StubPG())
    uid = os.getuid() if hasattr(os, "getuid") else 0
    assert "mp30400" in p1
    assert "mp30401" in p2
    assert f"u{uid}" in p1
    assert p1 != p2


def test_safe_fallback_on_init_failure() -> None:
    class _OversizedPG:
        group_name = "bad"

        def size(self) -> int:
            return MAX_RANKS + 1

        def rank(self) -> int:
            return 0

    assert is_real_process_group(_OversizedPG()) is False
    assert try_get_shm_dp_channel("oversized", _OversizedPG()) is None
    assert try_get_shm_dp_channel("oversized", _OversizedPG()) is None


def test_dp_sync_backend_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ATOM_DP_SYNC_BACKEND", raising=False)
    monkeypatch.delenv("ATOM_DP_SYNC_VERIFY", raising=False)
    assert envs.ATOM_DP_SYNC_BACKEND == "auto"
    assert envs.ATOM_DP_SYNC_VERIFY == 0
    monkeypatch.setenv("ATOM_DP_SYNC_BACKEND", "GLOO")
    monkeypatch.setenv("ATOM_DP_SYNC_VERIFY", "16")
    assert envs.ATOM_DP_SYNC_BACKEND == "gloo"
    assert envs.ATOM_DP_SYNC_VERIFY == 16
