# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Unit tests for lock-free /dev/shm and 2-level hierarchical DP metadata sync."""

from __future__ import annotations

import glob
import os
import socket
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from atom.distributed import shm_dp_sync as mod
from atom.distributed.shm_dp_sync import (
    MAX_RANKS,
    ShmDPChannel,
    _build_shm_path,
    _local_ip,
    _recv_exact,
    _so_cache_path,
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


def _worker_parity(
    rank: int, world_size: int, port: int, force_hier_nodes: int
) -> None:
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
                assert np.array_equal(
                    t_max.numpy(), got_max
                ), f"MAX mismatch at step={step}"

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
            expected = np.array(
                [base_val + r + s for r in range(world_size)], dtype=np.int32
            )
            assert np.array_equal(
                out[0], expected
            ), f"Expected {expected}, got {out[0]}"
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
    monkeypatch.delenv("ATOM_DP_SYNC_TIMEOUT_S", raising=False)
    monkeypatch.delenv("ATOM_DP_SYNC_LEADER_IP", raising=False)
    assert envs.ATOM_DP_SYNC_BACKEND == "auto"
    assert envs.ATOM_DP_SYNC_VERIFY == 0
    assert envs.ATOM_DP_SYNC_TIMEOUT_S == 120
    assert envs.ATOM_DP_SYNC_LEADER_IP == ""

    monkeypatch.setenv("ATOM_DP_SYNC_BACKEND", "GLOO")
    monkeypatch.setenv("ATOM_DP_SYNC_VERIFY", "16")
    monkeypatch.setenv("ATOM_DP_SYNC_TIMEOUT_S", "45")
    monkeypatch.setenv("ATOM_DP_SYNC_LEADER_IP", " 10.20.30.40 ")
    assert envs.ATOM_DP_SYNC_BACKEND == "gloo"
    assert envs.ATOM_DP_SYNC_VERIFY == 16
    assert envs.ATOM_DP_SYNC_TIMEOUT_S == 45
    assert envs.ATOM_DP_SYNC_LEADER_IP == "10.20.30.40"

    # Defensive parsing for invalid / non-positive timeout values.
    monkeypatch.setenv("ATOM_DP_SYNC_TIMEOUT_S", "not-an-int")
    assert envs.ATOM_DP_SYNC_TIMEOUT_S == 120
    monkeypatch.setenv("ATOM_DP_SYNC_TIMEOUT_S", "0")
    assert envs.ATOM_DP_SYNC_TIMEOUT_S == 1


def test_local_ip_never_falls_back_to_loopback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ATOM_DP_SYNC_LEADER_IP", "10.1.2.3")
    assert _local_ip() == "10.1.2.3"

    monkeypatch.setenv("ATOM_DP_SYNC_LEADER_IP", "127.0.0.1")
    with pytest.raises(RuntimeError, match="non-loopback"):
        _local_ip()

    monkeypatch.delenv("ATOM_DP_SYNC_LEADER_IP", raising=False)
    monkeypatch.delenv("GLOO_SOCKET_IFNAME", raising=False)

    class _LoopbackSock:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def connect(self, addr):
            raise OSError("network unreachable")

    monkeypatch.setattr(mod.socket, "socket", lambda *a, **k: _LoopbackSock())
    monkeypatch.setattr(mod.socket, "gethostbyname", lambda _h: "127.0.0.1")
    with pytest.raises(RuntimeError, match="Cannot resolve non-loopback"):
        _local_ip()


def test_recv_exact_handles_short_reads_and_eof() -> None:
    class _ChunkedSock:
        def __init__(self, chunks: list[bytes]) -> None:
            self._chunks = iter(chunks)

        def recv(self, n: int) -> bytes:
            return next(self._chunks, b"")

    assert _recv_exact(_ChunkedSock([b"\x01", b"\x02\x03", b"\x04"]), 4) == (
        b"\x01\x02\x03\x04"
    )
    with pytest.raises(RuntimeError, match="Unexpected EOF"):
        _recv_exact(_ChunkedSock([b"\x01\x02", b""]), 4)


def test_so_cache_key_and_no_march_native(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert "-march=native" not in mod._COMPILE_FLAGS
    monkeypatch.setenv("ATOM_CACHE_DIR", str(tmp_path))
    c_src = Path(mod.__file__).resolve().parent / "_shm_dp_sync.c"
    so_path = _so_cache_path(c_src)
    assert so_path.parent == tmp_path / "shm_dp_sync"
    assert so_path.name.startswith("_libshm_dp_sync_")
    assert so_path.suffix == ".so"


def test_cross_rank_consensus_single_rank_init_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If one rank fails _load_lib(), MIN-allreduce consensus ensures ALL ranks
    cleanly fall back to Gloo together without deadlocking."""

    class _Done:
        def wait(self) -> None:
            return None

    class _SharedMin:
        def __init__(self, size: int) -> None:
            self.barrier = threading.Barrier(size, timeout=5.0)
            self.vals = [0] * size

        def allreduce_min(self, rank: int, t: torch.Tensor) -> None:
            self.vals[rank] = int(t.item())
            self.barrier.wait()
            res = min(self.vals)
            self.barrier.wait()
            t.fill_(res)

    class _RankPG:
        group_name = "consensus_test"

        def __init__(self, rank: int, size: int, shared: _SharedMin) -> None:
            self._rank = rank
            self._size = size
            self._shared = shared

        def size(self) -> int:
            return self._size

        def rank(self) -> int:
            return self._rank

        def allreduce(self, tensors, opts=None):
            self._shared.allreduce_min(self._rank, tensors[0])
            return _Done()

    shared = _SharedMin(2)
    pgs = [_RankPG(0, 2, shared), _RankPG(1, 2, shared)]
    fail_thread = threading.Event()
    results: list[object] = [object(), object()]

    orig_load = mod._load_lib

    def _selective_load():
        if threading.current_thread().name == "rank-1":
            fail_thread.set()
            raise OSError("gcc not found on rank 1")
        return SimpleNamespace()

    monkeypatch.setattr(mod, "_load_lib", _selective_load)
    try:

        def _run(r: int) -> None:
            results[r] = try_get_shm_dp_channel("consensus_fail", pgs[r])

        threads = [
            threading.Thread(target=_run, args=(r,), name=f"rank-{r}") for r in range(2)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)
            assert not t.is_alive(), "Rank deadlocked instead of falling back together"

        assert fail_thread.is_set()
        assert results == [None, None]
        for r in range(2):
            assert ("consensus_fail", id(pgs[r])) in mod._DISABLED_CHANNELS
    finally:
        monkeypatch.setattr(mod, "_load_lib", orig_load)
        for r in range(2):
            mod._DISABLED_CHANNELS.discard(("consensus_fail", id(pgs[r])))


def test_channel_marked_broken_on_nonzero_rc() -> None:
    """When a C collective returns rc != 0 (e.g. timeout), the channel closes
    and disables itself so subsequent calls fall back to Gloo without seq desync."""
    pg = SimpleNamespace(group_name="broken_pg")
    key = ("broken_ch", id(pg))
    ch = ShmDPChannel.__new__(ShmDPChannel)
    ch.name = "broken_ch"
    ch.dp_group = pg
    ch.dp_size = 2
    ch.my_rank = 0
    ch.hierarchical = False
    ch.seq = 0
    ch._sockets = []
    ch._mmap = None
    ch._c_buf = None
    ch._shm_path = ""
    ch._closed = False
    ch._broken = False
    ch._base_ptr = 0
    ch._reduce_out = np.zeros(8, dtype=np.int64)
    ch.lib = SimpleNamespace(shm_all_reduce_sum_i64=lambda *a: -1)
    mod._RINGS[key] = ch
    try:
        buf = torch.zeros(4, dtype=torch.int64)
        with pytest.raises(RuntimeError, match="rc=-1"):
            ch.all_reduce_sum_i64_inplace(buf)
        assert ch._broken is True
        assert ch._closed is True
        assert key not in mod._RINGS
        assert key in mod._DISABLED_CHANNELS
        assert try_get_shm_dp_channel("broken_ch", pg) is None
    finally:
        mod._RINGS.pop(key, None)
        mod._DISABLED_CHANNELS.discard(key)
