# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Unit and fault-injection tests for /dev/shm and hierarchical DP CPU sync."""

from __future__ import annotations

import contextlib
import ctypes
import datetime
import inspect
import mmap
import os
import queue
import signal
import socket
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from aiter_stub import atom_under_stubs, stubbed_aiter

from atom.config import ParallelConfig
from atom.distributed import group_agreement as ga
from atom.distributed import shm_dp_sync as mod
from atom.model_engine.prefill_delayer import PrefillDelayer
from atom.utils import envs, init_exit_handler
from atom.utils.distributed import utils as du
from atom.utils.tbo.ubatching import sync_dp_metadata

_MK = tuple(inspect.signature(sync_dp_metadata).parameters)
_init_pg = du.stateless_init_torch_distributed_process_group
_kill_pg = du.stateless_destroy_torch_distributed_process_group


def _raise(exc: BaseException):
    raise exc


def _ports(n: int = 1) -> list[int]:
    with contextlib.ExitStack() as st:
        socks = [st.enter_context(socket.socket()) for _ in range(n)]
        for s in socks:
            s.bind(("127.0.0.1", 0))
        return [int(s.getsockname()[1]) for s in socks]


def _join(*ctxs: mp.ProcessContext, timeout_s: float = 60.0) -> None:
    dl = time.monotonic() + timeout_s
    for ctx in ctxs:
        while not ctx.join(timeout=max(0.05, dl - time.monotonic())):
            if time.monotonic() >= dl:
                for p in ctx.processes:
                    if p.is_alive():
                        p.kill()
                raise TimeoutError(f"Spawned processes timed out after {timeout_s}s")
        assert all(p.exitcode == 0 for p in ctx.processes)


def _md(m) -> dict:
    return {k: v.tolist() if hasattr(v, "tolist") else v for k, v in vars(m).items()}


def test_pp_comm_and_env_validation(monkeypatch, tmp_path: Path, caplog) -> None:
    with stubbed_aiter("aiter.ops", "aiter.ops.communication"):
        from atom.distributed import pp_comm

    monkeypatch.delenv("ATOM_DP_SYNC_BACKEND", raising=False)
    assert envs.ATOM_DP_SYNC_BACKEND == "auto"
    monkeypatch.setenv("ATOM_DP_SYNC_BACKEND", " GLOO ")
    assert envs.ATOM_DP_SYNC_BACKEND == "gloo"
    for bad in ("shm", "hier", "x"):
        monkeypatch.setenv("ATOM_DP_SYNC_BACKEND", bad)
        with pytest.raises(ValueError, match="ATOM_DP_SYNC_BACKEND"):
            _ = envs.ATOM_DP_SYNC_BACKEND
    monkeypatch.setenv("ATOM_DP_SYNC_BACKEND", "gloo")
    run1 = np.zeros(1, dtype=np.int32)
    v1 = (None, 1, 12, 3, True, True, run1, False, 2, True, True, (5, 7), 9)
    m1 = _md(sync_dp_metadata(**dict(zip(_MK, v1))))
    assert run1.tolist() == m1["scheduled_tokens_per_dp_rank"] == [12]
    assert (m1["prefill_across_dp"], m1["any_rank_needs_eager"]) == ((True,), False)
    assert m1["tbo_collective_active"] and m1["ub_tokens_across_dp"] == ((5,), (7,))
    pg = _init_pg("127.0.0.1", _ports()[0], 0, 1, "gloo")
    try:
        fns = ("set_custom_all_reduce", "init_distributed_environment")
        for fn in (*fns, "ensure_model_parallel_initialized"):
            monkeypatch.setattr(pp_comm, fn, lambda *_a, **_k: None)
        dp_ns, pp_mips = SimpleNamespace(cpu_group=pg), []
        monkeypatch.setattr(pp_comm, "get_dp_group", lambda: dp_ns)
        orig_pp = pp_comm.init_dp_cpu_sync
        monkeypatch.setattr(
            pp_comm,
            "init_dp_cpu_sync",
            lambda g, master_ip="": (
                pp_mips.append(master_ip) or orig_pp(g, master_ip)
            ),
        )
        for dps, dc, exp in ((1, True, False), (2, False, False), (2, True, True)):
            kw = {"data_parallel_size": dps, "device_communicators": dc}
            pp_comm.init_pp_aware_dist_env(1, 1, 0, dps, "tcp://node-m0:29500", **kw)
            assert (type(mod.get_dp_cpu_sync(pg)) is mod.GlooDpCpuSync) == exp
        assert pp_mips == ["node-m0"]
        assert mod._pg_timeout_ns(pg) // 10**9 == 1800
        gloo = mod.get_dp_cpu_sync(pg)
        assert gloo is not None and len(gloo.all_reduce_max_i64([3] * 160)) == 160
        assert gloo.all_gather_i32([4, 7]).tolist() == [[4], [7]]
        t_ok = torch.tensor([3, -5], dtype=torch.int64)
        gloo.all_reduce_sum_i64_inplace(t_ok)
        assert t_ok.tolist() == [3, -5]
        with pytest.raises(ValueError):
            gloo.all_gather_i32([])
        with pytest.raises(ValueError):
            gloo.all_reduce_sum_i64_inplace(torch.zeros(2, dtype=torch.int32))
        monkeypatch.setenv("ATOM_DP_SYNC_BACKEND", "auto")
        mod.close_dp_cpu_sync(pg)
        caplog.clear()
        assert type(mod.init_dp_cpu_sync(pg)) is mod.GlooDpCpuSync
        assert "init failed" not in caplog.text
        mod.close_dp_cpu_sync(pg)
        with monkeypatch.context() as mc:
            mc.setattr(mod, "MAX_RANKS", 0)
            assert type(mod.init_dp_cpu_sync(pg)) is mod.GlooDpCpuSync
        assert "using Gloo" in caplog.text and "init failed" not in caplog.text
        with pytest.raises(ValueError, match="dp_size"):
            mod.ShmDpCpuSync(pg)
        mod.close_dp_cpu_sync(pg)
        mod.init_dp_cpu_sync(pg)
        order: list[str] = []
        with atom_under_stubs() as load:
            mr = load("atom.model_engine.model_runner")
            orig_cl = mr.close_all_dp_cpu_syncs
            monkeypatch.setattr(
                mr, "close_all_dp_cpu_syncs", lambda: (order.append("sync"), orig_cl())
            )
            monkeypatch.setattr(mr, "destroy_dist_env", lambda: order.append("dist"))
            stub = SimpleNamespace(still_running=True, vision_embeddings={})
            stub.structured_compile_executor = None
            mr.ModelRunner.exit(stub)
        assert mod.get_dp_cpu_sync(pg) is None and order == ["sync", "dist"]
    finally:
        mod.close_dp_cpu_sync(pg)
        _kill_pg(pg)
    # C finish_bcast header mismatch (rc == -3), seq==0 & NULL scratch (-2), abort_seq.
    lib = mod._load_lib()
    with mmap.mmap(-1, mod._SHM_HIER) as mm:
        buf = (ctypes.c_char * mod._SHM_HIER).from_buffer(mm)
        base = ctypes.addressof(buf)
        ring1 = base + 64 + mod.MAX_RANKS * mod.SLOT_BYTES
        bcast1 = base + 64 + 8 * mod.MAX_RANKS * mod.SLOT_BYTES + mod.BCAST_BYTES
        ctypes.c_uint64.from_address(ring1).value = 1
        ctypes.c_uint64.from_address(bcast1).value = 1
        ctypes.c_uint32.from_address(bcast1 + 8).value = 99
        ckw = {"shm_base": base, "timeout_ns": 10**9, "my_rank": 1, "dp_size": 4}
        ctx_b = mod._ShmChannelCtx(
            **ckw, hierarchical=1, local_rank=1, local_size=2, num_nodes=2
        )
        i_in, i_out = (ctypes.c_int32 * 1)(5), (ctypes.c_int32 * 4)()
        assert lib.dp_sync_all_gather_i32(ctypes.byref(ctx_b), 0, i_in, i_out, 1) == -2
        assert lib.dp_sync_all_gather_i32(ctypes.byref(ctx_b), 1, i_in, i_out, 1) == -3
        ctx_l0 = mod._ShmChannelCtx(
            **ckw, hierarchical=1, local_rank=0, local_size=2, num_nodes=2
        )
        assert lib.dp_sync_all_gather_i32(ctypes.byref(ctx_l0), 1, i_in, i_out, 1) == -2
        ctypes.memset(base, 0, mod._SHM_SINGLE)
        lib.dp_sync_mark_abort_seq(base, 2)
        ctx_s = mod._ShmChannelCtx(shm_base=base, timeout_ns=10**9, dp_size=1)
        assert lib.dp_sync_all_gather_i32(ctypes.byref(ctx_s), 1, i_in, i_out, 1) == 0
        assert lib.dp_sync_all_gather_i32(ctypes.byref(ctx_s), 2, i_in, i_out, 1) == -1
        del buf
    # _find_ext_so: exact EXT_SUFFIX only, missing raises OSError.
    assert mod._find_ext_so(Path(mod.__file__).resolve().parent).is_file()
    (tmp_path / "_shm_dp_sync.stale.so").write_bytes(b"")
    with pytest.raises(OSError):
        mod._find_ext_so(tmp_path)
    # _local_ip: hostname resolution, loopback skip, and error fallback.
    monkeypatch.setenv("ATOM_DP_MASTER_IP", "slurm-master01")
    ip_box = ["127.0.0.1"]
    routes = {
        "localhost": "127.0.0.1",
        "slurm-n1": "10.8.0.2",
        "slurm-master01": "10.9.0.3",
    }

    def _connect(addr):
        if addr[0] == "bad-host":
            raise OSError("no route")
        ip_box[0] = routes.get(addr[0], "127.0.0.1")

    fake_sock = SimpleNamespace(connect=_connect, getsockname=lambda: (ip_box[0], 0))
    with monkeypatch.context() as mc:
        mc.setattr(mod.socket, "socket", lambda *_a: contextlib.nullcontext(fake_sock))
        assert mod._local_ip("slurm-n1") == "10.8.0.2"
        assert mod._local_ip("localhost") == "10.9.0.3"
        assert mod._local_ip("bad-host") == "10.9.0.3"
    with monkeypatch.context() as mpc, pytest.raises(RuntimeError):
        mpc.setattr(mod.socket, "socket", lambda *_a, **_k: _raise(OSError()))
        mod._local_ip("10.9.8.7")
    chunks, eofs = iter([b"a", b"bc", b"d"]), iter([b"ab", b""])
    assert mod._recv_exact(SimpleNamespace(recv=lambda _: next(chunks)), 4) == b"abcd"
    with pytest.raises(RuntimeError, match="Unexpected EOF"):
        mod._recv_exact(SimpleNamespace(recv=lambda _: next(eofs)), 4)


def _worker_parity(rank: int, ws: int, nodes: int, p_ws: int, p_ec: int) -> None:
    with stubbed_aiter():
        import atom.model_engine.engine_core as ec_mod

        DPEngineCoreProc, EngineCore = ec_mod.DPEngineCoreProc, ec_mod.EngineCore

    local_sz, seen_mip = ws // nodes, []
    if nodes > 1:
        mod._host_fingerprint = lambda: f"vnode-{rank % nodes}"
        mod._local_ip = lambda mip="": (seen_mip.append(mip) or "127.0.0.1")
        os.environ["ATOM_MULTINODE_PG_TIMEOUT_S"] = "9000"
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(p_ws)
    os.environ["ATOM_DP_SYNC_BACKEND"] = "auto"
    dist.init_process_group("gloo", rank=rank, world_size=ws)
    try:
        ref_pg, shm_pg = (dist.new_group(backend="gloo") for _ in (0, 1))
        sync = mod.init_dp_cpu_sync(shm_pg, master_ip="init-mip")
        assert isinstance(sync, mod.ShmDpCpuSync)
        assert mod.init_dp_cpu_sync(shm_pg) is sync and sync.hierarchical == (nodes > 1)
        mn = sync._ctx.my_node
        assert sync._ctx.send_fds[mn] == -1 and sync._ctx.recv_fds[mn] == -1
        assert nodes == 1 or list(sync._ctx.global_rank_map[:ws]) == [0, 2, 4, 1, 3, 5]
        dist.barrier(group=ref_pg)
        assert [f for f in os.listdir("/dev/shm") if f"_{os.getpid()}_" in f] == []
        assert ga.group_max_each((rank + 1, -(rank + 1)), shm_pg) == (ws, -1)
        assert ga.group_min_each((rank + 5, 10 - rank), shm_pg) == (5, 11 - ws)
        assert not ga.group_agree(rank < 1, shm_pg) and ga.group_agree(True, shm_pg)
        # Exact int32 & int64 inclusive boundary values (kills lo < v < hi mutants).
        b32 = [-(1 << 31), (1 << 31) - 1]
        assert sync.all_gather_i32(b32)[:, rank].tolist() == b32
        b64 = (-(1 << 63), (1 << 63) - 1)
        assert sync.all_reduce_max_i64(b64) == b64
        assert sync.seq == 6
        for step in range(1, 20):
            vals = [(rank + step) % 3, -(step + rank), (1 << 40) + rank, rank * 7]
            t_ref = torch.tensor(vals, dtype=torch.int64)
            dist.all_reduce(t_ref, op=dist.ReduceOp.MAX, group=ref_pg)
            assert list(sync.all_reduce_max_i64(vals)) == t_ref.tolist()
            sum_shm = (torch.arange(24, dtype=torch.int64) - 9) * (rank + 1) + step
            sum_ref = sum_shm.clone()
            dist.all_reduce(sum_ref, op=dist.ReduceOp.SUM, group=ref_pg)
            sync.all_reduce_sum_i64_inplace(sum_shm)
            assert torch.equal(sum_ref, sum_shm)
        for step, (tbo, dsq) in enumerate(((0, None), (0, 5), (1, None), (1, 9))):
            idle = step == 3 and rank == ws - 1
            tok, bs = (0, 0) if idle else (16 * (rank + 1) + step, 2 + rank)
            ub = (0, 0) if idle else (8 + rank, 12 + step)
            pf, eg = not idle and (rank + step) % 2 == 0, step == 2 and rank == 0
            q, fr = dsq and dsq + rank, 0 if idle else rank + step
            t1, t2 = (ws, tok, bs, pf, tbo > 0), (eg, fr, rank == 0, not idle, ub, q)
            r_ref, r_shm = np.zeros(ws, np.int32), np.zeros(ws, np.int32)
            ref_m = sync_dp_metadata(**dict(zip(_MK, (ref_pg, *t1, r_ref, *t2))))
            got_m = sync_dp_metadata(**dict(zip(_MK, (shm_pg, *t1, r_shm, *t2))))
            assert np.array_equal(r_ref, r_shm) and _md(ref_m) == _md(got_m)
        assert sync.seq == 48
        pcfg = ParallelConfig(data_parallel_size=ws, data_parallel_size_local=local_sz)
        pcfg.data_parallel_master_ip, pcfg.data_parallel_master_port = "127.0.0.1", p_ec
        pcfg.data_parallel_rank, pcfg.data_parallel_rank_local = rank, rank // nodes
        core, core_ref = (DPEngineCoreProc.__new__(DPEngineCoreProc) for _ in range(2))
        for c in (core, core_ref):
            c.label, c._shutting_down, c._dp_expired_ids = "dp", False, []
            c.output_queue = queue.Queue()
        core_ref.dp_group = ref_pg
        seen_mip.clear()
        orig_init, ec_mips = ec_mod.init_dp_cpu_sync, []
        ec_mod.init_dp_cpu_sync = lambda g, mip="": (
            ec_mips.append(mip) or orig_init(g, mip)
        )
        try:
            core._init_data_parallel(SimpleNamespace(parallel_config=pcfg))
        finally:
            ec_mod.init_dp_cpu_sync = orig_init
        ec_pg, ec_sync = core.dp_group, mod.get_dp_cpu_sync(core.dp_group)
        try:
            assert ec_mips == ["127.0.0.1"] and isinstance(ec_sync, mod.ShmDpCpuSync)
            assert nodes == 1 or (ec_sync._ctx.timeout_ns >= 9000 * 10**9)
            assert nodes == 1 or (rank >= nodes or seen_mip == ["127.0.0.1"])
            assert core._validate_dp_sync_interval(4) == 4 and ec_sync.seq == 1
            for step in range(4):
                dec, dl = (rank + step) % 2 == 1, time.time() - 60 * step + 90
                slot = (77, "c", {"request_id": "4d", "deadline": dl})
                for c in (core, core_ref):
                    c._dp_slot = slot if step in (1, 2) else None
                    c.scheduler = SimpleNamespace(has_running_decode=lambda d=dec: d)
                sa = (rank == step % ws, False, step == 3 and rank == 0, step == 1)
                rdy = not (step == 1 and rank == 0)
                c_s = core._sync_dp_state(*sa, ready=rdy)
                assert c_s == core_ref._sync_dp_state(*sa, ready=rdy)
                assert core._dp_group_hidden_work == core_ref._dp_group_hidden_work
                assert core.dp_group_decoding == core_ref.dp_group_decoding
            assert ec_sync.seq == 5 and core.output_queue.qsize() == 1
            dk = {"exchange_prefill_costs": True, "cost_gate": True}
            d_shm = PrefillDelayer(ws, ec_pg, 1024, admit_policy="adaptive", **dk)
            d_ref = PrefillDelayer(ws, ref_pg, 1024, admit_policy="adaptive", **dk)
            for step in range(4):
                pa = ((rank + step) % 2 == 0, 128 * (rank + 1) + step * 16)
                rb, cost = (2 if step < 3 else 0), 99.0 * (rank + 1)
                pk = {"running_decode_batch": rb, "prefill_budget": 1024}
                r_s = d_shm.should_allow_prefill(*pa, prefill_cost=cost, **pk)
                assert r_s == d_ref.should_allow_prefill(*pa, prefill_cost=cost, **pk)
                assert torch.equal(d_shm._reduce_buf, d_ref._reduce_buf)
            assert ec_sync.seq == 9
            b0 = torch.zeros(4, dtype=torch.int32)
            b1 = torch.zeros(8, dtype=torch.int64)[::2]
            b2, b3 = torch.empty(0, dtype=torch.int64), torch.zeros(
                127, dtype=torch.int64
            )
            v_bad = [(ec_sync.all_gather_i32, x) for x in ([], [0] * 253)]
            v_bad += [(ec_sync.all_reduce_max_i64, x) for x in ([], [0] * 127)]
            v_bad += [(ec_sync.all_reduce_sum_i64_inplace, x) for x in (b0, b1, b2, b3)]
            for fn, bad in v_bad:
                ec_sync._broken = False
                with pytest.raises(ValueError):
                    fn(bad)
                assert ec_sync._broken
            i32_lim, i64_lim = 1 << 31, 1 << 63
            o_bad = [(ec_sync.all_gather_i32, x) for x in ([-i32_lim - 1], [i32_lim])]
            o_bad += [
                (ec_sync.all_reduce_max_i64, x) for x in ([-i64_lim - 1], [i64_lim])
            ]
            o_bad.append((lambda x: ga.group_min_each(x, ec_pg), [-i64_lim]))
            for fn, bad in o_bad:
                ec_sync._broken = False
                with pytest.raises(OverflowError):
                    fn(bad)
                assert ec_sync._broken
        finally:
            EngineCore.exit = lambda self: None
            core.exit()
            assert mod.get_dp_cpu_sync(ec_pg) is None
        mod.close_dp_cpu_sync(shm_pg)
    finally:
        mod.close_all_dp_cpu_syncs()
        dist.destroy_process_group()


def _worker_abort_and_c_guards(rank: int, port: int) -> None:
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    os.environ["ATOM_DP_SYNC_BACKEND"] = "auto"
    dist.init_process_group(
        "gloo", rank=rank, world_size=4, timeout=datetime.timedelta(seconds=30)
    )
    try:
        # 1. Clean close sets abort_seq = seq + 1: lagging peers finish step 1, fail step 2.
        pg1 = dist.new_group(backend="gloo")
        s1 = mod.init_dp_cpu_sync(pg1)
        if rank == 3:
            assert s1.all_reduce_max_i64([rank]) == (3,)
            mod.close_dp_cpu_sync(pg1)
        else:
            time.sleep(0.05)
            assert s1.all_reduce_max_i64([rank]) == (3,)
            t0 = time.monotonic()
            with pytest.raises(RuntimeError):
                s1.all_reduce_max_i64([9])
            assert time.monotonic() - t0 < 2.0
        # 1b. Single-rank Python OverflowError inside `with self:` marks abort_seq=1.
        pg_ov = dist.new_group(backend="gloo")
        s_ov = mod.init_dp_cpu_sync(pg_ov)
        if rank == 3:
            time.sleep(0.04)
            with pytest.raises(OverflowError):
                s_ov.all_reduce_max_i64([1 << 63])
        else:
            t0 = time.monotonic()
            with pytest.raises(RuntimeError):
                s_ov.all_reduce_max_i64([1])
            assert time.monotonic() - t0 < 2.0
        # 2. Asymmetric node layout falls back all ranks to GlooDpCpuSync.
        mod._host_fingerprint = lambda: "h0" if rank == 0 else "h1"
        assert (
            type(mod.init_dp_cpu_sync(dist.new_group(backend="gloo")))
            is mod.GlooDpCpuSync
        )
        # 3. Hier 2x2: Node-1 leader (rank 2) closes mid-step -> all wake <2s.
        mod._host_fingerprint = lambda: f"vn-{rank // 2}"
        mod._local_ip = lambda *_a: "127.0.0.1"
        pg2 = dist.new_group(backend="gloo")
        s2 = mod.init_dp_cpu_sync(pg2)
        assert isinstance(s2, mod.ShmDpCpuSync) and s2.hierarchical
        assert s2.all_reduce_max_i64([rank]) == (3,)
        dist.barrier(pg2)
        if rank == 2:
            time.sleep(0.06)
            mod.close_dp_cpu_sync(pg2)
        else:
            t0 = time.monotonic()
            with pytest.raises(RuntimeError):
                s2.all_gather_i32([rank + 1])
            assert time.monotonic() - t0 < 2.0
        # 4. Hier 2x2: C ring n_elems mismatch (rc=-3) wakes all ranks <2s.
        s3 = mod.init_dp_cpu_sync(dist.new_group(backend="gloo"))
        t0 = time.monotonic()
        with pytest.raises(RuntimeError) as ei:
            s3.all_gather_i32([1, 2] if rank == 3 else [1, 2, 3])
        assert time.monotonic() - t0 < 2.0 and (rank != 2 or "rc=-3" in str(ei.value))
        # 5. Hier 2x2: leader_mesh_exchange op_tag mismatch (rc=-3) wakes all <2s.
        s4 = mod.init_dp_cpu_sync(dist.new_group(backend="gloo"))
        t0 = time.monotonic()
        with pytest.raises(RuntimeError) as ei4:
            if rank < 2:
                s4.all_reduce_max_i64([1, 2])
            else:
                s4.all_reduce_sum_i64_inplace(torch.zeros(2, dtype=torch.int64))
        assert time.monotonic() - t0 < 2.0 and (
            rank not in (0, 2) or "rc=-3" in str(ei4.value)
        )
    finally:
        mod.close_all_dp_cpu_syncs()
        dist.destroy_process_group()


def _worker_faults(rank: int, port: int, case: str) -> None:
    os.environ.pop("ATOM_DP_SYNC_BACKEND", None)
    to = datetime.timedelta(seconds=1) if case == "timeout" else None
    pg = _init_pg("127.0.0.1", port, rank, 2, "gloo", timeout=to)
    try:
        if case.startswith("pair_"):
            b, sync = int(case.split("_")[1]), mod.init_dp_cpu_sync(pg)
            assert isinstance(sync, mod.ShmDpCpuSync)
            for v in range(b, b + 9):
                assert sync.all_gather_i32([v + rank])[0].tolist() == [v, v + 1]
        elif case == "oserror":
            if rank == 1:
                orig = mod.os.open
                mod.os.open = lambda p, *a: (
                    _raise(OSError()) if "/atom_dp" in str(p) else orig(p, *a)
                )
            sync = mod.init_dp_cpu_sync(pg)
            assert type(sync) is mod.GlooDpCpuSync
            assert [f for f in os.listdir("/dev/shm") if f"_{os.getpid()}_" in f] == []
            assert sync.all_reduce_max_i64([rank + 9]) == (10,)
            t_sum = torch.tensor([rank + 2, -(rank + 1)], dtype=torch.int64)
            sync.all_reduce_sum_i64_inplace(t_sum)
            assert t_sum.tolist() == [5, -3]
        elif case == "peer_bad":
            mod._host_fingerprint = lambda: f"vn-{rank}"
            mod._local_ip = lambda *_a: "127.0.0.1"
            mod._recv_exact = lambda *_a: (0).to_bytes(4, "little")
            assert type(mod.init_dp_cpu_sync(pg)) is mod.GlooDpCpuSync
        elif case == "base_exc":
            if rank == 1:
                mod._host_fingerprint = lambda: _raise(KeyboardInterrupt("ab"))
                with pytest.raises(KeyboardInterrupt, match="ab"):
                    mod.init_dp_cpu_sync(pg)
            else:
                assert type(mod.init_dp_cpu_sync(pg)) is mod.GlooDpCpuSync
        elif case == "sig_and_close":
            pid = os.getpid()
            # (a) Concurrent close() wakes blocked C wait <1s without SIGSEGV.
            s_c = mod.init_dp_cpu_sync(pg)
            if rank == 0:
                threading.Timer(0.05, lambda: mod.close_dp_cpu_sync(pg)).start()
                t0 = time.monotonic()
                with pytest.raises(RuntimeError):
                    s_c.all_reduce_max_i64([1])
                assert time.monotonic() - t0 < 1.0
            dist.barrier(pg)
            mod.close_dp_cpu_sync(pg)
            # (b) SIGURG ignored; SIGINT raises KeyboardInterrupt <1s & wakes peer.
            s_i = mod.init_dp_cpu_sync(pg)
            if rank == 0:
                signal.signal(signal.SIGURG, lambda *_: None)
                threading.Timer(0.02, lambda: os.kill(pid, signal.SIGURG)).start()
                threading.Timer(0.07, lambda: os.kill(pid, signal.SIGINT)).start()
                t0 = time.monotonic()
                with pytest.raises(KeyboardInterrupt):
                    s_i.all_reduce_max_i64([1])
                assert 0.05 <= time.monotonic() - t0 < 1.0
            else:
                time.sleep(0.12)
                t0 = time.monotonic()
                with pytest.raises(RuntimeError):
                    s_i.all_reduce_max_i64([1])
                assert time.monotonic() - t0 < 1.0
            dist.barrier(pg)
            mod.close_dp_cpu_sync(pg)
            # (c) SIGTERM with init_exit_handler wakes wait <1s and finishes teardown.
            s_t = mod.init_dp_cpu_sync(pg)
            if rank == 0:
                old_i, old_t = signal.getsignal(signal.SIGINT), signal.getsignal(
                    signal.SIGTERM
                )
                ran_exit = []

                class _Holder(SimpleNamespace):
                    pass

                h = _Holder(
                    label="dp0",
                    exit=lambda: (ran_exit.append(1), mod.close_dp_cpu_sync(pg)),
                )
                init_exit_handler(h)
                try:
                    threading.Timer(0.05, lambda: os.kill(pid, signal.SIGTERM)).start()
                    t0 = time.monotonic()
                    with pytest.raises(RuntimeError):
                        s_t.all_reduce_max_i64([1])
                    assert time.monotonic() - t0 < 1.0 and ran_exit == [1]
                    assert s_t._torn_down and s_t._mmap is None
                finally:
                    signal.signal(signal.SIGINT, old_i)
                    signal.signal(signal.SIGTERM, old_t)
            dist.barrier(pg)
        elif case == "timeout":
            sync, delayer = mod.init_dp_cpu_sync(pg), PrefillDelayer(2, pg, 64)
            if rank == 1:
                time.sleep(1.5)
            with pytest.raises(RuntimeError):
                delayer.should_allow_prefill(True, 32, prefill_budget=64)
            assert mod.get_dp_cpu_sync(pg) is sync
            with pytest.raises(RuntimeError, match="closed or aborted"):
                sync.all_reduce_max_i64([1])
        elif case == "mismatch":
            for v, pat in (("gloo", "match"), ("shm", "ATOM_DP_SYNC_BACKEND")):
                os.environ["ATOM_DP_SYNC_BACKEND"] = "auto"
                if rank == 1:
                    os.environ["ATOM_DP_SYNC_BACKEND"] = v
                with pytest.raises(ValueError, match=pat):
                    mod.init_dp_cpu_sync(pg)
    finally:
        mod.close_dp_cpu_sync(pg)
        _kill_pg(pg)


_CASES = (
    "dp2",
    "dp6",
    "abort_c",
    "pair",
    "oserror",
    "peer_bad",
    "base_exc",
    "sig_and_close",
    "timeout",
    "mismatch",
)


@pytest.mark.parametrize("case", _CASES)
def test_shm_dp_sync_parity_and_faults(case: str) -> None:
    if case in ("dp2", "dp6"):
        with stubbed_aiter():
            __import__("atom.model_engine.engine_core")
        ws, nodes = (2, 1) if case == "dp2" else (6, 2)
        args = (ws, nodes, *_ports(2))
        _join(mp.spawn(_worker_parity, args=args, nprocs=ws, join=False))
    elif case == "abort_c":
        ctx = mp.spawn(
            _worker_abort_and_c_guards, args=(_ports()[0],), nprocs=4, join=False
        )
        _join(ctx, timeout_s=30.0)
    elif case == "pair":
        p_a, p_b = _ports(2)
        ca = mp.spawn(_worker_faults, args=(p_a, "pair_100"), nprocs=2, join=False)
        cb = mp.spawn(_worker_faults, args=(p_b, "pair_900"), nprocs=2, join=False)
        _join(ca, cb)
    else:
        ctx = mp.spawn(_worker_faults, args=(_ports()[0], case), nprocs=2, join=False)
        _join(ctx, timeout_s=30.0)
