# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Unit and fault-injection tests for single-node /dev/shm DP CPU sync."""

from __future__ import annotations

import contextlib
import ctypes
import datetime
import inspect
import logging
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
    for empty in ("", "  "):
        monkeypatch.setenv("ATOM_DP_SYNC_BACKEND", empty)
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
    ag_none = ga.group_all_gather_i32([4, 7], None, 1)
    assert ag_none.dtype == np.int32 and ag_none.tolist() == [[4], [7]]
    assert ga.group_max_each((4, -2), None) == (4, -2)
    t_none = torch.tensor([5, -1], dtype=torch.int64)
    ga.group_sum_i64_inplace(t_none, None)
    assert t_none.tolist() == [5, -1]
    pg = _init_pg("127.0.0.1", _ports()[0], 0, 1, "gloo")
    try:
        fns = ("set_custom_all_reduce", "init_distributed_environment")
        for fn in (*fns, "ensure_model_parallel_initialized"):
            monkeypatch.setattr(pp_comm, fn, lambda *_a, **_k: None)
        dp_ns = SimpleNamespace(cpu_group=pg)
        monkeypatch.setattr(pp_comm, "get_dp_group", lambda: dp_ns)
        for dps, dc, exp in ((1, True, False), (2, False, False), (2, True, True)):
            kw = {"data_parallel_size": dps, "device_communicators": dc}
            pp_comm.init_pp_aware_dist_env(1, 1, 0, dps, "tcp://node-m0:29500", **kw)
            assert (type(mod.get_dp_cpu_sync(pg)) is mod.GlooDpCpuSync) == exp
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
            gloo.all_reduce_max_i64([])
        with pytest.raises(ValueError):
            gloo.all_reduce_sum_i64_inplace(torch.zeros(2, dtype=torch.int32))
        with pytest.raises(ValueError):
            gloo.all_reduce_sum_i64_inplace(
                torch.empty(2, dtype=torch.int64, device="meta")
            )
        # _run_agreed secondary failure-vote error does not mask primary exception.
        with monkeypatch.context() as mc:
            mc.setattr(
                mod.dist,
                "all_reduce",
                lambda *_a, **_k: _raise(RuntimeError("gloo down")),
            )
            with pytest.raises(KeyError, match="primary"):
                mod._run_agreed(pg, lambda: _raise(KeyError("primary")), "fail")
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
    # C guards: seq==0, invalid my_rank (-2), mark_abort_min CAS monotonicity,
    # header mismatch (-3), and abort_seq watermark semantics.
    lib = mod._load_lib()
    with mmap.mmap(-1, mod._SHM_BYTES) as mm:
        buf = (ctypes.c_char * mod._SHM_BYTES).from_buffer(mm)
        base = ctypes.addressof(buf)
        i_in, i_out = (ctypes.c_int32 * 1)(5), (ctypes.c_int32 * 2)()
        p_in, p_out = ctypes.addressof(i_in), ctypes.addressof(i_out)
        ctx_s = mod._ShmChannelCtx(
            shm_base=base, timeout_ns=10**9, my_rank=0, dp_size=1
        )
        assert lib.dp_sync_all_gather_i32(ctypes.byref(ctx_s), 0, p_in, p_out, 1) == -2
        ctx_bad = mod._ShmChannelCtx(
            shm_base=base, timeout_ns=10**9, my_rank=1, dp_size=1
        )
        assert (
            lib.dp_sync_all_gather_i32(ctypes.byref(ctx_bad), 1, p_in, p_out, 1) == -2
        )
        # mark_abort_min monotonicity: 0 -> 5 -> (8 ignored) -> 2 -> (0 ignored).
        ab_u64 = ctypes.c_uint64.from_address(base)
        assert ab_u64.value == 0
        lib.dp_sync_mark_abort_seq(base, 5)
        assert ab_u64.value == 5
        lib.dp_sync_mark_abort_seq(base, 8)
        assert ab_u64.value == 5
        lib.dp_sync_mark_abort_seq(base, 2)
        assert ab_u64.value == 2
        lib.dp_sync_mark_abort_seq(base, 0)
        assert ab_u64.value == 2
        # seq=1 finishes when abort_seq=2; seq=2 fails (-1) without writing ring.
        ring2 = base + 64 + 2 * mod.MAX_RANKS * mod.SLOT_BYTES
        assert lib.dp_sync_all_gather_i32(ctypes.byref(ctx_s), 1, p_in, p_out, 1) == 0
        assert lib.dp_sync_all_gather_i32(ctypes.byref(ctx_s), 2, p_in, p_out, 1) == -1
        assert ctypes.c_uint64.from_address(ring2).value == 0
        # Invalid pointers/counts/op return -2 on both C entry points.
        i64_b = (ctypes.c_int64 * 1)(7)
        p64 = ctypes.addressof(i64_b)
        for bad_ag in (
            (0, p_out, 1),
            (p_in, 0, 1),
            (p_in, p_out, 0),
            (p_in, p_out, 253),
        ):
            assert lib.dp_sync_all_gather_i32(ctypes.byref(ctx_s), 1, *bad_ag) == -2
        for bad_ar in (
            (2, p64, p64, 1),
            (-1, p64, p64, 1),
            (0, 0, p64, 1),
            (0, p64, 0, 1),
            (0, p64, p64, 0),
            (0, p64, p64, 127),
        ):
            assert lib.dp_sync_all_reduce_i64(ctypes.byref(ctx_s), 1, *bad_ar) == -2
        # Ring wrap across slots 4..7 lands at seq & 7 (not seq & 3).
        ctypes.memset(base, 0, mod._SHM_BYTES)
        for sq in range(1, 10):
            assert (
                lib.dp_sync_all_gather_i32(ctypes.byref(ctx_s), sq, p_in, p_out, 1) == 0
            )
            slot_addr = base + 64 + (sq & 7) * mod.MAX_RANKS * mod.SLOT_BYTES
            assert ctypes.c_uint64.from_address(slot_addr).value == sq
        # safe_deadline: timeout_ns <= 0 times out now; INT64_MAX avoids overflow.
        ctypes.memset(base, 0, mod._SHM_BYTES)
        ctx_z = mod._ShmChannelCtx(shm_base=base, timeout_ns=0, my_rank=0, dp_size=2)
        assert lib.dp_sync_all_gather_i32(ctypes.byref(ctx_z), 1, p_in, p_out, 1) == -1
        ctypes.memset(base, 0, mod._SHM_BYTES)
        peer1 = base + 64 + mod.MAX_RANKS * mod.SLOT_BYTES + mod.SLOT_BYTES

        def _pub_peer1() -> None:
            ctypes.c_uint32.from_address(peer1 + 8).value = 1
            ctypes.c_uint32.from_address(peer1 + 12).value = 1
            ctypes.c_uint64.from_address(peer1).value = 1

        t_ovf = threading.Timer(0.03, _pub_peer1)
        t_ovf.start()
        try:
            ctx_m = mod._ShmChannelCtx(
                shm_base=base, timeout_ns=(1 << 63) - 1, my_rank=0, dp_size=2
            )
            assert (
                lib.dp_sync_all_gather_i32(ctypes.byref(ctx_m), 1, p_in, p_out, 1) == 0
            )
        finally:
            t_ovf.cancel()
            t_ovf.join()
        # Peer slot header mismatch at seq=2 returns -3 and marks abort_seq = 2.
        ctypes.memset(base, 0, mod._SHM_BYTES)
        peer2 = ring2 + mod.SLOT_BYTES
        ctypes.c_uint64.from_address(peer2).value = 2
        ctypes.c_uint32.from_address(peer2 + 8).value = 99
        ctx_2 = mod._ShmChannelCtx(
            shm_base=base, timeout_ns=10**9, my_rank=0, dp_size=2
        )
        assert lib.dp_sync_all_gather_i32(ctypes.byref(ctx_2), 2, p_in, p_out, 1) == -3
        assert ab_u64.value == 2
        del ab_u64, buf
    # _find_ext_so: exact EXT_SUFFIX only, missing raises OSError.
    assert mod._find_ext_so(Path(mod.__file__).resolve().parent).is_file()
    (tmp_path / "_shm_dp_sync.stale.so").write_bytes(b"")
    with pytest.raises(OSError):
        mod._find_ext_so(tmp_path)


def _worker_parity(rank: int, ws: int, p_ws: int, p_ec: int) -> None:
    with stubbed_aiter():
        import atom.model_engine.engine_core as ec_mod

        DPEngineCoreProc, EngineCore = ec_mod.DPEngineCoreProc, ec_mod.EngineCore

    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(p_ws)
    os.environ["ATOM_DP_SYNC_BACKEND"] = "auto"
    dist.init_process_group("gloo", rank=rank, world_size=ws)
    try:
        ref_pg, shm_pg = (dist.new_group(backend="gloo") for _ in (0, 1))
        sync = mod.init_dp_cpu_sync(shm_pg)
        assert isinstance(sync, mod.ShmDpCpuSync)
        assert mod.init_dp_cpu_sync(shm_pg) is sync
        assert sync._ctx.my_rank == rank and sync._ctx.dp_size == ws
        dist.barrier(group=ref_pg)
        assert [f for f in os.listdir("/dev/shm") if f"_{os.getpid()}_" in f] == []
        assert ga.group_max_each((rank + 1, -(rank + 1)), shm_pg) == (ws, -1)
        assert ga.group_min_each((rank + 5, 10 - rank), shm_pg) == (5, 11 - ws)
        assert not ga.group_agree(rank < 1, shm_pg) and ga.group_agree(True, shm_pg)
        # Exact int32 & int64 inclusive boundary values (kills lo < v < hi mutants).
        b32 = [-(1 << 31), (1 << 31) - 1]
        assert ga.group_all_gather_i32(b32, shm_pg, ws)[:, rank].tolist() == b32
        b64 = (-(1 << 63), (1 << 63) - 1)
        assert sync.all_reduce_max_i64(b64) == b64
        # Copy isolation & exact inclusive upper limits (MAX_I32_FIELDS, MAX_I64_ELEMS).
        ag1 = sync.all_gather_i32([10 + rank, 20 + rank])
        snap1 = ag1.tolist()
        ag2 = sync.all_gather_i32([30 + rank] * mod.MAX_I32_FIELDS)
        assert ag1.tolist() == snap1 and ag2.shape == (mod.MAX_I32_FIELDS, ws)
        assert len(sync.all_reduce_max_i64([rank] * mod.MAX_I64_ELEMS)) == (
            mod.MAX_I64_ELEMS
        )
        assert sync.seq == 9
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
        assert sync.seq == 51
        pcfg = ParallelConfig(data_parallel_size=ws, data_parallel_size_local=ws)
        pcfg.data_parallel_master_ip, pcfg.data_parallel_master_port = "127.0.0.1", p_ec
        pcfg.data_parallel_rank, pcfg.data_parallel_rank_local = rank, rank
        core, core_ref = (DPEngineCoreProc.__new__(DPEngineCoreProc) for _ in range(2))
        for c in (core, core_ref):
            c.label, c._shutting_down, c._dp_expired_ids = "dp", False, []
            c.output_queue = queue.Queue()
        core_ref.dp_group = ref_pg
        core._init_data_parallel(SimpleNamespace(parallel_config=pcfg))
        ec_pg, ec_sync = core.dp_group, mod.get_dp_cpu_sync(core.dp_group)
        try:
            assert isinstance(ec_sync, mod.ShmDpCpuSync)
            assert core._validate_dp_sync_interval(4) == 4 and ec_sync.seq == 1
            for step in range(4):
                dec = (step != 1) and ((rank + step) % 2 == 1)
                dl = time.time() - 60 * step + 90
                slot = (77, "c", {"request_id": "4d", "deadline": dl})
                for c in (core, core_ref):
                    c._dp_slot = slot if step in (1, 2) else None
                    c.scheduler = SimpleNamespace(has_running_decode=lambda d=dec: d)
                sa = (rank == step % ws, False, step == 3 and rank == 0, step == 1)
                rdy = not (step == 1 and rank == 0)
                c_s = core._sync_dp_state(*sa, ready=rdy)
                assert c_s == core_ref._sync_dp_state(*sa, ready=rdy)
                assert core._dp_group_hidden_work == (step == 1)
                assert core.dp_group_decoding == (step != 1)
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
            b4 = torch.empty(2, dtype=torch.int64, device="meta")
            v_bad = [(ec_sync.all_gather_i32, x) for x in ([], [0] * 253)]
            v_bad += [(ec_sync.all_reduce_max_i64, x) for x in ([], [0] * 127)]
            v_bad += [
                (ec_sync.all_reduce_sum_i64_inplace, x) for x in (b0, b1, b2, b3, b4)
            ]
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
            ec_ord: list[str] = []
            ocl = ec_mod.close_dp_cpu_sync
            ods = ec_mod.stateless_destroy_torch_distributed_process_group
            ec_mod.close_dp_cpu_sync = lambda g: (ec_ord.append("close"), ocl(g))
            ec_mod.stateless_destroy_torch_distributed_process_group = lambda g: (
                ec_ord.append("destroy"),
                ods(g),
            )
            try:
                EngineCore.exit = lambda self: None
                core.exit()
            finally:
                ec_mod.close_dp_cpu_sync = ocl
                ec_mod.stateless_destroy_torch_distributed_process_group = ods
            assert mod.get_dp_cpu_sync(ec_pg) is None and ec_ord == ["close", "destroy"]
        sync.close()
        assert mod.get_dp_cpu_sync(shm_pg) is None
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
        # 1. Clean close sets abort_seq = seq + 1: lagging peers finish step 1,
        # fail step 2, and step-2 RuntimeError never downgrades abort_seq to 1.
        pg1 = dist.new_group(backend="gloo")
        s1 = mod.init_dp_cpu_sync(pg1)
        if rank == 3:
            assert s1.all_reduce_max_i64([rank]) == (3,)
            mod.close_dp_cpu_sync(pg1)
        else:
            if rank == 1:
                time.sleep(0.05)
            assert s1.all_reduce_max_i64([rank]) == (3,)
            t0 = time.monotonic()
            with pytest.raises(RuntimeError):
                s1.all_reduce_max_i64([9])
            assert time.monotonic() - t0 < 2.0
            assert ctypes.c_uint64.from_address(s1._ctx.shm_base).value == 2
        dist.barrier(pg1)
        mod.close_dp_cpu_sync(pg1)
        # 1b. Deterministic regression: after rank 3 closes at seq=1 (abort_seq=2)
        # and rank 0 fails step 2, abort_seq stays 2 (never downgraded to 1).
        pg1b = dist.new_group(backend="gloo")
        s1b = mod.init_dp_cpu_sync(pg1b)
        assert s1b.all_reduce_max_i64([rank]) == (3,)
        dist.barrier(pg1b)
        if rank == 3:
            mod.close_dp_cpu_sync(pg1b)
        dist.barrier(pg1b)
        if rank == 0:
            with pytest.raises(RuntimeError):
                s1b.all_reduce_max_i64([9])
        dist.barrier(pg1b)
        if rank != 3:
            assert ctypes.c_uint64.from_address(s1b._ctx.shm_base).value == 2
        dist.barrier(pg1b)
        mod.close_dp_cpu_sync(pg1b)
        # 1c. Single-rank Python OverflowError inside `with self:` marks abort_seq.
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
        # 2. Multi-node DP: auto cleanly uses GlooDpCpuSync without init-failed log;
        # forcing ATOM_DP_SYNC_BACKEND=shm raises ValueError loudly.
        mod._host_fingerprint = lambda: f"vn-{rank // 2}"
        recs: list[logging.LogRecord] = []

        class _Cap(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                recs.append(record)

        h = _Cap()
        mod.logger.addHandler(h)
        try:
            pg_mn = dist.new_group(backend="gloo")
            s_mn = mod.init_dp_cpu_sync(pg_mn)
            assert type(s_mn) is mod.GlooDpCpuSync
            assert s_mn.all_reduce_max_i64([rank + 1]) == (4,)
            assert not any("init failed" in r.getMessage() for r in recs)
            if rank == 0:
                assert any("multi-node DP" in r.getMessage() for r in recs)
        finally:
            mod.logger.removeHandler(h)
        os.environ["ATOM_DP_SYNC_BACKEND"] = "shm"
        with pytest.raises(ValueError, match="ATOM_DP_SYNC_BACKEND"):
            mod.init_dp_cpu_sync(dist.new_group(backend="gloo"))
        os.environ["ATOM_DP_SYNC_BACKEND"] = "auto"
        # 3. Single-node 4-rank: C ring n_elems mismatch (rc=-3) wakes all <2s.
        mod._host_fingerprint = lambda: "single-host"
        pg3 = dist.new_group(backend="gloo")
        s3 = mod.init_dp_cpu_sync(pg3)
        assert isinstance(s3, mod.ShmDpCpuSync)
        t0 = time.monotonic()
        with pytest.raises(RuntimeError) as ei:
            s3.all_gather_i32([1, 2] if rank == 3 else [1, 2, 3])
        assert time.monotonic() - t0 < 2.0
        seen3 = torch.tensor([int("rc=-3" in str(ei.value))], dtype=torch.int64)
        dist.all_reduce(seen3, op=dist.ReduceOp.MAX, group=pg3)
        assert int(seen3[0]) == 1
        # 4. Single-node 4-rank: C ring op_tag mismatch (rc=-3) wakes all <2s.
        pg4 = dist.new_group(backend="gloo")
        s4 = mod.init_dp_cpu_sync(pg4)
        t0 = time.monotonic()
        with pytest.raises(RuntimeError) as ei4:
            if rank < 2:
                s4.all_reduce_max_i64([1, 2])
            else:
                s4.all_reduce_sum_i64_inplace(torch.zeros(2, dtype=torch.int64))
        assert time.monotonic() - t0 < 2.0
        seen4 = torch.tensor([int("rc=-3" in str(ei4.value))], dtype=torch.int64)
        dist.all_reduce(seen4, op=dist.ReduceOp.MAX, group=pg4)
        assert int(seen4[0]) == 1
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
            assert sync.all_gather_i32([rank + 3, rank + 7]).tolist() == [
                [3, 4],
                [7, 8],
            ]
            assert sync.all_reduce_max_i64([rank + 9]) == (10,)
            t_sum = torch.tensor([rank + 2, -(rank + 1)], dtype=torch.int64)
            sync.all_reduce_sum_i64_inplace(t_sum)
            assert t_sum.tolist() == [5, -3]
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
                tc = threading.Timer(0.05, lambda: mod.close_dp_cpu_sync(pg))
                tc.start()
                try:
                    t0 = time.monotonic()
                    with pytest.raises(RuntimeError):
                        s_c.all_reduce_max_i64([1])
                    assert time.monotonic() - t0 < 1.0
                finally:
                    tc.cancel()
                    tc.join()
                assert s_c._torn_down and s_c._mmap is None
            dist.barrier(pg)
            mod.close_dp_cpu_sync(pg)
            # (b) SIGURG ignored; SIGINT raises KeyboardInterrupt <1s & wakes peer.
            s_i = mod.init_dp_cpu_sync(pg)
            if rank == 0:
                signal.signal(signal.SIGURG, lambda *_: None)
                t_urg = threading.Timer(0.02, lambda: os.kill(pid, signal.SIGURG))
                t_int = threading.Timer(0.07, lambda: os.kill(pid, signal.SIGINT))
                t_urg.start()
                t_int.start()
                try:
                    t0 = time.monotonic()
                    with pytest.raises(KeyboardInterrupt):
                        s_i.all_reduce_max_i64([1])
                    assert 0.05 <= time.monotonic() - t0 < 1.0
                finally:
                    t_urg.cancel()
                    t_int.cancel()
                    t_urg.join()
                    t_int.join()
                dist.barrier(pg)
            else:
                dist.barrier(pg)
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
                t_term = threading.Timer(0.05, lambda: os.kill(pid, signal.SIGTERM))
                try:
                    t_term.start()
                    t0 = time.monotonic()
                    with pytest.raises(RuntimeError):
                        s_t.all_reduce_max_i64([1])
                    assert time.monotonic() - t0 < 1.0 and ran_exit == [1]
                    assert s_t._torn_down and s_t._mmap is None
                finally:
                    t_term.cancel()
                    t_term.join()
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
    "abort_c",
    "pair",
    "oserror",
    "base_exc",
    "sig_and_close",
    "timeout",
    "mismatch",
)


@pytest.mark.parametrize("case", _CASES)
def test_shm_dp_sync_parity_and_faults(case: str) -> None:
    if case == "dp2":
        with stubbed_aiter():
            __import__("atom.model_engine.engine_core")
        args = (2, *_ports(2))
        _join(mp.spawn(_worker_parity, args=args, nprocs=2, join=False))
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
