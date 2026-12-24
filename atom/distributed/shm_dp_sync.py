# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Per-DP-group CPU collective transport (/dev/shm, 2-level hier, or Gloo)."""

from __future__ import annotations

import atexit
import contextlib
import ctypes
import logging
import mmap
import os
import re
import socket
import sysconfig
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from atom.utils import envs

logger = logging.getLogger("atom")
MAX_RANKS, MAX_NODES, SLOT_BYTES, BCAST_BYTES = 32, 16, 1024, 32832
MAX_I32_FIELDS, MAX_I64_ELEMS = (SLOT_BYTES - 16) // 4, (SLOT_BYTES - 16) // 8
_SHM_SINGLE = 64 + 8 * MAX_RANKS * SLOT_BYTES
_SHM_HIER, _MAX_I64_CAP = _SHM_SINGLE + 8 * BCAST_BYTES, (1 << 62) - 1
_I32_MIN, _I32_MAX = -(1 << 31), (1 << 31) - 1
_I64_MIN, _I64_MAX = -(1 << 63), (1 << 63) - 1
_C_I32_P, _C_I64_P = ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int64)
_I32_F = "my_rank dp_size hierarchical local_rank local_size my_node num_nodes pad"
_PY_RESTORE = ctypes.pythonapi.PyErr_Restore
_PY_RESTORE.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
_PY_RESTORE.restype = None


class _ShmChannelCtx(ctypes.Structure):
    _fields_ = [
        ("shm_base", ctypes.c_void_p),
        ("leader_scratch", ctypes.c_void_p),
        ("py_exc", ctypes.c_void_p * 3),
        ("timeout_ns", ctypes.c_int64),
        *((k, ctypes.c_int32) for k in _I32_F.split()),
        ("global_rank_map", ctypes.c_int32 * MAX_RANKS),
        ("send_fds", ctypes.c_int32 * MAX_NODES),
        ("recv_fds", ctypes.c_int32 * MAX_NODES),
    ]


_C_CTX_P, _LIB, _LIB_LOCK = ctypes.POINTER(_ShmChannelCtx), None, threading.Lock()
_GROUP_SYNCS: dict[dist.ProcessGroup, GlooDpCpuSync] = {}


def close_all_dp_cpu_syncs() -> None:
    for g in list(_GROUP_SYNCS):
        close_dp_cpu_sync(g)


atexit.register(close_all_dp_cpu_syncs)


def close_dp_cpu_sync(group) -> None:
    if (sync := _GROUP_SYNCS.pop(group, None)) is not None:
        sync.close()


def get_dp_cpu_sync(group) -> GlooDpCpuSync | None:
    return _GROUP_SYNCS.get(group)


def _find_ext_so(here: Path) -> Path:
    sfx = sysconfig.get_config_var("EXT_SUFFIX") or ""
    cand = here / f"_shm_dp_sync{sfx}"
    if cand.is_file():
        return cand
    raise OSError(f"atom.distributed._shm_dp_sync extension not found at {cand}")


def _load_lib() -> ctypes.CDLL:
    global _LIB
    with _LIB_LOCK:
        if _LIB is None:
            so = _find_ext_so(Path(__file__).resolve().parent)
            lib = ctypes.CDLL(str(so), use_errno=True)
            lib.dp_sync_ctx_sizeof.restype = ctypes.c_size_t
            lib.dp_sync_scratch_sizeof.restype = ctypes.c_size_t
            if int(lib.dp_sync_ctx_sizeof()) != ctypes.sizeof(_ShmChannelCtx):
                raise RuntimeError("ShmChannelCtx ABI size mismatch")
            u64, ci = ctypes.c_uint64, ctypes.c_int
            lib.dp_sync_mark_abort_seq.argtypes = [ctypes.c_void_p, u64]
            lib.dp_sync_mark_abort_seq.restype = None
            ag_s = [_C_CTX_P, u64, _C_I32_P, _C_I32_P, ci]
            ar_s = [_C_CTX_P, u64, ci, _C_I64_P, _C_I64_P, ci]
            lib.dp_sync_all_gather_i32.argtypes = ag_s
            lib.dp_sync_all_reduce_i64.argtypes = ar_s
            lib.dp_sync_all_gather_i32.restype = ci
            lib.dp_sync_all_reduce_i64.restype = ci
            _LIB = lib
        return _LIB


def _host_fingerprint() -> str:
    p = Path("/proc/sys/kernel/random/boot_id")
    return f"{socket.gethostname()}:{p.read_text().strip()}"


def _run_agreed(dp_group: dist.ProcessGroup, fn: Callable[[], Any], msg: str) -> Any:
    def _vote(ok: bool) -> bool:
        t = torch.tensor([int(ok)], dtype=torch.int64, device="cpu")
        dist.all_reduce(t, op=dist.ReduceOp.MIN, group=dp_group)
        return int(t[0]) == 1

    try:
        res = fn()
    except BaseException:
        try:
            _vote(False)
        except Exception:
            logger.debug("DP sync failure vote failed", exc_info=True)
        raise
    if not _vote(True):
        raise RuntimeError(msg)
    return res


def _local_ip(master_ip: str = "") -> str:
    def _ok(addr: str) -> bool:
        try:
            return bool(addr) and socket.inet_pton(socket.AF_INET, addr)[0] not in (
                0,
                127,
            )
        except OSError:
            return False

    af, dg = socket.AF_INET, socket.SOCK_DGRAM
    for dst in (master_ip, envs.ATOM_DP_MASTER_IP, "10.255.255.255"):
        if dst:
            with contextlib.suppress(OSError), socket.socket(af, dg) as s:
                s.connect((dst, 1))
                if _ok(cand := s.getsockname()[0]):
                    return cand
    raise RuntimeError("Cannot resolve routable non-loopback IPv4 address")


def _recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        if not (chunk := conn.recv(n - len(buf))):
            raise RuntimeError(f"Unexpected EOF during handshake ({len(buf)}/{n}B)")
        buf.extend(chunk)
    return bytes(buf)


def _pg_timeout_ns(dp_group: dist.ProcessGroup) -> int:
    sec = dp_group._get_backend(torch.device("cpu")).options._timeout.total_seconds()
    return min(max(1, int(sec * 1_000_000_000)), _MAX_I64_CAP)


def _chk(n: int, limit: int = _MAX_I64_CAP) -> int:
    if not (0 < n <= limit):
        raise ValueError(f"DP sync count {n} outside 1..{limit}")
    return n


def _pack_i(vals: Sequence[int], lim: int, lo: int, hi: int, dst) -> int:
    n = _chk(len(vals), lim)
    for i, v in enumerate(vals):
        if not (lo <= v <= hi):
            raise OverflowError(f"DP sync value {v} outside [{lo}, {hi}]")
        dst[i] = v
    return n


def _chk_sum(t: torch.Tensor, limit: int = _MAX_I64_CAP) -> int:
    if t.dtype != torch.int64 or t.device.type != "cpu" or not t.is_contiguous():
        raise ValueError("all_reduce_sum_i64_inplace requires contiguous CPU int64")
    return _chk(t.numel(), limit)


def _mmap_shm(path: str, flags: int, sz: int) -> mmap.mmap:
    fd, rw = os.open(path, flags, 0o600), mmap.PROT_READ | mmap.PROT_WRITE
    try:
        if flags & os.O_CREAT:
            os.posix_fallocate(fd, 0, sz)
        return mmap.mmap(fd, sz, mmap.MAP_SHARED, rw)
    finally:
        os.close(fd)


class GlooDpCpuSync:
    def __init__(self, dp_group: dist.ProcessGroup) -> None:
        self.dp_group, self.dp_size = dp_group, dp_group.size()
        self.my_rank = dp_group.rank()

    def close(self) -> None:
        pass

    def all_gather_i32(self, local_vals: Sequence[int]) -> np.ndarray:
        n = _chk(len(local_vals))
        if self.dp_size <= 1:
            return np.array(local_vals, dtype=np.int32).reshape(n, 1)
        local = torch.tensor(list(local_vals), dtype=torch.int32, device="cpu")
        outs = [torch.empty_like(local) for _ in range(self.dp_size)]
        dist.all_gather(outs, local, group=self.dp_group)
        return torch.stack(outs, dim=1).numpy()

    def all_reduce_max_i64(self, local_vals: Sequence[int]) -> tuple[int, ...]:
        _chk(len(local_vals))
        if self.dp_size <= 1:
            return tuple(int(v) for v in local_vals)
        flags = torch.tensor(list(local_vals), dtype=torch.int64, device="cpu")
        dist.all_reduce(flags, op=dist.ReduceOp.MAX, group=self.dp_group)
        return tuple(flags.tolist())

    def all_reduce_sum_i64_inplace(self, t: torch.Tensor) -> None:
        _chk_sum(t)
        if self.dp_size > 1:
            dist.all_reduce(t, op=dist.ReduceOp.SUM, group=self.dp_group)


class ShmDpCpuSync(GlooDpCpuSync):
    def __init__(self, dp_group: dist.ProcessGroup, mip: str = "") -> None:
        super().__init__(dp_group)
        dp_size, my_rank = self.dp_size, self.my_rank
        self.seq = 0
        self._sockets, self._mmap, self._c_buf, self._shm_path = [], None, None, ""
        self._leader_buf = None
        self._closed = self._broken = self._torn_down = False
        self._cv, self._active_tids = threading.Condition(), {}
        self._ctx = _ShmChannelCtx()

        def _pre() -> tuple[str, int]:
            if not (1 < dp_size <= MAX_RANKS):
                raise ValueError(f"dp_size={dp_size} outside [2, {MAX_RANKS}]")
            self.lib = _load_lib()
            return _host_fingerprint(), _pg_timeout_ns(dp_group)

        host_fp, timeout_ns = _run_agreed(dp_group, _pre, "ShmDpCpuSync: precheck fail")
        hosts = [""] * dp_size
        dist.all_gather_object(hosts, host_fp, group=dp_group)
        by_host: dict[str, list[int]] = {}
        for r, h in enumerate(hosts):
            by_host.setdefault(h, []).append(r)
        nodes, nn = list(by_host), len(by_host)
        self.hierarchical = nn > 1
        self._ag_in = (ctypes.c_int32 * MAX_I32_FIELDS)()
        self._ag_out = np.zeros(MAX_I32_FIELDS * dp_size, dtype=np.int32)
        self._ag_out_ptr = self._ag_out.ctypes.data_as(_C_I32_P)
        self._ar_in = (ctypes.c_int64 * MAX_I64_ELEMS)()
        self._ar_out = (ctypes.c_int64 * MAX_I64_ELEMS)()

        def _tcp(s: socket.socket | None, to_s: float) -> socket.socket:
            sock = s or socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._sockets.append(sock)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.settimeout(to_s)
            return sock

        try:
            lsizes = {len(v) for v in by_host.values()}
            if len(lsizes) != 1 or nn > MAX_NODES:
                raise RuntimeError(f"Unsupported node layout: {by_host}")
            lsize, my_node = next(iter(lsizes)), nodes.index(host_fp)
            lrank = by_host[host_fp].index(my_rank)
            scratch_ptr = None
            if self.hierarchical and lrank == 0:
                self._leader_buf = (
                    ctypes.c_uint8 * int(self.lib.dp_sync_scratch_sizeof())
                )()
                scratch_ptr = ctypes.addressof(self._leader_buf)
            gmap = [r for h in nodes for r in by_host[h]] + [0] * (MAX_RANKS - dp_size)
            neg = (-1,) * MAX_NODES
            self._ctx = _ShmChannelCtx(
                shm_base=None,
                leader_scratch=scratch_ptr,
                timeout_ns=timeout_ns,
                my_rank=my_rank,
                dp_size=dp_size,
                hierarchical=int(self.hierarchical),
                local_rank=lrank,
                local_size=lsize,
                my_node=my_node,
                num_nodes=nn,
                pad=0,
                global_rank_map=(*gmap,),
                send_fds=neg,
                recv_fds=neg,
            )
            self._ctx_ptr = ctypes.byref(self._ctx)
            shm_sz = _SHM_HIER if self.hierarchical else _SHM_SINGLE
            hs_to, lsock_box = max(1.0, min(30.0, timeout_ns / 1_000_000_000)), []

            def _leader_create() -> tuple[str, tuple[str, int] | None]:
                if lrank != 0:
                    return "", None
                tag = re.sub(r"[^A-Za-z0-9_-]", "_", dp_group.group_name or "pg")[:16]
                uid = f"u{os.getuid()}_pg{os.getpgrp()}_{os.getpid()}"
                self._shm_path = f"/dev/shm/atom_dp_{tag}_{uid}_{uuid.uuid4().hex[:12]}"
                cf = os.O_CREAT | os.O_RDWR | os.O_EXCL
                self._mmap = _mmap_shm(self._shm_path, cf, shm_sz)
                if not self.hierarchical:
                    return self._shm_path, None
                ip, ls = _local_ip(mip), _tcp(None, hs_to)
                lsock_box.append(ls)
                ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                ls.bind((ip, 0))
                ls.listen(MAX_NODES * 2)
                return self._shm_path, (ip, ls.getsockname()[1])

            my_path, my_addr = _run_agreed(dp_group, _leader_create, "leader init fail")
            info = [None] * dp_size
            dist.all_gather_object(info, (my_node, lrank, my_path, my_addr), dp_group)
            leaders = {n: (p, a) for n, lr, p, a in info if lr == 0}

            def _attach_and_mesh() -> None:
                if lrank != 0:
                    self._mmap = _mmap_shm(leaders[my_node][0], os.O_RDWR, shm_sz)
                elif self.hierarchical:
                    dl = time.monotonic() + hs_to

                    def _rem() -> float:
                        left = dl - time.monotonic()
                        if left <= 0:
                            raise TimeoutError("Leader mesh handshake timed out")
                        return left

                    for peer in range(nn):
                        if peer != my_node:
                            s = _tcp(None, _rem())
                            s.connect(leaders[peer][1])
                            s.sendall(my_node.to_bytes(4, "little"))
                            s.settimeout(None)
                            self._ctx.send_fds[peer] = s.fileno()
                    seen: set[int] = set()
                    for _ in range(nn - 1):
                        lsock_box[0].settimeout(_rem())
                        conn = _tcp(lsock_box[0].accept()[0], _rem())
                        peer = int.from_bytes(_recv_exact(conn, 4), "little")
                        if not (0 <= peer < nn) or peer == my_node or peer in seen:
                            raise RuntimeError(f"Invalid peer_node={peer}")
                        seen.add(peer)
                        conn.settimeout(None)
                        self._ctx.recv_fds[peer] = conn.fileno()
                    lsock_box[0].close()
                self._c_buf = (ctypes.c_char * shm_sz).from_buffer(self._mmap)
                self._ctx.shm_base = ctypes.addressof(self._c_buf)

            _run_agreed(dp_group, _attach_and_mesh, "ShmDpCpuSync: attach/mesh failed")
            if lrank == 0:
                self._unlink_shm()
            if my_rank == 0:
                m = "hier_2level" if self.hierarchical else "shm_single_node"
                logger.info("[SHM-DPSync] mode=%s nodes=%d dp=%d", m, nn, dp_size)
        except BaseException:
            self.close()
            raise

    def _mark_abort_seq(self, min_seq: int) -> None:
        if self._ctx.shm_base:
            self.lib.dp_sync_mark_abort_seq(self._ctx.shm_base, min_seq)

    def _unlink_shm(self) -> None:
        if self._shm_path:
            try:
                Path(self._shm_path).unlink(missing_ok=True)
            except OSError:
                logger.debug("Failed to unlink %s", self._shm_path, exc_info=True)
            self._shm_path = ""

    def _drop_socks(self) -> None:
        for s in self._sockets:
            try:
                s.close()
            except OSError:
                logger.debug("Failed to close DP sync socket", exc_info=True)
        self._sockets.clear()

    def _finish_teardown(self) -> None:
        if not self._torn_down:
            self._torn_down = True
            self._drop_socks()
            self._unlink_shm()
            self._ctx.shm_base = self._c_buf = None
            self._ctx.leader_scratch = self._leader_buf = None
            if self._mmap is not None:
                self._mmap.close()
                self._mmap = None

    def close(self) -> None:
        if _GROUP_SYNCS.get(self.dp_group) is self:
            _GROUP_SYNCS.pop(self.dp_group, None)
        tid = threading.get_ident()
        with self._cv:
            if not self._closed:
                self._closed = True
                self._mark_abort_seq(1 if self._active_tids else self.seq + 1)
            if tid in self._active_tids:
                return
            self._cv.wait_for(lambda: not self._active_tids)
            self._finish_teardown()

    def __enter__(self) -> None:
        if self._closed or self._broken:
            raise RuntimeError("ShmDpCpuSync channel is closed or aborted")

    def __exit__(self, exc_type, _exc, _tb) -> None:
        if exc_type is not None:
            with self._cv:
                self._broken = True
                self._mark_abort_seq(1)
                if not self._active_tids:
                    self._drop_socks()

    def _call_c(self, fn, *args) -> None:
        tid = threading.get_ident()
        with self._cv:
            if self._closed or self._broken:
                raise RuntimeError("ShmDpCpuSync channel is closed or aborted")
            self._active_tids[tid] = self._active_tids.get(tid, 0) + 1
            self.seq += 1
            seq = self.seq
        try:
            rc = fn(self._ctx_ptr, seq, *args)
            if rc != 0:
                if self._ctx.py_exc[0]:
                    tp, val, tb = self._ctx.py_exc
                    self._ctx.py_exc[:] = (None, None, None)
                    _PY_RESTORE(tp, val, tb)
                raise RuntimeError(f"ShmDpCpuSync collective failed (rc={rc})")
        finally:
            with self._cv:
                if (rem := self._active_tids[tid] - 1) > 0:
                    self._active_tids[tid] = rem
                else:
                    del self._active_tids[tid]
                if not self._active_tids and self._closed:
                    self._finish_teardown()
                    self._cv.notify_all()

    def all_gather_i32(self, local_vals: Sequence[int]) -> np.ndarray:
        with self:
            n = _pack_i(local_vals, MAX_I32_FIELDS, _I32_MIN, _I32_MAX, self._ag_in)
            fn = self.lib.dp_sync_all_gather_i32
            self._call_c(fn, self._ag_in, self._ag_out_ptr, n)
            return self._ag_out[: n * self.dp_size].reshape(n, self.dp_size).copy()

    def all_reduce_max_i64(self, local_vals: Sequence[int]) -> tuple[int, ...]:
        with self:
            n = _pack_i(local_vals, MAX_I64_ELEMS, _I64_MIN, _I64_MAX, self._ar_in)
            fn = self.lib.dp_sync_all_reduce_i64
            self._call_c(fn, 0, self._ar_in, self._ar_out, n)
            return tuple(self._ar_out[:n])

    def all_reduce_sum_i64_inplace(self, t: torch.Tensor) -> None:
        with self:
            n, ptr = _chk_sum(t, MAX_I64_ELEMS), ctypes.cast(t.data_ptr(), _C_I64_P)
            self._call_c(self.lib.dp_sync_all_reduce_i64, 1, ptr, self._ar_out, n)
            ctypes.memmove(t.data_ptr(), self._ar_out, n * 8)


def init_dp_cpu_sync(dp_group: dist.ProcessGroup, master_ip: str = "") -> GlooDpCpuSync:
    if (existing := _GROUP_SYNCS.get(dp_group)) is not None:
        return existing
    gloo = GlooDpCpuSync(dp_group)
    cfg_err, backend = None, "gloo"
    try:
        backend = envs.ATOM_DP_SYNC_BACKEND
    except ValueError as exc:
        cfg_err = exc
    votes = (c := int(backend == "auto"), -c, int(cfg_err is not None))
    c_hi, c_nlo, bad = gloo.all_reduce_max_i64(votes)
    if bad or c_hi != -c_nlo:
        if bad:
            raise cfg_err or ValueError("Invalid ATOM_DP_SYNC_BACKEND on peer")
        raise ValueError("ATOM_DP_SYNC_BACKEND must match on every DP rank")
    sync: GlooDpCpuSync = gloo
    if c_hi == 1 and gloo.dp_size > MAX_RANKS:
        if gloo.my_rank == 0:
            msg = "[SHM-DPSync] dp=%d > %d; using Gloo"
            logger.warning(msg, gloo.dp_size, MAX_RANKS)
    elif c_hi == 1 and gloo.dp_size > 1:
        try:
            sync = ShmDpCpuSync(dp_group, master_ip)
        except Exception:
            logger.exception("[SHM-DPSync] init failed; DP group falling back to Gloo")
    _GROUP_SYNCS[dp_group] = sync
    return sync
