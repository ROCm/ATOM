# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Per-DP-group CPU collective transport (single-node /dev/shm ring or Gloo)."""

from __future__ import annotations

import atexit
import ctypes
import logging
import mmap
import os
import re
import socket
import sysconfig
import threading
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from atom.utils import envs

logger = logging.getLogger("atom")
MAX_RANKS, SLOT_BYTES = 32, 1024
MAX_I32_FIELDS, MAX_I64_ELEMS = (SLOT_BYTES - 16) // 4, (SLOT_BYTES - 16) // 8
_SHM_BYTES, _MAX_I64_CAP = 64 + 8 * MAX_RANKS * SLOT_BYTES, (1 << 62) - 1
_I32_MIN, _I32_MAX = -(1 << 31), (1 << 31) - 1
_I64_MIN, _I64_MAX = -(1 << 63), (1 << 63) - 1
_PY_DLL = ctypes.PyDLL(None)
_PY_RESTORE = _PY_DLL.PyErr_Restore
_PY_RESTORE.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
_PY_RESTORE.restype = None


class _ShmChannelCtx(ctypes.Structure):
    _fields_ = [
        ("shm_base", ctypes.c_void_p),
        ("py_exc", ctypes.c_void_p * 3),
        ("timeout_ns", ctypes.c_int64),
        ("my_rank", ctypes.c_int32),
        ("dp_size", ctypes.c_int32),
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
            if int(lib.dp_sync_ctx_sizeof()) != ctypes.sizeof(_ShmChannelCtx):
                raise RuntimeError("ShmChannelCtx ABI size mismatch")
            vp, u64, ci = ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int
            lib.dp_sync_mark_abort_seq.argtypes = [vp, u64]
            lib.dp_sync_mark_abort_seq.restype = None
            lib.dp_sync_all_gather_i32.argtypes = [_C_CTX_P, u64, vp, vp, ci]
            lib.dp_sync_all_reduce_i64.argtypes = [_C_CTX_P, u64, ci, vp, vp, ci]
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


def _pg_timeout_ns(dp_group: dist.ProcessGroup) -> int:
    # Private _get_backend/_timeout needed for PyTorch 2.10-2.15 without get_backend().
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


def _chk_sum(tensor: torch.Tensor, limit: int = _MAX_I64_CAP) -> int:
    if tensor.dtype != torch.int64 or not tensor.is_cpu or not tensor.is_contiguous():
        raise ValueError("all_reduce_sum_i64_inplace requires contiguous CPU int64")
    return _chk(tensor.numel(), limit)


def _mmap_shm(path: str, flags: int, sz: int) -> mmap.mmap:
    fd, rw = os.open(path, flags, 0o600), mmap.PROT_READ | mmap.PROT_WRITE
    try:
        if flags & os.O_CREAT:
            os.posix_fallocate(fd, 0, sz)
        return mmap.mmap(fd, sz, mmap.MAP_SHARED, rw)
    finally:
        os.close(fd)


def gloo_all_gather_i32(
    local_vals: Sequence[int], group, world_size: int
) -> np.ndarray:
    _chk(len(local_vals))
    local = torch.tensor(list(local_vals), dtype=torch.int32, device="cpu")
    outs = [torch.empty_like(local) for _ in range(world_size)]
    dist.all_gather(outs, local, group=group)
    return torch.stack(outs, dim=1).numpy()


def gloo_all_reduce_max_i64(local_vals: Sequence[int], group) -> tuple[int, ...]:
    _chk(len(local_vals))
    flags = torch.tensor(list(local_vals), dtype=torch.int64, device="cpu")
    dist.all_reduce(flags, op=dist.ReduceOp.MAX, group=group)
    return tuple(flags.tolist())


def gloo_all_reduce_sum_i64_inplace(tensor: torch.Tensor, group) -> None:
    _chk_sum(tensor)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=group)


class GlooDpCpuSync:
    def __init__(self, dp_group: dist.ProcessGroup) -> None:
        self.dp_group, self.dp_size = dp_group, dp_group.size()
        self.my_rank = dp_group.rank()

    def close(self) -> None:
        pass

    def all_gather_i32(self, local_vals: Sequence[int]) -> np.ndarray:
        return gloo_all_gather_i32(local_vals, self.dp_group, self.dp_size)

    def all_reduce_max_i64(self, local_vals: Sequence[int]) -> tuple[int, ...]:
        return gloo_all_reduce_max_i64(local_vals, self.dp_group)

    def all_reduce_sum_i64_inplace(self, tensor: torch.Tensor) -> None:
        gloo_all_reduce_sum_i64_inplace(tensor, self.dp_group)


class ShmDpCpuSync(GlooDpCpuSync):
    def __init__(self, dp_group: dist.ProcessGroup) -> None:
        super().__init__(dp_group)
        dp_size, my_rank = self.dp_size, self.my_rank
        self.seq = self._enter_seq = 0
        self._mmap, self._c_buf, self._shm_path = None, None, ""
        self._closed = self._broken = self._torn_down = False
        self._cv, self._active_tids = threading.Condition(), {}
        self._ctx = _ShmChannelCtx()

        def _pre() -> int:
            if not (1 < dp_size <= MAX_RANKS):
                raise ValueError(f"dp_size={dp_size} outside [2, {MAX_RANKS}]")
            self.lib = _load_lib()
            return _pg_timeout_ns(dp_group)

        timeout_ns = _run_agreed(dp_group, _pre, "ShmDpCpuSync: precheck fail")
        self._ag_in = (ctypes.c_int32 * MAX_I32_FIELDS)()
        self._ag_in_ptr = ctypes.addressof(self._ag_in)
        self._ag_out = np.zeros(MAX_I32_FIELDS * dp_size, dtype=np.int32)
        self._ag_out_ptr = self._ag_out.ctypes.data
        self._ar_in = (ctypes.c_int64 * MAX_I64_ELEMS)()
        self._ar_in_ptr = ctypes.addressof(self._ar_in)
        self._ar_out = (ctypes.c_int64 * MAX_I64_ELEMS)()
        self._ar_out_ptr = ctypes.addressof(self._ar_out)

        try:
            self._ctx = _ShmChannelCtx(
                shm_base=None,
                timeout_ns=timeout_ns,
                my_rank=my_rank,
                dp_size=dp_size,
            )
            self._ctx_ptr = ctypes.byref(self._ctx)

            def _leader_create() -> str:
                if my_rank != 0:
                    return ""
                tag = re.sub(r"[^A-Za-z0-9_-]", "_", dp_group.group_name or "pg")[:16]
                uid = f"u{os.getuid()}_pg{os.getpgrp()}_{os.getpid()}"
                self._shm_path = f"/dev/shm/atom_dp_{tag}_{uid}_{uuid.uuid4().hex[:12]}"
                cf = os.O_CREAT | os.O_RDWR | os.O_EXCL
                self._mmap = _mmap_shm(self._shm_path, cf, _SHM_BYTES)
                return self._shm_path

            my_path = _run_agreed(dp_group, _leader_create, "leader init fail")
            paths = [""] * dp_size
            dist.all_gather_object(paths, my_path, group=dp_group)

            def _attach() -> None:
                if my_rank != 0:
                    self._mmap = _mmap_shm(paths[0], os.O_RDWR, _SHM_BYTES)
                self._c_buf = (ctypes.c_char * _SHM_BYTES).from_buffer(self._mmap)
                self._ctx.shm_base = ctypes.addressof(self._c_buf)

            _run_agreed(dp_group, _attach, "ShmDpCpuSync: attach failed")
            if my_rank == 0:
                self._unlink_shm()
                logger.info("[SHM-DPSync] mode=shm_single_node dp=%d", dp_size)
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

    def _finish_teardown(self) -> None:
        if not self._torn_down:
            self._torn_down = True
            self._unlink_shm()
            self._ctx.shm_base = self._c_buf = None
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
                self._mark_abort_seq(self.seq if self._active_tids else self.seq + 1)
            if tid in self._active_tids:
                return
            self._cv.wait_for(lambda: not self._active_tids)
            self._finish_teardown()

    def __enter__(self) -> None:
        if self._closed or self._broken:
            raise RuntimeError("ShmDpCpuSync channel is closed or aborted")
        self._enter_seq = self.seq

    def __exit__(self, exc_type, _exc, _tb) -> None:
        if exc_type is not None:
            with self._cv:
                self._broken = True
                self._mark_abort_seq(self._enter_seq + 1)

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
            self._call_c(fn, self._ag_in_ptr, self._ag_out_ptr, n)
            return self._ag_out[: n * self.dp_size].reshape(n, self.dp_size).copy()

    def all_reduce_max_i64(self, local_vals: Sequence[int]) -> tuple[int, ...]:
        with self:
            n = _pack_i(local_vals, MAX_I64_ELEMS, _I64_MIN, _I64_MAX, self._ar_in)
            fn = self.lib.dp_sync_all_reduce_i64
            self._call_c(fn, 0, self._ar_in_ptr, self._ar_out_ptr, n)
            return tuple(self._ar_out[:n])

    def all_reduce_sum_i64_inplace(self, tensor: torch.Tensor) -> None:
        with self:
            n, ptr = _chk_sum(tensor, MAX_I64_ELEMS), tensor.data_ptr()
            self._call_c(self.lib.dp_sync_all_reduce_i64, 1, ptr, ptr, n)


def init_dp_cpu_sync(dp_group: dist.ProcessGroup) -> GlooDpCpuSync:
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
            host_fp = _run_agreed(
                dp_group, _host_fingerprint, "ShmDpCpuSync: host check failed"
            )
            hosts = [""] * gloo.dp_size
            dist.all_gather_object(hosts, host_fp, group=dp_group)
            n_nodes = len(set(hosts))
            if n_nodes > 1:
                if gloo.my_rank == 0:
                    msg = "[SHM-DPSync] multi-node DP (nodes=%d, dp=%d); using Gloo"
                    logger.info(msg, n_nodes, gloo.dp_size)
            else:
                sync = ShmDpCpuSync(dp_group)
        except Exception:
            logger.exception("[SHM-DPSync] init failed; DP group falling back to Gloo")
    _GROUP_SYNCS[dp_group] = sync
    return sync
