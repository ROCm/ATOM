# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Lock-Free /dev/shm & 2-Level Hierarchical DP Metadata Consensus.

Replaces per-step TCP `gloo:all_gather` (`ubatching.py`) and TCP `gloo:all_reduce`
(`engine_core.py`, `prefill_delayer.py`) with:
  1. Single-node: cache-line-aligned (64B) 8-slot lock-free `/dev/shm` atomic ring
     in C (`_libshm_dp_sync.so`), with zero syscalls on the fast path, zero heap
     allocations, and automatic GIL release via `ctypes.CDLL`.
  2. Multi-node (e.g. EP16 = 4x4): 2-level hierarchical consensus where each node
     aggregates intra-node via `/dev/shm` onto a single node leader (`local_rank=0`),
     only the `N` node leaders exchange one compact packet over a persistent
     `TCP_NODELAY` C socket mesh, and the node leader broadcasts back via `/dev/shm`.
"""

from __future__ import annotations

import atexit
import ctypes
import logging
import mmap
import os
import pickle
import re
import socket
import subprocess
import tempfile
import threading
import uuid
from pathlib import Path

import numpy as np
import torch

logger = logging.getLogger("atom")

RING_DEPTH = 8
MAX_RANKS = 32
SLOT_BYTES = 512
BCAST_BYTES = 8192
MAX_I32_FIELDS = (SLOT_BYTES - 16) // 4   # 124
MAX_I64_ELEMS = (SLOT_BYTES - 16) // 8    # 62
SHM_SINGLE_BYTES = RING_DEPTH * MAX_RANKS * SLOT_BYTES          # 128 KiB
SHM_HIER_BYTES = SHM_SINGLE_BYTES + RING_DEPTH * BCAST_BYTES    # 192 KiB
DEFAULT_TIMEOUT_NS = int(os.environ.get("ATOM_DP_SYNC_TIMEOUT_S", "120")) * 1_000_000_000

_LIB: ctypes.CDLL | None = None
_LIB_LOCK = threading.Lock()
_RINGS: dict[tuple[str, int], "ShmDPChannel"] = {}
_DISABLED_CHANNELS: set[tuple[str, int]] = set()
_ATEXIT_REGISTERED = False


def _cleanup_all_channels() -> None:
    for chan in list(_RINGS.values()):
        try:
            chan.close()
        except Exception:
            pass
    _RINGS.clear()


def _ensure_atexit() -> None:
    global _ATEXIT_REGISTERED
    if not _ATEXIT_REGISTERED:
        atexit.register(_cleanup_all_channels)
        _ATEXIT_REGISTERED = True


def _load_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    with _LIB_LOCK:
        if _LIB is not None:
            return _LIB
        here = Path(__file__).resolve().parent
        c_src = here / "_shm_dp_sync.c"
        so_path = here / "_libshm_dp_sync.so"
        if not so_path.exists():
            # Atomic build via pid-unique temp file + rename so concurrent ranks never race
            tmp_so = (
                Path(tempfile.gettempdir())
                / f"_libshm_dp_sync_{os.getpid()}_{uuid.uuid4().hex[:8]}.so"
            )
            subprocess.run(
                [
                    "gcc", "-O3", "-march=native", "-shared", "-fPIC", "-pthread",
                    str(c_src), "-o", str(tmp_so),
                ],
                check=True,
            )
            try:
                os.replace(tmp_so, so_path)
            except OSError:
                so_path = tmp_so
        lib = ctypes.CDLL(str(so_path), use_errno=True)

        c_void_p = ctypes.c_void_p
        c_int = ctypes.c_int
        c_u64 = ctypes.c_uint64
        c_i64 = ctypes.c_int64
        c_i32_p = ctypes.POINTER(ctypes.c_int32)
        c_i64_p = ctypes.POINTER(ctypes.c_int64)
        c_int_p = ctypes.POINTER(ctypes.c_int)

        lib.shm_all_gather_i32_colmajor.argtypes = [
            c_void_p, c_int, c_int, c_u64, c_i32_p, c_i32_p, c_int, c_i64,
        ]
        lib.shm_all_gather_i32_colmajor.restype = c_int

        lib.shm_all_reduce_max_i64.argtypes = [
            c_void_p, c_int, c_int, c_u64, c_i64_p, c_i64_p, c_int, c_i64,
        ]
        lib.shm_all_reduce_max_i64.restype = c_int

        lib.shm_all_reduce_sum_i64.argtypes = [
            c_void_p, c_int, c_int, c_u64, c_i64_p, c_i64_p, c_int, c_i64,
        ]
        lib.shm_all_reduce_sum_i64.restype = c_int

        lib.hier_all_gather_i32_colmajor.argtypes = [
            c_void_p, c_int, c_int, c_int, c_int, c_int_p, c_int_p, c_int_p,
            c_u64, c_i32_p, c_i32_p, c_int, c_i64,
        ]
        lib.hier_all_gather_i32_colmajor.restype = c_int

        lib.hier_all_reduce_i64.argtypes = [
            c_void_p, c_int, c_int, c_int, c_int, c_int, c_int_p, c_int_p,
            c_u64, c_i64_p, c_i64_p, c_int, c_i64,
        ]
        lib.hier_all_reduce_i64.restype = c_int

        _LIB = lib
        return lib


def _host_fingerprint() -> str:
    boot_id = ""
    try:
        boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        pass
    return f"{socket.gethostname()}:{boot_id}"


def _pg_gather_objects(dp_group, obj) -> list:
    dp_size = dp_group.size()
    raw = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    if len(raw) > 1020:
        raise ValueError(f"ShmDPChannel bootstrap payload too large: {len(raw)}")
    pkt = torch.zeros(1024, dtype=torch.uint8, device="cpu")
    pkt[:4] = torch.frombuffer(bytearray(len(raw).to_bytes(4, "little")), dtype=torch.uint8)
    pkt[4 : 4 + len(raw)] = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
    gathered = [torch.zeros(1024, dtype=torch.uint8, device="cpu") for _ in range(dp_size)]
    w = dp_group.allgather([gathered], [pkt])
    w.wait()
    out = []
    for t in gathered:
        b = bytes(t.numpy())
        n = int.from_bytes(b[:4], "little")
        out.append(pickle.loads(b[4 : 4 + n]))
    return out


def _pg_barrier(dp_group) -> None:
    t = torch.zeros(1, dtype=torch.int64, device="cpu")
    w = dp_group.allreduce([t])
    w.wait()


def _local_ip() -> str:
    ip = os.environ.get("ATOM_DP_SYNC_LEADER_IP", "").strip()
    if ip:
        return ip
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def _sanitize_tag(raw: str, max_len: int = 24) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "_", raw or "pg")
    return cleaned[:max_len] or "pg"


def _build_shm_path(name: str, dp_group, prefix: str = "atom_dp") -> str:
    safe_name = _sanitize_tag(name, 20)
    pg_name = getattr(dp_group, "group_name", "") or ""
    safe_pg = _sanitize_tag(str(pg_name), 16)
    uid = os.getuid() if hasattr(os, "getuid") else 0
    try:
        pgid = os.getpgrp()
    except (AttributeError, OSError):
        pgid = os.getpid()
    mport = _sanitize_tag(
        os.environ.get("MASTER_PORT") or os.environ.get("ATOM_DP_MASTER_PORT") or "0",
        12,
    )
    return (
        f"/dev/shm/{prefix}_{safe_name}_{safe_pg}"
        f"_u{uid}_mp{mport}_pg{pgid}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    )


def is_real_process_group(dp_group) -> bool:
    return dp_group is not None and isinstance(dp_group, torch.distributed.ProcessGroup)


class ShmDPChannel:
    """Lock-free `/dev/shm` (single-node) or 2-level hierarchical (multi-node) DP channel."""

    def __init__(self, name: str, dp_group, force_hier_nodes: int = 0) -> None:
        self.lib = _load_lib()
        self.name = name
        self.dp_group = dp_group
        self.dp_size = dp_group.size()
        self.my_rank = dp_group.rank()
        if self.dp_size > MAX_RANKS:
            raise ValueError(f"dp_size={self.dp_size} exceeds MAX_RANKS={MAX_RANKS}")
        self.seq = 0
        self._sockets: list[socket.socket] = []
        self._mmap: mmap.mmap | None = None
        self._c_buf = None
        self._shm_path: str = ""
        self._closed = False

        # Pre-allocated scratch buffers for zero-allocation hot loops
        self._gather_in = np.zeros(MAX_I32_FIELDS, dtype=np.int32)
        self._gather_out_ring = (
            np.zeros((MAX_I32_FIELDS, self.dp_size), dtype=np.int32),
            np.zeros((MAX_I32_FIELDS, self.dp_size), dtype=np.int32),
        )
        self._reduce_in = np.zeros(MAX_I64_ELEMS, dtype=np.int64)
        self._reduce_out = np.zeros(MAX_I64_ELEMS, dtype=np.int64)

        host_fp = _host_fingerprint()
        if force_hier_nodes > 1 and self.dp_size % force_hier_nodes == 0:
            local_sz = self.dp_size // force_hier_nodes
            host_fp = f"{host_fp}:vnode{self.my_rank // local_sz}"

        hosts = _pg_gather_objects(dp_group, host_fp)

        unique_hosts: list[str] = []
        host_to_ranks: dict[str, list[int]] = {}
        for r, h in enumerate(hosts):
            if h not in host_to_ranks:
                unique_hosts.append(h)
                host_to_ranks[h] = []
            host_to_ranks[h].append(r)

        self.num_nodes = len(unique_hosts)
        self.hierarchical = self.num_nodes > 1

        _ensure_atexit()
        try:
            if not self.hierarchical:
                shm_bytes = SHM_SINGLE_BYTES
                shm_path = ""
                if self.my_rank == 0:
                    shm_path = _build_shm_path(name, dp_group, prefix="atom_dp")
                    self._shm_path = shm_path
                    fd = os.open(shm_path, os.O_CREAT | os.O_RDWR | os.O_EXCL, 0o600)
                    try:
                        os.ftruncate(fd, shm_bytes)
                        self._mmap = mmap.mmap(
                            fd, shm_bytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE
                        )
                    finally:
                        os.close(fd)
                paths = _pg_gather_objects(dp_group, shm_path)
                shm_path = paths[0]
                if self.my_rank != 0:
                    fd = os.open(shm_path, os.O_RDWR)
                    try:
                        self._mmap = mmap.mmap(
                            fd, shm_bytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE
                        )
                    finally:
                        os.close(fd)
                _pg_barrier(dp_group)
                if self.my_rank == 0:
                    try:
                        os.unlink(shm_path)
                    except OSError:
                        pass
                    self._shm_path = ""
                self._buf_type = ctypes.c_char * shm_bytes
                self._c_buf = self._buf_type.from_buffer(self._mmap)
                self._base_ptr = ctypes.addressof(self._c_buf)
                if self.my_rank == 0:
                    logger.info(
                        "[SHM-DPSync] channel=%s mode=shm_single_node dp_size=%d bytes=%d",
                        name, self.dp_size, shm_bytes,
                    )
            else:
                # 2-Level Hierarchical mode (e.g. EP16 = 4 nodes x 4 ranks)
                local_sizes = {len(v) for v in host_to_ranks.values()}
                if len(local_sizes) != 1:
                    raise RuntimeError(
                        f"Asymmetric ranks per node unsupported in hier mode: {host_to_ranks}"
                    )
                self.local_size = next(iter(local_sizes))
                if self.num_nodes > 16:
                    raise RuntimeError(f"num_nodes={self.num_nodes} exceeds 16")
                self.my_node = unique_hosts.index(host_fp)
                my_node_ranks = host_to_ranks[host_fp]
                self.local_rank = my_node_ranks.index(self.my_rank)

                flat_map = [r for h in unique_hosts for r in host_to_ranks[h]]
                self._global_rank_map = (ctypes.c_int * self.dp_size)(*flat_map)

                shm_bytes = SHM_HIER_BYTES
                my_shm_path = ""
                listen_addr = None
                listen_sock = None
                if self.local_rank == 0:
                    my_shm_path = _build_shm_path(name, dp_group, prefix="atom_dph")
                    self._shm_path = my_shm_path
                    fd = os.open(my_shm_path, os.O_CREAT | os.O_RDWR | os.O_EXCL, 0o600)
                    try:
                        os.ftruncate(fd, shm_bytes)
                        self._mmap = mmap.mmap(
                            fd, shm_bytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE
                        )
                    finally:
                        os.close(fd)

                    listen_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    listen_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    listen_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    ip = "127.0.0.1" if force_hier_nodes > 1 else _local_ip()
                    listen_sock.bind((ip, 0))
                    listen_sock.listen(self.num_nodes * 2)
                    self._sockets.append(listen_sock)
                    listen_addr = (ip, listen_sock.getsockname()[1])

                node_info = _pg_gather_objects(
                    dp_group, (self.my_node, self.local_rank, my_shm_path, listen_addr)
                )
                node_shm_paths = {}
                leader_addrs = {}
                for n_idx, l_rk, spath, laddr in node_info:
                    if l_rk == 0:
                        node_shm_paths[n_idx] = spath
                        leader_addrs[n_idx] = laddr

                if self.local_rank != 0:
                    fd = os.open(node_shm_paths[self.my_node], os.O_RDWR)
                    try:
                        self._mmap = mmap.mmap(
                            fd, shm_bytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE
                        )
                    finally:
                        os.close(fd)

                send_fds = [-1] * self.num_nodes
                recv_fds = [-1] * self.num_nodes
                if self.local_rank == 0:
                    accepted: dict[int, socket.socket] = {}
                    accept_err: list[BaseException] = []

                    def _accept_loop() -> None:
                        try:
                            for _ in range(self.num_nodes - 1):
                                conn, _ = listen_sock.accept()
                                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                                peer_node = int.from_bytes(conn.recv(4), "little")
                                accepted[peer_node] = conn
                        except BaseException as exc:
                            accept_err.append(exc)

                    t = threading.Thread(target=_accept_loop, daemon=True)
                    t.start()
                    for peer_node in range(self.num_nodes):
                        if peer_node == self.my_node:
                            continue
                        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                        s.connect(leader_addrs[peer_node])
                        s.sendall(self.my_node.to_bytes(4, "little"))
                        self._sockets.append(s)
                        send_fds[peer_node] = s.fileno()
                    t.join(timeout=30.0)
                    if accept_err:
                        raise RuntimeError(f"Leader mesh accept failed: {accept_err[0]}")
                    if len(accepted) != self.num_nodes - 1:
                        raise RuntimeError(
                            f"Leader mesh incomplete: got {len(accepted)}/{self.num_nodes - 1}"
                        )
                    for peer_node, conn in accepted.items():
                        self._sockets.append(conn)
                        recv_fds[peer_node] = conn.fileno()

                _pg_barrier(dp_group)
                if self.local_rank == 0:
                    try:
                        os.unlink(node_shm_paths[self.my_node])
                    except OSError:
                        pass
                    self._shm_path = ""

                self._send_fds = (ctypes.c_int * self.num_nodes)(*send_fds)
                self._recv_fds = (ctypes.c_int * self.num_nodes)(*recv_fds)
                self._buf_type = ctypes.c_char * shm_bytes
                self._c_buf = self._buf_type.from_buffer(self._mmap)
                self._base_ptr = ctypes.addressof(self._c_buf)
                if self.my_rank == 0:
                    logger.info(
                        "[SHM-DPSync] channel=%s mode=hier_2level nodes=%d local_size=%d dp_size=%d",
                        name, self.num_nodes, self.local_size, self.dp_size,
                    )
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for s in self._sockets:
            try:
                s.close()
            except OSError:
                pass
        self._sockets.clear()
        self._c_buf = None
        if self._mmap is not None:
            try:
                self._mmap.close()
            except (BufferError, ValueError, OSError):
                pass
            self._mmap = None
        if self._shm_path:
            try:
                os.unlink(self._shm_path)
            except OSError:
                pass
            self._shm_path = ""

    def all_gather_i32_colmajor(self, local_vals: np.ndarray, n_fields: int) -> np.ndarray:
        if self._closed:
            raise RuntimeError(f"ShmDPChannel({self.name}) is closed")
        self.seq += 1
        out = self._gather_out_ring[self.seq & 1][:n_fields]
        in_ptr = local_vals.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        out_ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        if not self.hierarchical:
            rc = self.lib.shm_all_gather_i32_colmajor(
                self._base_ptr, self.my_rank, self.dp_size, self.seq,
                in_ptr, out_ptr, n_fields, DEFAULT_TIMEOUT_NS,
            )
        else:
            rc = self.lib.hier_all_gather_i32_colmajor(
                self._base_ptr, self.local_rank, self.local_size, self.my_node, self.num_nodes,
                self._global_rank_map, self._send_fds, self._recv_fds,
                self.seq, in_ptr, out_ptr, n_fields, DEFAULT_TIMEOUT_NS,
            )
        if rc != 0:
            raise RuntimeError(f"ShmDPChannel({self.name}) all_gather failed with rc={rc}")
        return out

    def all_reduce_max_i64(self, local_vals: np.ndarray, n_elems: int) -> np.ndarray:
        if self._closed:
            raise RuntimeError(f"ShmDPChannel({self.name}) is closed")
        self.seq += 1
        out = self._reduce_out[:n_elems]
        in_ptr = local_vals.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
        out_ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
        if not self.hierarchical:
            rc = self.lib.shm_all_reduce_max_i64(
                self._base_ptr, self.my_rank, self.dp_size, self.seq,
                in_ptr, out_ptr, n_elems, DEFAULT_TIMEOUT_NS,
            )
        else:
            rc = self.lib.hier_all_reduce_i64(
                self._base_ptr, self.local_rank, self.local_size, self.my_node, self.num_nodes, 0,
                self._send_fds, self._recv_fds,
                self.seq, in_ptr, out_ptr, n_elems, DEFAULT_TIMEOUT_NS,
            )
        if rc != 0:
            raise RuntimeError(f"ShmDPChannel({self.name}) all_reduce_max failed with rc={rc}")
        return out

    def all_reduce_sum_i64_inplace(self, tensor_i64: torch.Tensor) -> None:
        if self._closed:
            raise RuntimeError(f"ShmDPChannel({self.name}) is closed")
        if tensor_i64.dtype != torch.int64 or tensor_i64.device.type != "cpu" or not tensor_i64.is_contiguous():
            raise ValueError("all_reduce_sum_i64_inplace requires contiguous CPU int64 tensor")
        self.seq += 1
        n_elems = tensor_i64.numel()
        ptr = ctypes.cast(tensor_i64.data_ptr(), ctypes.POINTER(ctypes.c_int64))
        out_ptr = self._reduce_out.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
        if not self.hierarchical:
            rc = self.lib.shm_all_reduce_sum_i64(
                self._base_ptr, self.my_rank, self.dp_size, self.seq,
                ptr, out_ptr, n_elems, DEFAULT_TIMEOUT_NS,
            )
        else:
            rc = self.lib.hier_all_reduce_i64(
                self._base_ptr, self.local_rank, self.local_size, self.my_node, self.num_nodes, 1,
                self._send_fds, self._recv_fds,
                self.seq, ptr, out_ptr, n_elems, DEFAULT_TIMEOUT_NS,
            )
        if rc != 0:
            raise RuntimeError(f"ShmDPChannel({self.name}) all_reduce_sum failed with rc={rc}")
        ctypes.memmove(tensor_i64.data_ptr(), out_ptr, n_elems * 8)


def get_shm_dp_channel(name: str, dp_group) -> ShmDPChannel:
    key = (name, id(dp_group))
    chan = _RINGS.get(key)
    if chan is None:
        force_nodes = int(os.environ.get("ATOM_DP_SYNC_FORCE_HIER_NODES", "0") or "0")
        chan = ShmDPChannel(name, dp_group, force_hier_nodes=force_nodes)
        _RINGS[key] = chan
    return chan


def try_get_shm_dp_channel(name: str, dp_group) -> ShmDPChannel | None:
    key = (name, id(dp_group))
    if key in _DISABLED_CHANNELS:
        return None
    try:
        return get_shm_dp_channel(name, dp_group)
    except Exception as exc:
        _DISABLED_CHANNELS.add(key)
        logger.warning(
            "[SHM-DPSync] channel=%s init failed (%s); falling back to gloo",
            name, exc,
        )
        return None
