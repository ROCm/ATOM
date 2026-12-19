# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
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
import hashlib
import logging
import mmap
import os
import pickle
import re
import socket
import struct
import subprocess
import tempfile
import threading
import uuid
from pathlib import Path

import numpy as np
import torch

from atom.utils import envs

logger = logging.getLogger("atom")

RING_DEPTH = 8
MAX_RANKS = 32
SLOT_BYTES = 512
BCAST_BYTES = 8192
MAX_I32_FIELDS = (SLOT_BYTES - 16) // 4  # 124
MAX_I64_ELEMS = (SLOT_BYTES - 16) // 8  # 62
SHM_SINGLE_BYTES = RING_DEPTH * MAX_RANKS * SLOT_BYTES  # 128 KiB
SHM_HIER_BYTES = SHM_SINGLE_BYTES + RING_DEPTH * BCAST_BYTES  # 192 KiB
_COMPILE_FLAGS = ("-O3", "-shared", "-fPIC", "-pthread")
_SIOCGIFADDR = 0x8915

_LIB: ctypes.CDLL | None = None
_LIB_LOCK = threading.Lock()
_RINGS: dict[tuple[str, int], ShmDPChannel] = {}
_DISABLED_CHANNELS: set[tuple[str, int]] = set()
_ATEXIT_REGISTERED = False


def _timeout_ns() -> int:
    return envs.ATOM_DP_SYNC_TIMEOUT_S * 1_000_000_000


def _cleanup_all_channels() -> None:
    for chan in list(_RINGS.values()):
        try:
            chan.close()
        except OSError:
            logger.debug("[SHM-DPSync] ignoring error while closing channel at exit")
    _RINGS.clear()


def _ensure_atexit() -> None:
    global _ATEXIT_REGISTERED
    if not _ATEXIT_REGISTERED:
        atexit.register(_cleanup_all_channels)
        _ATEXIT_REGISTERED = True


def _cache_dir() -> Path:
    custom = os.environ.get("ATOM_CACHE_DIR", "").strip()
    if custom:
        return Path(custom) / "shm_dp_sync"
    uid = os.getuid() if hasattr(os, "getuid") else 0
    return Path(tempfile.gettempdir()) / f"atom_shm_dp_cache_{uid}"


def _so_cache_path(c_src: Path) -> Path:
    digest = hashlib.sha256(
        c_src.read_bytes() + b"\0" + " ".join(_COMPILE_FLAGS).encode("utf-8")
    ).hexdigest()[:16]
    return _cache_dir() / f"_libshm_dp_sync_{digest}.so"


def _load_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    with _LIB_LOCK:
        if _LIB is not None:
            return _LIB
        here = Path(__file__).resolve().parent
        c_src = here / "_shm_dp_sync.c"
        so_path = _so_cache_path(c_src)
        if not so_path.exists():
            so_path.parent.mkdir(parents=True, exist_ok=True)
            # Stage temp .so in the SAME directory as `so_path` so os.replace
            # is always an atomic same-filesystem rename (never EXDEV).
            tmp_so = (
                so_path.parent
                / f".{so_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
            )
            try:
                subprocess.run(
                    ["gcc", *_COMPILE_FLAGS, str(c_src), "-o", str(tmp_so)],
                    check=True,
                )
                os.replace(tmp_so, so_path)
            finally:
                if tmp_so.exists():
                    try:
                        tmp_so.unlink()
                    except OSError:
                        logger.debug("[SHM-DPSync] failed to unlink temp so %s", tmp_so)
        lib = ctypes.CDLL(str(so_path), use_errno=True)

        c_void_p = ctypes.c_void_p
        c_int = ctypes.c_int
        c_u64 = ctypes.c_uint64
        c_i64 = ctypes.c_int64
        c_i32_p = ctypes.POINTER(ctypes.c_int32)
        c_i64_p = ctypes.POINTER(ctypes.c_int64)
        c_int_p = ctypes.POINTER(ctypes.c_int)

        lib.shm_all_gather_i32_colmajor.argtypes = [
            c_void_p,
            c_int,
            c_int,
            c_u64,
            c_i32_p,
            c_i32_p,
            c_int,
            c_i64,
        ]
        lib.shm_all_gather_i32_colmajor.restype = c_int

        lib.shm_all_reduce_max_i64.argtypes = [
            c_void_p,
            c_int,
            c_int,
            c_u64,
            c_i64_p,
            c_i64_p,
            c_int,
            c_i64,
        ]
        lib.shm_all_reduce_max_i64.restype = c_int

        lib.shm_all_reduce_sum_i64.argtypes = [
            c_void_p,
            c_int,
            c_int,
            c_u64,
            c_i64_p,
            c_i64_p,
            c_int,
            c_i64,
        ]
        lib.shm_all_reduce_sum_i64.restype = c_int

        lib.hier_all_gather_i32_colmajor.argtypes = [
            c_void_p,
            c_int,
            c_int,
            c_int,
            c_int,
            c_int_p,
            c_int_p,
            c_int_p,
            c_u64,
            c_i32_p,
            c_i32_p,
            c_int,
            c_i64,
        ]
        lib.hier_all_gather_i32_colmajor.restype = c_int

        lib.hier_all_reduce_i64.argtypes = [
            c_void_p,
            c_int,
            c_int,
            c_int,
            c_int,
            c_int,
            c_int_p,
            c_int_p,
            c_u64,
            c_i64_p,
            c_i64_p,
            c_int,
            c_i64,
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
    pkt[:4] = torch.frombuffer(
        bytearray(len(raw).to_bytes(4, "little")), dtype=torch.uint8
    )
    pkt[4 : 4 + len(raw)] = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
    gathered = [
        torch.zeros(1024, dtype=torch.uint8, device="cpu") for _ in range(dp_size)
    ]
    w = dp_group.allgather([gathered], [pkt])
    w.wait()
    out = []
    for t in gathered:
        b = bytes(t.numpy())
        n = int.from_bytes(b[:4], "little")
        out.append(pickle.loads(b[4 : 4 + n]))
    return out


def _pg_all_ok(dp_group, local_ok: bool) -> bool:
    """Exchange a MIN-allreduce consensus flag across ``dp_group``.

    Returns True iff every rank reported ``local_ok=True``. Ensures that a
    single-rank init failure never leaves peers blocked or split across
    different sync backends.
    """
    t = torch.tensor([1 if local_ok else 0], dtype=torch.int64, device="cpu")
    opts = torch.distributed.AllreduceOptions()
    opts.reduceOp = torch.distributed.ReduceOp.MIN
    w = dp_group.allreduce([t], opts)
    w.wait()
    return int(t.item()) == 1


def _is_non_loopback_ipv4(ip: str) -> bool:
    if not ip:
        return False
    try:
        packed = socket.inet_aton(ip)
    except OSError:
        return False
    return packed[0] != 127 and ip != "0.0.0.0"


def _ifname_ipv4(ifname: str) -> str | None:
    try:
        import fcntl
    except ImportError:
        return None
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            req = struct.pack("256s", ifname.encode("utf-8")[:15])
            res = fcntl.ioctl(s.fileno(), _SIOCGIFADDR, req)
            return socket.inet_ntoa(res[20:24])
    except OSError:
        return None


def _local_ip() -> str:
    """Resolve a routable non-loopback IPv4 address for multi-node leaders.

    Never falls back to ``127.0.0.1``: if no non-loopback IP can be determined,
    raises ``RuntimeError`` so all ranks fall back cleanly to Gloo together.
    """
    ip = envs.ATOM_DP_SYNC_LEADER_IP
    if ip:
        if not _is_non_loopback_ipv4(ip):
            raise RuntimeError(
                f"ATOM_DP_SYNC_LEADER_IP={ip!r} is not a valid non-loopback IPv4 address"
            )
        return ip
    ifname = os.environ.get("GLOO_SOCKET_IFNAME", "").strip()
    if ifname:
        iface_ip = _ifname_ipv4(ifname)
        if iface_ip and _is_non_loopback_ipv4(iface_ip):
            return iface_ip
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            probe_ip = s.getsockname()[0]
            if _is_non_loopback_ipv4(probe_ip):
                return probe_ip
    except OSError:
        pass
    try:
        host_ip = socket.gethostbyname(socket.gethostname())
        if _is_non_loopback_ipv4(host_ip):
            return host_ip
    except OSError:
        pass
    raise RuntimeError(
        "Cannot resolve non-loopback local IP for multi-node SHM DP sync; "
        "set ATOM_DP_SYNC_LEADER_IP or GLOO_SOCKET_IFNAME"
    )


def _recv_exact(conn: socket.socket, n: int) -> bytes:
    """Read exactly ``n`` bytes from ``conn``, raising on EOF or short read."""
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise RuntimeError(
                f"Unexpected EOF during leader handshake (got {len(buf)}/{n} bytes)"
            )
        buf.extend(chunk)
    return bytes(buf)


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
        self.name = name
        self.dp_group = dp_group
        self.dp_size = dp_group.size()
        self.my_rank = dp_group.rank()
        self.seq = 0
        self._sockets: list[socket.socket] = []
        self._mmap: mmap.mmap | None = None
        self._c_buf = None
        self._shm_path: str = ""
        self._closed = False
        self._broken = False

        # Phase 0: Pre-check dp_size and load C library with cross-rank consensus
        # so a single-rank failure never leaves peers stuck in a later gather.
        pre_err: Exception | None = None
        self.lib = None
        try:
            if self.dp_size > MAX_RANKS:
                raise ValueError(
                    f"dp_size={self.dp_size} exceeds MAX_RANKS={MAX_RANKS}"
                )
            self.lib = _load_lib()
        except Exception as exc:  # noqa: BLE001 - consensus fallback boundary
            pre_err = exc

        if not hasattr(dp_group, "allreduce"):
            if pre_err is not None:
                raise pre_err
        elif not _pg_all_ok(dp_group, pre_err is None):
            raise pre_err or RuntimeError(
                f"ShmDPChannel({name}): peer rank failed init pre-check"
            )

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
                self._init_single_node(name, dp_group)
            else:
                self._init_hierarchical(
                    name,
                    dp_group,
                    host_fp,
                    unique_hosts,
                    host_to_ranks,
                    force_hier_nodes,
                )
        except Exception:
            self.close()
            raise

    def _init_single_node(self, name: str, dp_group) -> None:
        shm_bytes = SHM_SINGLE_BYTES
        shm_path = ""
        local_err: Exception | None = None
        if self.my_rank == 0:
            try:
                shm_path = _build_shm_path(name, dp_group, prefix="atom_dp")
                self._shm_path = shm_path
                fd = os.open(shm_path, os.O_CREAT | os.O_RDWR | os.O_EXCL, 0o600)
                try:
                    os.ftruncate(fd, shm_bytes)
                    self._mmap = mmap.mmap(
                        fd,
                        shm_bytes,
                        mmap.MAP_SHARED,
                        mmap.PROT_READ | mmap.PROT_WRITE,
                    )
                finally:
                    os.close(fd)
            except Exception as exc:  # noqa: BLE001 - consensus fallback boundary
                local_err = exc
                shm_path = ""

        paths = _pg_gather_objects(dp_group, shm_path)
        shm_path = paths[0]
        if self.my_rank != 0:
            if not shm_path:
                local_err = RuntimeError("rank 0 failed to create /dev/shm segment")
            else:
                try:
                    fd = os.open(shm_path, os.O_RDWR)
                    try:
                        self._mmap = mmap.mmap(
                            fd,
                            shm_bytes,
                            mmap.MAP_SHARED,
                            mmap.PROT_READ | mmap.PROT_WRITE,
                        )
                    finally:
                        os.close(fd)
                except Exception as exc:  # noqa: BLE001 - consensus fallback boundary
                    local_err = exc

        # Consensus barrier: guarantees every rank finished mmap before unlink
        # and agrees on whether to commit or fall back to Gloo together.
        all_ok = _pg_all_ok(dp_group, local_err is None and bool(shm_path))
        if self.my_rank == 0 and self._shm_path:
            try:
                os.unlink(self._shm_path)
            except OSError:
                pass
            self._shm_path = ""
        if not all_ok:
            raise local_err or RuntimeError(
                f"ShmDPChannel({name}): peer rank failed single-node shm init"
            )

        self._buf_type = ctypes.c_char * shm_bytes
        self._c_buf = self._buf_type.from_buffer(self._mmap)
        self._base_ptr = ctypes.addressof(self._c_buf)
        if self.my_rank == 0:
            logger.info(
                "[SHM-DPSync] channel=%s mode=shm_single_node dp_size=%d bytes=%d",
                name,
                self.dp_size,
                shm_bytes,
            )

    def _init_hierarchical(
        self,
        name: str,
        dp_group,
        host_fp: str,
        unique_hosts: list[str],
        host_to_ranks: dict[str, list[int]],
        force_hier_nodes: int,
    ) -> None:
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
        handshake_timeout = min(30.0, float(envs.ATOM_DP_SYNC_TIMEOUT_S))
        phase1_err: Exception | None = None

        if self.local_rank == 0:
            try:
                my_shm_path = _build_shm_path(name, dp_group, prefix="atom_dph")
                self._shm_path = my_shm_path
                fd = os.open(my_shm_path, os.O_CREAT | os.O_RDWR | os.O_EXCL, 0o600)
                try:
                    os.ftruncate(fd, shm_bytes)
                    self._mmap = mmap.mmap(
                        fd,
                        shm_bytes,
                        mmap.MAP_SHARED,
                        mmap.PROT_READ | mmap.PROT_WRITE,
                    )
                finally:
                    os.close(fd)

                ip = "127.0.0.1" if force_hier_nodes > 1 else _local_ip()
                listen_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self._sockets.append(listen_sock)
                listen_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                listen_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                listen_sock.settimeout(handshake_timeout)
                listen_sock.bind((ip, 0))
                listen_sock.listen(self.num_nodes * 2)
                listen_addr = (ip, listen_sock.getsockname()[1])
            except Exception as exc:  # noqa: BLE001 - consensus fallback boundary
                phase1_err = exc
                my_shm_path = ""
                listen_addr = None

        node_info = _pg_gather_objects(
            dp_group, (self.my_node, self.local_rank, my_shm_path, listen_addr)
        )
        if not _pg_all_ok(dp_group, phase1_err is None):
            raise phase1_err or RuntimeError(
                f"ShmDPChannel({name}): peer node leader failed shm/listener setup"
            )

        node_shm_paths = {}
        leader_addrs = {}
        for n_idx, l_rk, spath, laddr in node_info:
            if l_rk == 0:
                node_shm_paths[n_idx] = spath
                leader_addrs[n_idx] = laddr

        phase2_err: Exception | None = None
        if self.local_rank != 0:
            try:
                fd = os.open(node_shm_paths[self.my_node], os.O_RDWR)
                try:
                    self._mmap = mmap.mmap(
                        fd,
                        shm_bytes,
                        mmap.MAP_SHARED,
                        mmap.PROT_READ | mmap.PROT_WRITE,
                    )
                finally:
                    os.close(fd)
            except Exception as exc:  # noqa: BLE001 - consensus fallback boundary
                phase2_err = exc

        send_fds = [-1] * self.num_nodes
        recv_fds = [-1] * self.num_nodes
        if self.local_rank == 0:
            accepted: dict[int, socket.socket] = {}
            accepted_all: list[socket.socket] = []
            accept_err: list[Exception] = []

            def _accept_loop() -> None:
                try:
                    for _ in range(self.num_nodes - 1):
                        conn, _ = listen_sock.accept()
                        accepted_all.append(conn)
                        conn.settimeout(handshake_timeout)
                        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                        peer_node = int.from_bytes(_recv_exact(conn, 4), "little")
                        if not (0 <= peer_node < self.num_nodes):
                            raise RuntimeError(
                                f"Invalid peer_node={peer_node} (num_nodes={self.num_nodes})"
                            )
                        if peer_node == self.my_node:
                            raise RuntimeError(
                                f"Self-connection from peer_node={peer_node}"
                            )
                        if peer_node in accepted:
                            raise RuntimeError(
                                f"Duplicate connection from peer_node={peer_node}"
                            )
                        conn.settimeout(None)
                        accepted[peer_node] = conn
                except (OSError, RuntimeError, ValueError) as exc:
                    accept_err.append(exc)

            t = threading.Thread(target=_accept_loop, daemon=True)
            t.start()
            outbound: list[socket.socket] = []
            try:
                for peer_node in range(self.num_nodes):
                    if peer_node == self.my_node:
                        continue
                    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    outbound.append(s)
                    s.settimeout(handshake_timeout)
                    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    s.connect(leader_addrs[peer_node])
                    s.sendall(self.my_node.to_bytes(4, "little"))
                    s.settimeout(None)
                    send_fds[peer_node] = s.fileno()
                t.join(timeout=handshake_timeout)
                if t.is_alive():
                    raise RuntimeError("Leader mesh accept timed out")
                if accept_err:
                    raise RuntimeError(f"Leader mesh accept failed: {accept_err[0]}")
                if len(accepted) != self.num_nodes - 1:
                    raise RuntimeError(
                        f"Leader mesh incomplete: got {len(accepted)}/{self.num_nodes - 1}"
                    )
                self._sockets.extend(outbound)
                for peer_node, conn in accepted.items():
                    self._sockets.append(conn)
                    recv_fds[peer_node] = conn.fileno()
            except Exception as exc:  # noqa: BLE001 - consensus fallback boundary
                phase2_err = exc
                # Unblock accept thread if still waiting, then close all sockets
                # created in this handshake before reporting consensus failure.
                try:
                    listen_sock.close()
                except OSError:
                    pass
                t.join(timeout=5.0)
                for sock in outbound + accepted_all:
                    try:
                        sock.close()
                    except OSError:
                        pass

        all_ok = _pg_all_ok(dp_group, phase2_err is None)
        if self.local_rank == 0 and self._shm_path:
            try:
                os.unlink(self._shm_path)
            except OSError:
                pass
            self._shm_path = ""
        if not all_ok:
            raise phase2_err or RuntimeError(
                f"ShmDPChannel({name}): peer rank failed hierarchical mesh/shm init"
            )

        self._send_fds = (ctypes.c_int * self.num_nodes)(*send_fds)
        self._recv_fds = (ctypes.c_int * self.num_nodes)(*recv_fds)
        self._buf_type = ctypes.c_char * shm_bytes
        self._c_buf = self._buf_type.from_buffer(self._mmap)
        self._base_ptr = ctypes.addressof(self._c_buf)
        if self.my_rank == 0:
            logger.info(
                "[SHM-DPSync] channel=%s mode=hier_2level nodes=%d local_size=%d dp_size=%d",
                name,
                self.num_nodes,
                self.local_size,
                self.dp_size,
            )

    def _mark_broken(self) -> None:
        """Disable and close this channel after a collective failure/timeout so
        ``self.seq`` can never desync on subsequent calls."""
        self._broken = True
        key = (self.name, id(self.dp_group))
        _DISABLED_CHANNELS.add(key)
        if _RINGS.get(key) is self:
            _RINGS.pop(key, None)
        self.close()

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

    def all_gather_i32_colmajor(
        self, local_vals: np.ndarray, n_fields: int
    ) -> np.ndarray:
        if self._closed or self._broken:
            raise RuntimeError(f"ShmDPChannel({self.name}) is closed")
        self.seq += 1
        out = self._gather_out_ring[self.seq & 1][:n_fields]
        in_ptr = local_vals.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        out_ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        timeout_ns = _timeout_ns()
        if not self.hierarchical:
            rc = self.lib.shm_all_gather_i32_colmajor(
                self._base_ptr,
                self.my_rank,
                self.dp_size,
                self.seq,
                in_ptr,
                out_ptr,
                n_fields,
                timeout_ns,
            )
        else:
            rc = self.lib.hier_all_gather_i32_colmajor(
                self._base_ptr,
                self.local_rank,
                self.local_size,
                self.my_node,
                self.num_nodes,
                self._global_rank_map,
                self._send_fds,
                self._recv_fds,
                self.seq,
                in_ptr,
                out_ptr,
                n_fields,
                timeout_ns,
            )
        if rc != 0:
            self._mark_broken()
            raise RuntimeError(
                f"ShmDPChannel({self.name}) all_gather failed with rc={rc}"
            )
        return out

    def all_reduce_max_i64(self, local_vals: np.ndarray, n_elems: int) -> np.ndarray:
        if self._closed or self._broken:
            raise RuntimeError(f"ShmDPChannel({self.name}) is closed")
        self.seq += 1
        out = self._reduce_out[:n_elems]
        in_ptr = local_vals.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
        out_ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
        timeout_ns = _timeout_ns()
        if not self.hierarchical:
            rc = self.lib.shm_all_reduce_max_i64(
                self._base_ptr,
                self.my_rank,
                self.dp_size,
                self.seq,
                in_ptr,
                out_ptr,
                n_elems,
                timeout_ns,
            )
        else:
            rc = self.lib.hier_all_reduce_i64(
                self._base_ptr,
                self.local_rank,
                self.local_size,
                self.my_node,
                self.num_nodes,
                0,
                self._send_fds,
                self._recv_fds,
                self.seq,
                in_ptr,
                out_ptr,
                n_elems,
                timeout_ns,
            )
        if rc != 0:
            self._mark_broken()
            raise RuntimeError(
                f"ShmDPChannel({self.name}) all_reduce_max failed with rc={rc}"
            )
        return out

    def all_reduce_sum_i64_inplace(self, tensor_i64: torch.Tensor) -> None:
        if self._closed or self._broken:
            raise RuntimeError(f"ShmDPChannel({self.name}) is closed")
        if (
            tensor_i64.dtype != torch.int64
            or tensor_i64.device.type != "cpu"
            or not tensor_i64.is_contiguous()
        ):
            raise ValueError(
                "all_reduce_sum_i64_inplace requires contiguous CPU int64 tensor"
            )
        self.seq += 1
        n_elems = tensor_i64.numel()
        ptr = ctypes.cast(tensor_i64.data_ptr(), ctypes.POINTER(ctypes.c_int64))
        out_ptr = self._reduce_out.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
        timeout_ns = _timeout_ns()
        if not self.hierarchical:
            rc = self.lib.shm_all_reduce_sum_i64(
                self._base_ptr,
                self.my_rank,
                self.dp_size,
                self.seq,
                ptr,
                out_ptr,
                n_elems,
                timeout_ns,
            )
        else:
            rc = self.lib.hier_all_reduce_i64(
                self._base_ptr,
                self.local_rank,
                self.local_size,
                self.my_node,
                self.num_nodes,
                1,
                self._send_fds,
                self._recv_fds,
                self.seq,
                ptr,
                out_ptr,
                n_elems,
                timeout_ns,
            )
        if rc != 0:
            self._mark_broken()
            raise RuntimeError(
                f"ShmDPChannel({self.name}) all_reduce_sum failed with rc={rc}"
            )
        ctypes.memmove(tensor_i64.data_ptr(), out_ptr, n_elems * 8)


def get_shm_dp_channel(name: str, dp_group) -> ShmDPChannel:
    key = (name, id(dp_group))
    chan = _RINGS.get(key)
    if chan is None:
        chan = ShmDPChannel(name, dp_group)
        _RINGS[key] = chan
    return chan


def try_get_shm_dp_channel(name: str, dp_group) -> ShmDPChannel | None:
    key = (name, id(dp_group))
    if key in _DISABLED_CHANNELS:
        return None
    try:
        return get_shm_dp_channel(name, dp_group)
    except Exception as exc:  # noqa: BLE001 - intentional fallback to Gloo
        _DISABLED_CHANNELS.add(key)
        logger.warning(
            "[SHM-DPSync] channel=%s init failed (%s); falling back to gloo",
            name,
            exc,
        )
        return None
