# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Lock-free POSIX ``/dev/shm`` ring collectives for single-host CPU DP syncs.

Replaces per-step ``127.0.0.1`` Gloo TCP socket ``all_gather`` / ``all_reduce``
barriers (``sync_dp_metadata``, ``DPEngineCoreProc._sync_dp_state``, and
``PrefillDelayer.should_allow_prefill``) when all ranks of a CPU
``ProcessGroup`` share the same ``/dev/shm`` mount and ``2 <= world_size <= 8``.

Safety invariants:
1. **Unanimous Gloo bootstrap**: every rank exchanges ``/dev/shm`` ``(st_dev,
   st_ino)`` and ``/proc/self/ns/pid`` ``(st_dev, st_ino)`` over the existing
   ``ProcessGroup`` once at creation, opens + ``mmap``s the segment, and
   commits via a ``ReduceOp.MIN`` barrier. If any rank cannot use ``/dev/shm``
   or compile the helper library, all ranks stay on Gloo.
2. **Zero ``/dev/shm`` leaks**: Rank 0 ``unlink``s the ``/dev/shm`` path
   immediately after the ``ReduceOp.MIN`` mmap barrier while all processes hold
   their open ``mmap`` descriptors, so even ``SIGKILL`` leaves zero files.
3. **Overwrite-free 4-slot ring**: slot ``s = seq & 3`` is written once by its
   owning rank before ``__atomic_store_n(&slot->seq, seq, __ATOMIC_RELEASE)``.
   Because no rank can advance to ``seq + 2`` until every peer has published
   ``seq + 1`` (which happens strictly after reading ``seq``), ``RING = 4``
   guarantees zero concurrent read/write hazards with no second ack barrier.
"""

from __future__ import annotations

import atexit
import contextlib
import ctypes
import hashlib
import json
import logging
import mmap
import os
import platform
import stat
import subprocess
import tempfile
import weakref
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

logger = logging.getLogger("atom")

MAX_SHM_RANKS = 8
RING_SLOTS = 4
MAX_I64_ELEMS = 56  # 56 * 8B = 448B payload + 64B header = 512B (8 cachelines) / slot
MAX_I32_ELEMS = MAX_I64_ELEMS * 2
SHM_SEGMENT_BYTES = 512 + MAX_SHM_RANKS * RING_SLOTS * 512  # 16,896 bytes
SHM_MAGIC = 0x41544F4D53484D31  # "ATOMSHM1"

REDUCE_SUM = 0
REDUCE_MAX = 1

_C_SOURCE = r"""
#define _GNU_SOURCE
#include <errno.h>
#include <sched.h>
#include <signal.h>
#include <stdint.h>
#include <time.h>

#define MAX_RANKS 8
#define RING_SLOTS 4
#define MAX_I64 56

typedef struct __attribute__((aligned(64))) {
    uint64_t magic;
    int32_t world_size;
    int32_t same_pid_ns;
    int32_t pids[MAX_RANKS];
    uint8_t pad[512 - 16 - 4 * MAX_RANKS];
} ShmHeader;

typedef struct __attribute__((aligned(64))) {
    uint64_t seq;
    uint8_t pad_hdr[56];
    int64_t data[MAX_I64];
} ShmSlot;

typedef struct {
    ShmHeader hdr;
    ShmSlot slots[MAX_RANKS][RING_SLOTS];
} ShmRegion;

static inline void cpu_relax(void) {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#else
    __asm__ __volatile__("" ::: "memory");
#endif
}

static inline int64_t mono_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
}

static int wait_peer_slot(
    const ShmHeader *hdr,
    const ShmSlot *peer_slot,
    int peer_rank,
    uint64_t seq,
    int64_t timeout_ns
) {
    uint64_t got = __atomic_load_n(&peer_slot->seq, __ATOMIC_ACQUIRE);
    if (__builtin_expect(got == seq, 1)) {
        return 0;
    }
    if (__builtin_expect(got > seq, 0)) {
        return -3;
    }
    for (int i = 0; i < 32768; ++i) {
        cpu_relax();
        got = __atomic_load_n(&peer_slot->seq, __ATOMIC_ACQUIRE);
        if (got == seq) {
            return 0;
        }
        if (__builtin_expect(got > seq, 0)) {
            return -3;
        }
    }
    const int64_t start_ns = mono_ns();
    int64_t last_pid_check_ns = start_ns;
    uint32_t outer = 0;
    for (;;) {
        for (int i = 0; i < 256; ++i) {
            cpu_relax();
            got = __atomic_load_n(&peer_slot->seq, __ATOMIC_ACQUIRE);
            if (got == seq) {
                return 0;
            }
            if (__builtin_expect(got > seq, 0)) {
                return -3;
            }
        }
        const int64_t now_ns = mono_ns();
        const int64_t elapsed_ns = now_ns - start_ns;
        if (timeout_ns > 0 && elapsed_ns >= timeout_ns) {
            return -1;
        }
        if (hdr->same_pid_ns && (now_ns - last_pid_check_ns) >= 10000000LL) {
            last_pid_check_ns = now_ns;
            int32_t pid = hdr->pids[peer_rank];
            if (pid > 0 && kill((pid_t)pid, 0) != 0 && errno == ESRCH) {
                return -2;
            }
        }
        if (elapsed_ns < 2000000LL || (outer++ & 3u) != 0u) {
            sched_yield();
        } else {
            struct timespec req = {0, 25000};
            nanosleep(&req, NULL);
        }
    }
}

void atom_shm_init_header(
    void *base,
    uint64_t magic,
    int world_size,
    int same_pid_ns
) {
    ShmRegion *reg = (ShmRegion *)base;
    reg->hdr.magic = magic;
    reg->hdr.world_size = world_size;
    reg->hdr.same_pid_ns = same_pid_ns;
}

void atom_shm_set_rank_pid(void *base, int rank, int pid) {
    ShmRegion *reg = (ShmRegion *)base;
    __atomic_store_n(&reg->hdr.pids[rank], pid, __ATOMIC_RELEASE);
}

int atom_shm_all_gather_i32_t(
    void *base,
    int rank,
    int world_size,
    uint64_t seq,
    const int32_t *src,
    int n_fields,
    int32_t *dst_t,
    int64_t timeout_ns
) {
    if (n_fields < 0 || n_fields > MAX_I64 * 2 || world_size > MAX_RANKS) {
        return -4;
    }
    ShmRegion *reg = (ShmRegion *)base;
    const uint32_t s = (uint32_t)(seq & (RING_SLOTS - 1));
    ShmSlot *my_slot = &reg->slots[rank][s];
    int32_t *my_i32 = (int32_t *)my_slot->data;
    for (int f = 0; f < n_fields; ++f) {
        my_i32[f] = src[f];
    }
    __atomic_store_n(&my_slot->seq, seq, __ATOMIC_RELEASE);

    for (int r = 0; r < world_size; ++r) {
        const ShmSlot *ps = &reg->slots[r][s];
        if (r != rank) {
            int rc = wait_peer_slot(&reg->hdr, ps, r, seq, timeout_ns);
            if (__builtin_expect(rc != 0, 0)) {
                return rc;
            }
        }
        const int32_t *p_i32 = (const int32_t *)ps->data;
        for (int f = 0; f < n_fields; ++f) {
            dst_t[f * world_size + r] = p_i32[f];
        }
    }
    return 0;
}

int atom_shm_all_reduce_i64(
    void *base,
    int rank,
    int world_size,
    uint64_t seq,
    int64_t *inout,
    int count,
    int op,
    int64_t timeout_ns
) {
    if (count < 0 || count > MAX_I64 || world_size > MAX_RANKS) {
        return -4;
    }
    ShmRegion *reg = (ShmRegion *)base;
    const uint32_t s = (uint32_t)(seq & (RING_SLOTS - 1));
    ShmSlot *my_slot = &reg->slots[rank][s];
    for (int i = 0; i < count; ++i) {
        my_slot->data[i] = inout[i];
    }
    __atomic_store_n(&my_slot->seq, seq, __ATOMIC_RELEASE);

    for (int i = 0; i < count; ++i) {
        inout[i] = my_slot->data[i];
    }
    for (int r = 0; r < world_size; ++r) {
        if (r == rank) {
            continue;
        }
        const ShmSlot *ps = &reg->slots[r][s];
        int rc = wait_peer_slot(&reg->hdr, ps, r, seq, timeout_ns);
        if (__builtin_expect(rc != 0, 0)) {
            return rc;
        }
        if (op == 0) {
            for (int i = 0; i < count; ++i) {
                inout[i] = (int64_t)((uint64_t)inout[i] + (uint64_t)ps->data[i]);
            }
        } else {
            for (int i = 0; i < count; ++i) {
                int64_t v = ps->data[i];
                if (v > inout[i]) {
                    inout[i] = v;
                }
            }
        }
    }
    return 0;
}
"""

_LIB: ctypes.CDLL | None | bool = None
_CHANNELS: dict[tuple[int, str], ShmGroupChannel | None] = {}
_GROUP_REFS: dict[int, weakref.ref] = {}
_STATS_HITS: dict[str, int] = {}
_STATS_FALLBACKS: dict[str, int] = {}
_ATEXIT_REGISTERED = False
_PRIMARY_RANK = -1


def _load_c_lib() -> ctypes.CDLL | None:
    global _LIB
    if _LIB is False:
        return None
    if isinstance(_LIB, ctypes.CDLL):
        return _LIB
    try:
        arch = platform.machine() or "unknown"
        digest = hashlib.sha256(_C_SOURCE.encode("utf-8")).hexdigest()[:16]
        env_dir = os.environ.get("ATOM_SHM_LIB_DIR", "").strip()
        cand_dirs = (
            [Path(env_dir)]
            if env_dir
            else [
                Path.home() / ".cache" / "atom_shm_coll",
                Path(tempfile.gettempdir()) / f"atom_shm_coll_{os.getuid()}",
            ]
        )
        uid = os.getuid()
        lib = None
        for cache_root in cand_dirs:
            try:
                cache_root.mkdir(mode=0o700, parents=True, exist_ok=True)
                dir_st = os.lstat(cache_root)
                if (
                    not stat.S_ISDIR(dir_st.st_mode)
                    or dir_st.st_uid != uid
                    or (dir_st.st_mode & 0o022) != 0
                ):
                    continue
                so_path = cache_root / f"libatom_shm_coll_{arch}_{digest}.so"
                if so_path.exists():
                    so_st = os.lstat(so_path)
                    if (
                        not stat.S_ISREG(so_st.st_mode)
                        or so_st.st_uid != uid
                        or (so_st.st_mode & 0o022) != 0
                    ):
                        continue
                if not so_path.exists():
                    tmp_fd, tmp_name = tempfile.mkstemp(
                        prefix=f".libatom_shm_{arch}_{digest}.",
                        suffix=".so",
                        dir=str(cache_root),
                    )
                    os.close(tmp_fd)
                    tmp_so = Path(tmp_name)
                    compilers: list[str] = []
                    env_cc = os.environ.get("CC", "").strip()
                    if env_cc:
                        compilers.append(env_cc)
                    compilers.extend(["gcc", "clang", "/opt/rocm/llvm/bin/clang", "cc"])
                    compiled = False
                    last_err = "no C compiler found"
                    try:
                        for cc in compilers:
                            try:
                                proc = subprocess.run(
                                    [
                                        cc,
                                        "-O3",
                                        "-fno-strict-aliasing",
                                        "-shared",
                                        "-fPIC",
                                        "-x",
                                        "c",
                                        "-",
                                        "-o",
                                        str(tmp_so),
                                    ],
                                    input=_C_SOURCE.encode("utf-8"),
                                    capture_output=True,
                                    check=False,
                                    timeout=30,
                                )
                            except FileNotFoundError:
                                continue
                            if proc.returncode == 0:
                                compiled = True
                                break
                            last_err = (
                                f"{cc} rc={proc.returncode}: "
                                f"{proc.stderr.decode('utf-8', errors='replace').strip()}"
                            )
                        if not compiled:
                            logger.warning(
                                "atom shm_collectives C build failed (%s)", last_err
                            )
                            _LIB = False
                            return None
                        os.chmod(tmp_so, 0o700)
                        os.replace(tmp_so, so_path)
                    finally:
                        if tmp_so.exists():
                            try:
                                tmp_so.unlink()
                            except OSError:
                                pass
                lib = ctypes.CDLL(str(so_path), use_errno=False)
                break
            except OSError:
                lib = None
                continue
        if lib is None:
            _LIB = False
            return None
        lib.atom_shm_init_header.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.atom_shm_init_header.restype = None
        lib.atom_shm_set_rank_pid.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.atom_shm_set_rank_pid.restype = None
        lib.atom_shm_all_gather_i32_t.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_int64,
        ]
        lib.atom_shm_all_gather_i32_t.restype = ctypes.c_int
        lib.atom_shm_all_reduce_i64.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int64,
        ]
        lib.atom_shm_all_reduce_i64.restype = ctypes.c_int
        _LIB = lib
        return lib
    except Exception as exc:  # noqa: BLE001
        logger.warning("atom shm_collectives disabled (%s)", exc)
        _LIB = False
        return None


def shm_collectives_stats() -> dict[str, Any]:
    return {
        "hits": dict(sorted(_STATS_HITS.items())),
        "fallbacks": dict(sorted(_STATS_FALLBACKS.items())),
    }


def _emit_stats_file() -> None:
    raw = os.environ.get("ATOM_SHM_DP_STATS_FILE", "").strip()
    if not raw or not _STATS_HITS:
        return
    try:
        base = Path(raw)
        payload = json.dumps(shm_collectives_stats()) + "\n"
        suffix = base.suffix or ".json"
        proc_tag = f"r{max(0, _PRIMARY_RANK)}.p{os.getpid()}"
        proc_path = base.with_name(f"{base.stem}.{proc_tag}{suffix}")
        tmp = proc_path.with_name(f".{proc_path.name}.tmp")
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, proc_path)
        if _PRIMARY_RANK == 0:
            if "dp_sync_metadata" in _STATS_HITS:
                top = base
            else:
                top = base.with_name(f"{base.stem}.engine_r0{suffix}")
            tmp0 = top.with_name(f".{top.name}.{os.getpid()}.tmp")
            tmp0.write_text(payload, encoding="utf-8")
            os.replace(tmp0, top)
    except OSError:
        pass


def _note_hit(tag: str, seq: int) -> None:
    cur = _STATS_HITS.get(tag, 0) + 1
    _STATS_HITS[tag] = cur
    if (
        _PRIMARY_RANK == 0
        and (cur == 1 or (cur & 4095) == 0)
        and os.environ.get("ATOM_SHM_DP_STATS_FILE", "").strip()
    ):
        _emit_stats_file()


class ShmGroupChannel:
    """Single-host ``/dev/shm`` cacheline ring bound to one ``(group, tag)``."""

    def __init__(
        self,
        *,
        lib: ctypes.CDLL,
        mm: mmap.mmap,
        buf_obj: ctypes.Array,
        base_ptr: int,
        rank: int,
        world_size: int,
        tag: str,
        timeout_ns: int,
    ) -> None:
        self._lib = lib
        self._mm = mm
        self._buf_obj = buf_obj
        self.base_ptr = int(base_ptr)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.tag = tag
        self.timeout_ns = int(timeout_ns)
        self.seq = 0
        self._closed = False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.base_ptr = 0
        self._buf_obj = None
        with contextlib.suppress(Exception):
            self._mm.close()

    def __del__(self) -> None:
        self.close()

    def _raise_rc(self, op_name: str, rc: int) -> None:
        reason = {
            -1: "timed out waiting for peer rank",
            -2: "peer DP rank process exited",
            -3: "out-of-order ring sequence",
            -4: "payload exceeds shm slot capacity",
        }.get(rc, f"code={rc}")
        raise RuntimeError(
            f"ShmGroupChannel({self.tag}, rank={self.rank}/{self.world_size}) "
            f"{op_name} failed: {reason}"
        )

    def all_gather_i32_transposed(
        self, local_np: np.ndarray, out_transposed_np: np.ndarray, n_fields: int
    ) -> None:
        if self._closed:
            raise RuntimeError("ShmGroupChannel is closed")
        self.seq += 1
        rc = self._lib.atom_shm_all_gather_i32_t(
            self.base_ptr,
            self.rank,
            self.world_size,
            self.seq,
            local_np.ctypes.data,
            n_fields,
            out_transposed_np.ctypes.data,
            self.timeout_ns,
        )
        if rc != 0:
            self._raise_rc("all_gather_i32_t", rc)
        _note_hit(self.tag, self.seq)

    def all_reduce_i64_inplace(self, buf_np: np.ndarray, count: int, op: int) -> None:
        if self._closed:
            raise RuntimeError("ShmGroupChannel is closed")
        self.seq += 1
        rc = self._lib.atom_shm_all_reduce_i64(
            self.base_ptr,
            self.rank,
            self.world_size,
            self.seq,
            buf_np.ctypes.data,
            count,
            op,
            self.timeout_ns,
        )
        if rc != 0:
            self._raise_rc("all_reduce_i64", rc)
        _note_hit(self.tag, self.seq)


def _stat_pair(path: str) -> tuple[int, int]:
    try:
        st = os.stat(path)
        return int(st.st_dev), int(st.st_ino)
    except OSError:
        return (-1, -1)


def _cleanup_group_channels(gid: int) -> None:
    _GROUP_REFS.pop(gid, None)
    stale = [k for k in _CHANNELS if k[0] == gid]
    for k in stale:
        ch = _CHANNELS.pop(k, None)
        if ch is not None:
            ch.close()


def get_shm_channel(group: Any, tag: str) -> ShmGroupChannel | None:
    """Return a lock-free ``ShmGroupChannel`` for ``(group, tag)``, or ``None``."""
    global _ATEXIT_REGISTERED, _PRIMARY_RANK
    if group is None or not isinstance(group, dist.ProcessGroup):
        return None
    if torch.compiler.is_compiling():
        return None
    gid = id(group)
    key = (gid, tag)
    if key in _CHANNELS:
        return _CHANNELS[key]

    world_size = int(group.size())
    rank = int(group.rank())
    if not (2 <= world_size <= MAX_SHM_RANKS):
        _CHANNELS[key] = None
        return None

    if _PRIMARY_RANK < 0:
        _PRIMARY_RANK = rank
    if not _ATEXIT_REGISTERED:
        _ATEXIT_REGISTERED = True
        atexit.register(_emit_stats_file)

    if gid not in _GROUP_REFS:
        try:
            _GROUP_REFS[gid] = weakref.ref(
                group, lambda _r, g=gid: _cleanup_group_channels(g)
            )
        except TypeError:
            pass

    lib = _load_c_lib()
    shm_dev, shm_ino = _stat_pair("/dev/shm")
    pid_dev, pid_ino = _stat_pair("/proc/self/ns/pid")
    try:
        boot_raw = Path("/proc/sys/kernel/random/boot_id").read_bytes()
    except OSError:
        boot_raw = os.uname().nodename.encode("utf-8")
    boot_digest = hashlib.sha256(boot_raw).digest()
    boot_hi = int.from_bytes(boot_digest[:8], "little", signed=True)
    boot_lo = int.from_bytes(boot_digest[8:16], "little", signed=True)
    local_ok = (
        1
        if (
            lib is not None
            and shm_dev >= 0
            and os.access("/dev/shm", os.W_OK | os.R_OK)
        )
        else 0
    )

    tok_bytes = os.urandom(16) if rank == 0 else b"\x00" * 16
    tok_hi = int.from_bytes(tok_bytes[:8], "little", signed=True)
    tok_lo = int.from_bytes(tok_bytes[8:], "little", signed=True)

    info = torch.tensor(
        [
            local_ok,
            shm_dev,
            shm_ino,
            pid_dev,
            pid_ino,
            os.getpid(),
            tok_hi,
            tok_lo,
            boot_hi,
            boot_lo,
        ],
        dtype=torch.int64,
        device="cpu",
    )
    mat_t = torch.zeros((world_size, 10), dtype=torch.int64, device="cpu")
    mat_t[rank] = info
    dist.all_reduce(mat_t, op=dist.ReduceOp.SUM, group=group)
    mat = mat_t.tolist()

    all_ok = all(row[0] == 1 for row in mat)
    same_host_shm = all(
        row[1] == mat[0][1]
        and row[2] == mat[0][2]
        and row[8] == mat[0][8]
        and row[9] == mat[0][9]
        for row in mat
    )
    same_pid_ns = int(
        mat[0][3] >= 0
        and all(row[3] == mat[0][3] and row[4] == mat[0][4] for row in mat)
    )
    if not (all_ok and same_host_shm):
        _STATS_FALLBACKS[tag] = _STATS_FALLBACKS.get(tag, 0) + 1
        _CHANNELS[key] = None
        return None

    r0_pid = int(mat[0][5])
    r0_hi = int(mat[0][6]).to_bytes(8, "little", signed=True)
    r0_lo = int(mat[0][7]).to_bytes(8, "little", signed=True)
    token_hex = (r0_hi + r0_lo).hex()
    shm_path = f"/dev/shm/atom_dp_{r0_pid}_{token_hex}"

    fd = -1
    mm = None
    buf_obj = None
    ready_ok = 0
    try:
        try:
            if rank == 0:
                fd = os.open(shm_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
                if hasattr(os, "posix_fallocate"):
                    os.posix_fallocate(fd, 0, SHM_SEGMENT_BYTES)
                else:
                    os.ftruncate(fd, SHM_SEGMENT_BYTES)
                mm = mmap.mmap(
                    fd,
                    SHM_SEGMENT_BYTES,
                    mmap.MAP_SHARED,
                    mmap.PROT_WRITE | mmap.PROT_READ,
                )
                os.close(fd)
                fd = -1
                buf_obj = (ctypes.c_char * SHM_SEGMENT_BYTES).from_buffer(mm)
                base_ptr = ctypes.addressof(buf_obj)
                lib.atom_shm_init_header(base_ptr, SHM_MAGIC, world_size, same_pid_ns)
                lib.atom_shm_set_rank_pid(base_ptr, rank, os.getpid())
                ready_ok = 1
        except OSError:
            ready_ok = 0
        finally:
            if fd >= 0:
                os.close(fd)
                fd = -1

        r0_gate = torch.tensor(
            [ready_ok if rank == 0 else 1], dtype=torch.int64, device="cpu"
        )
        dist.all_reduce(r0_gate, op=dist.ReduceOp.MIN, group=group)
        if int(r0_gate.item()) != 1:
            buf_obj = None
            if mm is not None:
                mm.close()
                mm = None
            _STATS_FALLBACKS[tag] = _STATS_FALLBACKS.get(tag, 0) + 1
            _CHANNELS[key] = None
            return None

        if rank != 0:
            try:
                fd = os.open(shm_path, os.O_RDWR)
                mm = mmap.mmap(
                    fd,
                    SHM_SEGMENT_BYTES,
                    mmap.MAP_SHARED,
                    mmap.PROT_WRITE | mmap.PROT_READ,
                )
                os.close(fd)
                fd = -1
                buf_obj = (ctypes.c_char * SHM_SEGMENT_BYTES).from_buffer(mm)
                base_ptr = ctypes.addressof(buf_obj)
                hdr_magic = ctypes.c_uint64.from_address(base_ptr).value
                hdr_ws = ctypes.c_int32.from_address(base_ptr + 8).value
                if hdr_magic == SHM_MAGIC and hdr_ws == world_size:
                    lib.atom_shm_set_rank_pid(base_ptr, rank, os.getpid())
                    ready_ok = 1
                else:
                    ready_ok = 0
            except OSError:
                ready_ok = 0
            finally:
                if fd >= 0:
                    os.close(fd)
                    fd = -1

        all_gate = torch.tensor([ready_ok], dtype=torch.int64, device="cpu")
        dist.all_reduce(all_gate, op=dist.ReduceOp.MIN, group=group)
    finally:
        if rank == 0:
            try:
                os.unlink(shm_path)
            except OSError:
                pass

    if int(all_gate.item()) != 1:
        buf_obj = None
        if mm is not None:
            mm.close()
        _STATS_FALLBACKS[tag] = _STATS_FALLBACKS.get(tag, 0) + 1
        _CHANNELS[key] = None
        return None

    try:
        timeout_s = max(5, int(os.environ.get("ATOM_SHM_DP_TIMEOUT_S", "300") or "300"))
    except ValueError:
        timeout_s = 300
    ch = ShmGroupChannel(
        lib=lib,
        mm=mm,
        buf_obj=buf_obj,
        base_ptr=base_ptr,
        rank=rank,
        world_size=world_size,
        tag=tag,
        timeout_ns=timeout_s * 1_000_000_000,
    )
    _CHANNELS[key] = ch
    if rank == 0:
        logger.info(
            "ATOM single-host /dev/shm DP collective enabled (tag=%s, world_size=%d).",
            tag,
            world_size,
        )
    return ch
