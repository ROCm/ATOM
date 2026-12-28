# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Mapped coherent host rings for the Muse mono v2 verify head, and the HIP
host-memory API that maps them (``HostRingApi``)."""

from __future__ import annotations

import ctypes
import logging
import mmap
import os
import struct
import tempfile
import threading
import time

import numpy as np

logger = logging.getLogger("atom")

# ---- mapped coherent host rings (2-slot ping-pong, 128-B slots) ----
RING_VERIFY_OFF = 0
RING_DRAFT_OFF = 256
RING_SLOT_BYTES = 128
RING_SEQ_OFF = 64
RING_BYTES = 4096
# Must outlast the prebuilt kernels' 15 s cross-rank poll deadline (their
# s_trap 2 bound), so a slow-but-live step publishes before the host gives up.
RING_TIMEOUT_S = 20.0
SC_MAP_SEQ = 620288  # mirror of SC_MAP_SEQ in the lm-head kernel (draft seq word)


class HostRingApi:
    """hipHostRegister / hipHostGetDevicePointer / hipHostUnregister through ctypes on the HIP runtime torch uses (``atom.mono.runtime.hip_ipc``)."""

    REGISTER_PORTABLE, REGISTER_MAPPED = 0x1, 0x2

    def __init__(self, lib=None):
        if lib is None:
            from atom.mono.runtime.hip_ipc import load_runtime

            lib = load_runtime()
        self.lib = lib
        vp, ui, sz = ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t
        for name, restype, argtypes in (
            ("hipHostRegister", ctypes.c_int, [vp, sz, ui]),
            ("hipHostGetDevicePointer", ctypes.c_int, [ctypes.POINTER(vp), vp, ui]),
            ("hipHostUnregister", ctypes.c_int, [vp]),
            ("hipGetErrorString", ctypes.c_char_p, [ctypes.c_int]),
        ):
            fn = getattr(lib, name)
            fn.restype, fn.argtypes = restype, argtypes

    def _check(self, rc: int, what: str) -> None:
        if rc:
            text = self.lib.hipGetErrorString(rc)
            raise RuntimeError(
                f"{what} failed: {(text or b'?').decode(errors='replace')} ({rc})"
            )

    def register(self, host: int, nbytes: int) -> int:
        """Pin ``nbytes`` at ``host`` (mapped, portable) and return its device address."""
        self._check(
            self.lib.hipHostRegister(
                ctypes.c_void_p(host),
                nbytes,
                self.REGISTER_MAPPED | self.REGISTER_PORTABLE,
            ),
            "hipHostRegister",
        )
        d = ctypes.c_void_p()
        rc = self.lib.hipHostGetDevicePointer(ctypes.byref(d), ctypes.c_void_p(host), 0)
        if rc or not d.value:
            self.lib.hipHostUnregister(ctypes.c_void_p(host))
            self._check(rc or -1, "hipHostGetDevicePointer")
        return int(d.value)

    def unregister(self, host: int) -> None:
        self._check(
            self.lib.hipHostUnregister(ctypes.c_void_p(host)), "hipHostUnregister"
        )


def _ring_directory() -> str:
    d = "/dev/shm"
    return d if os.path.isdir(d) and os.access(d, os.W_OK) else tempfile.gettempdir()


# mapped-host ring wait fast path: set a 1 ns thread timer slack so short sleeps
# wake accurately; non-Linux or sandboxed hosts keep the OS default.
_PR_SET_TIMERSLACK = 29
_TIMER_SLACK_NS = 1
_timer_slack_tids: dict[int, bool] = {}


def _set_timer_slack(ns: int = _TIMER_SLACK_NS) -> bool:
    """Best-effort PR_SET_TIMERSLACK on the calling thread (per-thread on Linux). Cached per thread id."""
    tid = threading.get_ident()
    cached = _timer_slack_tids.get(tid)
    if cached is not None:
        return cached
    ok = False
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        prctl = libc.prctl
        prctl.restype = ctypes.c_int
        cu = ctypes.c_ulong
        prctl.argtypes = [ctypes.c_int, cu, cu, cu, cu]
        ok = prctl(_PR_SET_TIMERSLACK, int(ns), 0, 0, 0) == 0
    except (AttributeError, OSError):
        ok = False
    _timer_slack_tids[tid] = ok
    return ok


# Wait policy (seconds / spin counts): low-CPU sleeps and short tail spins.
_WAIT_FAST_SPINS = 256
_VERIFY_SLEEP_S = 20e-6
# predicted verify publish tail spin window (seconds) + clock mask.
_VERIFY_SPIN_MARGIN_S = 120e-6
_VERIFY_SPIN_CLOCK_MASK = 1023
# Sanity bounds for the EWMA of the per-seq verify completion cadence.
_VERIFY_PERIOD_MIN_S = 1e-5
_VERIFY_PERIOD_MAX_S = 1.0
_DRAFT_SLEEP_S = 420e-6
_DRAFT_SPIN_END_S = 1.2e-3
_DRAFT_SPIN_CLOCK_MASK = 1023
_LATE_BACKOFF_S = 50e-6
_LATE_BACKOFF_MAX_S = 2e-3
_RING_UNPACKERS = {
    "<10i": struct.Struct("<10i").unpack_from,
    "<7q": struct.Struct("<7q").unpack_from,
}


class MappedHostRings:
    """Two 2-slot coherent host rings mapped into the device (4096 B, /dev/shm
    mmap + MADV_NOHUGEPAGE + hipHostRegister MAPPED|PORTABLE +
    hipHostGetDevicePointer): verify ring @0, slot s @ s*128, payload
    [int32 sampled[8], int32 spec[2]]; draft ring @256, slot s @ 256 + s*128,
    payload int64 draft_ids[7]; seq word @payload + 64 (uint64, 0 => not yet
    published). Slot = (seq - 1) & 1. The device publisher writes payload then
    seq; the host polls seq and re-checks it after copying the payload.
    ``read_verify`` / ``read_draft`` return ``None`` on a timeout, and
    ``HostRingWait`` raises ``TimeoutError`` directly."""

    def __init__(self, host=None, timeout: float = RING_TIMEOUT_S, directory=None):
        self.timeout = float(timeout)
        self.path = os.path.join(
            directory or _ring_directory(),
            f"muse_mono_hostring_p{os.getpid()}_{time.time_ns()}.bin",
        )
        self.closed = False
        self.device_ptr = 0
        self._host = 0
        self._api = None
        self._anchor = None
        self._seq_view = None
        self._seq_mv = None
        self._mm = None
        self._verify_bufs = None
        self._draft_bufs = None
        self._verify_done_seq = None
        self._verify_done_time = None
        self._verify_period = None
        self._verify_pub_seq = None
        self._verify_pub_time = None
        self._slack_tid = None
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.ftruncate(fd, RING_BYTES)
            self._mm = mmap.mmap(
                fd, RING_BYTES, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE
            )
        except BaseException:
            os.close(fd)
            try:
                os.unlink(self.path)
            except OSError:
                pass
            raise
        os.close(fd)
        try:
            try:
                nohugepage = mmap.MADV_NOHUGEPAGE
            except AttributeError:
                pass
            else:
                # khugepaged collapsing registered host pages evicts userptr GPU queues.
                self._mm.madvise(nohugepage)
            self._mm[:] = bytes(RING_BYTES)
            self._anchor = (ctypes.c_char * RING_BYTES).from_buffer(self._mm)
            self._seq_view = (ctypes.c_uint64 * (RING_BYTES // 8)).from_buffer(self._mm)
            self._seq_mv = memoryview(self._mm).cast("Q")
            # 2-slot ping-pong output storage: sizes match read_verify ([1,8], [2,1]) and read_draft ([1,7]).
            self._verify_bufs = tuple(
                (np.empty((1, 8), dtype=np.int32), np.empty((2, 1), dtype=np.int32))
                for _ in range(2)
            )
            self._draft_bufs = tuple(np.empty((1, 7), dtype=np.int64) for _ in range(2))
            self._host = ctypes.addressof(self._anchor)
            self._api = host if host is not None else HostRingApi()
            self.device_ptr = int(self._api.register(self._host, RING_BYTES) or 0)
            if not self.device_ptr:
                raise RuntimeError(
                    "hipHostGetDevicePointer returned a null device address"
                )
            _set_timer_slack()
            self._slack_tid = threading.get_ident()
        except BaseException:
            self._release()
            raise
        # The mapping/registration is what matters: unlink now so no /dev/shm
        # artifact is left behind on abnormal exit (pages stay mapped).
        try:
            os.unlink(self.path)
        except OSError:
            pass

    @property
    def verify_ring(self) -> int:
        return self.device_ptr + RING_VERIFY_OFF if self.device_ptr else 0

    @property
    def draft_ring(self) -> int:
        return self.device_ptr + RING_DRAFT_OFF if self.device_ptr else 0

    @property
    def verify_buffers(self):
        return self._verify_bufs

    @property
    def draft_buffers(self):
        return self._draft_bufs

    def _release(self) -> None:
        if self._host and self._api is not None:
            try:
                self._api.unregister(self._host)
            except (AttributeError, OSError, RuntimeError):
                logger.debug("muse_mono: fallback exception", exc_info=True)
        self._host = 0
        self.device_ptr = 0
        self._seq_mv = None
        self._seq_view = None
        self._anchor = None
        if self._mm is not None:
            try:
                self._mm.close()
            except (BufferError, OSError, ValueError):
                logger.debug("muse_mono: fallback exception", exc_info=True)
            self._mm = None
        try:
            os.unlink(self.path)
        except OSError:
            pass

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self._release()

    def _wait_payload(
        self,
        base_off: int,
        seq: int,
        fmt: str,
        size: int,
        timeout,
        *,
        late: bool = False,
        pred_time=None,
    ):
        seq = int(seq)
        if seq <= 0 or self._mm is None or self._seq_mv is None:
            return None
        slot = (seq - 1) & 1
        off = base_off + slot * RING_SLOT_BYTES
        seq_off = off + RING_SEQ_OFF
        seq_idx = seq_off // 8
        limit = self.timeout if timeout is None else float(timeout)
        start = time.monotonic()
        deadline = start + limit
        seq_view = self._seq_mv
        mm = self._mm
        unpack = _RING_UNPACKERS.get(fmt)
        if unpack is None:
            unpack = struct.Struct(fmt).unpack_from
        # Aligned 8-BYTE load; x86-64 TSO load acquire after the check.
        if seq_view[seq_idx] == seq:
            raw = unpack(mm, off)
            if seq_view[seq_idx] == seq:
                return raw
        if time.monotonic() >= deadline:
            return None
        if not late:
            # Early waiter: a few fast spins, then a low-CPU sleep loop; spin
            # tightly around the predicted completion time, sleep outside it.
            spins = 0
            spin_lo = spin_hi = None
            if pred_time is not None:
                spin_lo = pred_time - _VERIFY_SPIN_MARGIN_S
                spin_hi = pred_time + _VERIFY_SPIN_MARGIN_S
            while True:
                if seq_view[seq_idx] == seq:
                    raw = unpack(mm, off)
                    if seq_view[seq_idx] == seq:
                        return raw
                if spins < _WAIT_FAST_SPINS:
                    spins += 1
                    continue
                now = time.monotonic()
                if now >= deadline:
                    return None
                if spin_lo is not None and spin_lo <= now <= spin_hi:
                    it = 0
                    while True:
                        if seq_view[seq_idx] == seq:
                            raw = unpack(mm, off)
                            if seq_view[seq_idx] == seq:
                                return raw
                        it += 1
                        if (it & _VERIFY_SPIN_CLOCK_MASK) == 0:
                            now = time.monotonic()
                            if now >= deadline:
                                return None
                            if now > spin_hi:
                                break
                    continue
                if spin_lo is not None and now < spin_lo:
                    sleep_s = min(_VERIFY_SLEEP_S, spin_lo - now, deadline - now)
                else:
                    sleep_s = min(_VERIFY_SLEEP_S, deadline - now)
                time.sleep(sleep_s)
        # Late waiter: sleep once through the draft body, spin over the expected tail.
        base = start
        if (
            self._verify_done_seq == seq
            and self._verify_done_time is not None
            and self._verify_done_time <= start
        ):
            base = self._verify_done_time
        sleep_end = base + _DRAFT_SLEEP_S
        spin_end = base + _DRAFT_SPIN_END_S
        now = time.monotonic()
        if now < sleep_end:
            time.sleep(min(sleep_end - now, max(0.0, deadline - now)))
            now = time.monotonic()
        if now >= deadline:
            return None
        idx = seq_idx
        if now < spin_end:
            it = 0
            while True:
                if seq_view[idx] == seq:
                    raw = unpack(mm, off)
                    if seq_view[idx] == seq:
                        return raw
                it += 1
                if (it & _DRAFT_SPIN_CLOCK_MASK) == 0:
                    now = time.monotonic()
                    if now >= deadline:
                        return None
                    if now >= spin_end:
                        break
        # Past the tail: doubling bounded sleeps honor the timeout without burning a core.
        backoff = _LATE_BACKOFF_S
        while True:
            if seq_view[idx] == seq:
                raw = unpack(mm, off)
                if seq_view[idx] == seq:
                    return raw
            now = time.monotonic()
            if now >= deadline:
                return None
            time.sleep(min(backoff, deadline - now))
            backoff = min(backoff * 2.0, _LATE_BACKOFF_MAX_S)

    def _ensure_slack_thread(self) -> None:
        tid = threading.get_ident()
        if self._slack_tid != tid:
            _set_timer_slack()
            self._slack_tid = tid

    def _predict_verify_time(self, seq: int):
        """EWMA prediction of the verify completion time for ``seq``, or None on the first step / after a reset or gap."""
        last_seq = self._verify_pub_seq
        last_time = self._verify_pub_time
        period = self._verify_period
        if last_seq is None or last_time is None or period is None:
            return None
        if seq == last_seq:
            return last_time
        if seq < last_seq:
            return None
        return last_time + period * (seq - last_seq)

    def _note_verify_read(self, seq_i: int, now: float) -> None:
        """Update the verify completion cadence EWMA from a successful read."""
        last_seq = self._verify_pub_seq
        last_time = self._verify_pub_time
        if last_seq is None or last_time is None:
            self._verify_pub_seq = seq_i
            self._verify_pub_time = now
            return
        if seq_i == last_seq:
            return
        gap = seq_i - last_seq
        if gap == 1:
            sample = now - last_time
            if _VERIFY_PERIOD_MIN_S <= sample <= _VERIFY_PERIOD_MAX_S:
                if self._verify_period is None:
                    self._verify_period = sample
                else:
                    self._verify_period = 0.25 * sample + 0.75 * self._verify_period
            else:
                self._verify_period = None
        else:
            # Skipped / rewound sequence: drop the stale prediction.
            self._verify_period = None
        self._verify_pub_seq = seq_i
        self._verify_pub_time = now

    def read_verify(self, seq: int, timeout=None):
        """-> (sampled int32 [1, 8], spec_status int32 [2, 1]) or None on timeout.

        spec_status rows keep IdVerifier's layout: row 0 = bonus/accepted, row 1 = rejected. 2-slot ping-pong buffers; predict the publish time from the EWMA cadence and spin tightly in its tail.
        """
        self._ensure_slack_thread()
        seq_i = int(seq)
        pred_time = self._predict_verify_time(seq_i)
        raw = self._wait_payload(
            RING_VERIFY_OFF, seq, "<10i", 40, timeout, pred_time=pred_time
        )
        if raw is None:
            return None
        now = time.monotonic()
        self._verify_done_seq = seq_i
        self._verify_done_time = now
        self._note_verify_read(seq_i, now)
        slot = (seq_i - 1) & 1
        sampled, spec = self._verify_bufs[slot]
        sampled[0, :] = raw[:8]
        spec[0, 0] = raw[8]
        spec[1, 0] = raw[9]
        return sampled, spec

    def read_draft(self, seq: int, timeout=None):
        """-> draft ids int64 [1, 7] or None on timeout (2-slot ping-pong buffer)."""
        self._ensure_slack_thread()
        raw = self._wait_payload(RING_DRAFT_OFF, seq, "<7q", 56, timeout, late=True)
        if raw is None:
            return None
        slot = (int(seq) - 1) & 1
        draft = self._draft_bufs[slot]
        draft[0, :] = raw
        return draft
