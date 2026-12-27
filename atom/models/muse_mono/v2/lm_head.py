# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Fused TP8 LM head, greedy argmax and 8-rank spec-status reduce (k_muse_lm_head)."""

from __future__ import annotations

import ctypes
import logging
import mmap
import os
import struct
import tempfile
import threading
import time
import weakref
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from atom.model_engine.token_constraints import has_constraints
from atom.model_ops.verify_head import VerifyHead, _verify_alone_reads_logits
from atom.models.muse_mono import hipmod
from atom.models.muse_mono.arena import _HostApi
from atom.models.muse_mono.config import ROWS
from atom.models.muse_mono.runner import tp_group
from atom.models.muse_mono.v2.runner import _pack_rows
from atom.mono.runtime.consensus import MonoUnsupported, bind_agreed
from atom.mono.runtime.lifecycle import owned_peer_buffer
from atom.sampling_params import is_greedy
from atom.utils.forward_context import get_forward_context

logger = logging.getLogger("atom")


class MuseVerifyOutput(NamedTuple):
    """A verify step's outputs: token ids, spec status and the static next ids."""

    token_ids: torch.Tensor
    spec_status: torch.Tensor
    next_token_ids: torch.Tensor | None = None


def _verifier_rq(v) -> int:
    return int(v.num_tokens_per_req)


def _verifier_requests(v) -> int:
    return int(v.batch_size)


def _ensure_next_ids(v):
    n = _verifier_requests(v)
    try:
        nxt = v.next_ids
    except AttributeError:
        nxt = None
    if nxt is None or not isinstance(nxt, torch.Tensor) or int(nxt.shape[0]) < n:
        nxt = torch.zeros(n, dtype=torch.int32, device=v.out.device)
        v.next_ids = nxt
    return nxt


CSRC = Path(__file__).resolve().parent / "csrc"
KERNEL_SOURCE = "muse_lm_head.hip"
KERNEL_NAME = "muse_lm_head"
KERNEL_ENTRY = "k_muse_lm_head"
KERNEL_ENTRY_TOPK16 = "k_muse_lm_head_topk16"
KERNEL_ENTRY_PUB = "k_muse_pub_verify_host"
KERNEL_ENTRY_VERIFY_PUB = "k_muse_verify_and_pub_host"
# Optional fused lm-head + verify-publish entry; absent in a code object
# without it, and then launch_lm_head_and_verify_pub keeps the separate entries.
KERNEL_ENTRY_LM_VERIFY_PUB = "k_muse_lm_head_and_verify_pub"
NCTA = 512
NTHR = 512
PUB_NTHR = 64
# ---- mapped coherent host rings (2-slot ping-pong, 128-B slots) ----
RING_VERIFY_OFF = 0
RING_DRAFT_OFF = 256
RING_SLOT_BYTES = 128
RING_SEQ_OFF = 64
RING_BYTES = 4096
RING_TIMEOUT_S = 5.0
SC_MAP_SEQ = (
    620288  # mirror of SC_MAP_SEQ in the lm-head kernel (64-bit draft seq word)
)
SC_PUB_SEQ = (
    620416  # mirror of SC_PUB_SEQ in the lm-head kernel (device verify pub seq)
)
ARENA_BYTES = 32768
EPOCH_OFF = 4096
TOPK16_ARENA_OFF = 8192
TOPK16_ARENA_DATA_BYTES = 16384
# scratch layout: per-token top-k candidates, verify best / arrival, projection
# partials and output, arrival flags, walk ids and the sequence words.


SCRATCH_BYTES = 1048576
# ---- fused tail ABI constants ----
WALK_T = 7
WALK_K = 16
WALK_R = 256
SC_PROJ_OUT = 528384


class LmHeadArgs(ctypes.Structure):
    _fields_ = [
        ("rank", ctypes.c_uint32),
        ("nrank", ctypes.c_uint32),
        ("vocab_shard", ctypes.c_uint32),
        ("ntiles", ctypes.c_uint32),
        ("weight", ctypes.c_uint64),
        ("hidden", ctypes.c_uint64),
        ("out_ids", ctypes.c_uint64),
        ("scratch", ctypes.c_uint64),
        ("arena_local", ctypes.c_uint64),
        ("arena_peer", ctypes.c_uint64 * 8),
        ("out_vals", ctypes.c_uint64),
        # appended optional fused-walk ABI (all zero => disabled / old behavior)
        ("proj_weight", ctypes.c_uint64),
        ("pred_cb", ctypes.c_uint64),
        ("succ_cb", ctypes.c_uint64),
        ("anchor_ids", ctypes.c_uint64),
        ("draft_ids", ctypes.c_uint64),
        ("mult", ctypes.c_float),
        ("softcap", ctypes.c_float),
        ("vocab_size", ctypes.c_uint32),
        (
            "pad0",
            ctypes.c_uint32,
        ),  # @180: anchor_i32 flag (1 = int32 anchor_ids, 0 = int64)
        ("pad1", ctypes.c_uint64),  # @184: host_draft_ring devptr (0 => off)
    ]


assert (
    ctypes.sizeof(LmHeadArgs) == 192 and LmHeadArgs.pad0.offset == 180
)  # kernel static_assert
assert LmHeadArgs.pad1.offset == 184


class PubVerifyArgs(ctypes.Structure):
    """Mapped-host verify publisher args (mirror of the kernel's PubVerifyArgs)."""

    _fields_ = [
        ("verify_ring", ctypes.c_uint64),
        ("out_ids", ctypes.c_uint64),
        ("spec_status", ctypes.c_uint64),
        ("seq", ctypes.c_uint64),
        ("draft_seq", ctypes.c_uint64),
        ("spec_stride", ctypes.c_uint32),
        ("draft_arm", ctypes.c_uint32),
    ]


assert ctypes.sizeof(PubVerifyArgs) == 48  # kernel static_assert
assert PubVerifyArgs.spec_stride.offset == 40 and PubVerifyArgs.draft_arm.offset == 44


class VerifyAndPubArgs(ctypes.Structure):
    """Fused verify and mapped-host publish args (mirror of the kernel's VerifyAndPubArgs).

    requests == 1, rq == 8 (ROWS): target_idx [0..6], bonus_idx [7], cu [7] and SP == 8 are fixed compile-time constants. cond_rates == 0 selects exact match, else synthetic sampling. The publish seq is device-side SC_PUB_SEQ (no dynamic seq kernarg).
    """

    _fields_ = [
        ("verify_ring", ctypes.c_uint64),
        ("scratch", ctypes.c_uint64),
        ("head_ids", ctypes.c_uint64),
        ("input_ids", ctypes.c_uint64),
        ("out_ids", ctypes.c_uint64),
        ("spec_status", ctypes.c_uint64),
        ("next_ids", ctypes.c_uint64),
        ("launches", ctypes.c_uint64),
        ("cond_rates", ctypes.c_uint64),
        ("seed_base", ctypes.c_uint64),
        ("draft_arm", ctypes.c_uint64),
        ("pad0", ctypes.c_uint64),
    ]


assert ctypes.sizeof(VerifyAndPubArgs) == 96  # kernel static_assert
assert VerifyAndPubArgs.cond_rates.offset == 64
assert VerifyAndPubArgs.seed_base.offset == 72
assert VerifyAndPubArgs.draft_arm.offset == 80


class LmHeadMetaArgs(ctypes.Structure):
    """Fused block-metadata tail args (112 B, mirror of the kernel's LmHeadMetaArgs).

    ``flags & 1`` enables the unified-step row-0 write of anchor_positions, anchor_ids, block_positions, slots, ctx_lens and (``flags & 2``) ctx_n = 8 at the tail of the lm-head launch. All-zero flags keeps the original behavior.
    """

    _fields_ = [
        ("anchor_ptr", ctypes.c_uint64),
        ("bt_ptr", ctypes.c_uint64),
        ("alloc_ptr", ctypes.c_uint64),
        ("ids_out_ptr", ctypes.c_uint64),
        ("pos_out_ptr", ctypes.c_uint64),
        ("slot_out_ptr", ctypes.c_uint64),
        ("ctx_out_ptr", ctypes.c_uint64),
        ("ctx_n_ptr", ctypes.c_uint64),
        ("positions_ptr", ctypes.c_uint64),
        ("bt_stride", ctypes.c_uint32),
        ("cols", ctypes.c_uint32),
        ("entry_tokens", ctypes.c_uint32),
        ("vocab_max", ctypes.c_uint32),
        ("pad_ctx_len", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("scheduled_bs", ctypes.c_uint32),
        ("rsv", ctypes.c_uint32 * 3),
    ]


assert ctypes.sizeof(LmHeadMetaArgs) == 112  # kernel static_assert
for _name, _off in (
    ("anchor_ptr", 0),
    ("bt_ptr", 8),
    ("alloc_ptr", 16),
    ("ids_out_ptr", 24),
    ("pos_out_ptr", 32),
    ("slot_out_ptr", 40),
    ("ctx_out_ptr", 48),
    ("ctx_n_ptr", 56),
    ("positions_ptr", 64),
    ("bt_stride", 72),
    ("cols", 76),
    ("entry_tokens", 80),
    ("vocab_max", 84),
    ("pad_ctx_len", 88),
    ("flags", 92),
    ("scheduled_bs", 96),
    ("rsv", 100),
):
    assert getattr(LmHeadMetaArgs, _name).offset == _off, _name

META_FLAG_ENABLE = 1
META_FLAG_WRITE_CTX_N = 2


class LmHeadVerifyPubArgs(ctypes.Structure):
    """Fused lm-head + verify-publish args (400 B = LmHeadArgs 192 B + VerifyAndPubArgs 96 B + LmHeadMetaArgs 112 B).

    Same field order and byte offsets as the concatenation of the existing mirrors; duplicate field names on the two halves are suffixed ``v_`` on the VerifyAndPubArgs part. Never reuses LmHeadArgs.pad1 for this ABI.
    """

    _fields_ = [
        # LmHeadArgs (bytes 0..191)
        ("rank", ctypes.c_uint32),
        ("nrank", ctypes.c_uint32),
        ("vocab_shard", ctypes.c_uint32),
        ("ntiles", ctypes.c_uint32),
        ("weight", ctypes.c_uint64),
        ("hidden", ctypes.c_uint64),
        ("out_ids", ctypes.c_uint64),
        ("scratch", ctypes.c_uint64),
        ("arena_local", ctypes.c_uint64),
        ("arena_peer", ctypes.c_uint64 * 8),
        ("out_vals", ctypes.c_uint64),
        ("proj_weight", ctypes.c_uint64),
        ("pred_cb", ctypes.c_uint64),
        ("succ_cb", ctypes.c_uint64),
        ("anchor_ids", ctypes.c_uint64),
        ("draft_ids", ctypes.c_uint64),
        ("mult", ctypes.c_float),
        ("softcap", ctypes.c_float),
        ("vocab_size", ctypes.c_uint32),
        ("pad0", ctypes.c_uint32),
        ("pad1", ctypes.c_uint64),
        # VerifyAndPubArgs (bytes 192..287)
        ("verify_ring", ctypes.c_uint64),
        ("v_scratch", ctypes.c_uint64),
        ("head_ids", ctypes.c_uint64),
        ("input_ids", ctypes.c_uint64),
        ("v_out_ids", ctypes.c_uint64),
        ("spec_status", ctypes.c_uint64),
        ("next_ids", ctypes.c_uint64),
        ("launches", ctypes.c_uint64),
        ("cond_rates", ctypes.c_uint64),
        ("seed_base", ctypes.c_uint64),
        ("draft_arm", ctypes.c_uint64),
        ("v_pad0", ctypes.c_uint64),
        # LmHeadMetaArgs (bytes 288..399; the first 288 bytes stay frozen)
        ("meta", LmHeadMetaArgs),
    ]


assert ctypes.sizeof(LmHeadVerifyPubArgs) == 400
assert ctypes.sizeof(LmHeadArgs) == 192 and ctypes.sizeof(VerifyAndPubArgs) == 96
assert ctypes.sizeof(LmHeadMetaArgs) == 112
assert LmHeadVerifyPubArgs.meta.offset == 288
for _name, _ in LmHeadArgs._fields_:
    assert (
        getattr(LmHeadVerifyPubArgs, _name).offset == getattr(LmHeadArgs, _name).offset
    ), _name
for _name, _ in VerifyAndPubArgs._fields_:
    _fused_name = {
        "scratch": "v_scratch",
        "out_ids": "v_out_ids",
        "pad0": "v_pad0",
    }.get(_name, _name)
    assert (
        getattr(LmHeadVerifyPubArgs, _fused_name).offset
        == 192 + getattr(VerifyAndPubArgs, _name).offset
    ), _name
assert LmHeadVerifyPubArgs.draft_arm.offset == 272
assert LmHeadVerifyPubArgs.v_pad0.offset == 280
assert LmHeadVerifyPubArgs.pad1.offset == 184


def _ring_directory() -> str:
    d = "/dev/shm"
    return d if os.path.isdir(d) and os.access(d, os.W_OK) else tempfile.gettempdir()


# ---- mapped-host ring wait fast path: set a 1 ns thread timer slack so short
# sleeps wake accurately; non-Linux or sandboxed hosts keep the OS default. ----


_PR_SET_TIMERSLACK = 29
_TIMER_SLACK_NS = 1
_timer_slack_tids: dict[int, bool] = {}


def _set_timer_slack(ns: int = _TIMER_SLACK_NS) -> bool:
    """Best-effort PR_SET_TIMERSLACK on the calling thread (per-thread on
    Linux); never raises.  Cached per thread id."""
    tid = threading.get_ident()
    cached = _timer_slack_tids.get(tid)
    if cached is not None:
        return cached
    ok = False
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        prctl = libc.prctl
        prctl.restype = ctypes.c_int
        prctl.argtypes = [
            ctypes.c_int,
            ctypes.c_ulong,
            ctypes.c_ulong,
            ctypes.c_ulong,
            ctypes.c_ulong,
        ]
        ok = prctl(_PR_SET_TIMERSLACK, int(ns), 0, 0, 0) == 0
    except (AttributeError, OSError):
        ok = False
    _timer_slack_tids[tid] = ok
    return ok


# Wait policy (seconds / spin counts). The verify read keeps a low-CPU sleep once
# the immediate fast spins miss; the draft read sleeps once through the draft
# body, then tight-spins over the expected tail (clock check every 1024 spins)
# and only falls back to bounded sleeps after the spin window or at timeout, so
# a stalled GPU / shutdown never burns CPU indefinitely.
# or at timeout, so a stalled GPU / shutdown never burns CPU indefinitely.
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
    """Two 2-slot coherent host rings mapped into the device.

    Layout (4096 B, /dev/shm mmap + MADV_NOHUGEPAGE + hipHostRegister MAPPED|PORTABLE + hipHostGetDevicePointer):
      * verify ring @0   : slot s @ s*128, payload [int32 sampled[8], int32 spec[2]]
      * draft  ring @256 : slot s @ 256 + s*128, payload int64 draft_ids[7]
      * seq word         : payload + 64 in every slot (uint64, 0 => not yet published)

    Slot = (seq - 1) & 1. The device publisher writes payload with system-scope stores and then seq. The host polls seq and re-checks it after copying the payload. A timeout returns None so the caller can fall back to its GPU source tensor.
    """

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
        # predicted verify publish cadence for the tail tight spin.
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
                # registered host pages collapsed/moved by khugepaged evict userptr
                # GPU queues (MMU notifier); keep the ring out of THP.
                self._mm.madvise(nohugepage)
            self._mm[:] = bytes(RING_BYTES)
            self._anchor = (ctypes.c_char * RING_BYTES).from_buffer(self._mm)
            self._seq_view = (ctypes.c_uint64 * (RING_BYTES // 8)).from_buffer(self._mm)
            # Low-overhead aligned 8-byte seq read for the tight spin.
            self._seq_mv = memoryview(self._mm).cast("Q")
            # 2-slot ping-pong output storage (ring slots alternate by seq
            # parity; the consumer copies before the next same-slot publish);
            # sizes match read_verify ([1,8], [2,1]) and read_draft ([1,7]).
            self._verify_bufs = tuple(
                (np.empty((1, 8), dtype=np.int32), np.empty((2, 1), dtype=np.int32))
                for _ in range(2)
            )
            self._draft_bufs = tuple(np.empty((1, 7), dtype=np.int64) for _ in range(2))
            self._host = ctypes.addressof(self._anchor)
            self._api = host if host is not None else _HostApi()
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
            # Early waiter: a few fast spins, then a low-CPU sleep loop with an accurate
            # timer slack. Around the predicted completion time, spin tightly so OS sleep
            # quantization cannot skew the ranks' start; outside that window keep the
            # sleep loop and deadline fallback.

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
        # Late waiter: sleep once through the draft body, then tight-spin with no sleep
        # over the expected tail and check the clock only every 1024 spins.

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
        # Past the expected tail (slow / stalled GPU): bounded sleeps that double up
        # to a small cap honour the timeout without burning a core.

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

        spec_status rows keep IdVerifier's layout: row 0 = bonus/accepted, row 1 = rejected. 2-slot ping-pong buffers (no per-call numpy allocation/copy; consumers copy synchronously or hold the entry only until the next same-slot seq).

        Predict the verify publish time from the EWMA cadence and spin tightly in its tail; outside it keep the sleep loop.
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


class MuseV2VerifyHead(VerifyHead):
    """Drop-in wrapper around ATOM's ArgmaxVerifyHead that runs k_muse_lm_head on bs=1, q=8 greedy steps."""

    supports_lm_head_graph = False
    scheduled_rows_only = True

    def __init__(self, fallback) -> None:
        self._fallback = fallback
        # MuseV2VerifyHead serves greedy steps only; non-greedy steps fall back.
        self.samples = False
        self.ids_agree = fallback.ids_agree
        self.lm_head = fallback.lm_head
        self.verifiers = fallback.verifiers
        self.input_ids = fallback.input_ids
        self.row_ids = fallback.picked_ids

        group = tp_group()
        self.rank = int(group.rank_in_group)
        self.tp = int(group.world_size)
        w = self.lm_head.weight

        def _validate_and_load():
            if self.tp != 8 or w.dtype != torch.bfloat16 or w.shape[1] != 8192:
                raise MonoUnsupported(
                    f"k_muse_lm_head unsupported shape {tuple(w.shape)} tp={self.tp}"
                )
            ntiles = (int(w.shape[0]) + 15) // 16
            if ntiles > 1536 + NCTA:
                raise MonoUnsupported(
                    f"k_muse_lm_head unsupported tile count {ntiles} (vocab_shard={int(w.shape[0])})"
                )
            entry = hipmod.EntryRequirement(
                threads=NTHR, kernarg_size=ctypes.sizeof(LmHeadArgs)
            )
            pub_entry = hipmod.EntryRequirement(
                threads=PUB_NTHR, kernarg_size=ctypes.sizeof(PubVerifyArgs)
            )
            verify_pub_entry = hipmod.EntryRequirement(
                threads=PUB_NTHR, kernarg_size=ctypes.sizeof(VerifyAndPubArgs)
            )
            lm_verify_pub_entry = hipmod.EntryRequirement(
                threads=NTHR, kernarg_size=ctypes.sizeof(LmHeadVerifyPubArgs)
            )
            sources = hipmod.Sources.from_dir(CSRC, KERNEL_SOURCE)
            base_entries = {
                KERNEL_ENTRY: entry,
                KERNEL_ENTRY_TOPK16: entry,
                KERNEL_ENTRY_PUB: pub_entry,
                KERNEL_ENTRY_VERIFY_PUB: verify_pub_entry,
            }
            base_resident = {KERNEL_ENTRY: NCTA, KERNEL_ENTRY_TOPK16: NCTA}
            try:
                ks = hipmod.load_kernels(
                    sources,
                    {**base_entries, KERNEL_ENTRY_LM_VERIFY_PUB: lm_verify_pub_entry},
                    name=KERNEL_NAME,
                    rank=self.rank,
                    resident={**base_resident, KERNEL_ENTRY_LM_VERIFY_PUB: NCTA},
                )
                return ntiles, ks, ks[KERNEL_ENTRY_LM_VERIFY_PUB]
            except MonoUnsupported:
                ks = hipmod.load_kernels(
                    sources,
                    base_entries,
                    name=KERNEL_NAME,
                    rank=self.rank,
                    resident=base_resident,
                )
                return ntiles, ks, None

        self.ntiles, kernels, fused_k = bind_agreed(_validate_and_load, group.cpu_group)
        self.device = w.device
        self.vocab_shard = int(w.shape[0])
        pad_rows = self.ntiles * 16 - self.vocab_shard
        if pad_rows > 0:
            wp = torch.zeros(
                (self.ntiles * 16, 8192), dtype=torch.bfloat16, device=self.device
            )
            wp[: self.vocab_shard].copy_(w)
        else:
            wp = w
        self._packed_w = _pack_rows(wp)
        self.scratch = torch.zeros(SCRATCH_BYTES, dtype=torch.uint8, device=self.device)
        self.kernel = kernels[KERNEL_ENTRY]
        self.kernel_topk16 = kernels[KERNEL_ENTRY_TOPK16]
        self.kernel_pub = kernels[KERNEL_ENTRY_PUB]
        self.kernel_verify_pub = kernels[KERNEL_ENTRY_VERIFY_PUB]
        self.kernel_lm_head_verify_pub = (
            fused_k if fused_k is not None else self._probe_fused_lm_head_verify_pub()
        )
        self._verify_pub_args = None
        self._verify_pub_verifier = None
        self._fused_pub_args = None
        self._fused_pub_verifier = None
        self.peers, self._finalizer = owned_peer_buffer(
            self, ARENA_BYTES, group.cpu_group, self.rank, 8, self.device
        )
        self.peers.bytes[:EPOCH_OFF].fill_(0xFF)
        self.peers.bytes[
            TOPK16_ARENA_OFF : TOPK16_ARENA_OFF + TOPK16_ARENA_DATA_BYTES
        ].fill_(0xFF)
        torch.cuda.synchronize()
        bind_agreed(lambda: None, group.cpu_group)

        # mapped coherent host rings (fallback: rings=None -> original D2H path).
        self._pub_seq = 0
        self._last_pub_seq = None
        self._zero_sdma_draft_arm = False
        self._zero_sdma_rings = None
        self._zero_sdma_enabled = False
        self._zero_sdma_finalizer = None
        if self.verifiers is not None and _verifier_rq(self.verifiers) == ROWS:
            try:
                rings = MappedHostRings(timeout=RING_TIMEOUT_S)
                self._zero_sdma_rings = rings
                self._zero_sdma_enabled = True
                self._zero_sdma_finalizer = weakref.finalize(self, rings.close)
                self._zero_sdma_finalizer.atexit = False
            except (AttributeError, OSError, RuntimeError) as exc:
                logger.info(
                    "zero-sdma mapped host ring unavailable on rank %d (D2H fallback): %s",
                    self.rank,
                    exc,
                )
        self._pub_args = PubVerifyArgs()
        draft_ring = (
            self._zero_sdma_rings.draft_ring if self._zero_sdma_rings is not None else 0
        )

        self._tk_vals = torch.empty((7, 16), dtype=torch.float32, device=self.device)
        self._tk_ids = torch.empty((7, 16), dtype=torch.int64, device=self.device)
        self._tk_drafts = torch.empty(
            (1, WALK_T), dtype=torch.int64, device=self.device
        )
        self._proj_packed = None
        self._proj_src = None

        def _mk_tk_args(draft_ptr: int, walk: bool) -> LmHeadArgs:
            return LmHeadArgs(
                rank=self.rank,
                nrank=8,
                vocab_shard=self.vocab_shard,
                ntiles=self.ntiles,
                weight=self._packed_w.data_ptr(),
                hidden=0,
                out_ids=self._tk_ids.data_ptr(),
                scratch=self.scratch.data_ptr(),
                arena_local=self.peers.local,
                arena_peer=(ctypes.c_uint64 * 8)(
                    *(int(x) for x in self.peers.addresses.tolist())
                ),
                out_vals=self._tk_vals.data_ptr(),
                proj_weight=0,
                pred_cb=0,
                succ_cb=0,
                anchor_ids=0,
                draft_ids=draft_ptr if walk else 0,
                mult=1.0,
                softcap=0.0,
                vocab_size=0,
                pad0=0,
                pad1=draft_ring,
            )

        self._args = LmHeadArgs(
            rank=self.rank,
            nrank=8,
            vocab_shard=self.vocab_shard,
            ntiles=self.ntiles,
            weight=self._packed_w.data_ptr(),
            hidden=0,
            out_ids=self.row_ids.data_ptr(),
            scratch=self.scratch.data_ptr(),
            arena_local=self.peers.local,
            arena_peer=(ctypes.c_uint64 * 8)(
                *(int(x) for x in self.peers.addresses.tolist())
            ),
            out_vals=0,
            proj_weight=0,
            pred_cb=0,
            succ_cb=0,
            anchor_ids=0,
            draft_ids=0,
            mult=1.0,
            softcap=0.0,
            vocab_size=0,
            pad0=0,
            pad1=0,
        )
        self._tk_args = _mk_tk_args(0, walk=False)
        self._tk_walk_args = _mk_tk_args(self._tk_drafts.data_ptr(), walk=True)
        if self.rank == 0:
            logger.info(
                "MuseV2VerifyHead bound: k_muse_lm_head + k_muse_lm_head_topk16 [%d->%d, 8192] TP8 (%d tiles); "
                "fused lm-head + verify-pub %s",
                self.vocab_shard,
                self.ntiles * 16,
                self.ntiles,
                (
                    f"enabled (k_muse_lm_head_and_verify_pub, {ctypes.sizeof(LmHeadVerifyPubArgs)} B)"
                    if self.kernel_lm_head_verify_pub is not None
                    else "unavailable (keeping separate launches)"
                ),
            )

    def _packed_proj(self, weight: torch.Tensor) -> torch.Tensor:
        if self._proj_src is not weight:
            self._proj_packed = _pack_rows(weight.detach().contiguous())
            self._proj_src = weight
        return self._proj_packed

    def run_topk16(self, hidden: torch.Tensor):
        self._tk_args.hidden = hidden.data_ptr()
        self.kernel_topk16.launch(
            self._tk_args,
            (NCTA, 1, 1),
            (NTHR, 1, 1),
            stream=torch.cuda.current_stream().cuda_stream,
        )
        return self._tk_vals, self._tk_ids

    def run_topk16_walk(
        self,
        hidden: torch.Tensor,
        anchor_ids: torch.Tensor,
        selector,
        mult: float,
        softcap,
    ):
        """Optional fused tail: k_muse_lm_head_topk16 + hidden_projection + transform_logits + candidate_walk.

        Returns draft token ids [1, 7] int64 on success, or None when the inputs do not match the fused kernel contract (the caller then keeps the existing sharded_topk + greedy_path_fused path). ``anchor_ids`` may be int64 or int32.
        ``selector`` is the MuseSparkDFlash2 CandidateSelector (hidden_projection without bias, predecessor_codebook, successor_codebook; T=7, K=16, R=256, B=1).
        """
        if (
            not hidden.is_contiguous()
            or hidden.dtype != torch.bfloat16
            or tuple(hidden.shape) != (WALK_T, 8192)
            or anchor_ids.dtype not in (torch.int64, torch.int32)
            or not anchor_ids.is_contiguous()
            or anchor_ids.device != hidden.device
            or anchor_ids.numel() != 1
        ):
            return None
        try:
            hproj = selector.hidden_projection
            pred_cb = selector.predecessor_codebook
            succ_cb = selector.successor_codebook
        except AttributeError:
            return None
        if (
            hproj.bias is not None
            or tuple(hproj.weight.shape) != (WALK_R, 8192)
            or hproj.weight.dtype != torch.bfloat16
            or not hproj.weight.is_contiguous()
            or pred_cb.dtype != torch.bfloat16
            or succ_cb.dtype != torch.bfloat16
            or not pred_cb.is_contiguous()
            or not succ_cb.is_contiguous()
            or pred_cb.dim() != 2
            or succ_cb.dim() != 2
            or pred_cb.shape[1] != WALK_R
            or succ_cb.shape[0] != pred_cb.shape[0]
            or succ_cb.shape[1] != WALK_R
            or int(succ_cb.shape[0]) < self.tp * self.vocab_shard
            or int(selector.top_k) != WALK_K
            or pred_cb.device != hidden.device
            or succ_cb.device != hidden.device
            or hproj.weight.device != hidden.device
        ):
            return None
        packed_proj = self._packed_proj(hproj.weight)
        cap = 0.0 if softcap is None else float(softcap)
        self._tk_walk_args.hidden = hidden.data_ptr()
        self._tk_walk_args.anchor_ids = int(anchor_ids.data_ptr())
        self._tk_walk_args.pad0 = 1 if anchor_ids.dtype == torch.int32 else 0
        self._tk_walk_args.proj_weight = int(packed_proj.data_ptr())
        self._tk_walk_args.pred_cb = int(pred_cb.data_ptr())
        self._tk_walk_args.succ_cb = int(succ_cb.data_ptr())
        self._tk_walk_args.draft_ids = int(self._tk_drafts.data_ptr())
        self._tk_walk_args.mult = float(mult)
        self._tk_walk_args.softcap = cap
        self._tk_walk_args.vocab_size = int(succ_cb.shape[0])
        self.kernel_topk16.launch(
            self._tk_walk_args,
            (NCTA, 1, 1),
            (NTHR, 1, 1),
            stream=torch.cuda.current_stream().cuda_stream,
        )
        return self._tk_drafts

    def picks(self, rows: int) -> bool:
        return self._fallback.picks(rows)

    def draws_top_p(self, rows: int) -> bool:
        return bool(self._fallback.samples_top_p(rows))

    def samples_top_p(self, rows: int) -> bool:
        return self.draws_top_p(rows)

    def samples_step(self, batch, spec, rows: int) -> bool:
        if not self.samples:
            if spec is None or has_constraints(batch):
                return False
            if not _verify_alone_reads_logits(batch, spec):
                return False
            bs = batch.total_seqs_num
            if not is_greedy(batch.temperatures[:bs]).all():
                return False
            noise = batch.needs_independent_noise
            return not (noise is not None and noise.any())
        return self._fallback.samples_step(batch, spec, rows)

    def verify(self, rows: int):
        return self._fallback.verify(rows)

    @property
    def last_pub_seq(self):
        """seq of the last mapped-host verify publish for this step."""
        return self._last_pub_seq

    def mapped_draft_seq(self, draft_token):
        """seq for this step's mapped draft entry, or None when the static draft buffer was not produced by the fused walk."""
        if not self._zero_sdma_enabled or self._zero_sdma_rings is None:
            return None
        seq = self._last_pub_seq
        if seq is None or draft_token is None:
            return None
        try:
            if int(draft_token.data_ptr()) != int(self._tk_drafts.data_ptr()):
                return None
        except (AttributeError, RuntimeError, TypeError):
            return None
        return int(seq)

    def _fused_verify_pub_ready(self, rows: int, verifier, input_ids) -> bool:
        """Whether the fused 1-CTA verify+pub kernel can stand in for the separate verify and publish launches.

        Only the (requests == 1, rq == ROWS) layout the kernel specializes is accepted; any mismatch falls back to verify() without a mapped publish (D2H path), never mixing the host- and device-side sequence counters.
        """
        if self.kernel_verify_pub is None or not self._zero_sdma_enabled:
            return False
        rings = self._zero_sdma_rings
        if rings is None or rings.closed or not rings.verify_ring:
            return False
        if rows != ROWS or verifier is None:
            return False
        try:
            if _verifier_requests(verifier) != 1 or _verifier_rq(verifier) != ROWS:
                return False
            nxt = _ensure_next_ids(verifier)
            out, spec, launches = (
                verifier.out,
                verifier.spec_status,
                verifier.launches,
            )
            if launches is None:
                return False
            if (
                out.dtype != torch.int32
                or spec.dtype != torch.int32
                or nxt.dtype != torch.int32
                or launches.dtype != torch.int64
            ):
                return False
            if tuple(out.shape) != (1, ROWS) or tuple(spec.shape) != (3, 1):
                return False
            if tuple(nxt.shape) != (1,) or int(launches.numel()) < 2:
                return False
            if not (
                out.is_contiguous()
                and spec.is_contiguous()
                and nxt.is_contiguous()
                and launches.is_contiguous()
            ):
                return False
            dev = out.device
            if dev.type != "cuda":
                return False
            for tensor in (spec, nxt, launches, self.row_ids, self.scratch, input_ids):
                if tensor.device != dev:
                    return False
            if (
                self.row_ids.dtype != torch.int32
                or int(self.row_ids.numel()) < ROWS
                or not self.row_ids.is_contiguous()
            ):
                return False
            if (
                input_ids.dtype != torch.int32
                or int(input_ids.numel()) < ROWS
                or not input_ids.is_contiguous()
            ):
                return False
            cond = verifier.cond_rates
            if cond is not None and (
                cond.device != dev
                or cond.dtype != torch.float32
                or int(cond.numel()) < ROWS - 1
                or not cond.is_contiguous()
            ):
                return False
            seed_base = int(verifier.seed_base or 0)
            if seed_base < 0 or seed_base > 0xFFFFFFFFFFFFFFFF:
                return False
        except (AttributeError, RuntimeError, TypeError, ValueError):
            return False
        return True

    def _probe_fused_lm_head_verify_pub(self):
        """The optional fused lm-head + verify-pub entry when the code object carries it with the exact LmHeadVerifyPubArgs ABI (400 B) and the lm-head launch geometry. Older or smaller code objects return None, and ``launch_lm_head_and_verify_pub`` keeps launching the separate entries."""
        try:
            module = self.kernel.module
            metas = module.metas
            if not isinstance(metas, dict) or KERNEL_ENTRY_LM_VERIFY_PUB not in metas:
                return None
            fused = module.kernel(KERNEL_ENTRY_LM_VERIFY_PUB)
            expected = ctypes.sizeof(LmHeadVerifyPubArgs)
            arg_bytes = int(fused.arg_bytes)
            if arg_bytes != expected:
                logger.info(
                    "fused lm_head+verify_pub skipped: %s takes %d B args, kernel ABI is %d B",
                    KERNEL_ENTRY_LM_VERIFY_PUB,
                    arg_bytes,
                    expected,
                )
                return None
            max_threads = int(fused.meta.max_threads)
            if max_threads and max_threads < NTHR:
                logger.info(
                    "fused lm_head+verify_pub skipped: %s max_threads %d < %d",
                    KERNEL_ENTRY_LM_VERIFY_PUB,
                    max_threads,
                    NTHR,
                )
                return None
            return fused
        except (MonoUnsupported, OSError, RuntimeError) as exc:
            logger.info(
                "fused lm_head+verify_pub unavailable (%s); keeping separate launches",
                exc,
            )
            return None

    def _fill_fused_meta_args(self, m, meta_plan, verifier) -> bool:
        """Fill the LmHeadMetaArgs tail for the unified-step capture from a ``_muse_block_meta_kernel`` plan, or return False (caller leaves meta.flags == 0 and keeps the separate launches). Host-only; validates the fixed bs=1 / scheduled_bs=1 / T=8 layout and the row pointers produced by the lm-head launch."""
        if not isinstance(meta_plan, dict):
            return False
        if (
            int(meta_plan.get("running_bs", 0)) != 1
            or int(meta_plan.get("scheduled_bs", 0)) != 1
            or int(meta_plan.get("T", 0)) != 8
            or int(meta_plan.get("write_ctx_n", 0)) != 1
        ):
            return False
        need = (
            "anchor_positions",
            "block_tables",
            "alloc_dev",
            "next_ids",
            "positions",
            "rows",
            "ids_out",
            "block_positions",
            "slots",
            "ctx_lens",
            "ctx_n_tensor",
        )
        t = {}
        for name in need:
            obj = meta_plan.get(name)
            if not isinstance(obj, torch.Tensor) or int(obj.data_ptr()) == 0:
                return False
            t[name] = obj
        # explicit dtype contract for every tensor (mirrors the fixed kernel
        # signatures).
        for name, want_dtype in (
            ("anchor_positions", torch.int64),
            ("block_tables", torch.int32),
            ("alloc_dev", torch.int32),
            ("next_ids", torch.int32),
            ("positions", torch.int64),
            ("rows", torch.int32),
            ("ids_out", torch.int32),
            ("block_positions", torch.int64),
            ("slots", torch.int64),
            ("ctx_lens", torch.int32),
            ("ctx_n_tensor", torch.int32),
        ):
            if t[name].dtype != want_dtype:
                return False
        bp, sl = t["block_positions"], t["slots"]
        if tuple(int(x) for x in bp.shape) != (1, 8) or tuple(
            int(x) for x in sl.shape
        ) != (1, 8):
            return False
        if (int(bp.stride(0)), int(bp.stride(1))) != (8, 1) or (
            int(sl.stride(0)),
            int(sl.stride(1)),
        ) != (8, 1):
            return False
        bt = t["block_tables"]
        bt_stride = int(meta_plan.get("block_tables_stride0", -1))
        cols = int(meta_plan.get("block_tables_cols", 0))
        entry_tokens = int(meta_plan.get("entry_tokens", 0))
        vocab_max = int(meta_plan.get("vocab_max", -1))
        pad_ctx_len = int(meta_plan.get("pad_ctx_len", 0))
        if (
            bt.dim() != 2
            or int(bt.shape[0]) < 1
            or int(bt.shape[1]) != cols
            or cols <= 0
        ):
            return False
        if int(bt.stride(0)) != bt_stride or bt_stride < cols or int(bt.stride(1)) != 1:
            return False
        if entry_tokens <= 0 or vocab_max < 0:
            return False
        if int(t["anchor_positions"].numel()) != 1 or int(t["ctx_lens"].numel()) != 1:
            return False
        if int(t["ids_out"].numel()) != 1 or int(t["ctx_n_tensor"].numel()) != 1:
            return False
        if int(t["alloc_dev"].numel()) < 1:
            return False
        if int(t["positions"].numel()) < 8 or int(t["next_ids"].numel()) < 1:
            return False
        # The fused verify tail writes num_acc at spec_status + 8 and next_id at
        # next_ids[0]; the original kernel reads rows[0] / next_ids[0] from these.
        if int(t["next_ids"].data_ptr()) != int(verifier.next_ids.data_ptr()):
            return False
        if int(t["rows"].data_ptr()) != int(verifier.spec_status.data_ptr()) + 8:
            return False
        m.anchor_ptr = int(t["anchor_positions"].data_ptr())
        m.bt_ptr = int(bt.data_ptr())
        m.alloc_ptr = int(t["alloc_dev"].data_ptr())
        m.ids_out_ptr = int(t["ids_out"].data_ptr())
        m.pos_out_ptr = int(bp.data_ptr())
        m.slot_out_ptr = int(sl.data_ptr())
        m.ctx_out_ptr = int(t["ctx_lens"].data_ptr())
        m.ctx_n_ptr = int(t["ctx_n_tensor"].data_ptr())
        m.positions_ptr = int(t["positions"].data_ptr())
        m.bt_stride = bt_stride & 0xFFFFFFFF
        m.cols = cols & 0xFFFFFFFF
        m.entry_tokens = entry_tokens & 0xFFFFFFFF
        m.vocab_max = vocab_max & 0xFFFFFFFF
        m.pad_ctx_len = pad_ctx_len & 0xFFFFFFFF
        m.flags = META_FLAG_ENABLE | META_FLAG_WRITE_CTX_N
        m.scheduled_bs = 1
        return True

    def _fused_lm_head_verify_pub_args(
        self, hidden, verifier, input_ids, *, draft_arm: bool, meta_plan=None
    ):
        """Build/update the cached fused args (400 B), or None when the mapped verify ring is not usable. Pure host work: never launches, never touches ``_pub_seq`` / ``_last_pub_seq``. ``meta_plan`` (optional, unified-step capture only) fills the LmHeadMetaArgs tail; absent or invalid leaves meta.flags == 0."""
        rings = self._zero_sdma_rings
        if rings is None or rings.closed or not rings.verify_ring:
            return None
        _ensure_next_ids(verifier)
        a = self._fused_pub_args
        if a is None or self._fused_pub_verifier is not verifier:
            a = LmHeadVerifyPubArgs()
            a.rank = self.rank
            a.nrank = 8
            a.vocab_shard = self.vocab_shard
            a.ntiles = self.ntiles
            a.weight = int(self._packed_w.data_ptr())
            a.hidden = 0
            a.out_ids = int(self.row_ids.data_ptr())
            a.scratch = int(self.scratch.data_ptr())
            a.arena_local = self.peers.local
            a.arena_peer = (ctypes.c_uint64 * 8)(
                *(int(x) for x in self.peers.addresses.tolist())
            )
            a.out_vals = 0
            a.proj_weight = 0
            a.pred_cb = 0
            a.succ_cb = 0
            a.anchor_ids = 0
            a.draft_ids = 0
            a.mult = 1.0
            a.softcap = 0.0
            a.vocab_size = 0
            a.pad0 = 0
            a.pad1 = 0
            a.verify_ring = int(rings.verify_ring)
            a.v_scratch = int(self.scratch.data_ptr())
            a.head_ids = int(self.row_ids.data_ptr())
            a.input_ids = 0
            a.v_out_ids = int(verifier.out.data_ptr())
            a.spec_status = int(verifier.spec_status.data_ptr())
            a.next_ids = int(verifier.next_ids.data_ptr())
            a.launches = int(verifier.launches.data_ptr())
            cond = verifier.cond_rates
            a.cond_rates = 0 if cond is None else int(cond.data_ptr())
            a.seed_base = int(verifier.seed_base or 0) & 0xFFFFFFFFFFFFFFFF
            a.draft_arm = 1
            a.v_pad0 = 0
            self._fused_pub_args = a
            self._fused_pub_verifier = verifier
        a.hidden = int(hidden.data_ptr())
        a.out_ids = int(self.row_ids.data_ptr())
        a.head_ids = int(self.row_ids.data_ptr())
        a.input_ids = int(input_ids.data_ptr())
        a.draft_arm = 1 if draft_arm else 0
        # The meta tail is per-launch; clear on every call so a capture's fused
        # plan can never leak into a later eager launch.
        m = a.meta
        m.anchor_ptr = 0
        m.bt_ptr = 0
        m.alloc_ptr = 0
        m.ids_out_ptr = 0
        m.pos_out_ptr = 0
        m.slot_out_ptr = 0
        m.ctx_out_ptr = 0
        m.ctx_n_ptr = 0
        m.positions_ptr = 0
        m.bt_stride = 0
        m.cols = 0
        m.entry_tokens = 0
        m.vocab_max = 0
        m.pad_ctx_len = 0
        m.flags = 0
        m.scheduled_bs = 0
        if meta_plan is not None:
            try:
                if not self._fill_fused_meta_args(m, meta_plan, verifier):
                    m.flags = 0
            except (
                AttributeError,
                KeyError,
                RuntimeError,
                TypeError,
                ValueError,
            ) as exc:
                logger.info("fused meta args skipped (%s); keeping verify launch", exc)
                m.flags = 0
        return a

    def _launch_verify_and_pub(
        self, verifier, input_ids, stream: int, *, draft_arm: bool | None = None
    ) -> None:
        """Launch k_muse_verify_and_pub_host (1 CTA, 64 threads) with static pointers.

        The device increments SC_PUB_SEQ inside the kernel; the host only mirrors the
        expected counter in ``_pub_seq`` for the mapped-ring seq bookkeeping.
        ``draft_arm`` pins the arm flag (the unified step graph records it as the
        constant 1); None keeps the head's per-step arm flag."""
        _ensure_next_ids(verifier)
        a = self._verify_pub_args
        if a is None or self._verify_pub_verifier is not verifier:
            a = VerifyAndPubArgs()
            a.verify_ring = int(self._zero_sdma_rings.verify_ring)
            a.scratch = int(self.scratch.data_ptr())
            a.head_ids = int(self.row_ids.data_ptr())
            a.out_ids = int(verifier.out.data_ptr())
            a.spec_status = int(verifier.spec_status.data_ptr())
            a.next_ids = int(verifier.next_ids.data_ptr())
            a.launches = int(verifier.launches.data_ptr())
            cond = verifier.cond_rates
            a.cond_rates = 0 if cond is None else int(cond.data_ptr())
            a.seed_base = int(verifier.seed_base or 0) & 0xFFFFFFFFFFFFFFFF
            a.pad0 = 0
            self._verify_pub_args = a
            self._verify_pub_verifier = verifier
        a.input_ids = int(input_ids.data_ptr())
        arm = self._zero_sdma_draft_arm if draft_arm is None else bool(draft_arm)
        a.draft_arm = 1 if arm else 0
        self.kernel_verify_pub.launch(a, (1, 1, 1), (PUB_NTHR, 1, 1), stream=stream)

    def launch_lm_head_and_verify_pub(
        self,
        hidden: torch.Tensor,
        verifier,
        input_ids,
        stream: int | None = None,
        *,
        draft_arm: bool = True,
        meta_plan=None,
    ) -> bool:
        """Launch k_muse_lm_head and k_muse_verify_and_pub_host with static pointers, without touching the host publication counter.

        ``sample_token_ids`` pairs this with ``bookkeeping_verify_pub`` outside any capture. The unified step graph records this pair verbatim (``draft_arm`` fixed to True); capture/recording never advances ``_pub_seq`` and leaves ``_last_pub_seq`` cleared, so after capture device ``SC_PUB_SEQ`` and host ``_pub_seq`` still agree at the warmup value.

        ``meta_plan`` (unified-step capture only) fills the fused LmHeadMetaArgs tail so the lm-head launch writes the block metadata and the graph skips the separate verify launch. Returns True only when the fused kernel actually launched with ``meta.flags & 1``; False on the fallback or without meta.
        """
        if (
            hidden.dtype != torch.bfloat16
            or not hidden.is_contiguous()
            or tuple(hidden.shape) != (ROWS, 8192)
        ):
            raise ValueError(
                f"k_muse_lm_head expects contiguous bf16 (8, 8192), got "
                f"{hidden.dtype} {tuple(hidden.shape)}"
            )
        if not self._fused_verify_pub_ready(ROWS, verifier, input_ids):
            raise RuntimeError("fused verify publisher layout is not ready")
        if stream is None:
            stream = torch.cuda.current_stream().cuda_stream
        fused = self.kernel_lm_head_verify_pub
        if fused is not None:
            try:
                fused_args = self._fused_lm_head_verify_pub_args(
                    hidden,
                    verifier,
                    input_ids,
                    draft_arm=bool(draft_arm),
                    meta_plan=meta_plan,
                )
            except (
                AttributeError,
                KeyError,
                RuntimeError,
                TypeError,
                ValueError,
            ) as exc:
                logger.info(
                    "fused lm_head+verify_pub arg build failed (%s); launching separate entries",
                    exc,
                )
                fused_args = None
            if fused_args is not None:
                fused.launch(
                    fused_args,
                    (NCTA, 1, 1),
                    (NTHR, 1, 1),
                    stream=stream,
                )
                return bool(int(fused_args.meta.flags) & META_FLAG_ENABLE)
        self._args.hidden = hidden.data_ptr()
        self._args.out_ids = self.row_ids.data_ptr()
        self.kernel.launch(
            self._args,
            (NCTA, 1, 1),
            (NTHR, 1, 1),
            stream=stream,
        )
        self._launch_verify_and_pub(
            verifier, input_ids, stream, draft_arm=bool(draft_arm)
        )
        return False

    def bookkeeping_verify_pub(self, verifier) -> MuseVerifyOutput:
        """Host half of the fused verify+publish: advance the publish sequence
        once and return the static verify output."""
        nxt = _ensure_next_ids(verifier)
        if torch.cuda.is_current_stream_capturing():
            self._last_pub_seq = None
            return MuseVerifyOutput(verifier.out, verifier.spec_status, nxt)
        self._pub_seq += 1
        self._last_pub_seq = self._pub_seq
        return MuseVerifyOutput(verifier.out, verifier.spec_status, nxt)

    def sample_token_ids(self, hidden: torch.Tensor):
        self._last_pub_seq = None
        rows = hidden.shape[0]
        context = get_forward_context().context
        if context is None or context.is_prefill or not self.picks(rows):
            return None
        if (
            rows != ROWS
            or self.verifiers is None
            or _verifier_rq(self.verifiers) != ROWS
            or not hidden.is_contiguous()
            or hidden.dtype != torch.bfloat16
        ):
            return self._fallback.sample_token_ids(hidden)
        capturing = torch.cuda.is_current_stream_capturing()
        self._args.hidden = hidden.data_ptr()
        self._args.out_ids = self.row_ids.data_ptr()
        stream = torch.cuda.current_stream().cuda_stream
        self.kernel.launch(
            self._args,
            (NCTA, 1, 1),
            (NTHR, 1, 1),
            stream=stream,
        )
        rings = self._zero_sdma_rings
        if (
            rings is not None
            and self._zero_sdma_enabled
            and self.kernel_verify_pub is not None
        ):
            # Fused verify and mapped-host publish, with the sequence number maintained
            # device-side in SC_PUB_SEQ. The try only covers the pre-launch checks and the
            # launch itself: only a kernel that did not launch may fall through to the
            # Triton verify (D2H path). Once launched, the host expected counter /
            # VerifyOutput bookkeeping runs outside try so a later Python error can never
            # double-verify or double-increment launches[0].
            verifier = None
            launched = False
            try:
                verifier = (
                    self.verifiers.of(rows) if self.verifiers is not None else None
                )
                input_ids = (
                    self.input_ids() if callable(self.input_ids) else self.input_ids
                )
                spec = get_forward_context().spec_decode_metadata
                spec_ok = spec is None or int(spec.num_spec_steps) + 1 == _verifier_rq(
                    verifier
                )
                if (
                    spec_ok
                    and input_ids is not None
                    and self._fused_verify_pub_ready(rows, verifier, input_ids)
                ):
                    self._launch_verify_and_pub(verifier, input_ids, stream)
                    launched = True
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                logger.info(
                    "zero-sdma fused verify publisher disabled before launch: %s", exc
                )
                self._zero_sdma_enabled = False
                self._last_pub_seq = None
            if launched:
                # Capturing only records the launch; SC_PUB_SEQ did not move on the device,
                # so never advance the host counter here.
                return self.bookkeeping_verify_pub(verifier)
        out = self.verify(rows)
        if (
            out is not None
            and rings is not None
            and self._zero_sdma_enabled
            and self.kernel_verify_pub is None
            and not capturing
        ):
            tok, spec = out.token_ids, out.spec_status
            try:
                req = int(spec.shape[1])
                if (
                    req == 1
                    and int(tok.numel()) == ROWS
                    and tok.dtype == torch.int32
                    and spec.dtype == torch.int32
                ):
                    self._pub_seq += 1
                    seq = self._pub_seq
                    a = self._pub_args
                    a.verify_ring = rings.verify_ring
                    a.out_ids = int(tok.data_ptr())
                    a.spec_status = int(spec.data_ptr())
                    a.seq = seq
                    a.draft_seq = int(self.scratch.data_ptr()) + SC_MAP_SEQ
                    a.spec_stride = req
                    a.draft_arm = 1 if self._zero_sdma_draft_arm else 0
                    self.kernel_pub.launch(
                        a, (1, 1, 1), (PUB_NTHR, 1, 1), stream=stream
                    )
                    self._last_pub_seq = seq
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                logger.info(
                    "zero-sdma verify publisher disabled after launch failure: %s", exc
                )
                self._zero_sdma_enabled = False
                self._last_pub_seq = None
        if out is not None and (
            not isinstance(out, MuseVerifyOutput) or out.next_token_ids is None
        ):
            verifier = self.verifiers.of(rows) if self.verifiers is not None else None
            if verifier is not None:
                from atom.models.muse_mono.host import triton_ops as _host_triton

                try:
                    nxt = _ensure_next_ids(verifier)
                    bs = max(_verifier_requests(verifier), 1)
                    rq = max(_verifier_rq(verifier), 1)
                    _host_triton.get("_muse_next_id_kernel")[(bs, 1, 1)](
                        out.token_ids,
                        out.spec_status,
                        nxt,
                        rq=rq,
                        num_warps=1,
                    )
                    out = MuseVerifyOutput(out.token_ids, out.spec_status, nxt)
                except (AttributeError, RuntimeError, TypeError, ValueError):
                    logger.debug("muse_mono: fallback exception", exc_info=True)
        return out
