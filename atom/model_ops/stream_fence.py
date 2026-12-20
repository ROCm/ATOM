# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Device-side fork/join fence for a dual-stream MoE (env-gated).

A cross-stream wait (`alt.wait_stream(cur)`) becomes an AQL barrier-AND on
the waiting queue. On some MI350X platform firmware the command processor has
been seen to pass such a barrier while its dependency signal is still pending,
which lets the shared-expert branch start before the main stream reached the
fork. This fence backs every fork and join with a device-memory counter, so the
waiting side spins in a one-wave kernel until the other stream has really
arrived. The barrier stays in place; the fence only makes an early pass of it
harmless.

Each (post, wait) pair owns a slot: one per module for eager calls, and a fresh
one for every call made while a graph is captured, so the pairs of different
graphs never share a counter. A slot holds two counters and, per counter, how
many waits the waiting stream has finished (only that stream writes it, and in
order, so it needs no atomics).

ATOM_DUAL_STREAM_DEVICE_FENCE=2 also counts early passes. The posting kernel
precedes the barrier's producer marker on its stream, so with the barrier
honoured the waiting kernel always finds the post already done. A wait that has
to spin therefore started before its dependency was met: each one is a direct
observation of the barrier being passed early. The counts are mirrored to pinned
host memory and printed by a host thread that makes no HIP calls.

ATOM_DUAL_STREAM_DEVICE_FENCE=3 runs the same fence as HIP kernels that, on an
early pass, also read back the barrier from their own queue and the value of its
dependency signal at that moment (see stream_fence_hip).
"""

import logging
import os
import threading
import time

import torch
import triton
import triton.language as tl

MODE = int(os.environ.get("ATOM_DUAL_STREAM_DEVICE_FENCE", "0") or 0)
ENABLED = MODE in (1, 2, 3)
DETECT = MODE == 2
PROBE = MODE == 3
# Run a busy kernel this long on the waiting stream right before each fork
# barrier, so the side queue processes a dispatch before the barrier instead of
# taking the barrier as the first packet after it went idle. Works in any MODE
# (MODE 0 = the bare workaround, no fence).
SIDE_DELAY_US = int(os.environ.get("ATOM_DUAL_STREAM_SIDE_DELAY_US", "0") or 0)

_WORDS = 16  # int64 words per counter: 128 B, its own cache line
# fork count, fork seen, join count, join seen, fork post info, join post info
_SLOT_WORDS = 6 * _WORDS
_MAX_SLOTS = 1 << 15  # 16 MiB
_NEV = 64  # early events kept with their details
# log layout (int64): kind k in {0 fork, 1 join} at 8k: waits, early, max spins,
# total spins; [16] events logged; [32 + 4i]: slot*2+kind, count seen, target, spins
_LOG_WORDS = 32 + 4 * _NEV

_buf: torch.Tensor | None = None
_dlog: torch.Tensor | None = None
_hlog: torch.Tensor | None = None
_hip = None  # stream_fence_hip.Kernels when PROBE
_hlog_dev = 0
_next_slot = 0


@triton.jit
def _fence_post(cnt_ptr):
    tl.atomic_add(cnt_ptr, 1, sem="release", scope="gpu")


# Every lane issues the same acquire read and the loop runs on the reduced
# value, so the wave stays converged. A scalar atomic here would be issued by
# lane 0 alone and broadcast through LDS, which inside a loop compiles to an
# irreducible CFG whose other lanes spin on LDS with lane 0 masked off; a scalar
# `volatile` load loses its volatile flag and the loop is folded to `br self`.
@triton.jit
def _fence_wait(cnt_ptr, seen_ptr, LANES: tl.constexpr):
    lanes = tl.zeros([LANES], dtype=tl.int32)
    seen = tl.atomic_add(seen_ptr + lanes, 0, sem="acquire", scope="gpu")
    target = tl.max(seen, axis=0) + 1
    cur = tl.min(tl.atomic_add(cnt_ptr + lanes, 0, sem="acquire", scope="gpu"), axis=0)
    while cur < target:
        cur = tl.min(
            tl.atomic_add(cnt_ptr + lanes, 0, sem="acquire", scope="gpu"), axis=0
        )
    tl.atomic_xchg(seen_ptr, target, sem="release", scope="gpu")


@triton.jit
def _fence_wait_detect(
    cnt_ptr,
    seen_ptr,
    dlog_ptr,
    hlog_ptr,
    slot,
    KIND: tl.constexpr,
    LANES: tl.constexpr,
    NEV: tl.constexpr,
):
    lanes = tl.zeros([LANES], dtype=tl.int32)
    seen = tl.atomic_add(seen_ptr + lanes, 0, sem="acquire", scope="gpu")
    target = tl.max(seen, axis=0) + 1
    cur0 = tl.min(tl.atomic_add(cnt_ptr + lanes, 0, sem="acquire", scope="gpu"), axis=0)
    cur = cur0
    spins = cur0 * 0
    while cur < target:
        cur = tl.min(
            tl.atomic_add(cnt_ptr + lanes, 0, sem="acquire", scope="gpu"), axis=0
        )
        spins += 1
    # host mirror: write-through (sc0 sc1) plain stores, no atomics over PCIe
    base = dlog_ptr + KIND * 8
    waits = tl.atomic_add(base, 1, sem="relaxed", scope="gpu") + 1
    tl.store(hlog_ptr + KIND * 8, waits, cache_modifier=".wt")
    if spins > 0:
        early = tl.atomic_add(base + 1, 1, sem="relaxed", scope="gpu") + 1
        mx = tl.maximum(
            tl.atomic_max(base + 2, spins, sem="relaxed", scope="gpu"), spins
        )
        tot = tl.atomic_add(base + 3, spins, sem="relaxed", scope="gpu") + spins
        tl.store(hlog_ptr + KIND * 8 + 1, early, cache_modifier=".wt")
        tl.store(hlog_ptr + KIND * 8 + 2, mx, cache_modifier=".wt")
        tl.store(hlog_ptr + KIND * 8 + 3, tot, cache_modifier=".wt")
        n = tl.atomic_add(dlog_ptr + 16, 1, sem="relaxed", scope="gpu")
        if n < NEV:
            ev = hlog_ptr + 32 + n * 4
            tl.store(ev, slot * 2 + KIND, cache_modifier=".wt")
            tl.store(ev + 1, cur0, cache_modifier=".wt")
            tl.store(ev + 2, target, cache_modifier=".wt")
            tl.store(ev + 3, spins, cache_modifier=".wt")
            tl.store(hlog_ptr + 16, n + 1, cache_modifier=".wt")
    tl.atomic_xchg(seen_ptr, target, sem="release", scope="gpu")


class _Slot:
    __slots__ = (
        "fork_cnt",
        "fork_info",
        "fork_seen",
        "idx",
        "join_cnt",
        "join_info",
        "join_seen",
    )

    def __init__(self, idx: int, base: torch.Tensor):
        self.idx = idx
        self.fork_cnt = base[0:1]
        self.fork_seen = base[_WORDS : _WORDS + 1]
        self.join_cnt = base[2 * _WORDS : 2 * _WORDS + 1]
        self.join_seen = base[3 * _WORDS : 3 * _WORDS + 1]
        self.fork_info = base[4 * _WORDS : 4 * _WORDS + 2]
        self.join_info = base[5 * _WORDS : 5 * _WORDS + 2]

    def _post(self, cnt, info, kind):
        if PROBE:
            _hip.post(cnt.data_ptr(), info.data_ptr(), _dlog.data_ptr(), kind)
        else:
            _fence_post[(1,)](cnt, num_warps=1)

    def _wait(self, cnt, seen, kind):
        if PROBE:
            info = self.join_info if kind else self.fork_info
            _hip.wait(
                cnt.data_ptr(),
                seen.data_ptr(),
                info.data_ptr(),
                _dlog.data_ptr(),
                _hlog_dev,
                self.idx * 2 + kind,
            )
        elif DETECT:
            _fence_wait_detect[(1,)](
                cnt,
                seen,
                _dlog,
                _hlog,
                self.idx,
                KIND=kind,
                LANES=64,
                NEV=_NEV,
                num_warps=1,
            )
        else:
            _fence_wait[(1,)](cnt, seen, LANES=64, num_warps=1)

    def post_fork(self):
        self._post(self.fork_cnt, self.fork_info, 0)

    def wait_fork(self):
        self._wait(self.fork_cnt, self.fork_seen, 0)

    def post_join(self):
        self._post(self.join_cnt, self.join_info, 1)

    def wait_join(self):
        self._wait(self.join_cnt, self.join_seen, 1)


def _report(device: int, hlog: torch.Tensor) -> None:
    """Print the early-pass counts when they change; reads host memory only."""
    last = None
    while True:
        time.sleep(30)
        v = hlog.tolist()
        head = v[:17]
        if head == last:
            continue
        last = head
        n = min(int(v[16]), _NEV)
        evs = [
            f"slot{e[0] // 2}/{'join' if e[0] % 2 else 'fork'}"
            f" seen={e[1]} need={e[2]} spins={e[3]}"
            for e in (v[32 + 4 * i : 36 + 4 * i] for i in range(n))
        ]
        f, j = v[0:4], v[8:12]
        print(
            f"K31-FENCE dev={device} slots={_next_slot} fork: waits={f[0]} early={f[1]}"
            f" max_spins={f[2]} spins={f[3]} | join: waits={j[0]} early={j[1]}"
            f" max_spins={j[2]} spins={j[3]} | events={evs[:16]}",
            flush=True,
        )


def _report_probe(device: int, hlog: torch.Tensor) -> None:
    """Counts when they change, and each early pass once, decoded."""
    from atom.model_ops import stream_fence_hip as fh

    last, last_x, shown = None, None, 0
    while True:
        time.sleep(30)
        v = hlog.tolist()
        xs = v[fh.XS : fh.PC + 32] + v[fh.CK : fh.CK + 16]
        if xs != last_x and any(xs):
            last_x = xs

            def _f(o, v=v):
                return ",".join(str(x) for x in v[o : o + 8])

            edges = ",".join(f"<{e}" for e in fh.CK_EDGES)
            print(
                f"K31-FENCE-XCC dev={device} wgs={fh.WAIT_WGS} fork:"
                f" ok_by_xcc=[{_f(fh.XS)}] early_by_xcc=[{_f(fh.XS + 8)}]"
                f" rd_minus_own(<=-3,-2,-1,0,1,2,>=3,?)_ok=[{_f(fh.RS)}]"
                f" _early=[{_f(fh.RS + 8)}] early_xcc_count=[{_f(fh.PC)},{v[fh.PC + 8]}]"
                f" | join: ok_by_xcc=[{_f(fh.XS + 16)}] early_by_xcc=[{_f(fh.XS + 24)}]"
                f" rd_ok=[{_f(fh.RS + 16)}] rd_early=[{_f(fh.RS + 24)}]"
                f" | sclk_mhz({edges},>={fh.CK_EDGES[-1]}) sampled_ok=[{_f(fh.CK)}]"
                f" early=[{_f(fh.CK + 8)}]",
                flush=True,
            )
        head = v[:17]
        if head != last:
            last = head
            f, j = v[0:4], v[8:12]
            print(
                f"K31-FENCE dev={device} slots={_next_slot} fork: waits={f[0]}"
                f" early={f[1]} max_spins={f[2]} spins={f[3]} | join: waits={j[0]}"
                f" early={j[1]} max_spins={j[2]} spins={j[3]} | events={v[16]}",
                flush=True,
            )
        n = min(int(v[16]), fh.NEV)
        while shown < n:
            ev = v[fh.EV0 + shown * fh.EVW : fh.EV0 + (shown + 1) * fh.EVW]
            if not ev[63]:
                break
            print(f"K31-FENCE-EV dev={device} #{shown} {fh.describe(ev)}", flush=True)
            shown += 1


def reserve(device: torch.device) -> None:
    """Allocate the zeroed counters; call outside graph capture.

    Model construction runs with a CUDA default device, so the host log names
    device="cpu" explicitly.
    """
    global _buf, _dlog, _hlog, _hip, _hlog_dev
    if _buf is None:
        _buf = torch.zeros(_MAX_SLOTS * _SLOT_WORDS, dtype=torch.int64, device=device)
        if PROBE:
            from atom.model_ops import stream_fence_hip as fh

            _hip = fh.Kernels(device)
            _dlog = torch.zeros(fh.DLOG_WORDS, dtype=torch.int64, device=device)
            _hlog = torch.zeros(
                fh.LOG_WORDS, dtype=torch.int64, device="cpu"
            ).pin_memory()
            _hlog_dev = _hip.device_ptr(_hlog)
            threading.Thread(
                target=_report_probe, args=(device.index, _hlog), daemon=True
            ).start()
        elif DETECT:
            _dlog = torch.zeros(_LOG_WORDS, dtype=torch.int64, device=device)
            _hlog = torch.zeros(
                _LOG_WORDS, dtype=torch.int64, device="cpu"
            ).pin_memory()
            threading.Thread(
                target=_report, args=(device.index, _hlog), daemon=True
            ).start()
        logging.getLogger("atom").info(
            "stream_fence: device-side fork/join fence on for the dual-stream MoE"
            " (mode %d)",
            MODE,
        )


def reserve_side_delay(device: torch.device) -> None:
    """Build the HIP busy kernel for side_delay(); call outside graph capture."""
    global _hip
    if _hip is None:
        from atom.model_ops import stream_fence_hip as fh

        _hip = fh.Kernels(device)
        logging.getLogger("atom").info(
            "stream_fence: %d us side kernel before each dual-stream fork (mode %d)",
            SIDE_DELAY_US,
            MODE,
        )


def side_delay() -> None:
    """Launch the SIDE_DELAY_US busy kernel on the current stream."""
    assert _hip is not None, "stream_fence.reserve_side_delay() was not called"
    _hip.delay(SIDE_DELAY_US)


def _new_slot() -> _Slot:
    global _next_slot
    assert _buf is not None, "stream_fence.reserve() was not called"
    if _next_slot >= _MAX_SLOTS:
        raise RuntimeError("stream_fence: out of fence slots")
    base = _buf[_next_slot * _SLOT_WORDS : (_next_slot + 1) * _SLOT_WORDS]
    _next_slot += 1
    return _Slot(_next_slot - 1, base)


def slot_for(owner) -> _Slot:
    """A fresh slot per captured call; one reused slot per owner when eager."""
    if torch.cuda.is_current_stream_capturing():
        return _new_slot()
    eager = getattr(owner, "_stream_fence_eager", None)
    if eager is None:
        eager = _new_slot()
        owner._stream_fence_eager = eager
    return eager
