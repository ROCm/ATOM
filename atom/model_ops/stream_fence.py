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
"""

import logging
import os

import torch
import triton
import triton.language as tl

ENABLED = os.environ.get("ATOM_DUAL_STREAM_DEVICE_FENCE", "0") == "1"

_WORDS = 16  # int64 words per counter: 128 B, its own cache line
_SLOT_WORDS = 4 * _WORDS  # fork count, fork seen, join count, join seen
_MAX_SLOTS = 1 << 15  # 16 MiB

_buf: torch.Tensor | None = None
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


class _Slot:
    __slots__ = ("fork_cnt", "fork_seen", "join_cnt", "join_seen")

    def __init__(self, base: torch.Tensor):
        self.fork_cnt = base[0:1]
        self.fork_seen = base[_WORDS : _WORDS + 1]
        self.join_cnt = base[2 * _WORDS : 2 * _WORDS + 1]
        self.join_seen = base[3 * _WORDS : 3 * _WORDS + 1]

    def post_fork(self):
        _fence_post[(1,)](self.fork_cnt, num_warps=1)

    def wait_fork(self):
        _fence_wait[(1,)](self.fork_cnt, self.fork_seen, LANES=64, num_warps=1)

    def post_join(self):
        _fence_post[(1,)](self.join_cnt, num_warps=1)

    def wait_join(self):
        _fence_wait[(1,)](self.join_cnt, self.join_seen, LANES=64, num_warps=1)


def reserve(device: torch.device) -> None:
    """Allocate the zeroed counters; call outside graph capture."""
    global _buf
    if _buf is None:
        _buf = torch.zeros(_MAX_SLOTS * _SLOT_WORDS, dtype=torch.int64, device=device)
        logging.getLogger("atom").info(
            "stream_fence: device-side fork/join fence on for the dual-stream MoE"
        )


def _new_slot() -> _Slot:
    global _next_slot
    assert _buf is not None, "stream_fence.reserve() was not called"
    if _next_slot >= _MAX_SLOTS:
        raise RuntimeError("stream_fence: out of fence slots")
    base = _buf[_next_slot * _SLOT_WORDS : (_next_slot + 1) * _SLOT_WORDS]
    _next_slot += 1
    return _Slot(base)


def slot_for(owner) -> _Slot:
    """A fresh slot per captured call; one reused slot per owner when eager."""
    if torch.cuda.is_current_stream_capturing():
        return _new_slot()
    eager = getattr(owner, "_stream_fence_eager", None)
    if eager is None:
        eager = _new_slot()
        owner._stream_fence_eager = eager
    return eager
