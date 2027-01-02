# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_OUTPUTS_BY_WORDS: a step's small outputs reach the host as words that one launch
behind them, on their own stream, stores into host memory. A copy on another stream needs
an event on theirs, and the next launch there waits for that event."""

import ctypes
import time

import numpy as np
import torch
import triton
import triton.language as tl

from atom.model_engine.output_transfer import attach_host_mirror
from atom.model_ops.engram.host_memory import device_address
from atom.utils import envs
from atom.utils.hip_runtime import hip_runtime

_HIP_HOST_MALLOC_COHERENT = 0x40000000
_NOT_STORED = -(2**31)  # neither an id nor a count
_BLOCK = 256


# One specialization for every step: the warmup's first output compiles it.
@triton.jit(
    do_not_specialize=[
        "first",
        "second",
        "address",
        "cols0",
        "stride0",
        "n0",
        "cols1",
        "stride1",
        "n",
    ]
)
def _store_words_kernel(
    first, second, address, cols0, stride0, n0, cols1, stride1, n, BLOCK: tl.constexpr
):
    """The ``n0`` values of ``first``'s rows, then ``second``'s up to ``n`` in all, one
    behind another into the host memory at the device's ``address``."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    j = i - n0
    a = tl.load(first + i // cols0 * stride0 + i % cols0, mask=j < 0, other=0)
    b = tl.load(
        second + j // cols1 * stride1 + j % cols1, mask=(j >= 0) & (i < n), other=0
    )
    words = address.to(tl.pointer_type(tl.int32))
    tl.store(words + i, tl.where(j < 0, a, b), mask=i < n)


def _coherent_words(count: int) -> tuple[np.ndarray, int]:
    """``count`` int32 of host memory and the device's address of them, never freed.
    Coherent: the host sees what a launch stores without an event behind it."""
    host = ctypes.c_void_p()
    error = hip_runtime().hipHostMalloc(
        ctypes.byref(host),
        ctypes.c_size_t(4 * count),
        ctypes.c_uint(_HIP_HOST_MALLOC_COHERENT),
    )
    if error:
        raise RuntimeError(f"hipHostMalloc of {count} output words failed ({error})")
    words = np.ctypeslib.as_array((ctypes.c_int32 * count).from_address(host.value))
    return words, device_address(host.value)


class _StoredOutputs:
    """One launch's outputs: the mirrors' ready handle, and their ``values``."""

    def __init__(self, free: list, room: tuple[np.ndarray, int], n: int):
        self.free, self.room = free, room
        self.stream = torch.cuda.current_stream()
        self.values = torch.empty(n, dtype=torch.int32, device="cpu")

    def synchronize(self) -> None:
        if self.room is None:
            return
        words = self.room[0][: self.values.numel()]
        look = time.monotonic() + 1
        while (words == _NOT_STORED).any():
            time.sleep(0)  # the other threads get the interpreter
            if time.monotonic() > look:
                # `query` raises where the stream has failed.
                if self.stream.query() and (words == _NOT_STORED).any():
                    raise RuntimeError("a launch ended without storing its words")
                look += 1
        self.values.numpy()[:] = words
        self.free.append(self.room)
        self.room = None


class OutputWords:
    """Gives outputs of at most ``capacity`` values host mirrors, by one launch."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.free = []  # `_coherent_words` that no launch is still to store into

    def __call__(self, *outputs: torch.Tensor) -> bool:
        """Mirror one or two outputs that the current stream made and that are written
        again only behind this launch. False, and nothing is launched, where they are not
        int32 rows, have no values or too many."""
        n = sum(x.numel() for x in outputs)
        if not 0 < n <= self.capacity or any(
            x.dtype != torch.int32 or (x.shape[-1] > 1 and x.stride(-1) != 1)
            for x in outputs
        ):
            return False
        room = self.free.pop() if self.free else _coherent_words(self.capacity)
        room[0][:n] = _NOT_STORED
        first, second = outputs[0], outputs[-1]
        _store_words_kernel[(-(-n // _BLOCK),)](
            first,
            second,
            room[1],
            first.shape[-1],
            first.stride(0),
            first.numel(),
            second.shape[-1],
            second.stride(0),
            n,
            BLOCK=_BLOCK,
            num_warps=4,
        )
        stored = _StoredOutputs(self.free, room, n)
        values = stored.values.split([x.numel() for x in outputs])
        for output, mirror in zip(outputs, values):
            attach_host_mirror(output, mirror.view(output.shape), stored)
        return True


def output_words(processor) -> OutputWords | None:
    """The mirrors of the `tokenIDProcessor`'s outputs, None without the switch, deferred
    output or a drafter."""
    if not (
        envs.ATOM_OUTPUTS_BY_WORDS and processor.is_deferred_out and processor.use_spec
    ):
        return None
    ids, status = processor.token_ids_cpu, processor.spec_status_queue
    return OutputWords(ids.capacity + status.capacity)
