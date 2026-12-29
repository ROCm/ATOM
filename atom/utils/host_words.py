# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""What a stream tells the host by launches that store into coherent host memory,
instead of by events.

An event recorded between two launches is a packet of its own with a signal behind a
barrier: the second launch starts 4.5 us later (one MI355X, a busy stream), 9 us where
another stream is made to wait for it. A copy on that other stream reaches the host
some 20 us after the launch that made its source, a second one 33 us.

`StoredWord`: a launch that is there anyway stores a number: what was issued on its
stream before it is done. `Teller`: a small launch stores the values themselves.
"""

import ctypes
import time

import numpy as np
import torch

_COHERENT = 0x40000000  # hipHostMallocCoherent
_VALUE_BITS = 18
_TAGS = 1 << (31 - _VALUE_BITS)
MAX_VALUE = (1 << _VALUE_BITS) - 2


def coherent_words(count: int, dtype=np.int64) -> torch.Tensor:
    """``count`` zeroed words of host memory that the host sees a launch store to while
    it runs, as a CPU tensor; never freed."""
    from atom.mono.runtime.hip_ipc import check_hip_error, load_runtime

    at = ctypes.c_void_p()
    nbytes = np.dtype(dtype).itemsize * count
    error = load_runtime().hipHostMalloc(
        ctypes.byref(at), ctypes.c_size_t(nbytes), ctypes.c_uint(_COHERENT)
    )
    check_hip_error(error, operation="hipHostMalloc")
    ctypes.memset(at.value, 0, nbytes)
    memory = (ctypes.c_char * nbytes).from_address(at.value)
    return torch.from_numpy(np.frombuffer(memory, dtype=dtype))


def _spin(there, stream) -> None:
    """Until ``there()``: the other threads get the interpreter in between. Raises where
    ``stream`` (None: the current one) has failed, or has ended without the words."""
    look = time.monotonic() + 1
    while not there():
        time.sleep(0)
        if time.monotonic() > look:
            ended = (torch.cuda.current_stream() if stream is None else stream).query()
            if ended and not there():
                raise RuntimeError("a launch the host waits for has not stored words")
            look += 1


class StoredWord:
    """The completion of a `PublicationOwner` (``ATOM_STAGING_DONE_WORD``): ``event``,
    but for an epoch behind whose last upload a launch stores the number of `promise`."""

    def __init__(self, event, word: torch.Tensor | None = None):
        self.event = event
        self.word = coherent_words(1) if word is None else word
        self._seen = self.word.numpy()
        self._count = 0
        self._promised = False
        self._awaits: int | None = None  # the number `synchronize` waits for
        self._stream = None

    def promise(self) -> tuple[torch.Tensor, int]:
        """Where, and which number, a launch issued now on the stream stores."""
        self._count += 1
        self._promised = True
        return self.word, self._count

    def recall(self) -> None:
        """Another upload follows: the promised launch does not cover it."""
        self._promised = False

    def record(self, stream=None) -> None:
        self._awaits, self._promised = (
            self._count if self._promised else None
        ), False
        self._stream = stream
        if self._awaits is None:
            self.event.record(stream)

    def query(self) -> bool:
        if self._awaits is None:
            return self.event.query()
        return int(self._seen[0]) >= self._awaits

    def synchronize(self) -> None:
        if self._awaits is None:
            self.event.synchronize()
            return
        _spin(self.query, self._stream)


class Told:
    """One launch's values: an event's `query` and `synchronize`, after which
    ``values`` (a CPU tensor a source, of its shape) are there."""

    stream = None  # the launch's

    def __init__(self, teller, room, tag, shapes):
        self._teller, self._room, self._tag = teller, room, tag
        self.values = [torch.empty(s, dtype=torch.int32, device="cpu") for s in shapes]
        self._words = room.numpy()[: sum(v.numel() for v in self.values)]

    def query(self) -> bool:
        return self._room is None or bool(
            ((self._words >> _VALUE_BITS) == self._tag).all()
        )

    def synchronize(self) -> None:
        if self._room is None:
            return
        _spin(self.query, self.stream)
        at = 0
        for value in self.values:
            n = value.numel()
            words = self._words[at : at + n] & ((1 << _VALUE_BITS) - 1)
            value.numpy()[...] = (words - 1).reshape(value.shape)
            at += n
        self._teller.rooms.append(self._room)
        self._room = self._words = None


class Teller:
    """Small int32 tensors of values from -1 to ``MAX_VALUE`` to the host, by one launch
    on the stream that made them: no event on it, no copy on another."""

    def __init__(self, capacity: int, make_words=coherent_words):
        self.capacity = capacity
        self._make = lambda: make_words(capacity, np.int32)
        self.rooms = [self._make() for _ in range(4)]
        self._tag = 0

    def tell(self, first: torch.Tensor, second: torch.Tensor | None = None) -> Told:
        """A launch that stores ``first`` ([n], or [rows, n] of any row stride) and
        ``second``. Neither may be written before it has run: issue the writer on
        the same stream."""
        sources = [first] if second is None else [first, second]
        for x in sources:
            if x.dtype != torch.int32 or x.dim() > 2 or x.stride(-1) != 1:
                raise ValueError(f"told {x.dtype} {tuple(x.shape)} {x.stride()}")
        from atom.utils.tell_kernel import tell_words  # Triton, on first use

        n0, n = first.numel(), sum(x.numel() for x in sources)
        if n > self.capacity:
            raise ValueError(f"{n} values told, room for {self.capacity}")
        room = self.rooms.pop(0) if self.rooms else self._make()
        room.numpy()[:n] = 0  # no word of a former launch can pass for this one's
        self._tag = self._tag % (_TAGS - 1) + 1
        told = Told(self, room, self._tag, [x.shape for x in sources])
        if n:
            told.stream = torch.cuda.current_stream()
            tell_words(first, sources[-1], room, n0, n, self._tag)
        return told
