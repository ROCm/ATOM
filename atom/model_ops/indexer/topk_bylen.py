# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A decode band's exact top-2048 with a row's sample and blocks by its own length.

`ATOM_INDEX_TOPK_BYLEN`: aiter's sampled kernels plan a band by its plane's width,
so one long context holds up the whole step, and where its best keys lie close
together they miss its threshold and choose the row on one block, 300 us. The
kernels here (`topk_decode_bylen` of aiter's `module_top_k_per_row_sampled`, in an
aiter that has them) sample one key in 128 of every row and deal the blocks to the rows
by their keys. They take one end a request, and write the ids' cache slots as well
where the caller has a use for them (`DecodeSlots`), so a layer's launch before the
top-k and the one behind it go away: two launches instead of five.
"""

import dataclasses
import functools
import logging
import sys

import torch

TOPK, ROWS_MAX, WIDTH_MIN, WIDTH_MAX = 2048, 128, 131072, 1 << 20


@dataclasses.dataclass
class DecodeSlots:
    """What `triton_gather_kv_indices_sparse` is given for a decode step, int32:
    the requests' cache slots end to end and where each begins, a row's request
    (`-1`: padding) and place in `out`. `written` counts the rows whose slots a
    top-k has put there; the launch is still due unless that is all of them."""

    slots: torch.Tensor
    first: torch.Tensor
    request: torch.Tensor
    place: torch.Tensor
    out: torch.Tensor
    written: int = 0

    def tensors(self) -> tuple[torch.Tensor, ...]:
        """The five, in the order `index_stream.decode_topk_fp4` takes them."""
        return self.slots, self.first, self.request, self.place, self.out

    def refusal(self, rows: int) -> str | None:
        """Why a kernel cannot write the slots of the step's first `rows` rows."""
        for name in ("slots", "first", "request", "place", "out"):
            t = getattr(self, name)
            if t.dtype != torch.int32 or t.dim() != 1 or not t.is_contiguous():
                return f"{name} is no dense int32 vector: {t.dtype}, {tuple(t.shape)}"
        if self.request.shape[0] < rows or self.place.shape[0] < rows + 1:
            return f"{rows} rows, {self.request.shape[0]} requests of theirs"
        if self.out.shape[0] < rows * TOPK:
            return f"room for {self.out.shape[0]} slots, {rows} rows of {TOPK}"
        return None


def topk_refusal(scores, group, ends, out, topk) -> str | None:
    """Why a band keeps today's launches, None where the kernels serve it."""
    rows, width = scores.shape
    if topk != TOPK:
        return f"a top-{topk}, not {TOPK}"
    if scores.dtype != torch.float32 or scores.stride(1) != 1:
        return f"scores {scores.dtype}, strides {tuple(scores.stride())}"
    if not 0 < rows <= ROWS_MAX or not WIDTH_MIN <= scores.stride(0) <= WIDTH_MAX:
        return f"{rows} rows, {scores.stride(0)} columns apart"
    if width != scores.stride(0):
        return f"rows of {width} in a plane of {scores.stride(0)}"
    if rows % group or ends.shape[0] * group < rows:
        return f"{rows} rows, {ends.shape[0]} ends for {group} each"
    for name, t in (("ends", ends), ("out", out)):
        if t.dtype != torch.int32 or not t.is_contiguous():
            return f"{name} is no dense int32: {t.dtype}, strides {tuple(t.stride())}"
    if out.shape[-1] != topk:
        return f"ids {out.shape[-1]} wide"
    return None


@functools.cache
def _module():
    """aiter's compiled module, if it has the kernels."""
    from aiter.ops.topk import topk_sampled_supports

    topk_sampled_supports(1, WIDTH_MAX, TOPK)  # loads it
    for name in ("aiter.jit.", ""):
        module = sys.modules.get(name + "module_top_k_per_row_sampled")
        if hasattr(module, "topk_decode_bylen"):
            return module
    return None


@functools.cache
def say_refused(why: str) -> None:
    logging.getLogger("atom").warning("ATOM_INDEX_TOPK_BYLEN: not here: %s", why)


_WORK: dict = {}


def _workspace(module, device, stream):
    """Scratch of the largest band, held for the server's life, one a stream."""
    key = (device, stream)
    if key not in _WORK:
        if torch.cuda.is_current_stream_capturing():
            return None  # a capture's memory is the graph's
        size = module.topk_decode_bylen_bytes(ROWS_MAX)
        _WORK[key] = torch.empty(size, dtype=torch.uint8, device=device)
    return _WORK[key]


def install(device) -> None:
    """Before warm-up, on the stream the steps run on: the kernels are there and the
    scratch is held, so that no capture finds either missing and keeps today's five
    launches for the life of its graph. A server that was told to use them and has an
    aiter without them does not start: every rank waits for the slowest."""
    module = _module()
    if module is None:
        raise RuntimeError(
            "ATOM_INDEX_TOPK_BYLEN=1, but aiter's module_top_k_per_row_sampled has no "
            "topk_decode_bylen; run an aiter that has it, or unset the switch"
        )
    _workspace(module, device, torch.cuda.current_stream(device).cuda_stream)


def topk_decode(scores, group, ends, out, topk, slots=None, first=0) -> bool:
    """`[rows, topk]` ids of `scores`' best into `out`, and with `slots` their cache
    slots: `scores` are the step's rows from `first` on, `group` a request, whose
    ends are one column after another, the last at the request's own (`ends`).
    False, nothing done, where the kernels do not serve, and why is said once."""
    why = topk_refusal(scores, group, ends, out, topk)
    module = _module() if why is None else None
    if why is None and module is None:
        why = "this aiter has no topk_decode_bylen"
    rows, stream = scores.shape[0], torch.cuda.current_stream().cuda_stream
    work = _workspace(module, scores.device, stream) if why is None else None
    if why is None and work is None:
        why = "first called while a graph is captured"
    if why is not None:
        say_refused(why)
        return False
    maps = ()
    if slots is not None:
        no_slots = slots.refusal(first + rows)
        if no_slots is None:
            maps = (slots.slots, slots.first, slots.request[first:])
            maps += (slots.place[first:], slots.out)
        else:
            say_refused("the ids' slots keep their launch: " + no_slots)
    served = module.topk_decode_bylen(
        scores.data_ptr(),
        rows,
        scores.stride(0),
        ends.data_ptr(),
        group,
        topk,
        out.data_ptr(),
        work.data_ptr(),
        work.numel(),
        stream,
        *(t.data_ptr() for t in maps),
    )
    if not served:
        say_refused(f"the module took no band of {rows} rows of {scores.stride(0)}")
        return False
    if maps:
        slots.written += rows
    return True
