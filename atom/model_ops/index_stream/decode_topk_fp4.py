# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The best keys of a decode step's rows on an FP4 index, with no logits plane
(``ATOM_INDEX_SCORE_TOPK_DECODE=1``, ``decode_topk_fp4.hip``).

Three launches for all rows of a step: a small one scores a sample of every request's
keys, for the thresholds, and cuts the scan into runs; the scan scores all keys and
lists the few that reach their row's threshold; the last one selects exactly K of a
row's list and can look up their cache slots. Keys are read from their pages. The ids
are an exact top-K, in no order, of logits within 2e-6 of a row's largest from those of
AITER's ``mqa_logits_mxfp4``. (Not so near where nearly all of a row's products cancel:
the rounding follows the terms, not their sum.) Where a text repeats itself, thousands of
keys have one logit: a row lists a share of those at its threshold
(``decode_threshold.h``). A row whose lists hold too few keys or too many all the same is
scored again by one CU, 0.5 to 2 ms: exact, but slow. Fewer than one in 10^5 are, but one
in 15 of a request that is the same key throughout.

Nothing of a step is read on the host: how long the requests are is in ``row_ends``,
where their keys lie in ``block_tables``. So a recorded step follows its requests."""

import ctypes
import functools
from itertools import accumulate

import torch

from atom.model_ops import stream_gemm

from . import _DIR, _FLAGS

HEADS, DIM, GROUP = 32, 128, 64  # a group: the keys the "mfma" layout permutes together
TOPK = 2048
MAX_GROUP_ROWS = 8  # rows of a request, all in a wave's registers
MAX_ROWS, MAX_REQUESTS = 128, 64
MAX_KEYS = 1 << 20  # of a request: the sample covers no more
MAX_GROUPS = (1 << 20) - 1  # of a layer's index: a descriptor has 32 bits for its bytes
# Entries of the list of a run and row. A request has so many runs that the keys its rows
# list, 5,800 as a rule and 12,288 at most but once in 10^8, fill a quarter of theirs.
LIST_ENTRIES = 3072
_RUNS = 256  # workgroups of the scan, one a CU
_SAMPLE_WAVES = 64  # that share a request's sample; 32 values each
_VECTORS = 4  # of 128 six-bit values and four scales, a row's linear term
_KERNELS = ("sample", "scan", "choose")


class _Step(ctypes.Structure):
    """``struct Step`` of ``decode_topk_fp4.hip``."""

    _fields_ = [
        (name, ctypes.c_void_p)
        for name in (
            *("q", "q_scale", "weights", "kv_cache", "kv_scale", "tables", "ends"),
            *("vectors", "vector_scales", "sample", "thresholds", "runs", "shares"),
            *("lists", "counts", "ids"),
            *("slots", "slots_first", "row_request", "row_place", "slots_out"),
        )
    ] + [
        (name, ctypes.c_uint32)
        for name in (
            *("num_requests", "table_stride", "shift", "num_groups"),
            *("topk", "id_stride"),
        )
    ]


@functools.cache
def _build(group, extra=()):
    path = _DIR / "decode_topk_fp4.hip"
    defines = {"NR": group, "PARTS": _SAMPLE_WAVES, "DIRECT": LIST_ENTRIES}
    return stream_gemm._compile(
        path, f"index_decode4x{group}", defines | dict(extra), _FLAGS
    )


@functools.cache
def _function(kernel, group, device, extra=()):
    symbol = f"index_decode4_{kernel}".encode()
    return stream_gemm._load(_build(group, extra), symbol, device)


def install(device: torch.device, group: int) -> None:
    """Build and load the launches for requests of ``group`` rows before a step is
    recorded; nothing on a GPU they do not serve."""
    if stream_gemm._gfx950_256():
        for kernel in _KERNELS:
            _function(kernel, group, device.index or 0, ())


def _workspace(rows: int) -> dict[str, int]:
    """fp32 elements of what the launches keep in the workspace, in its order."""
    return {
        "lists": _RUNS * MAX_GROUP_ROWS * LIST_ENTRIES * 2,
        "sample": rows * _SAMPLE_WAVES * 32,
        "vectors": rows * _VECTORS * DIM * 6 // 32,
        "vector_scales": rows * _VECTORS,
        "runs": _RUNS * 8,
        "shares": MAX_REQUESTS * 4,
        "counts": _RUNS * MAX_GROUP_ROWS,
        "thresholds": rows * 2,
    }


def workspace_elements(num_rows: int) -> int:
    """fp32 elements of storage enough for steps of up to ``num_rows`` rows."""
    return sum(_workspace(num_rows).values())


def config_refusal(
    heads: int, dim: int, topk: int, block_rows: int, group: int
) -> str | None:
    """Why no decode step of this server is taken, None if steps are. ``group``: the
    rows of a request."""
    if (heads, dim) != (HEADS, DIM):
        return f"{heads} heads of {dim}"
    if topk != TOPK:
        return f"the {topk} best keys"
    if block_rows not in (GROUP, 2 * GROUP):
        return f"blocks of {block_rows} tokens"
    if not 1 <= group <= MAX_GROUP_ROWS:
        return f"{group} rows a request"
    if not stream_gemm._gfx950_256():
        return "not a gfx950 with 256 CUs"
    return None


def _shape_misfit(tensors) -> str | None:
    for name, tensor, dtype, shape in tensors:
        if tensor.dtype != dtype:
            return f"{name} in {tensor.dtype}"
        if tensor.dim() != len(shape) or any(
            want is not None and size != want for size, want in zip(tensor.shape, shape)
        ):
            return f"{name} of another shape"
        if not tensor.is_contiguous():
            return f"strided {name}"
    return None


def topk_refusal(
    q,
    q_scale,
    kv_cache,
    kv_scale,
    weights,
    block_tables,
    row_ends,
    ids,
    workspace,
    *,
    group,
    block_rows,
    slots=None,
) -> str | None:
    """Why ``topk_decode_fp4`` does not take this call, None when it does."""
    why = config_refusal(q.shape[1], q.shape[2] * 2, ids.shape[1], block_rows, group)
    if why is not None:
        return why
    if not q.is_cuda:
        return "rows off the GPU"
    rows, groups = q.shape[0], kv_cache.shape[0]
    requests = rows // group
    if rows % group or not 1 <= requests <= MAX_REQUESTS or rows > MAX_ROWS:
        return f"{rows} rows, {group} a request"
    u8, i32 = torch.uint8, torch.int32
    why = _shape_misfit(
        (
            ("queries", q, u8, (rows, HEADS, DIM // 2)),
            ("query scales", q_scale, u8, (rows, 2, 32, 2)),
            ("keys", kv_cache, u8, (groups, 4, GROUP, 16)),
            ("key scales", kv_scale, u8, (groups, 2, 32, 4)),
            ("weights", weights, torch.bfloat16, (rows, HEADS)),
            ("row ends", row_ends, i32, (rows,)),
            ("ids", ids, i32, (rows, None)),
            ("the workspace", workspace, torch.float32, (None,)),
        )
    )
    if why is not None:
        return why
    if block_tables.dtype != i32 or block_tables.dim() != 2:
        return "block tables of another kind"
    if block_tables.shape[0] < requests or block_tables.stride(1) != 1:
        return "block tables of another shape"
    if block_tables.shape[1] * block_rows > MAX_KEYS:
        return f"tables of {block_tables.shape[1]} blocks"
    if groups > MAX_GROUPS:
        return "4 GB of keys"
    if workspace.data_ptr() % 16 or kv_cache.data_ptr() % 16 or q.data_ptr() % 16:
        return "an operand off a 16-byte boundary"
    if workspace.numel() < workspace_elements(rows):
        return "a workspace too small"
    if slots is not None:
        for tensor in slots:
            if tensor.dtype != i32 or tensor.dim() != 1 or not tensor.is_contiguous():
                return "cache slots of another kind"
        _, _, request, place, _ = slots
        if request.shape[0] < rows or place.shape[0] < rows + 1:
            return "cache slots of fewer rows"
    return None


def topk_decode_fp4(
    q,
    q_scale,
    kv_cache,
    kv_scale,
    weights,
    block_tables,
    row_ends,
    ids,
    workspace,
    *,
    group,
    block_rows,
    slots=None,
    **extra,
):
    """``ids`` [R, K] int32: the K of the first ``row_ends[r]`` keys of row r's request
    with the largest logits, counted from the request's first, in no order, -1 behind
    those of a row with fewer. ``q`` [R, 32, 64] and ``q_scale`` [R, 2, 32, 2], the key
    pages ``kv_cache`` [G, 4, 64, 16] and ``kv_scale`` [G, 2, 32, 4], ``weights`` [R, 32]
    BF16 without the scale all of them share, ``block_tables`` [B, W], whose entries name
    ``block_rows`` keys each and are not followed behind a request's last block. The rows
    are ``group`` for each request and see a key more each; ``row_ends`` is read for the
    last of a request, 0 for one that has none.

    ``slots``: the int32 tensors ``slots, first, request, place, out`` of
    ``topk_bylen.DecodeSlots``, for the cache slots of the ids beside them.
    ``workspace``: flat fp32 storage of ``workspace_elements(R)``. The launches go to the
    current stream, a capture records them. ``extra``: compile-time overrides of the
    kernels, for their bench."""
    rows, topk = ids.shape
    sizes = _workspace(rows)
    first = dict(zip(sizes, accumulate(sizes.values(), initial=0)))
    at = {name: workspace.data_ptr() + 4 * start for name, start in first.items()}
    if slots is not None:
        names = ("slots", "slots_first", "row_request", "row_place", "slots_out")
        at |= {name: tensor.data_ptr() for name, tensor in zip(names, slots)}
    step = _Step(
        **at,
        q=q.data_ptr(),
        q_scale=q_scale.data_ptr(),
        weights=weights.data_ptr(),
        kv_cache=kv_cache.data_ptr(),
        kv_scale=kv_scale.data_ptr(),
        tables=block_tables.data_ptr(),
        ends=row_ends.data_ptr(),
        ids=ids.data_ptr(),
        num_requests=rows // group,
        table_stride=block_tables.stride(0),
        shift=(block_rows // GROUP).bit_length() - 1,
        num_groups=kv_cache.shape[0],
        topk=topk,
        id_stride=ids.stride(0),
    )
    device, extra = q.device, tuple(sorted(extra.items()))
    # The vectors of four rows a workgroup, the plan of the scan, the samples.
    small = -(-rows // 4) + 1 + rows // group * _SAMPLE_WAVES
    for kernel, groups, threads in (
        ("sample", small, 64),
        ("scan", _RUNS, 512),
        ("choose", rows, 1024),
    ):
        function = _function(kernel, group, device.index or 0, extra)
        stream_gemm._launch(function, device, groups, threads, [step])
    return ids
