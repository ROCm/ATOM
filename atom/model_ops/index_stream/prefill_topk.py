# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The K best keys of a prefill pass's rows with no logits plane
(``ATOM_INDEX_SCORE_TOPK_PREFILL=1``, ``prefill_topk.hip``).

Four launches: a threshold for every row from a sample of its keys, the scan of
all keys, which lists the few at or above it, the exact selection of K among those,
and the same from all keys of a row whose threshold failed, mostly none. The logits compared are ``score_prefill``'s bit for bit, and the ids those
of an exact top-K of them, in no order. The lists and thresholds live in storage
the caller lends, the plane the logits would have filled."""

import ctypes
import functools
from concurrent.futures import ThreadPoolExecutor

import torch

from atom.model_ops import stream_gemm

from . import _DIR, _FLAGS, BLOCK_ROWS, prefill_refusal, prefill_splits

# Rows, and rows times keys, from which the launches beat the separate scorer and
# top-k (MI355X; even at 1,024 rows of 131,072 keys).
MIN_ROWS, MIN_WORK = 512, 3 << 26
# Entries of the list two rows share.
LIST_ENTRIES = 16384
# The sample that gives a threshold holds 32 of a row's best keys, one key in
# topk / 32: with a smaller topk it would cost what the scan does.
MIN_TOPK, MAX_TOPK = 512, 2048
_FINAL_THREADS, _RETRY_GROUPS = 256, 256
# Rows from which a wave of the threshold launch takes four of them, not one.
_SMALL_ROWS = 4096


class _Rows(ctypes.Structure):
    """``struct Rows`` of ``prefill_topk.hip``."""

    _fields_ = [
        ("query", ctypes.c_void_p),
        ("keys", ctypes.c_void_p),
        ("weights", ctypes.c_void_p),
        ("scales", ctypes.c_void_p),
        ("starts", ctypes.c_void_p),
        ("ends", ctypes.c_void_p),
        ("num_rows", ctypes.c_uint32),
        ("num_keys", ctypes.c_uint32),
        ("query_stride", ctypes.c_uint32),
        ("weight_stride", ctypes.c_uint32),
    ]


@functools.cache
def _build(rows_per_wave, extra=()):
    return stream_gemm._compile(
        _DIR / "prefill_topk.hip",
        f"index_topk{rows_per_wave}",
        {"AR": rows_per_wave} | dict(extra),
        _FLAGS,
    )


@functools.cache
def _function(kernel, rows_per_wave, device, extra=()):
    return stream_gemm._load(_build(rows_per_wave, extra), kernel, device)


def install(device: torch.device) -> None:
    """Build and load every launch before traffic. No pass of a server's warm-up
    comes here (two prompts of 8,192 tokens are below ``MIN_WORK``), so hipcc would
    hold up the first long prompt for three seconds and the first pass of 512 to
    4,095 rows for two."""
    if not stream_gemm._gfx950_256():
        return
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(_build, (1, 4), ((), ())))
    for kernel in ("threshold", "scan", "final", "retry"):
        for rows_per_wave in (1, 4) if kernel == "threshold" else (4,):
            name = f"index_topk_{kernel}".encode()
            _function(name, rows_per_wave, device.index or 0, ())


def num_pairs(num_rows: int) -> int:
    """Lists of a launch: one for every two rows, blocks of 16 rows each its own."""
    return -(-num_rows // BLOCK_ROWS) * BLOCK_ROWS // 2


def workspace_elements(num_rows: int) -> int:
    """fp32 elements of storage ``topk_prefill`` works in."""
    pairs = num_pairs(num_rows)
    return pairs * LIST_ENTRIES * 2 + pairs + 1 + num_rows * 2


def merge_bands(bands, strides, elements: int):
    """The launches of a pass whose rows were cut into `bands` ``(first, end)``,
    each of rows of about ``stride`` keys: ``(first, end, longest stride, bands)``.

    The bands were cut to a plane of logits that is not written here, so bands
    that follow each other are launched together while their rows are alike (the
    keys of a block of rows are cut into one number of pieces) and their lists
    fit ``elements`` of workspace. Rows short of ``MIN_ROWS`` or ``MIN_WORK`` are
    in no launch: the caller keeps those bands."""
    limit = elements // workspace_elements(BLOCK_ROWS) * BLOCK_ROWS
    groups = []
    for band, ((first, end), stride) in enumerate(zip(bands, strides)):
        if groups:
            start, stop, longest, members = groups[-1]
            shortest = min(strides[member] for member in members)
            alike = min(shortest, stride) * 8 >= max(longest, stride) * 7
            if stop == first and alike and end - start <= limit:
                groups[-1] = (start, end, max(longest, stride), (*members, band))
                continue
        groups.append((first, end, stride, (band,)))
    return [
        (first, end, longest, members)
        for first, end, longest, members in groups
        if MIN_ROWS <= end - first <= limit and (end - first) * longest >= MIN_WORK
    ]


def topk_refusal(query, keys, scales, weights, starts, ends, workspace, topk):
    """Why ``topk_prefill`` does not take this call, None when it does. As for
    ``prefill_refusal``, no reason names a number that changes by pass."""
    why = prefill_refusal(query, keys, scales, weights, starts, ends, workspace, starts)
    if why is not None:
        return why
    if not MIN_TOPK <= topk <= MAX_TOPK:
        return f"the {topk} best keys"
    if workspace.data_ptr() % 16:
        return "a workspace off a 16-byte boundary"
    if workspace.numel() < workspace_elements(BLOCK_ROWS):
        return "a workspace too small for a block of rows"
    return None


def topk_prefill(
    query,
    keys,
    scales,
    weights,
    starts,
    ends,
    ids,
    workspace,
    *,
    longest=None,
    splits=None,
    **extra,
):
    """``ids`` [R, K] int32: the K keys of ``[starts[r], ends[r])`` with the largest
    logits, counted from ``starts[r]``, in no order, -1 past a row with fewer.
    ``longest``: about the keys of the longest row, ``keys`` holding others' too.
    ``workspace``: flat fp32 storage of ``workspace_elements(R)``. Returns the
    number of rows whose threshold failed, which were scored a second time: a
    tensor in ``workspace``."""
    num_rows, topk = ids.shape
    device = query.device
    pairs, index = num_pairs(num_rows), device.index or 0
    base, element = workspace.data_ptr(), workspace.element_size()
    lists = base
    counts = lists + pairs * LIST_ENTRIES * 2 * element
    thresholds = counts + (pairs + 1) * element
    failed = thresholds + num_rows * element
    pointers = [t.data_ptr() for t in (query, keys, weights, scales, starts, ends)]
    strides = (query.stride(0), weights.stride(0))
    rows = _Rows(*pointers, num_rows, keys.shape[0], *strides)
    pointer, number = ctypes.c_void_p, ctypes.c_uint32
    extra = tuple(sorted(extra.items()))
    launch = stream_gemm._launch

    per_wave = 4 if num_rows >= _SMALL_ROWS else 1
    function = _function(b"index_topk_threshold", per_wave, index, extra)
    values = [rows, pointer(thresholds), pointer(counts), number(topk)]
    launch(function, device, -(-num_rows // (4 * per_wave)), 256, values)

    splits = splits or prefill_splits(num_rows, longest or keys.shape[0])
    function = _function(b"index_topk_scan", 4, index, extra)
    values = [rows, pointer(thresholds), pointer(counts), pointer(lists)]
    values += [number(LIST_ENTRIES), number(splits)]
    launch(function, device, (splits, -(-num_rows // BLOCK_ROWS)), 256, values)

    function = _function(b"index_topk_final", 4, index, extra)
    values = [rows, pointer(thresholds), pointer(counts), pointer(lists)]
    selection = [pointer(ids.data_ptr()), pointer(failed)]
    values += [*selection, number(LIST_ENTRIES), number(topk), number(ids.stride(0))]
    launch(function, device, pairs, _FINAL_THREADS, values)

    function = _function(b"index_topk_retry", 4, index, extra)
    values = [rows, pointer(thresholds), pointer(counts), *selection]
    values += [number(topk), number(ids.stride(0))]
    launch(function, device, _RETRY_GROUPS, _FINAL_THREADS, values)
    return workspace[pairs * LIST_ENTRIES * 2 + pairs :][:1].view(torch.int32)
