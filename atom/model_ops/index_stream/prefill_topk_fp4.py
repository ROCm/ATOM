# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The K best keys of a prefill step's rows on an FP4 index, with no logits plane
(``ATOM_INDEX_SCORE_TOPK_PREFILL=1``, ``prefill_topk_fp4.hip``).

Five launches for all rows of a step, whatever the lengths of its requests: a small
one for what the others share, a threshold for every row from a sample of its keys,
the scan of all keys, which lists the few at or above it, the exact selection of K
among those, and the same from all keys of a row whose threshold failed, mostly none.
However many keys are equal, as in a prompt that repeats itself, none fails for that.
Keys are read from their pages: nothing is gathered. The logits compared lie within
2e-6 of a row's largest from those of AITER's ``mqa_logits_mxfp4``; the ids are an
exact top-K of them, in no order. (Not so near where nearly all of a row's products
cancel: the rounding follows the terms, not their sum.) Everything the launches need
besides is in storage the caller lends."""

import ctypes
import functools
from itertools import accumulate

import torch

from atom.model_ops import stream_gemm

from . import _DIR, _FLAGS

HEADS, DIM, GROUP = 32, 128, 64  # a group: the keys the "mfma" layout permutes together
# Rows of a workgroup, all of one request: the last block of a request may be short.
BLOCK_ROWS = 8
# Rows of a step, and rows times the keys of its longest, from which the launches beat
# the separate scorer and top-k.
MIN_ROWS, MIN_WORK = 128, 3 << 25
# Entries of the list two rows share.
LIST_ENTRIES = 12288
# The sample that gives a threshold holds 48 of a row's best keys, one key in
# topk / 48: with a smaller topk it would cost what the scan does.
MIN_TOPK, MAX_TOPK = 512, 2048
MAX_REQUESTS = 64  # a lane each
MAX_GROUPS = (1 << 20) - 1  # of a layer's index: a descriptor has 32 bits for its bytes
_PAIRS = BLOCK_ROWS // 2  # lists of a block
_VECTORS = 4  # of 128 six-bit values and four scales, a row's linear term
# The sample that gives a request's rows their thresholds: a key in topk / 48, in groups
# of 64 with their scales, cut into tasks so that every place of a wave gets about three.
# Rows of a request are alike and share its luck, so a list must hold what a bad sample
# lets through for all of them: a mean of 7,300 entries, with a spread of 680.
_SAMPLED_BEST, _SAMPLE_GROUPS = 48, 256
_SAMPLE_TASKS, _TASK_GROUPS = 3, (6, 32)
_WORKERS, _RETRY_GROUPS = 2048, 256
_KERNELS = ("prepare", "threshold", "scan", "final", "retry")


class _Pass(ctypes.Structure):
    """``struct Pass`` of ``prefill_topk_fp4.hip``."""

    _fields_ = [
        (name, ctypes.c_void_p)
        for name in (
            *("q", "q_scale", "weights", "kv_cache", "kv_scale"),
            *("tables", "starts", "ends", "vectors", "vector_scales"),
            *("sample", "sample_scales", "thresholds", "lists"),
            *("failed", "rows_of", "counts", "done", "queue", "ids"),
        )
    ] + [
        (name, ctypes.c_uint32)
        for name in (
            *("num_rows", "num_requests", "table_stride", "shift", "num_groups"),
            *("num_blocks", "num_counters", "topk", "id_stride", "part"),
        )
    ]


@functools.cache
def _build(extra=()):
    path = _DIR / "prefill_topk_fp4.hip"
    defines = {"CAP": LIST_ENTRIES, "EXPECT": _SAMPLED_BEST}
    defines |= {"SAMPLES": _SAMPLE_GROUPS * GROUP} | dict(extra)
    return stream_gemm._compile(path, "index_topk4", defines, _FLAGS)


@functools.cache
def _function(kernel, device, extra=()):
    return stream_gemm._load(_build(extra), f"index_topk4_{kernel}".encode(), device)


def install(device: torch.device) -> None:
    """Build and load every launch before traffic; nothing on a GPU they do not serve."""
    if stream_gemm._gfx950_256():
        for kernel in _KERNELS:
            _function(kernel, device.index or 0, ())


def config_refusal(heads: int, dim: int, topk: int, block_rows: int) -> str | None:
    """Why no step of this server is taken, None if steps are. Asked once, before the
    KV pool exists: the plane of logits is made smaller where they are taken."""
    if (heads, dim) != (HEADS, DIM):
        return f"{heads} heads of {dim}"
    if not MIN_TOPK <= topk <= MAX_TOPK:
        return f"the {topk} best keys"
    if block_rows not in (GROUP, 2 * GROUP):
        return f"blocks of {block_rows} tokens"
    if not stream_gemm._gfx950_256():
        return "not a gfx950 with 256 CUs"
    return None


def _workspace(rows: int, blocks: int, requests: int) -> dict[str, int]:
    """fp32 elements of what the launches keep in the workspace, in its order."""
    sample = requests * _SAMPLE_GROUPS * GROUP
    return {
        "lists": blocks * _PAIRS * LIST_ENTRIES * 2,
        "sample": sample * DIM // 8,
        "sample_scales": sample,
        "vectors": rows * _VECTORS * DIM * 6 // 32,
        "vector_scales": rows * _VECTORS,
        "thresholds": 2 * rows,
        "failed": rows,
        **_counters(blocks),
    }


def _counters(blocks: int) -> dict[str, int]:
    """What the first launch clears: the blocks' first rows, a count a list and one of
    the rows scored twice, a count of ended tasks a block, the task counters."""
    counts = blocks * _PAIRS + 1
    return {"rows_of": blocks, "counts": counts, "done": blocks, "queue": 9 * 32}


def workspace_elements(num_rows: int, num_requests: int) -> int:
    """fp32 elements of storage enough for ``num_rows`` rows however they are divided
    among ``num_requests`` requests. Grows with both."""
    blocks = (num_rows + (BLOCK_ROWS - 1) * num_requests) // BLOCK_ROWS
    return sum(_workspace(num_rows, blocks, num_requests).values())


def _sample_tasks(topk: int, request_rows, request_keys) -> tuple[int, int, int]:
    """Workgroups of the threshold launch, the groups of the sample each scores, and the
    groups of all requests' samples, which the first launch copies."""
    blocks = [-(-count // BLOCK_ROWS) for count in request_rows]
    groups = []
    for keys in request_keys:
        stretch = max(topk // _SAMPLED_BEST, keys // (_SAMPLE_GROUPS * GROUP) + 1)
        groups.append(-(-(keys // stretch) // GROUP))
    work = sum(b * g for b, g in zip(blocks, groups))
    least, most = _TASK_GROUPS
    part = min(max(work // (_WORKERS * _SAMPLE_TASKS), least), most)
    tasks = sum(b * max(-(-g // part), 1) for b, g in zip(blocks, groups))
    return tasks, part, sum(groups)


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
    query_start_loc,
    row_ends,
    ids,
    workspace,
    *,
    block_rows,
    request_rows,
    request_keys,
) -> str | None:
    """Why ``topk_prefill_fp4`` does not take this call, None when it does. No reason
    names a number that changes by step: the caller logs each once."""
    why = config_refusal(q.shape[1], q.shape[2] * 2, ids.shape[1], block_rows)
    if why is not None:
        return why
    if not q.is_cuda:
        return "rows off the GPU"
    rows, requests, groups = q.shape[0], len(request_rows), kv_cache.shape[0]
    if not 1 <= requests <= MAX_REQUESTS:
        return f"no requests, or more than {MAX_REQUESTS}"
    u8, i32 = torch.uint8, torch.int32
    why = _shape_misfit(
        (
            ("queries", q, u8, (rows, HEADS, DIM // 2)),
            ("query scales", q_scale, u8, (rows, 2, 32, 2)),
            ("keys", kv_cache, u8, (groups, 4, GROUP, 16)),
            ("key scales", kv_scale, u8, (groups, 2, 32, 4)),
            ("weights", weights, torch.bfloat16, (rows, HEADS)),
            ("query starts", query_start_loc, i32, (requests + 1,)),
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
    if max(request_keys) > block_tables.shape[1] * block_rows:
        return "rows of more keys than their table names"
    if groups > MAX_GROUPS:
        return "4 GB of keys"
    if workspace.data_ptr() % 16 or kv_cache.data_ptr() % 16 or q.data_ptr() % 16:
        return "an operand off a 16-byte boundary"
    if workspace.numel() < workspace_elements(rows, requests):
        return "a workspace too small"
    return None


def topk_prefill_fp4(
    q,
    q_scale,
    kv_cache,
    kv_scale,
    weights,
    block_tables,
    query_start_loc,
    row_ends,
    ids,
    workspace,
    *,
    block_rows,
    request_rows,
    request_keys,
    **extra,
):
    """``ids`` [R, K] int32: the K of the first ``row_ends[r]`` keys of row r's request
    with the largest logits, counted from the request's first, in no order, -1 behind
    those of a row with fewer. The first eight arguments are those of AITER's
    ``mqa_logits_mxfp4``: ``q`` [R, 32, 64] and ``q_scale`` [R, 2, 32, 2], the key pages
    ``kv_cache`` [G, 4, 64, 16] and ``kv_scale`` [G, 2, 32, 4], ``weights`` [R, 32] BF16
    without the scale all of them share, ``block_tables`` [B, W] whose entries name
    ``block_rows`` keys each, ``query_start_loc`` [B + 1], the requests' first rows;
    ``row_ends`` [R] does not fall within a request.
    ``workspace``: flat fp32 storage of ``workspace_elements(R, B)``.

    What the host has to know is in ``request_rows``, the rows of each request, and
    ``request_keys``, the keys the last of these sees. Returns the number of rows
    that were scored a second time: a tensor in ``workspace``. ``extra``: compile-time
    overrides of the kernels, for their bench."""
    rows, topk = ids.shape
    requests = len(request_rows)
    blocks = sum(-(-count // BLOCK_ROWS) for count in request_rows)
    sizes = _workspace(rows, blocks, requests)
    first = dict(zip(sizes, accumulate(sizes.values(), initial=0)))
    at = {name: workspace.data_ptr() + 4 * start for name, start in first.items()}
    sample_tasks, part, samples = _sample_tasks(topk, request_rows, request_keys)
    step = _Pass(
        **at,
        q=q.data_ptr(),
        q_scale=q_scale.data_ptr(),
        weights=weights.data_ptr(),
        kv_cache=kv_cache.data_ptr(),
        kv_scale=kv_scale.data_ptr(),
        tables=block_tables.data_ptr(),
        starts=query_start_loc.data_ptr(),
        ends=row_ends.data_ptr(),
        ids=ids.data_ptr(),
        num_rows=rows,
        num_requests=requests,
        table_stride=block_tables.stride(0),
        shift=(block_rows // GROUP).bit_length() - 1,
        num_groups=kv_cache.shape[0],
        num_blocks=blocks,
        num_counters=sum(_counters(blocks).values()),
        topk=topk,
        id_stride=ids.stride(0),
        part=part,
    )
    device, extra = q.device, tuple(sorted(extra.items()))
    for kernel, groups, threads in (
        # 16 rows each, and the samples' groups between them: many requests of few rows
        # have more of these.
        ("prepare", max(-(-rows // 16), min(samples, _WORKERS)), 64),
        ("threshold", sample_tasks, 64),
        ("scan", _WORKERS, 64),
        ("final", blocks * _PAIRS, 256),
        ("retry", _RETRY_GROUPS, 256),
    ):
        function = _function(kernel, device.index or 0, extra)
        stream_gemm._launch(function, device, groups, threads, [step])
    twice = first["counts"] + blocks * _PAIRS
    return workspace[twice : twice + 1].view(torch.int32)
