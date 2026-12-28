# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""FP8 index scoring on gfx950 by kernels that stream the keys once
(``ATOM_INDEX_FP8_STREAM=1``, ``ATOM_INDEX_FP8_STREAM_PREFILL=1``).

``decode.hip`` scores a decode step's paged rows: 1-8 rows a request over the
request's own block table, the contract of AITER's paged FP8 MQA logits with
per-request lengths. The 256 CUs share the keys by bytes, however uneven the
requests are, and the rows of a request share every key they read.

``prefill.hip`` scores a prefill band's packed rows against their gathered keys,
the packed call of AITER's ``fp8_mqa_logits``: the logits of the K3.1 kernel
snapshot's bit for bit, AITER's too for large bands, a last bit apart for small.

Kernels are built with hipcc on first use, which is the eager run ATOM makes
before every graph capture."""

import ctypes
import functools
from pathlib import Path

import torch

from atom.model_ops import stream_gemm

_DIR = Path(__file__).parent
_FLAGS = ("-fno-slp-vectorize", "-ffp-contract=off")
HEADS, DIM, GROUPS = 32, 128, 256
MAX_ROWS, MAX_REQUESTS = 8, 64
STEP_KEYS = 128
# split.h multiplies a request's steps by its runs in 24 bits.
MAX_LENGTH = ((1 << 24) // GROUPS - 1) * STEP_KEYS


@functools.cache
def _decode_function(rows, page_rows, row_bytes, requests, device, extra=()):
    defines = {"RQ": rows, "PB": page_rows, "PS": row_bytes, "BMAX": requests}
    defines |= dict(extra)
    path = stream_gemm._compile(
        _DIR / "decode.hip", f"index_decode{rows}x{page_rows}", defines, _FLAGS
    )
    return stream_gemm._load(path, b"index_decode", device)


def decode_refusal(query, pages, weights, out, lengths, tables) -> str | None:
    """Why ``score_decode`` does not take this call, None when it does.

    ``query`` [B, n, 32, 128] e4m3, ``pages`` [P, page rows, row bytes] uint8,
    ``weights`` [B n, 32] fp32, ``out`` [B n, width] fp32, ``lengths`` [B] int32,
    ``tables`` [B, blocks] int32."""
    if not query.is_cuda or not stream_gemm._gfx950_256():
        return "not a gfx950 with 256 CUs"
    return _decode_misfit(query, pages, weights, out, lengths, tables)


def _decode_misfit(query, pages, weights, out, lengths, tables) -> str | None:
    b, n = query.shape[:2]
    if tuple(query.shape[2:]) != (HEADS, DIM) or not 1 <= n <= MAX_ROWS:
        return f"{n} rows a request of {tuple(query.shape[2:])}"
    if not 1 <= b <= MAX_REQUESTS:
        return f"{b} requests"
    if query.dtype != torch.float8_e4m3fn or pages.dtype != torch.uint8:
        return f"{query.dtype} queries on {pages.dtype} pages"
    if weights.dtype != torch.float32 or out.dtype != torch.float32:
        return f"{weights.dtype} weights, {out.dtype} logits"
    if lengths.dtype != torch.int32 or tables.dtype != torch.int32:
        return f"{lengths.dtype} lengths, {tables.dtype} tables"
    if not all(t.is_contiguous() for t in (query, pages, weights, lengths, tables)) or (
        out.dim() != 2 or out.stride(1) != 1
    ):
        return "a strided operand"
    page_rows, row_bytes = pages.shape[1:]
    if page_rows % 64 or page_rows // 64 & (page_rows // 64 - 1) or row_bytes % 4:
        return f"pages of {page_rows} rows of {row_bytes} bytes"
    if row_bytes < DIM + 4 or pages.numel() > 0xFFFFFFF0 or pages.data_ptr() % 16:
        return f"{pages.numel()} bytes of pages of {row_bytes} bytes a row"
    if out.shape[0] != b * n or weights.shape != (b * n, HEADS):
        return "rows of another count"
    if lengths.shape != (b,) or tables.shape[0] != b or tables.shape[1] % 2:
        return f"tables {tuple(tables.shape)} of {tuple(lengths.shape)} lengths"
    if out.stride(0) > MAX_LENGTH:
        return f"rows of {out.stride(0)} logits"
    return None


def score_decode(query, pages, weights, out, lengths, tables, *, stamps=None, **extra):
    """``out[b n + r, j] = scale[j] sum_h relu(q[b, r, h] . key[b, j]) w[b n + r, h]``
    for ``j < lengths[b] - n + 1 + r``, nothing written past it. ``extra``:
    compile-time overrides of the kernel (NS, STORE, STAMP), for its bench."""
    b, n = query.shape[:2]
    page_rows, row_bytes = pages.shape[1:]
    device = query.device
    function = _decode_function(
        n,
        page_rows,
        row_bytes,
        -(-b // 16) * 16,
        device.index or 0,
        tuple(sorted(extra.items())),
    )
    tensors = (query, pages, weights, out, lengths, tables)
    values = [ctypes.c_void_p(t.data_ptr()) for t in tensors]
    values += [ctypes.c_void_p(0 if stamps is None else stamps.data_ptr())]
    numbers = (b, tables.shape[1], out.stride(0), pages.numel())
    values += [ctypes.c_uint32(v) for v in numbers]
    stream_gemm._launch(function, device, GROUPS, 512, values)
    return out


@functools.cache
def _prefill_function(device, extra=()):
    path = stream_gemm._compile(
        _DIR / "prefill.hip", "index_prefill", dict(extra), _FLAGS
    )
    return stream_gemm._load(path, b"index_prefill", device)


BLOCK_ROWS = 16  # a prefill workgroup's


def prefill_refusal(query, keys, scales, weights, starts, ends, out, offsets):
    """Why ``score_prefill`` does not take this call, None when it does. The
    caller logs each reason once, so none may name a number that changes by pass.

    ``query`` [R, 32, 128] e4m3 (any row stride), ``keys`` [S, 128] e4m3 with fp32
    ``scales``, ``weights`` [R, 32] fp32, int32 ``starts`` / ``ends``, flat fp32
    ``out`` and each row's int32 / int64 ``offsets`` in it."""
    if not query.is_cuda or not stream_gemm._gfx950_256():
        return "not a gfx950 with 256 CUs"
    return _prefill_misfit(query, keys, scales, weights, starts, ends, out, offsets)


def _prefill_misfit(query, keys, scales, weights, starts, ends, out, offsets):
    r, s = query.shape[0], keys.shape[0]
    if tuple(query.shape[1:]) != (HEADS, DIM):
        return f"rows of {tuple(query.shape[1:])}"
    if r < BLOCK_ROWS or s == 0:
        return f"fewer than {BLOCK_ROWS} rows, or no keys"
    fp8, fp32, int32 = torch.float8_e4m3fn, torch.float32, torch.int32
    if query.dtype != fp8 or keys.dtype != fp8 or weights.dtype != fp32:
        return f"{query.dtype} queries, {keys.dtype} keys, {weights.dtype} weights"
    if scales.dtype != fp32 or out.dtype != fp32:
        return f"{scales.dtype} scales, {out.dtype} logits"
    if starts.dtype != int32 or ends.dtype != int32:
        return f"{starts.dtype} starts, {ends.dtype} ends"
    if offsets.dtype not in (torch.int32, torch.int64):
        return f"{offsets.dtype} offsets"
    if query.stride()[1:] != (DIM, 1) or keys.stride() != (DIM, 1):
        return "strided queries or keys"
    if weights.stride(1) != 1 or not all(
        t.is_contiguous() for t in (scales, starts, ends, out, offsets)
    ):
        return "a strided operand"
    if s * DIM >= 1 << 31 or out.numel() >= 1 << 29 or keys.data_ptr() % 16:
        return "2 GB of keys or logits, or keys off a 16-byte boundary"
    return None


def prefill_splits(rows: int, keys: int) -> int:
    """Cuts of the keys: a multiple of the 8 XCDs once every cut is worth its
    start-up, enough for some 2,048 workgroups, four rounds of the two a CU."""
    blocks = -(-rows // BLOCK_ROWS)
    splits = max(1, -(-8 * GROUPS // blocks))
    if keys >= 8 * 2048:
        splits = -(-splits // 8) * 8
    return max(1, min(splits, keys // 1024))


def score_prefill(
    query,
    keys,
    scales,
    weights,
    starts,
    ends,
    out,
    offsets,
    *,
    splits=None,
    **extra,
):
    """``out[offsets[r] + j - starts[r]] = scales[j] sum_h relu(q[r, h] . key[j]) w[r, h]``
    for ``starts[r] <= j < ends[r]``. ``extra``: compile-time overrides, for its bench.
    """
    r, s = query.shape[0], keys.shape[0]
    device = query.device
    splits = splits or prefill_splits(r, s)
    function = _prefill_function(device.index or 0, tuple(sorted(extra.items())))
    tensors = (query, keys, weights, out, scales, starts, ends, offsets)
    values = [ctypes.c_void_p(t.data_ptr()) for t in tensors]
    numbers = (offsets.dtype == torch.int64, r, s, splits)
    numbers += (query.stride(0), weights.stride(0), out.numel())
    values += [ctypes.c_uint32(v) for v in numbers]
    groups = (splits, -(-r // BLOCK_ROWS))
    stream_gemm._launch(function, device, groups, 256, values)
    return out
