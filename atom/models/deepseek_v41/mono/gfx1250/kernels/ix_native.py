# SPDX-License-Identifier: MIT
"""Exact wave32 projection and selection for rank-local FP4 decode on gfx1250.

Compile once per worker at warmup. The library is private to that process.
Only kernel launches are recorded into the caller's graph, on its stream.
"""

import ctypes as ct
import logging
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import torch

from atom.model_ops.deepseek_v41.candidate_table import CandidateBlocks


class _Blocks(ct.Structure):
    _fields_ = [
        (name, ct.c_void_p)
        for name in ("scores", "offsets", "visible", "block_offsets", "ids", "maxima")
    ]


class _Selection(ct.Structure):
    _fields_ = [
        (name, ct.c_void_p)
        for name in (
            "scores",
            "ends",
            "ids",
            "offsets",
            "batch",
            "pages",
            "out",
            "table",
            "lengths",
        )
    ] + [("pitch", ct.c_int)]


def _compile(name, flags=()):
    hipcc = shutil.which("hipcc")
    if hipcc is None:
        return None
    try:
        with tempfile.TemporaryDirectory(prefix="atom-index-") as folder:
            so = str(Path(folder) / f"{name}.so")
            subprocess.run(
                [
                    hipcc,
                    "-O3",
                    "-std=c++20",
                    "-fPIC",
                    "--shared",
                    "--offload-arch=gfx1250",
                    *flags,
                    str(Path(__file__).with_name(f"{name}.hip")),
                    "-o",
                    so,
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            lib = ct.CDLL(so)
    except (OSError, subprocess.CalledProcessError) as exc:
        logging.getLogger(__name__).warning(
            "Using AITER fallback after gfx1250 %s build failed (%s)",
            name,
            getattr(exc, "stderr", None) or exc,
        )
        return None
    return lib


def _cached(build):
    build = lru_cache(maxsize=1)(build)

    def get():
        if not build.cache_info().currsize and torch.cuda.is_current_stream_capturing():
            return None
        return build()

    return get


@_cached
def load():
    lib = _compile("ix_select")
    if lib is None:
        return None
    lib.ix_blocks.argtypes = [ct.POINTER(_Blocks), ct.c_void_p, ct.c_int]
    lib.ix_select.argtypes = [ct.POINTER(_Selection), ct.c_void_p, ct.c_int]
    return lib


class _Pair(ct.Structure):
    _fields_ = [
        (name, ct.c_void_p)
        for name in (
            "x",
            "weight",
            "q",
            "positions",
            "cache",
            "out",
            "values",
            "scales",
            "partials",
        )
    ] + [("rows", ct.c_int)]


@_cached
def load_pair():
    from aiter.jit.core import AITER_ROOT_DIR

    include = Path(AITER_ROOT_DIR) / "csrc" / "include"
    if not (include / "opus" / "opus.hpp").is_file():
        return None
    lib = _compile("ix_pair", ["-I", str(include)])
    if lib is not None:
        lib.ix_pair.argtypes = [ct.POINTER(_Pair), ct.c_void_p, ct.c_int]
    return lib


@lru_cache(maxsize=32)
def same_reduction(rows):
    # The reference accumulation tree may change with tuning or AITER.
    # Only replace the exact 8-way split over contiguous 640-element slices.
    from aiter.tuned_gemm import get_GEMM_A16W16_config

    bf = str(torch.bfloat16)
    cfg = get_GEMM_A16W16_config(rows, 32, 5120, False, bf, bf)
    return cfg.get("kernelName") == (
        "flydsl_hgemm_abf16_wbf16_bf16_t16x32x128x6_ks8_w1x2x1_"
        "bias0_ktail0_gm0_ptdm_gfx1250"
    )


def project_pair(lib, hidden, weight, query, positions, cs):
    n = positions.numel()
    v = torch.empty((n, 1, 32, 64), device=query.device, dtype=torch.uint8)
    s = torch.empty((n, 1, 32, 4), device=query.device, dtype=torch.uint8)
    w = torch.empty((n, 32), device=query.device, dtype=torch.bfloat16)
    temp = torch.empty((n, 8, 32), device=query.device, dtype=torch.float32)
    desc = _Pair(
        *(t.data_ptr() for t in (hidden, weight, query, positions, cs, w, v, s, temp)),
        n,
    )
    _launch(lib.ix_pair, desc, n)
    return (v, s), w


def _launch(fn, desc, rows):
    err = fn(ct.byref(desc), torch.cuda.current_stream().cuda_stream, rows)
    if err:
        raise RuntimeError(f"{fn.__name__} returned HIP error {err}")


def select(lib, scores, ends, ids=None, *, offsets=None, step=None):
    """Select 512 columns and optionally build and lift the producer's PAGE table."""
    n = ends.numel()
    out = torch.empty((n, 512), device=scores.device, dtype=torch.int32)
    args = _Selection(
        scores.data_ptr(),
        ends.data_ptr(),
        ids.data_ptr() if ids is not None else None,
        offsets.data_ptr() if offsets is not None else None,
    )
    args.out = out.data_ptr()
    bound = None
    if step is not None:
        table = torch.empty_like(ids)
        lengths = torch.empty_like(ends)
        args.batch = step.batch_ids.data_ptr()
        args.pages = step.block_tables.data_ptr()
        args.pitch = step.block_tables.stride(0)
        args.table = table.data_ptr()
        args.lengths = lengths.data_ptr()
        bound = CandidateBlocks(ids, table, lengths, 8)
    _launch(lib.ix_select, args, n)
    return out, bound


def blocks(lib, scores, packed, maxima):
    n = packed.visible.numel()
    ids = torch.empty((n, 2048), device=scores.device, dtype=torch.int32)
    args = _Blocks(
        scores.data_ptr(),
        packed.offsets.data_ptr(),
        packed.visible.data_ptr(),
        packed.block_offsets.data_ptr(),
        ids.data_ptr(),
        maxima.data_ptr(),
    )
    _launch(lib.ix_blocks, args, n)
    return ids
