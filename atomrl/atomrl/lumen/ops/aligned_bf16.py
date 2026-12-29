# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""BF16 kernels whose output rows do not depend on how many rows a call has.

Rollout and the trainer run these same kernels, so a token's activations are
bit-identical whether it is one of 16 decode rows or one of 4096 packed rows.

``rowinv_mm``: ``x @ w.T`` without split-K. Each tile chains its MFMA
accumulator over K in order (``acc = tl.dot(a, b, acc)``) with 16x16 MFMAs, so
an output element is the same sequence of MFMAs for every tile shape: the tile
config is free to follow M (small tiles for decode, large ones for training).

``qk_rmsnorm``: per-head RMSNorm of q and k in one launch, read in place from
the fused qkv projection (no ``.contiguous()`` copies).
"""

from __future__ import annotations

import csv
import functools
import os
from pathlib import Path

import torch
import triton
import triton.language as tl


# Both switches are read from the environment once per process. Rollout and trainer must
# agree on them for the whole run, so a later change to ``os.environ`` (a monitor, a
# profiler, a stale shell) must not flip a kernel choice halfway. A test that sets the
# variable calls :func:`reset_env_cache` afterwards.
@functools.cache
def enabled() -> bool:
    return os.environ.get("ATOMRL_ALIGN_GEMM", "") == "rowinv"


@functools.cache
def qk_norm_enabled() -> bool:
    return os.environ.get("ATOMRL_ALIGN_QK_NORM", "0") == "1"


def reset_env_cache() -> None:
    """Forget the switches read so far; the next call reads the environment again."""
    enabled.cache_clear()
    qk_norm_enabled.cache_clear()


@triton.jit(do_not_specialize=["M"])
def _rowinv_mm_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    group = GROUP_M * num_pid_n
    first_m = (pid // group) * GROUP_M
    gsize = tl.minimum(num_pid_m - first_m, GROUP_M)
    pid_m = first_m + (pid % group) % gsize
    pid_n = (pid % group) // gsize
    # Rows and columns past M and N wrap onto real ones, so the K loop needs no
    # load masks; only the store is masked. A masked load would feed zeros to the
    # same MFMAs (the tile's MFMA count is fixed), and a row's result never
    # depends on the other rows of the tile.
    offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        # The accumulator must feed the MFMA chain; `acc += tl.dot(a, b)` would
        # round each tile's partial sum separately and depend on BLOCK_K.
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    c_ptrs = c_ptr + rm[:, None] * stride_cm + rn[None, :] * stride_cn
    tl.store(
        c_ptrs,
        acc.to(c_ptr.dtype.element_ty),
        mask=(rm[:, None] < M) & (rn[None, :] < N),
    )


_TABLE_PATH = Path(__file__).parent / "configs" / "rowinv_mm_tiles_gfx950.csv"
_INF = 1 << 62
_MIN_BLOCK_K = 16


@functools.cache
def _load_table(path: str):
    """``{(n, k): ((max_m, (block_m, block_n, block_k, warps, stages)), ...)}``.

    Rows keep file order, which is the order ``_config`` scans. ``(0, 0)`` holds
    the default segments for shapes that have no rows of their own.
    """
    table: dict[tuple[int, int], list] = {}
    with open(path, newline="") as f:
        rows = csv.DictReader(line for line in f if not line.startswith("#"))
        for row in rows:
            max_m = _INF if row["max_m"] == "inf" else int(row["max_m"])
            cfg = tuple(
                int(row[c])
                for c in ("block_m", "block_n", "block_k", "num_warps", "num_stages")
            )
            table.setdefault((int(row["n"]), int(row["k"])), []).append((max_m, cfg))
    if (0, 0) not in table:
        raise ValueError(f"{path}: no default (n=0, k=0) rows")
    return {key: tuple(segs) for key, segs in table.items()}


def _config(m: int, n: int, k: int):
    table = _load_table(os.environ.get("ATOMRL_ROWINV_TABLE") or str(_TABLE_PATH))
    for limit, cfg in table.get((n, k), table[(0, 0)]):
        if m <= limit:
            break
    bm, bn, bk, warps, stages = cfg
    while k % bk:
        bk //= 2
    # tl.dot needs a K tile of at least 16. Rows of the shipped table are powers
    # of two and ``supports`` needs K % 32 == 0, so they stop at 16 or more; a
    # custom ATOMRL_ROWINV_TABLE with another BLOCK_K could halve down to 1.
    if bk < _MIN_BLOCK_K:
        raise ValueError(
            f"rowinv_mm: no BLOCK_K >= {_MIN_BLOCK_K} divides K={k} "
            f"(table row {cfg}); fix the BLOCK_K of the ATOMRL_ROWINV_TABLE row"
        )
    return bm, bn, bk, warps, stages


def supports(x: torch.Tensor, weight: torch.Tensor, bias) -> bool:
    """Shapes and dtypes ``rowinv_mm`` takes. Depends only on (N, K, dtype)."""
    return (
        bias is None
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and weight.dim() == 2
        and weight.stride(1) == 1
        and weight.shape[1] % 32 == 0
    )


def rowinv_mm(
    x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor | None = None
) -> torch.Tensor:
    """``x @ weight.T`` for ``x`` ``(..., K)``, ``weight`` ``(N, K)``; rows independent of M.

    ``out``, if given, is a contiguous buffer of the result's shape and is returned.
    """
    n, k = weight.shape
    lead = x.shape[:-1]
    x_2d = x.reshape(-1, k)
    if x_2d.stride(1) != 1:
        x_2d = x_2d.contiguous()
    m = x_2d.shape[0]
    if out is None:
        out = torch.empty((*lead, n), dtype=x.dtype, device=x.device)
    y = out.view(m, n)
    if m == 0:
        return out
    bm, bn, bk, warps, stages = _config(m, n, k)
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    _rowinv_mm_kernel[grid](
        x_2d,
        weight,
        y,
        m,
        n,
        k,
        x_2d.stride(0),
        x_2d.stride(1),
        weight.stride(0),
        weight.stride(1),
        y.stride(0),
        y.stride(1),
        BLOCK_M=bm,
        BLOCK_N=bn,
        BLOCK_K=bk,
        GROUP_M=1 if m <= 64 else 8,
        num_warps=warps,
        num_stages=stages,
        matrix_instr_nonkdim=16,
        kpack=1,
    )
    return out


@triton.jit
def _qk_rmsnorm_kernel(
    q_ptr,
    k_ptr,
    wq_ptr,
    wk_ptr,
    qo_ptr,
    ko_ptr,
    stride_q,
    stride_k,
    eps,
    NQ: tl.constexpr,
    NK: tl.constexpr,
    D: tl.constexpr,
):
    pid = tl.program_id(0)
    tok = pid // (NQ + NK)
    head = pid % (NQ + NK)
    offs = tl.arange(0, D)
    if head < NQ:
        x = tl.load(q_ptr + tok * stride_q + head * D + offs).to(tl.float32)
        w = tl.load(wq_ptr + offs).to(tl.float32)
        dst = qo_ptr + tok * (NQ * D) + head * D + offs
    else:
        x = tl.load(k_ptr + tok * stride_k + (head - NQ) * D + offs).to(tl.float32)
        w = tl.load(wk_ptr + offs).to(tl.float32)
        dst = ko_ptr + tok * (NK * D) + (head - NQ) * D + offs
    r = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / D + eps)
    y = (x * r).to(tl.bfloat16).to(tl.float32) * w
    tl.store(dst, y.to(qo_ptr.dtype.element_ty))


def qk_rmsnorm(q, k, weight_q, weight_k, eps: float, head_dim: int):
    """Per-head RMSNorm of ``q`` ``(T, NQ*D)`` and ``k`` ``(T, NK*D)``; rows may be strided.

    Returns contiguous ``(T, NQ*D)`` and ``(T, NK*D)``. HF Qwen3 order: the
    normalised value rounds to the input dtype before the weight multiplies it.
    """
    t = q.shape[0]
    nq = q.shape[1] // head_dim
    nk = k.shape[1] // head_dim
    q_out = torch.empty((t, nq * head_dim), dtype=q.dtype, device=q.device)
    k_out = torch.empty((t, nk * head_dim), dtype=k.dtype, device=k.device)
    if t == 0:
        return q_out, k_out
    if q.stride(1) != 1 or k.stride(1) != 1:
        raise ValueError(
            "qk_rmsnorm needs q and k with unit stride over the head dim, "
            f"got strides {tuple(q.stride())} and {tuple(k.stride())}"
        )
    _qk_rmsnorm_kernel[(t * (nq + nk),)](
        q,
        k,
        weight_q,
        weight_k,
        q_out,
        k_out,
        q.stride(0),
        k.stride(0),
        float(eps),
        NQ=nq,
        NK=nk,
        D=head_dim,
        num_warps=1,
    )
    return q_out, k_out
