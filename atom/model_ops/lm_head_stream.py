# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The LM head GEMM at decode rows as one TDM-streamed launch (gfx1250): ``x[M, K] @ w[N, K]^T``, bf16, M <= 8.

At decode the LM head is a pure weight stream (615 MB of a 200K vocabulary's shard at TP 4). ``tgemm.mm`` runs it
on opus_gemm (128 x 64 x 256 tiles over 391 blocks); here every CU streams its own run of 16-row groups through a
non-temporal TDM ring a wave (16 waves, one group each, 128 K a slot, 3 slots), with x staged once in LDS
(kernels/dspark_tail_gfx1250.hip, ``tail_l_launch``). 36.7 vs 42.9 us per call on gfx1250 (graph of 20, 1 GPU).

Numerics: bit-identical to ``tgemm.mm`` (opus_gemm): per 16-row group one f32 accumulator chained over K in 32-wide
chunks from 0 upwards (``v_wmma_f32_16x16x32_bf16``, the weight in the first operand slot as opus's swap_ab, no
split-K), one round-to-nearest-even cast. Checked op-level at M = 8 / 7 / 1 (normal, wide-range and large-row x,
every logit) and on graph replay.

Served (``mm``) at M <= 8 rows, bf16 x and w, no bias, w contiguous with whole 16-row groups, K a multiple of 128 up
to 6144, gfx1250, and a shape whose groups fit one a wave (the launcher checks it before launching). Anything else
returns None and the caller keeps ``tgemm.mm``. Used by ``ParallelLMHead`` for the target's and the DSpark draft's
LM head alike (the draft shares the target's head).

The wide head (kernels/lm_head_wide_gfx1250.hip, ``lm_head_wide_launch``) serves the replicated full-vocabulary head
of a DP decode rank (TP1) at up to 192 rows (a verify's 8 rows a request, the draft's 7): the same chained-K WMMA
arithmetic, blocks of 16-row groups of w a wave over 1-7 token tiles of 16 (8-12 tiles, the last one partial or not:
a group of 2, 3 or 5 waves shares a block and splits the tiles), x streamed through a CTA-shared TDM ring, one pass
over the weight at every row count.
Served on ``WIDE_SHAPES`` at ``WIDE_ROWS``, where it was checked bit-identical to ``tgemm.mm`` (the gluon a16w16
kernel there) and measured faster.

With ATOM_LM_HEAD_WIDE_SPLIT the replicated head also takes 193..384 rows, as two launches over the halves of the rows
(checked bit-identical to ``tgemm.mm`` at 15 row counts of that range, on graph replay too).
"""

import ctypes
import fcntl
import hashlib
import logging
import os
import subprocess
import tempfile

import torch

logger = logging.getLogger("atom")

_SRC = os.path.join(os.path.dirname(__file__), "kernels", "dspark_tail_gfx1250.hip")
_SRC_WIDE = os.path.join(
    os.path.dirname(__file__), "kernels", "lm_head_wide_gfx1250.hip"
)
MT = 8
KMAX = 6144
KB = 128
# The (N, K) weight shapes it was measured on: bit-identical to tgemm.mm and faster at every M = 1..8 (MI455X,
# graphs of 20 calls, interleaved rounds: -6.0 us at M 1 .. -1.7 us at M 8). Every other shape keeps tgemm.mm.
MEASURED_SHAPES = frozenset({(50016, 6144)})
# The wide head's (N, K) shapes and row range, as measured (MI455X, one run, graphs of 10 interleaved with tgemm.mm and
# with the gluon config of GEMM-A16W16-N=200064-K=6144.json): bit-identical to tgemm.mm at M = 1..192, faster than
# that config at M = 1..112 (-28 us at M 1, -53..-78 at 7-16, -89..-115 at 21-32, -69..-87 at 40-64, -154..-159 at
# 70-80, -102..-108 at 84-96, -80..-85 at 98-112); at M 113..192 the wave-group kernel (12-03, 30 rounds) is
# -50..-53 us against tgemm.mm at 119-128 (8 tiles), -312..-320 at 133-144 (9), -283..-285 at 152-160 (10) and
# -235..-238 at 168-192 (11-12): past 128 rows tgemm.mm's config takes two 128-row M tiles, ~600 us at every M.
#
# (25008, 6144) is the DEP8 vocab shard of the all2all DP-sharded head (`ParallelLMHead._vocab_shard_logits`, 8 x the
# padded rows, 64 at one request a rank): bit-identical to tgemm.mm (which has no tuned row for it on gfx1250) at
# M = 64..768, faster at 64-256 (12-09, MI455X, graphs of 10, 5 interleaved rounds: 36.2 / 46.7 / 79.6 vs 43.3 / 61.0
# / 100.7 us at M 64 / 128 / 192), slower at 320; served at those rows only (a TP8 head's shard has the same shape,
# unmeasured below 64 rows). The DEP4 shard (50016, 6144) stays on tgemm.mm (its tuned opus config: 44.0 vs 54.2 us
# at M 64).
WIDE_SHAPES = {(200064, 6144): (1, 192), (25008, 6144): (64, 192)}
# The DEP8 shard's top row the wide head serves (ATOM_LM_HEAD_WIDE_SHARD_MAX_ROWS, 192 by default: all of the above;
# 0 sends that shard to tgemm.mm at every row count), for a table that holds tuned rows for the shard: with them
# tgemm.mm is no longer the default kernel the range above was checked bit-identical to and measured against, and the
# row counts where it is faster are a measurement's (b1204/opd3).
DEP8_SHARD = (25008, 6144)
WIDE_ROWS = (1, 192)  # the kernel's (lm_head_wide_launch's MMAX)
# The replicated head above WIDE_ROWS: two launches of the wide kernel over the halves of the rows
# (ATOM_LM_HEAD_WIDE_SPLIT). Rows are independent in it, so the bytes are those of one launch.
SPLIT_SHAPE = (200064, 6144)
# A/B switch (read at call time; a module attribute, not an env flag): False keeps tgemm.mm.
_STREAM = True
# Calls served, counted per call (a graph recording counts its captures).
LMH_STATS = {"lmh_stream": 0, "lmh_wide": 0, "lmh_wide_split": 0}
_lib = None
_lib_failed = False
_lib_wide = None
_lib_wide_failed = False
_ncta: dict = {}


def _opus_include() -> "str | None":
    import aiter

    inc = os.path.join(
        os.path.dirname(os.path.dirname(aiter.__file__)), "csrc", "include"
    )
    return inc if os.path.isfile(os.path.join(inc, "opus", "opus.hpp")) else None


def _build(src_path: str, cache_name: str, prefix: str, entry: str):
    """Build (once per source + include, under a file lock: every TP rank imports this) and load a launcher."""
    inc = _opus_include()
    if inc is None:
        raise RuntimeError("aiter's opus.hpp not found")
    with open(src_path, "rb") as f:
        src = f.read()
    key = hashlib.sha1(src + inc.encode()).hexdigest()[:16]
    cache = os.path.join(os.path.expanduser("~"), ".cache", "atom", cache_name)
    os.makedirs(cache, exist_ok=True)
    so = os.path.join(cache, f"{prefix}_{key}.so")
    with open(os.path.join(cache, ".lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if not os.path.exists(so):
            hipcc = os.path.join(
                os.environ.get("ROCM_PATH", "/opt/rocm"), "bin", "hipcc"
            )
            fd, tmp = tempfile.mkstemp(suffix=".so", dir=cache)
            os.close(fd)
            cmd = [
                hipcc,
                "-O3",
                "--offload-arch=gfx1250",
                "-std=c++17",
                "-fPIC",
                "-shared",
                f"-I{inc}",
                src_path,
                "-o",
                tmp,
            ]
            r = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if r.returncode:
                os.unlink(tmp)
                raise RuntimeError(f"hipcc failed: {r.stderr[-2000:]}")
            os.replace(tmp, so)
    lib = ctypes.CDLL(so)
    P, I, L = ctypes.c_void_p, ctypes.c_int, ctypes.c_long
    fn = getattr(lib, entry)
    fn.restype = I
    fn.argtypes = [P, I, L, P, I, I, P, L, I, P]
    return lib


def _load():
    """The narrow head's launcher, built and loaded once (None when unavailable)."""
    global _lib, _lib_failed
    if _lib is not None or _lib_failed:
        return _lib
    try:
        _lib = _build(_SRC, "dspark_tail", "tail", "tail_l_launch")
    except Exception as e:  # noqa: BLE001
        _lib_failed = True
        logger.warning(
            f"LM head stream: launcher unavailable ({e}); the LM head keeps tgemm.mm"
        )
    return _lib


def _load_wide():
    """The wide head's launcher, built and loaded once (None when unavailable)."""
    global _lib_wide, _lib_wide_failed
    if _lib_wide is not None or _lib_wide_failed:
        return _lib_wide
    try:
        _lib_wide = _build(_SRC_WIDE, "lm_head_wide", "wide", "lm_head_wide_launch")
    except Exception as e:  # noqa: BLE001
        _lib_wide_failed = True
        logger.warning(
            f"LM head wide: launcher unavailable ({e}); the LM head keeps tgemm.mm"
        )
    return _lib_wide


def _common(x: torch.Tensor, w: torch.Tensor, bias) -> bool:
    return (
        bias is None
        and x.dim() == 2
        and x.dtype == w.dtype == torch.bfloat16
        and x.stride(-1) == 1
        and x.stride(0) % 8 == 0
        and x.data_ptr() % 16 == 0
        and w.dim() == 2
        and w.is_contiguous()
        and w.shape[1] == x.shape[1]
        and x.shape[1] <= KMAX
        and x.shape[1] % KB == 0
        and w.shape[0] % 16 == 0
        and x.device.type == "cuda"
        and x.device == w.device
    )


def _wide(x: torch.Tensor, w: torch.Tensor, bias) -> bool:
    shape = tuple(w.shape)
    rows = WIDE_SHAPES.get(shape)
    if rows is None or x.dim() != 2:
        return False
    top = min(rows[1], WIDE_ROWS[1])
    if shape == DEP8_SHARD:
        from atom.utils import envs

        top = min(top, envs.ATOM_LM_HEAD_WIDE_SHARD_MAX_ROWS)
    return max(rows[0], WIDE_ROWS[0]) <= x.shape[0] <= top and _common(x, w, bias)


def _wide_split(x: torch.Tensor, w: torch.Tensor, bias) -> bool:
    if tuple(w.shape) != SPLIT_SHAPE or x.dim() != 2:
        return False
    if not WIDE_ROWS[1] < x.shape[0] <= 2 * WIDE_ROWS[1]:
        return False
    from atom.utils import envs

    return envs.ATOM_LM_HEAD_WIDE_SPLIT and _common(x, w, bias)


def _usable(x: torch.Tensor, w: torch.Tensor, bias) -> bool:
    return (
        bias is None
        and x.dim() == 2
        and 0 < x.shape[0] <= MT
        and x.dtype == w.dtype == torch.bfloat16
        and x.stride(-1) == 1
        and x.stride(0) % 8 == 0
        and x.data_ptr() % 16 == 0
        and w.dim() == 2
        and w.is_contiguous()
        and w.shape[1] == x.shape[1]
        and x.shape[1] <= KMAX
        and x.shape[1] % KB == 0
        and w.shape[0] % 16 == 0
        and tuple(w.shape) in MEASURED_SHAPES
        and x.device.type == "cuda"
        and x.device == w.device
    )


def _cus(dev) -> "int | None":
    n = _ncta.get(dev.index)
    if n is None:
        p = torch.cuda.get_device_properties(dev)
        n = _ncta[dev.index] = (
            p.multi_processor_count if "gfx1250" in p.gcnArchName else 0
        )
    return n or None


def mm(x: torch.Tensor, w: torch.Tensor, bias=None) -> "torch.Tensor | None":
    """``tgemm.mm(x, w, bias)`` bit for bit in one streamed launch (two for the split wide head), or None when not
    served."""
    if not _STREAM:
        return None
    if _wide(x, w, bias):
        return _mm_wide(x, w)
    if _wide_split(x, w, bias):
        return _mm_wide_split(x, w)
    if not _usable(x, w, bias):
        return None
    ncta = _cus(x.device)
    if ncta is None or _load() is None:
        return None
    m, k = x.shape
    n = w.shape[0]
    out = torch.empty(m, n, dtype=torch.bfloat16, device=x.device)
    rc = _lib.tail_l_launch(
        x.data_ptr(),
        m,
        x.stride(0),
        w.data_ptr(),
        n,
        k,
        out.data_ptr(),
        out.stride(0),
        ncta,
        ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream),
    )
    if rc in (-1, -2):  # the shape check refused before any launch
        return None
    if rc != 0:
        raise RuntimeError(
            f"LM head stream launch failed ({rc}) after its checks passed"
        )
    LMH_STATS["lmh_stream"] += 1
    return out


def _mm_wide(x: torch.Tensor, w: torch.Tensor) -> "torch.Tensor | None":
    if _cus(x.device) is None or _load_wide() is None:
        return None
    out = torch.empty(x.shape[0], w.shape[0], dtype=torch.bfloat16, device=x.device)
    if not _launch_wide(x, w, out):
        return None
    LMH_STATS["lmh_wide"] += 1
    return out


def _mm_wide_split(x: torch.Tensor, w: torch.Tensor) -> "torch.Tensor | None":
    """The wide head over the two halves of 193..384 rows, into one output.

    The first half is whole 16-row token tiles, so that only the second one
    has a partial tile.
    """
    if _cus(x.device) is None or _load_wide() is None:
        return None
    m = x.shape[0]
    top = -(-m // 32) * 16
    out = torch.empty(m, w.shape[0], dtype=torch.bfloat16, device=x.device)
    if not _launch_wide(x[:top], w, out[:top]):
        return None
    if not _launch_wide(x[top:], w, out[top:]):
        return None
    if not LMH_STATS["lmh_wide_split"]:
        logger.info(f"LM head wide: {m} rows in two launches (ATOM_LM_HEAD_WIDE_SPLIT)")
    LMH_STATS["lmh_wide_split"] += 1
    return out


def _launch_wide(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> bool:
    """One launch of the wide head into ``out``; False when it was refused."""
    rc = _lib_wide.lm_head_wide_launch(
        x.data_ptr(),
        x.shape[0],
        x.stride(0),
        w.data_ptr(),
        w.shape[0],
        x.shape[1],
        out.data_ptr(),
        out.stride(0),
        _cus(x.device),
        ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream),
    )
    if rc == -1:  # the shape check refused before any launch
        return False
    if rc != 0:
        raise RuntimeError(f"LM head wide launch failed ({rc}) after its checks passed")
    return True
