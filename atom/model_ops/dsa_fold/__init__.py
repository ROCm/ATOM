# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Kimi-K3.1 decode rows: launches of the DSA / MLA half folded into their neighbours
(gfx950, 256 CUs).

``ATOM_K31_DSA_FOLD`` = 1 for all, or a comma list, empty (off) by default:

front  everything the qkv_a projection feeds, at most 128 rows: q_a / kv_a RMSNorm, the
       index query and its FP8 quantization, ``q_proj``, the K-up, the FP8 query and the
       step's KV cache rows and index keys, one stream of weights instead of six
       launches (``front.hip``). Outputs as before up to the order of two sums.
gate   V-up GEMM, sigmoid and multiply inside ``g_proj``'s GEMM, at most 112 rows
       (``GATE`` of ``stream_gemm/kernel.hip``). The V-up adds its two halves of K last.

Both return None for a call they do not serve; the caller then runs the separate
launches, and each reason is logged once.
"""

import ctypes
import functools
import logging
from pathlib import Path

import torch

from atom.model_ops import stream_gemm
from atom.model_ops.stream_gemm import _compile, _gfx950_256, _launch, _load
from atom.utils import envs

logger = logging.getLogger("atom")

HEADS, LORA, ROPE, HEAD, HIDDEN = 96, 512, 64, 128, 7168  # K3.1-Pro
INDEX_HEADS, INDEX_DIM, Q_RANK = 32, 128, 1536
COLUMNS = (Q_RANK, LORA, ROPE, INDEX_DIM, INDEX_HEADS)  # of the qkv_a projection
MAX_ROWS = 128
NAMES = ("front", "gate")
_FP8, _BF16 = torch.float8_e4m3fn, torch.bfloat16
_FRONT = Path(__file__).with_name("front.hip")
# MFMA sums in registers the conversions read directly, not in AGPRs.
_FLAGS = ("-mllvm", "-amdgpu-mfma-vgpr-form=1")

ON: frozenset[str] = frozenset()  # what `install` enabled; fixed before warmup
_declined: set[str] = set()


def decline(name: str, why: str) -> None:
    """Say once a reason why an enabled fold left a call to the separate launches: a
    silent fallback looks like a fold without a gain."""
    if f"{name}: {why}" not in _declined:
        _declined.add(f"{name}: {why}")
        logger.warning("ATOM_K31_DSA_FOLD %s: separate launches, %s", name, why)


def wanted(names: str) -> frozenset[str]:
    """The folds ``names`` asks for."""
    chosen = {n for n in names.replace(" ", "").split(",") if n not in ("", "0")}
    if "1" in chosen:
        return frozenset(NAMES)
    if unknown := chosen - set(NAMES):
        raise ValueError(f"ATOM_K31_DSA_FOLD: unknown {sorted(unknown)}")
    return frozenset(chosen)


@functools.cache
def _front_function(rows: int, device: int) -> ctypes.c_void_p:
    path = _compile(_FRONT, f"k31_front{rows}", {"MR": rows}, _FLAGS)
    return _load(path, b"front", device)


def install(device: torch.device, names: str | None = None) -> None:
    """Enable the folds of ``ATOM_K31_DSA_FOLD`` (or ``names``), built and loaded
    here, before warm-up records the first graph."""
    global ON
    chosen = wanted(envs.ATOM_K31_DSA_FOLD if names is None else names)
    if chosen and not _gfx950_256():
        logger.warning("ATOM_K31_DSA_FOLD needs a gfx950 with 256 CUs: left off")
        chosen = frozenset()
    if "front" in chosen:
        for rows in (64, 128):
            _front_function(rows, device.index or 0)
    if "gate" in chosen:
        keys = [key for key in stream_gemm.table() if key[3] == stream_gemm.GATE]
        stream_gemm.build(keys)
        for key in keys:
            stream_gemm._function(key, device.index or 0)
    ON = chosen
    logger.info("ATOM_K31_DSA_FOLD: %s", ", ".join(sorted(ON)) or "none")


def _aligned(t: torch.Tensor) -> bool:
    """Rows of ``t`` are dense and start on 16 bytes."""
    size = t.element_size()
    return (
        t.stride(-1) == 1
        and t.data_ptr() % 16 == 0
        and all(s * size % 16 == 0 for s in t.stride()[:-1])
    )


def _misfit(what: str, t: torch.Tensor, shape: tuple, dtype=_BF16) -> str | None:
    """Why ``t`` is not a contiguous ``dtype`` tensor of ``shape`` (None: any), or None."""
    fits = t.dim() == len(shape) and all(
        want is None or size == want for size, want in zip(t.shape, shape)
    )
    if t.dtype != dtype or not fits:
        return f"{what} is {tuple(t.shape)} {t.dtype}"
    if not (t.is_contiguous() and _aligned(t)):
        return f"{what} is strided or unaligned"
    return None


class _Pages(ctypes.Structure):
    """``struct Pages`` of ``front.hip``."""

    _fields_ = [
        ("k_gain", ctypes.c_void_p),
        ("k_bias", ctypes.c_void_p),
        ("pages", ctypes.c_void_p),
        ("page_rows", ctypes.c_uint32),
        ("page_row_bytes", ctypes.c_uint32),
        ("k_eps", ctypes.c_float),
    ]


class _Args(ctypes.Structure):
    """``struct Args`` of ``front.hip``."""

    _fields_ = [
        ("x", ctypes.c_void_p),
        ("ldx", ctypes.c_uint32),
        ("M", ctypes.c_uint32),
        ("wq", ctypes.c_void_p),
        ("wi", ctypes.c_void_p),
        ("wk", ctypes.c_void_p),
        ("q_gain", ctypes.c_void_p),
        ("kv_gain", ctypes.c_void_p),
        ("q", ctypes.c_void_p),
        ("out", ctypes.c_void_p),
        ("kv", ctypes.c_void_p),
        ("qo", ctypes.c_void_p),
        ("wo", ctypes.c_void_p),
        ("q_scale", ctypes.c_void_p),
        ("k_scale", ctypes.c_void_p),
        ("slot", ctypes.c_void_p),
        ("slots", ctypes.c_long),
        ("key", _Pages),
        ("eps", ctypes.c_float),
        ("w_scale", ctypes.c_float),
        ("flags", ctypes.c_void_p),
        ("peaks", ctypes.c_void_p),
        ("normed", ctypes.c_void_p),
    ]


@functools.cache
def _shared():
    from aiter.utility.graph_alloc import capture_scoped_cache, persistent_alloc

    @capture_scoped_cache
    def shared(stream, device):
        """What ``front``'s workgroups meet on: flags, one a wave and one a row and XCD,
        which count its launches and are never reset; the largest value of each half head
        of an index query row; each XCD's normed rows. Launches of a stream are serial.
        """
        with persistent_alloc(device):
            return (
                torch.zeros(256 * 16 + 8 * MAX_ROWS, dtype=torch.int32, device=device),
                torch.zeros(
                    2 * INDEX_HEADS * MAX_ROWS, dtype=torch.float32, device=device
                ),
                torch.empty(8, MAX_ROWS, Q_RANK, dtype=_BF16, device=device),
            )

    return shared


def _front_misfit(
    x, q_weight, index_weight, k_up, gains, k_gains, cache, pages, slots, scales
) -> str | None:
    m = x.shape[0]
    if not 0 < m <= MAX_ROWS:
        return f"{m} rows"
    fp32 = torch.float32
    whys = (
        _misfit("the projection", x, (m, sum(COLUMNS))),
        _misfit("q_proj's weight", q_weight, (HEADS * (HEAD + ROPE), Q_RANK)),
        _misfit("wq_b", index_weight, (INDEX_HEADS * INDEX_DIM, Q_RANK)),
        _misfit("W_K", k_up, (HEADS, LORA, HEAD)),
        _misfit("q_a's norm", gains[0], (Q_RANK,)),
        _misfit("kv_a's norm", gains[1], (LORA,)),
        _misfit("the index key's norm", k_gains[0], (INDEX_DIM,), fp32),
        _misfit("the index key's bias", k_gains[1], (INDEX_DIM,), fp32),
        _misfit("the KV cache", cache, (*cache.shape[:-1], LORA + ROPE), _FP8),
        _misfit("the index", pages, (None, None, None), torch.uint8),
    )
    if why := next(filter(None, whys), None):
        return why
    if cache.numel() == 0:
        return "an empty KV cache"
    if pages.shape[1] % 16 or pages.shape[2] < INDEX_DIM + 4:
        return f"index pages of {tuple(pages.shape[1:])}"
    if slots.dtype != torch.int64 or slots.numel() < m or not slots.is_contiguous():
        return f"{slots.numel()} {slots.dtype} slots for {m} rows"
    if any(s.numel() != 1 or s.dtype != fp32 for s in scales):
        return "a scale that is no fp32 scalar"
    return None


def front(
    x,
    q_weight,
    index_weight,
    k_up,
    gains,
    eps,
    k_gains,
    k_eps,
    cache,
    pages,
    slots,
    q_scale,
    k_scale,
    weights_scale,
):
    """From the qkv_a projection ``x`` [rows, 2272] bf16 in one launch: ``(q_out, query,
    weights)``, the attention's FP8 query [rows, 96, 576], the FP8 index query [rows, 32,
    128] and the fp32 head weights [rows, 32] with its scales. This step's rows of
    ``cache`` [.., 576] fp8 and of the index ``pages`` [pages, rows, row bytes] uint8 are
    written at ``slots``. ``gains`` / ``k_gains``: the norms of q_a and kv_a, the weight
    and bias of the index key's. None for a call it does not serve."""
    if "front" not in ON:
        return None
    scales = (q_scale, k_scale)
    why = _front_misfit(
        x, q_weight, index_weight, k_up, gains, k_gains, cache, pages, slots, scales
    )
    if why is not None:
        return decline("front", why)
    m, device = x.shape[0], x.device
    q = x.new_empty(m, HEADS * (HEAD + ROPE))  # q_proj's output, between two halves
    q_out = torch.empty((m, HEADS, LORA + ROPE), dtype=_FP8, device=device)
    query = torch.empty((m, INDEX_HEADS, INDEX_DIM), dtype=_FP8, device=device)
    weights = torch.empty((m, INDEX_HEADS), dtype=torch.float32, device=device)
    stream = torch.cuda.current_stream(device)
    flags, peaks, normed = _shared()(stream, device)
    tensors = {
        "x": x,
        "wq": q_weight,
        "wi": index_weight,
        "wk": k_up,
        "q_gain": gains[0],
        "kv_gain": gains[1],
        "q": q,
        "out": q_out,
        "kv": cache,
        "qo": query,
        "wo": weights,
        "q_scale": q_scale,
        "k_scale": k_scale,
        "slot": slots,
        "flags": flags,
        "peaks": peaks,
        "normed": normed,
    }
    pointers = (t.data_ptr() for t in (*k_gains, pages))
    args = _Args(
        ldx=x.stride(0) * 2,
        M=m,
        slots=slots.numel(),
        key=_Pages(*pointers, *pages.shape[1:], k_eps),
        eps=eps,
        w_scale=weights_scale,
        **{name: t.data_ptr() for name, t in tensors.items()},
    )
    rows, waves = (64, 7) if m <= 64 else (128, 10)  # MR, CW + LW of front.hip
    function = _front_function(rows, device.index or 0)
    _launch(function, device, 256, 64 * waves, [args])
    return q_out, query, weights


def _gate_misfit(x, weight, latent, v_weight) -> str | None:
    m = x.shape[0]
    whys = (
        _misfit("g_proj's input", x, (m, HIDDEN)),
        _misfit("g_proj's weight", weight, (HEADS * HEAD, HIDDEN)),
        _misfit("W_V", v_weight, (HEADS, HEAD, LORA)),
        _misfit("the attention's output", latent, (m, HEADS, LORA)),
    )
    if why := next(filter(None, whys), None):
        return why
    if getattr(weight, "is_shuffled", False):
        return "a shuffled weight"
    if stream_gemm.lookup(m, *weight.shape, stream_gemm.GATE) is None:
        return f"{m} rows"
    return None


def gated_v_up(x, weight, latent, v_weight) -> torch.Tensor | None:
    """``sigmoid(x @ weight^T) * v`` [rows, 12288] bf16 in one launch, ``v`` the
    attention's ``latent`` [rows, 96, 512] through ``v_weight`` [96, 128, 512]; None
    for a call it does not serve."""
    if "gate" not in ON:
        return None
    why = _gate_misfit(x, weight, latent, v_weight)
    if why is not None:
        return decline("gate", why)
    m, n = x.shape[0], weight.shape[0]
    out = torch.empty(m, n, dtype=_BF16, device=x.device)
    config = stream_gemm.lookup(m, *weight.shape, stream_gemm.GATE)
    v_up = (v_weight, latent)
    stream_gemm.launch(x, weight, out, config, stream_gemm.GATE, v_up=v_up)
    return out
