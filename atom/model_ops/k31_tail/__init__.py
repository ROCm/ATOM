# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The part of a Kimi-K3.1 decode step outside its layers (``ATOM_K31_TAIL=1``): with the
released DSpark draft (`KimiK3DSparkGQASWA`) at TP1 on gfx950.

* ``WindowRead`` (``window.hip``): a draft layer's attention over its window ring, one
  launch that reads a request's window once for all of its block rows, in place of
  AITER's ``unified_attention`` and its reduce, which read it once a row;
* ``glue.py``: a draft layer's q / k norm, RoPE, saturation and cache write in one launch,
  and the context rows' for every layer at once;
* ``picks.py``: the verify's argmax of every row and the verify on them, two launches in
  place of eight, for a step whose rows are all greedy (forced acceptance makes them so).

The target's own logits, picks and tokens keep their bits; the draft's K / V and attention
move in the last place, so a draft may differ on a near tie, never what the target
verifies. Every piece returns or logs why it does not serve a call and leaves it to
today's launches. With the switch the MLA builder also skips the dense work plan of a
model without a dense layer (`AiterMLAMetadataBuilder._skips_dense_plan`).
"""

import ctypes
import functools
import logging
from pathlib import Path

import torch

from atom.model_ops.stream_gemm import _compile, _gfx950_256, _launch, _load

logger = logging.getLogger("atom")

_WINDOW_SRC = Path(__file__).with_name("window.hip")
KV_HEADS, GROUP, HEAD_DIM, WAVES = 16, 6, 64, 8
MAX_BLOCK_ROWS = 8
MIN_REQUESTS = 2


@functools.cache
def say_once(message: str) -> None:
    """Log ``message`` the first time it comes up."""
    logger.info("ATOM_K31_TAIL: %s", message)


def window_refusal(
    *,
    num_heads: int,
    num_kv_heads: int,
    head_size: int,
    block_rows: int,
    window: int,
    page_tokens: int,
    ring_tokens: int,
    kv_dtype: torch.dtype,
) -> str | None:
    """Why ``window.hip`` cannot read this ring, or None. Pure: no device is asked."""
    if (num_heads, num_kv_heads, head_size) != (KV_HEADS * GROUP, KV_HEADS, HEAD_DIM):
        return f"{num_heads} q / {num_kv_heads} kv heads of {head_size}"
    if not 1 <= block_rows <= MAX_BLOCK_ROWS:
        return f"{block_rows} block rows"
    if kv_dtype != torch.float8_e4m3fn:
        return f"a ring in {kv_dtype}"
    keys = window + page_tokens + block_rows - 2
    if page_tokens % 16 or ring_tokens % page_tokens:
        return f"a ring of {ring_tokens} keys in pages of {page_tokens}"
    if ring_tokens < keys or keys // 16 * 16 + 16 > ring_tokens + page_tokens:
        return f"a ring of {ring_tokens} keys for a window of {window}"
    return None


class WindowRead:
    """`DSparkGQAWindowBlockAttention.__call__` on ``window.hip``: the same inputs, the
    same per-row page tables and key counts (`dspark_fused_prep.ring_block_meta`)."""

    def __init__(self, block_rows, window, page_tokens, ring_tokens, softmax_scale):
        self.block_rows = block_rows
        self.softmax_scale = float(softmax_scale)
        defines = {
            "ROWS": block_rows,
            "WINDOW": window,
            "PAGE": page_tokens,
            "RING": ring_tokens,
        }
        self._path = _compile(_WINDOW_SRC, f"window{block_rows}x{window}", defines)
        self._functions = {}

    def serves(self, rows: int) -> bool:
        """Below ``MIN_REQUESTS`` aiter's read, which cuts a window over more CUs, is
        the faster one."""
        return rows >= MIN_REQUESTS * self.block_rows

    def _function(self, device: int):
        if device not in self._functions:
            self._functions[device] = _load(self._path, b"window_read", device)
        return self._functions[device]

    def __call__(
        self, q, k_cache, v_cache, k_descale, v_descale, row_tables, row_lens
    ) -> torch.Tensor:
        """``[bs * T, 96, 64]`` in BF16 for q of that shape, contiguous."""
        rows, device = q.shape[0], q.device
        requests, rest = divmod(rows, self.block_rows)
        if rest or q.dtype != torch.bfloat16:
            raise ValueError(f"{rows} block rows of {self.block_rows} in {q.dtype}")
        out = q.new_empty(q.shape)
        tensors = (out, q, k_cache)
        values = [ctypes.c_void_p(t.data_ptr()) for t in tensors]
        values += [ctypes.c_uint64(v_cache.data_ptr() - k_cache.data_ptr())]
        tensors = (row_tables, row_lens, k_descale, v_descale)
        values += [ctypes.c_void_p(t.data_ptr()) for t in tensors]
        values += [ctypes.c_uint32(row_tables.shape[1])]
        values += [ctypes.c_float(self.softmax_scale)]
        function = self._function(device.index or 0)
        _launch(function, device, requests * KV_HEADS, 64 * WAVES, values)
        return out


def window_read(k_cache, v_cache, **shape) -> WindowRead | None:
    """The one-launch read of the ring the draft's layers are bound to, or None (said
    once in the log). ``shape``: `window_refusal`'s arguments and ``softmax_scale``."""
    softmax_scale = shape.pop("softmax_scale")
    why = window_refusal(**shape)
    if why is None and not (k_cache.is_contiguous() and v_cache.is_contiguous()):
        why = "planes that are not contiguous"
    if why is None and not (k_cache.is_cuda and _gfx950_256()):
        why = "a GPU that is not a gfx950 with 256 CUs"
    if why is not None:
        say_once(f"the draft's window stays on unified_attention: {why}")
        return None
    say_once("the draft's window is read by window.hip")
    return WindowRead(
        shape["block_rows"],
        shape["window"],
        shape["page_tokens"],
        shape["ring_tokens"],
        softmax_scale,
    )
