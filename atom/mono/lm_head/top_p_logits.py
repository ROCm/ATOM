# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A top-p token's sampling and its logits in the LM head launch, what both of
its sampling paths read (``top_p_candidates``, ``top_p_scan``): which tokens
sample within their top-p, the token's ``helpers`` CTAs and their slices of
its logits ``lg`` (bf16 [num_tokens][vocab_shard_size], the dot's
epilogue's), loaded 16 bytes a thread in batches, and a logit's 16-bit order
key."""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr.typing import T

from atom.mono.device.ops import CM_DEV, ld_f32, pin_v
from atom.mono.device.select import INT_MIN, order_key
from atom.mono.plan.execution import THREADS

# 16-byte loads of a token's logits in flight a thread
SCAN_BATCH = 8
# CTAs a token's sampling is split over at most (a lead's poll of its helpers'
# records stays a few batches)
HELPERS_MAX = 16


def helpers(num_tokens: int, tasks: int) -> int:
    """CTAs a token's sampling is split over: as many as the tasks hold a
    token, at most ``HELPERS_MAX``."""
    return max(1, min(HELPERS_MAX, tasks // num_tokens))


def samples_top_p(t, top_p, greedy_eps: float):
    """A token sampled within its top-p: T > ``greedy_eps`` and top_p < 1 (the
    dot keeps its greedy keys, its logits go to ``lg``)."""
    return (t > fx.Float32(greedy_eps)) & (top_p < fx.Float32(1.0))


def row_sampling(ctx, row):
    """Token ``row``'s (T, top_p), its request's."""
    p, a = ctx["key"], ctx["args"]
    return (
        ld_f32(a["temps"], row // p.num_tokens_per_req),
        ld_f32(a["top_ps"], row // p.num_tokens_per_req),
    )


def slice_span(p, j):
    """Helper j's quads [j Q / H, (j + 1) Q / H) of a token's Q, H helpers."""
    quads = p.vocab // 8
    return j * quads // p.helpers, (j + 1) * quads // p.helpers


def key16(w, hi_half):
    """(the bf16 as f32, its 16-bit order key) of the low / high half of word
    ``w`` (-0 as +0)."""
    bits = (w & fx.Int32(-65536)) if hi_half else (w << 16)
    bits = (bits == fx.Int32(INT_MIN)).select(fx.Int32(0), bits)
    return bits.bitcast(fx.Float32), (order_key(bits) >> 16) & 0xFFFF


def _quad(ctx, r, i, span):
    """This thread's i-th 16-byte quad of its slice ``span`` (first, end
    quad) of token r of ``lg`` (8 logits): its words, its index in the token's,
    and whether it is in the slice."""
    p = ctx["key"]
    first, end = span
    q = first + fx.Int32(i * THREADS) + pin_v(ctx["tid"])
    ok = q < end
    q = fx.min(q, fx.Int32(p.vocab // 8 - 1))
    w = bo.buffer_load(
        ctx["r_lg"], r * (p.vocab // 2) + q * 4, vec_width=4, dtype=T.i32,
        cache_modifier=CM_DEV,
    )  # fmt: skip
    return fx.Vector(w), q, ok


def batches(p) -> int:
    """A slice's loads in batches of ``SCAN_BATCH`` a thread."""
    return -(-p.scan_loads // SCAN_BATCH)


def slice_batch(ctx, r, bi, span):
    """Batch ``bi`` of this thread's loads of its slice of token r (each a
    quad's words, its index, whether in the slice), every one issued before
    any use."""
    p = ctx["key"]
    first = bi * SCAN_BATCH
    return [
        _quad(ctx, r, i, span)
        for i in range(first, min(first + SCAN_BATCH, p.scan_loads))
    ]
