# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Muse Spark's FP8 KV cache on AITER's head-major FP8 paged attention (gfx1250).

Selected by ``--kv-cache-dtype fp8`` on gfx1250 (`MuseSparkAttention`). Every
target layer keeps one FP8 E4M3FN tensor ``[pages, 2, kv_heads, 16384]``: a page
is 256 tokens, ``[e, 0, h]`` the K block of KV head ``h`` and ``[e, 1, h]`` its V
block, each four 64-token chunks of 4096 bytes in WMMA fragment order (layout
T3b-i, "ps11" after the kernels that introduced it; AITER's
``pa_decode_bf16(kv_layout="head_major")``, called PS12 here after its kernel
generation).

* The layer takes Muse's fused ``[q | k | v | gate]`` projection. One Triton
  launch (`ps12_write_qkv`) norms q / k without weights, scales q by
  ``qk_scale_factor``, rotates both (neox; the full-attention layers are NoPE),
  returns Q as FP8 and writes K / V into the pages.
* Decode and speculative verify (q_len 1 / 8): the full-attention layers run
  the persistent kernels of ``pa_decode_bf16`` on metadata built once per
  (q_len, window) for the batch capacity and rewritten in place every step on
  the GPU from the step's device lengths (`Ps12DecodePlans`), so captured graphs
  replay it. The sliding-window layers verify (q_len 8) through
  its metadata-free sliding-window kernels, and decode (q_len 1) through the
  persistent kernels on window metadata. Both read the step's block tables
  directly (block-table mode) and fuse Muse's output gate
  ``head_rms(o) * sigmoid(gate)`` into their epilogue.
* Prefill / extend reads the pages in place: AITER's paged mode of the gfx1250
  ``fmha_fwd_mxfp8_asm`` (FP8, d64, page 256, varlen Q, the sliding layers'
  out-of-window KV blocks skipped) through the step's block tables, then gates
  the output. With ``ATOM_MUSE_PS11_PREFILL=flydsl`` it gathers visible KV into
  token-major FP8 (`ps11_gather_kv`) and runs the FlyDSL a8w8 varlen prefill.
* Q is FP8 too: Muse's Q is RMS-normed without weights and multiplied by
  ``qk_scale_factor`` before the cast (|q| <= 8 * 5.473), so the per-tensor scales
  are 1 and the softmax scale stays 1/8. K and V use per-tensor scale 1 (the
  checkpoint has none), clamped to +-448 like AITER's reference writer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import aiter
import numpy as np
import torch
import triton
import triton.language as tl

from atom.model_ops.attention_mha import PagedAttentionImpl
from atom.model_ops.attentions.pool_layout.entry_arena import EntryField
from atom.model_ops.base_attention import window_left
from atom.utils import envs

PS11_PAGE = 256  # tokens a page (the scheduler block)
PS11_HEAD_DIM = 64
PS11_HEAD_BYTES = PS11_PAGE * PS11_HEAD_DIM  # one KV head's K (or V) of a page
PS11_GQA = 8
PS11_WINDOW_LEFT = 2047  # Muse's 2048-token sliding window
FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0


def ps11_paged_prefill() -> bool:
    """Select the configured prefill implementation at layer construction."""
    choice = envs.ATOM_MUSE_PS11_PREFILL
    if choice not in ("paged", "flydsl"):
        raise ValueError(f"ATOM_MUSE_PS11_PREFILL: paged or flydsl, got {choice!r}")
    return choice == "paged"


def validate_ps11_capacity(max_num_seqs: int) -> None:
    """AITER's head-major GPU metadata generator accepts up to 1024 requests."""
    if not 1 <= max_num_seqs <= 1024:
        raise ValueError(
            "Muse Spark FP8 KV on gfx1250 requires --max-num-seqs in [1, 1024] "
            f"for PS12 GPU metadata, got {max_num_seqs}"
        )


def use_muse_ps11(config) -> bool:
    """Whether a Muse Spark config runs its attention on the PS11 FP8 cache:
    ``--kv-cache-dtype fp8`` on gfx1250, ATOM native. Read by `Config` (the
    256-token block), the attention builder and `MuseSparkAttention`."""
    from atom.config import is_muse_spark_hf

    if (
        not is_muse_spark_hf(config.hf_config)
        or config.kv_cache_dtype != "fp8"
        or getattr(config, "plugin_config", None) is not None
    ):
        return False
    from aiter.jit.utils.chip_info import get_gfx_runtime

    return get_gfx_runtime() == "gfx1250"


def ps11_page_bytes(num_kv_heads: int) -> int:
    """Bytes of one layer's page: K and V of every KV head."""
    return 2 * num_kv_heads * PS11_HEAD_BYTES


@dataclass(frozen=True)
class MusePs11KvLayout:
    """The PS11 page as an ``MhaKvPool`` layout: ONE field per page holding K and
    V of all KV heads (the kernel steps pages by one stride and finds V at
    ``kv_heads * 16384`` bytes past K), no scale planes (per-tensor scales).
    ``kv_views`` returns the whole pages as ``k_cache`` and an empty ``v_cache``:
    whatever moves a layer's cache tensors by bytes (the Store's dense codec
    skips empty ones) then moves every page once, K and V together."""

    tag: str = "muse_ps11"
    muse_ps11 = True  # what the attention builder keys the PS11 metadata on

    def check(self, block_size: int, head_dim: int, blocks_per_entry: int) -> None:
        if (
            block_size != PS11_PAGE
            or head_dim != PS11_HEAD_DIM
            or blocks_per_entry != 1
        ):
            raise ValueError(
                f"a PS11 page is {PS11_PAGE} tokens of head_dim {PS11_HEAD_DIM}, one "
                f"block an entry; got block_size {block_size}, head_dim {head_dim}, "
                f"{blocks_per_entry} blocks an entry (run with --block-size 256)"
            )

    def cache_fields(self, layers, entry_tokens, num_kv_heads, head_dim):
        return [EntryField("kv", layers, (ps11_page_bytes(num_kv_heads),), torch.uint8)]

    def scale_fields(self, layers, entry_tokens, num_kv_heads):
        return []

    def kv_views(self, pool, layer):
        pages = pool.field_view(
            "kv", layer, FP8, (-1, 2, pool.num_kv_heads, PS11_HEAD_BYTES)
        )
        return pages, pages[:0]

    def head_runs(self, field: str, num_kv_heads: int) -> tuple[int, tuple[int, ...]]:
        """The page's head-major runs for a P/D head cut: K of each head, then V."""
        if field != "kv":
            raise ValueError(f"a PS11 KV pool has no field {field!r}")
        return (num_kv_heads, (PS11_HEAD_BYTES, PS11_HEAD_BYTES))


@dataclass(frozen=True)
class SwaMusePs11KvLayout(MusePs11KvLayout):
    """The PS11 pages of the sliding-window layers in the hybrid layout's SWA
    pool (`model_engine/swa_window.py`): the same bytes, a pool of its own
    (`KvGeometry` is keyed by the layout; `swa_pool` tells the builder not to
    price it per block)."""

    tag: str = "muse_ps11-swa"
    swa_pool = True


# ---------------------------------------------------------------------------
# Decode / verify metadata
# ---------------------------------------------------------------------------


class Ps12DecodePlans:
    """AITER's GPU-built PS12 metadata for the launches of a decode step that
    take it: the full-attention layers' and, at q_len 1, the sliding-window
    layers' (window metadata; at q_len 8 those verify through
    the sliding-window verify, which takes none).

    Built once per (q_len, window) for ``max_batch`` requests with the schedule
    of long contexts (worker count, objects and fuse mode are fixed at build
    time; every object gives the same rows, aiter ``pa_decode_bf16``
    section 4). `update` launches once per window on the current stream: two
    updates for q_len 1 and one for q_len 8. Captured graphs read the same
    buffers after each refresh without a host read of the device lengths.

    Block-table mode: the launches read the step's block tables as they are,
    ``[requests, row_stride]`` rows of the builder's persistent table (a
    256-token block is a page), so no flattened page list is built per step.
    ``page_indptr`` is the matching per-request page offset that
    the sliding-window verify takes (a constant ``b * row_stride``).
    """

    def __init__(
        self, kv_heads: int, max_batch: int, device: torch.device, row_stride: int
    ):
        validate_ps11_capacity(max_batch)
        if row_stride <= 0:
            raise ValueError(f"PS12 block tables need a row stride, got {row_stride}")
        self.kv_heads = int(kv_heads)
        self.max_batch = int(max_batch)
        self.device = device
        self.row_stride = int(row_stride)
        self.page_indptr = (
            torch.arange(self.max_batch + 1, dtype=torch.int32, device=device)
            * self.row_stride
        )
        self._plans: dict[tuple[int, int], object] = {}

    @staticmethod
    def windows(q_len: int) -> tuple[int, ...]:
        """The windows of the metadata a step of ``q_len`` launches with."""
        if q_len not in (1, 8):
            raise ValueError(f"PS12 expects 1 or 8 query rows per request, got {q_len}")
        return (-1,) if q_len == 8 else (-1, PS11_WINDOW_LEFT)

    def get(self, q_len: int, window: int):
        key = (int(q_len), int(window))
        plan = self._plans.get(key)
        if plan is None:
            plan = aiter.get_pa_decode_bf16_metadata(
                None,
                key[0],
                self.kv_heads,
                device=self.device,
                window_left=key[1],
                max_batch=self.max_batch,
                row_stride=self.row_stride,
            )
            if plan.generator != "gpu":
                raise RuntimeError(
                    f"PS12 metadata for q_len {key[0]}, window {key[1]} is not "
                    f"GPU-built ({plan.generator})"
                )
            self._plans[key] = plan
        return plan

    def update(self, context_lens: torch.Tensor, q_len: int) -> None:
        """``context_lens``: the step's device int32 KV lengths incl. their new
        tokens, one per request of the launches, zero for a graph's padded
        requests (the first zero ends the batch)."""
        if context_lens.numel() == 0:
            return
        for window in self.windows(q_len):
            aiter.update_pa_decode_bf16_metadata_(self.get(q_len, window), context_lens)

    def check_tables(self, tables: torch.Tensor) -> None:
        if tables.dtype != torch.int32 or tables.stride() != (self.row_stride, 1):
            raise ValueError(
                f"PS12 block tables: int32 rows {self.row_stride} apart, got "
                f"{tables.dtype} strides {tables.stride()}"
            )


# ---------------------------------------------------------------------------
# Prefill: gather the visible KV into token-major FP8
# ---------------------------------------------------------------------------


class Ps11GatherSpan(NamedTuple):
    """Per request: gather positions ``[starts, ctx)`` of its KV to rows
    ``cu_k[b] ..`` of the token-major buffers."""

    starts: torch.Tensor  # int32 [n]
    ctx: torch.Tensor  # int32 [n]
    cu_k: torch.Tensor  # int32 [n + 1]
    max_k: int
    total: int
    num_reqs: int


class Ps11PrefillPlan(NamedTuple):
    """A prefill step's KV extents: the gather spans (``full.ctx`` /
    ``full.max_k`` are also the paged kernel's KV lengths) and ``order``, the
    requests longest context first (int32 [n], the paged kernel's dispatch
    order, built once per step instead of once per layer)."""

    full: Ps11GatherSpan
    window: Ps11GatherSpan
    order: torch.Tensor

    @classmethod
    def build(cls, context_lens, query_lens, device) -> Ps11PrefillPlan:
        """``context_lens`` (cached + new) and ``query_lens`` of the step's
        requests, on the host. The window span starts at the window of the
        request's first query row."""
        ctx = np.asarray(context_lens, dtype=np.int64)
        qlen = np.asarray(query_lens, dtype=np.int64)
        n = ctx.size
        win_start = np.maximum(ctx - qlen - PS11_WINDOW_LEFT, 0)
        rows = []
        meta = []
        for start in (np.zeros_like(ctx), win_start):
            lens = ctx - start
            cu = np.zeros(n + 1, dtype=np.int64)
            np.cumsum(lens, out=cu[1:])
            rows += [start, ctx, cu]
            meta.append((int(lens.max(initial=0)), int(cu[-1])))
        # torch.argsort(ctx, descending=True, stable=True), as AITER builds it.
        rows.append(np.argsort(-ctx, kind="stable"))
        host = torch.from_numpy(np.concatenate(rows).astype(np.int32))
        if device.type == "cuda":
            host = host.pin_memory()
        flat = host.to(device, non_blocking=True)
        spans = []
        at = 0
        for max_k, total in meta:
            starts, ctx_t, cu_k = (
                flat[at : at + n],
                flat[at + n : at + 2 * n],
                flat[at + 2 * n : at + 3 * n + 1],
            )
            at += 3 * n + 1
            spans.append(Ps11GatherSpan(starts, ctx_t, cu_k, max_k, total, n))
        return cls(*spans, flat[at : at + n])


_GATHER_BLOCK = 32


@triton.jit
def _ps11_gather_kernel(
    kv_ptr,  # uint8 view of the layer's PS11 pages
    out_k_ptr,  # uint8 [total, HKV, 64]
    out_v_ptr,
    block_tables_ptr,  # int32 [n, cols] (the layer's: window pool or full)
    bt_stride,
    starts_ptr,
    ctx_ptr,
    cu_k_ptr,
    page_stride,  # bytes between pages
    HKV: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tile = tl.program_id(0)
    b = tl.program_id(1)
    h = tl.program_id(2)
    start = tl.load(starts_ptr + b)
    end = tl.load(ctx_ptr + b)
    out0 = tl.load(cu_k_ptr + b)
    pos = start + tile * BLOCK + tl.arange(0, BLOCK)
    valid = pos < end
    blk = tl.load(block_tables_ptr + b * bt_stride + pos // 256, mask=valid, other=0)
    t = pos % 256
    j = t // 64
    tau = t % 64
    d = tl.arange(0, 64)
    # K: 16-byte rows of the QK operand (layout T3b-i).
    tt = tau // 16
    r = tau % 16
    c = d // 32
    hh = (d % 32) // 16
    i = d % 16
    k_off = (
        4096 * j[:, None]
        + (2 * tt[:, None] + c[None, :]) * 512
        + 16 * (r[:, None] + 16 * hh[None, :])
        + i[None, :]
    )
    # V, transposed: 16-byte rows of 8 + 8 tokens of one dim.
    ch = tau // 16
    c2 = ch // 2
    hv = (tau % 16) // 8
    kk = tau % 8
    dd = d // 16
    n16 = d % 16
    v_off = (
        4096 * j[:, None]
        + (2 * dd[None, :] + c2[:, None]) * 512
        + 16 * (n16[None, :] + 16 * hv[:, None])
        + 8 * (ch[:, None] % 2)
        + kk[:, None]
    )
    base = blk.to(tl.int64) * page_stride + h * 16384
    m = valid[:, None]
    kb = tl.load(kv_ptr + base[:, None] + k_off, mask=m, other=0)
    vb = tl.load(kv_ptr + base[:, None] + HKV * 16384 + v_off, mask=m, other=0)
    row = (out0 + pos - start).to(tl.int64)
    dst = (row[:, None] * HKV + h) * 64 + d[None, :]
    tl.store(out_k_ptr + dst, kb, mask=m)
    tl.store(out_v_ptr + dst, vb, mask=m)


def ps11_gather_kv(
    kv: torch.Tensor, block_tables: torch.Tensor, span: Ps11GatherSpan
) -> tuple[torch.Tensor, torch.Tensor]:
    """The positions ``span`` names, from a layer's PS11 pages, as token-major FP8
    ``[span.total, kv_heads, 64]`` K and V."""
    hkv = kv.shape[2]
    out_k = torch.empty((span.total, hkv, PS11_HEAD_DIM), dtype=FP8, device=kv.device)
    out_v = torch.empty_like(out_k)
    if span.total and span.num_reqs:
        grid = (triton.cdiv(span.max_k, _GATHER_BLOCK), span.num_reqs, hkv)
        _ps11_gather_kernel[grid](
            kv.view(torch.uint8),
            out_k.view(torch.uint8),
            out_v.view(torch.uint8),
            block_tables,
            block_tables.stride(0),
            span.starts,
            span.ctx,
            span.cu_k,
            kv.stride(0),
            HKV=hkv,
            BLOCK=_GATHER_BLOCK,
        )
    return out_k, out_v


# ---------------------------------------------------------------------------
# The fused writer: Muse's q / k from the projection, quantized; K / V cached
# ---------------------------------------------------------------------------

_QKV_BLOCK = 32


@triton.jit
def _ps12_qkv_write_kernel(
    qkv_ptr,  # bf16 [n, >= (HQ + 2 HKV) * 64]: q heads, k heads, v heads, ...
    stride_qkv,
    pos_ptr,  # [n] positions (HAS_ROPE)
    cos_ptr,  # fp32 [positions, 32] (HAS_ROPE)
    sin_ptr,
    stride_cs,
    num_positions,
    q8_ptr,  # float8_e4m3fn [n, HQ, 64]
    kv_ptr,  # the layer's PS11 pages (float8_e4m3fn)
    page_stride,  # elements between pages
    slot_ptr,  # [n_slots]; negative = skip
    n,
    n_slots,
    eps,
    q_scale,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One (token tile, head) a program: heads < HQ are query heads, the rest
    KV heads. Muse's math in the order and roundings of AITER's BF16 fused
    writer (`fused_qkv_split_qk_norm_rope_cache`, unit gains): weightless RMS in
    fp32 -> bf16, q times qk_scale_factor -> bf16, neox RoPE in fp32 on the
    fp32-widened bf16 tables -> bf16; then clamp(+-448) and RNE to E4M3FN."""
    tile = tl.program_id(0)
    h = tl.program_id(1)
    tok = tile * BLOCK + tl.arange(0, BLOCK)
    live = tok < n
    m = live[:, None]
    d = tl.arange(0, 64)
    # q heads then k heads: head h's 64 columns start at h * 64 either way.
    src = qkv_ptr + tok.to(tl.int64)[:, None] * stride_qkv + h * 64
    x = tl.load(src + d[None, :], mask=m, other=0.0).to(tl.float32)
    inv = tl.math.rsqrt(tl.sum(x * x, axis=1) / 64.0 + eps)[:, None]
    is_q = h < HQ
    scale = tl.where(is_q, q_scale, 1.0)  # K: x 1.0 leaves the bf16 as it is
    y = (x * inv).to(tl.bfloat16)
    y = (y.to(tl.float32) * scale).to(tl.bfloat16)
    if HAS_ROPE:
        # neox: out = y * cos + [-y[32:], y[:32]] * sin, half-width tables
        xr = tl.load(src + ((d + 32) % 64)[None, :], mask=m, other=0.0)
        yr = (xr.to(tl.float32) * inv).to(tl.bfloat16)
        yr = (yr.to(tl.float32) * scale).to(tl.bfloat16)
        pos = tl.load(pos_ptr + tok, mask=live, other=0).to(tl.int64)
        # A final speculative verify can extend past the target's RoPE table.
        # Discarded rows use identity rotation and never read those positions.
        in_range = live & (pos >= 0) & (pos < num_positions)
        safe_pos = tl.where(in_range, pos, 0)
        cs = safe_pos[:, None] * stride_cs + (d % 32)[None, :]
        cos = tl.load(cos_ptr + cs, mask=in_range[:, None], other=1.0)
        sin = tl.load(sin_ptr + cs, mask=in_range[:, None], other=0.0)
        sign = tl.where(d < 32, -1.0, 1.0)[None, :]
        y = (y.to(tl.float32) * cos + (yr.to(tl.float32) * sign) * sin).to(tl.bfloat16)
    y8 = tl.clamp(y.to(tl.float32), -448.0, 448.0).to(kv_ptr.type.element_ty)
    if is_q:
        dst = (tok.to(tl.int64)[:, None] * HQ + h) * 64 + d[None, :]
        tl.store(q8_ptr + dst, y8, mask=m)
    else:
        hk = h - HQ
        slot = tl.load(slot_ptr + tok, mask=live & (tok < n_slots), other=-1).to(
            tl.int64
        )
        valid = slot >= 0
        s = tl.where(valid, slot, 0)
        t = s % 256
        j = t // 64
        tau = t % 64
        # K: 16-byte rows of the QK operand (layout T3b-i), as in `_ps11_gather_kernel`.
        tt = tau // 16
        r = tau % 16
        c = d // 32
        hh = (d % 32) // 16
        i = d % 16
        k_off = (
            4096 * j[:, None]
            + (2 * tt[:, None] + c[None, :]) * 512
            + 16 * (r[:, None] + 16 * hh[None, :])
            + i[None, :]
        )
        # V, transposed: 16-byte rows of 8 + 8 tokens of one dim.
        ch = tau // 16
        c2 = ch // 2
        hv = (tau % 16) // 8
        kk = tau % 8
        dd = d // 16
        n16 = d % 16
        v_off = (
            4096 * j[:, None]
            + (2 * dd[None, :] + c2[:, None]) * 512
            + 16 * (n16[None, :] + 16 * hv[:, None])
            + 8 * (ch[:, None] % 2)
            + kk[:, None]
        )
        mk = valid[:, None]
        v = tl.load(src + (HKV * 64) + d[None, :], mask=mk, other=0.0)
        v8 = tl.clamp(v.to(tl.float32), -448.0, 448.0).to(kv_ptr.type.element_ty)
        base = (s // 256) * page_stride + hk * 16384
        tl.store(kv_ptr + base[:, None] + k_off, y8, mask=mk)
        tl.store(kv_ptr + base[:, None] + HKV * 16384 + v_off, v8, mask=mk)


def ps12_write_qkv(
    qkv: torch.Tensor,
    positions: torch.Tensor | None,
    rope_tables: tuple[torch.Tensor, torch.Tensor] | None,
    kv: torch.Tensor,
    slot_mapping: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    eps: float,
    q_scale: float,
) -> torch.Tensor:
    """Muse's attention inputs from its projection ``qkv`` (``[n, >= (num_heads +
    2 num_kv_heads) * 64]`` BF16, q / k / v heads first, unit column stride), in
    one launch: q and k RMS-normed without weights, q times ``q_scale``, both
    rotated (neox, ``rope_tables`` = fp32 half-width cos / sin by position; None
    for a NoPE layer); K and V written into the layer's PS11 pages at
    ``slot_mapping`` (negative: skipped), Q returned as FP8 ``[n, num_heads, 64]``.
    Per-tensor scale 1, clamped to ±448 with round-to-nearest-even."""
    n = qkv.shape[0]
    q8 = torch.empty((n, num_heads, PS11_HEAD_DIM), dtype=FP8, device=qkv.device)
    if n == 0:
        return q8
    if qkv.stride(-1) != 1:
        raise ValueError("ps12_write_qkv: qkv needs a unit column stride")
    if qkv.shape[-1] < (num_heads + 2 * num_kv_heads) * PS11_HEAD_DIM:
        raise ValueError(f"ps12_write_qkv: qkv of {qkv.shape[-1]} columns")
    if rope_tables is None:
        cos = sin = qkv  # not read
        positions = slot_mapping
    else:
        cos, sin = rope_tables
        if (
            cos.ndim != 2
            or cos.dtype != torch.float32
            or cos.shape[-1] != PS11_HEAD_DIM // 2
            or cos.stride(-1) != 1
            or sin.dtype != cos.dtype
            or sin.shape != cos.shape
            or sin.stride() != cos.stride()
        ):
            raise ValueError("ps12_write_qkv: RoPE tables are fp32 [positions, 32]")
        if positions is None or positions.numel() < n or not positions.is_contiguous():
            raise ValueError("ps12_write_qkv: expected one position per query row")
    grid = (triton.cdiv(n, _QKV_BLOCK), num_heads + num_kv_heads)
    _ps12_qkv_write_kernel[grid](
        qkv,
        qkv.stride(0),
        positions,
        cos,
        sin,
        cos.stride(0),
        cos.shape[0],
        q8,
        kv,
        kv.stride(0),
        slot_mapping,
        n,
        slot_mapping.numel(),
        float(eps),
        float(q_scale),
        HQ=num_heads,
        HKV=num_kv_heads,
        HAS_ROPE=rope_tables is not None,
        BLOCK=_QKV_BLOCK,
    )
    return q8


# ---------------------------------------------------------------------------
# The attention impl
# ---------------------------------------------------------------------------


class MuseSparkPs11Attention(PagedAttentionImpl):
    """A Muse Spark attention layer on the PS11 FP8 cache.

    Takes Muse's fused projection ``qkv`` = ``[q | k | v | gate]`` (BF16, as the
    qkvg GEMM leaves it) and returns the layer's gated output
    ``head_rms(o) * sigmoid(gate)``, ready for ``o_proj``. `rope_cache` runs the
    fused writer (`ps12_write_qkv`: norms, scale, RoPE, FP8 Q, K / V into the
    pages); decode reads the pages with ``pa_decode_bf16(kv_layout="head_major")``
    (persistent kernels; sliding-window verify: its window kernels) straight from the
    step's block tables with the gate fused into the kernel's epilogue; prefill
    reads them in place through AITER's paged ``fmha_fwd_mxfp8_asm`` (or gathers
    them, `ps11_gather_kv`, for the FlyDSL a8w8 prefill) and gates after.
    Writes go through `_slot_mapping` and reads through `_block_tables`, so a
    sliding layer under the hybrid KV layout (`model_engine/swa_window.py`)
    follows its pages to the SWA pool.
    """

    def __init__(self, *args, muse_q_scale: float, muse_norm_eps: float, **kwargs):
        super().__init__(*args, **kwargs)
        from aiter.ops.triton.fusions.fused_sigmoid_mul import fused_sigmoid_mul

        self._output_gate = fused_sigmoid_mul
        self.paged_prefill = ps11_paged_prefill()
        if self.paged_prefill:
            from aiter.ops.mha import fmha_fwd_mxfp8_asm

            self._prefill_kernel = fmha_fwd_mxfp8_asm
        else:
            from aiter.ops.flydsl.fmha_kernels import flydsl_flash_attn_varlen_fwd

            self._prefill_kernel = flydsl_flash_attn_varlen_fwd
        # Hybrid KV: a sliding-window layer addresses its own small pool through
        # meta.slot_mapping_swa / meta.page_tables_swa (the builder's swa_map).
        self.swa_pool = False
        if self.sliding_window > 0:
            from atom.config import get_current_atom_config
            from atom.model_engine.swa_window import swa_hybrid_enabled

            self.swa_pool = swa_hybrid_enabled(get_current_atom_config())
        self.kv_layout = SwaMusePs11KvLayout() if self.swa_pool else MusePs11KvLayout()
        if (
            self.head_dim != PS11_HEAD_DIM
            or self.num_kv_heads not in (2, 4)
            or self.num_heads != PS11_GQA * self.num_kv_heads
        ):
            raise ValueError(
                f"PS11 attention takes head_dim {PS11_HEAD_DIM}, 2 or 4 KV heads and "
                f"GQA {PS11_GQA}; got head_dim {self.head_dim}, {self.num_heads} / "
                f"{self.num_kv_heads} heads"
            )
        self.ps11_window = window_left(self.sliding_window)
        if self.ps11_window not in (-1, PS11_WINDOW_LEFT):
            raise ValueError(
                f"PS11 attention runs full attention or a {PS11_WINDOW_LEFT + 1}-token "
                f"window, got sliding_window {self.sliding_window}"
            )
        self.muse_q_scale = float(muse_q_scale)
        self.muse_norm_eps = float(muse_norm_eps)
        # Per-tensor dequantization scales of the cache; the checkpoint has none.
        self.ps11_k_scale = 1.0
        self.ps11_v_scale = 1.0
        rope = self.rotary_emb
        if rope is not None and not hasattr(rope, "muse_cos_fp32"):
            # The BF16 path's tables (`MuseSparkPagedAttention`): get_rope's
            # rounded BF16 coefficients, widened once and shared by the layers.
            half = self.head_dim // 2
            rope.register_buffer(
                "muse_cos_fp32", rope.cos_cache.view(-1, half).float(), persistent=False
            )
            rope.register_buffer(
                "muse_sin_fp32", rope.sin_cache.view(-1, half).float(), persistent=False
            )

    def _slot_mapping(self, attn_metadata):
        if not self.swa_pool:
            return attn_metadata.slot_mapping
        slots = getattr(attn_metadata, "slot_mapping_swa", None)
        if slots is None:
            # Metadata built without the SWA tables (a warmup forward): write
            # nowhere, which the writer skips as -1.
            return torch.full_like(attn_metadata.slot_mapping, -1)
        return slots

    def _block_tables(self, attn_metadata):
        tables = attn_metadata.block_tables
        if not self.swa_pool or tables is None:
            return tables
        window_tables = getattr(attn_metadata, "page_tables_swa", None)
        if window_tables is None:
            # Same warmup case: read the SWA pool's scratch page 0.
            return torch.zeros_like(tables)
        return window_tables

    @property
    def _qkv_width(self) -> int:
        return (self.num_heads + 2 * self.num_kv_heads) * self.head_dim

    def rope_cache(self, q, k, v, qkv, position, fwd_ctx):
        """Returns ``(q8, gate, None, pages, pages, None, None)``: the attention
        paths below take the gate where the base class passes K."""
        width = self._qkv_width
        if qkv is None or qkv.shape[-1] != width + self.num_heads * self.head_dim:
            raise ValueError(
                "PS12 attention takes Muse's fused [q | k | v | gate] projection"
            )
        # The whole pages (`MusePs11KvLayout.kv_views`; v_cache is empty).
        kv = fwd_ctx.kv_cache_data[f"layer_{self.layer_num}"].k_cache
        rope = self.rotary_emb
        q8 = ps12_write_qkv(
            qkv,
            position,
            None if rope is None else (rope.muse_cos_fp32, rope.muse_sin_fp32),
            kv,
            self._slot_mapping(fwd_ctx.attn_metadata),
            self.num_heads,
            self.num_kv_heads,
            self.muse_norm_eps,
            self.muse_q_scale,
        )
        return q8, qkv[:, width:], None, kv, kv, None, None

    def dispatch_backend(self, fwd_ctx, q, k, v):
        if fwd_ctx.context.is_prefill:
            return self.ps11_prefill
        return self.ps12_decode

    def decode_reads_ragged_queries(self, max_qlen: int) -> bool:
        """No: PS12 reads every request's rows ``q_len`` apart."""
        return False

    def ps12_decode(self, q, gate, _v, kv, _kv, k_scale, v_scale, fwd_ctx):
        md = fwd_ctx.attn_metadata
        q_len = int(md.max_seqlen_q)
        plans: Ps12DecodePlans = md.muse_ps11_plans
        tables = self._block_tables(md)
        plans.check_tables(tables)
        num_requests = md.context_lens.numel()
        num_tokens = num_requests * q_len
        if q.shape[0] < num_tokens:
            raise ValueError(
                f"PS12 decode: {q.shape[0]} query rows for "
                f"{md.context_lens.shape[0]} requests of {q_len}"
            )
        out = torch.zeros(q.shape, dtype=torch.bfloat16, device=q.device)
        if not num_requests:
            return out
        common = {
            "mtp": q_len - 1,
            "key_scale": self.ps11_k_scale,
            "value_scale": self.ps11_v_scale,
            "out": out[:num_tokens],
            "kv_layout": "head_major",
            "window_left": self.ps11_window,
            "gate": gate[:num_tokens],
            "gate_eps": self.muse_norm_eps,
        }
        k_pages, v_pages = kv[:, 0], kv[:, 1]
        if self.ps11_window >= 0 and q_len == 8:
            # The window verify: no metadata, the window found from
            # `context_lens` in the kernel. Every request is computed: a graph's
            # padded ones have length 0 and read nothing.
            aiter.pa_decode_bf16(
                q[:num_tokens],
                k_pages,
                v_pages,
                tables.view(-1),
                md.context_lens,
                self.scale,
                plans.page_indptr[: num_requests + 1],
                **common,
            )
            return out
        # Rows of padded requests (a graph's bucket) are not written: zero, so
        # they stay finite through the layers after this one.
        aiter.pa_decode_bf16(
            q[:num_tokens],
            k_pages,
            v_pages,
            tables.view(-1),
            md.context_lens,
            self.scale,
            None,
            metadata=plans.get(q_len, self.ps11_window),
            **common,
        )
        return out

    def ps11_prefill(self, q, gate, _v, kv, _kv, k_scale, v_scale, fwd_ctx):
        md = fwd_ctx.attn_metadata
        if md.block_tables is None:
            # A padding prefill (an idle rank's): no tables were uploaded and
            # nothing reads its rows.
            return torch.zeros(q.shape, dtype=torch.bfloat16, device=q.device)
        plan: Ps11PrefillPlan = md.muse_ps11_prefill
        n = plan.full.num_reqs
        if self.paged_prefill:
            # Every request's queries are the last rows of its KV; a sliding
            # layer's table (the window pool's) names stale pages outside the
            # window, which the kernel skips.
            out, _ = self._prefill_kernel(
                q,
                kv[:, 0],
                kv[:, 1],
                1.0,  # Q: unit scale (`ps12_write_qkv`)
                self.ps11_k_scale,
                self.ps11_v_scale,
                softmax_scale=self.scale,
                is_causal=True,
                block_table=self._block_tables(md)[:n],
                seqlen_k=plan.full.ctx,
                max_seqlen_k=plan.full.max_k,
                window_left=self.ps11_window,
                cu_seqlens_q=md.cu_seqlens_q[: n + 1],
                max_seqlen_q=int(md.max_seqlen_q),
                batch_order=plan.order,
            )
        else:
            out = self._ps11_prefill_flydsl(q, kv, md, plan)
        # The output gate the model applies on the BF16 path (eager rounding).
        out = out.view(out.shape[0], -1)
        return self._output_gate(
            out,
            gate,
            torch.empty_like(out),
            rms_group_size=self.head_dim,
            rms_eps=self.muse_norm_eps,
            round_sigmoid=True,
        )

    def _ps11_prefill_flydsl(self, q, kv, md, plan: Ps11PrefillPlan):
        """The KV the queries can see gathered into token-major FP8, then the
        FlyDSL a8w8 varlen prefill: ``[rows, heads, 64]`` BF16."""
        span = plan.window if self.ps11_window >= 0 else plan.full
        k8, v8 = ps11_gather_kv(kv, self._block_tables(md), span)
        n = span.num_reqs
        # Scales of 1 are the descales the kernel defaults to; a calibrated cache
        # would pass them here (per-tensor fp32 tensors).
        assert self.ps11_k_scale == 1.0 and self.ps11_v_scale == 1.0
        out = self._prefill_kernel(
            q,
            k8,
            v8,
            md.cu_seqlens_q[: n + 1],
            span.cu_k,
            int(md.max_seqlen_q),
            span.max_k,
            softmax_scale=self.scale,
            causal=True,
            window_size=((self.ps11_window, 0) if self.ps11_window >= 0 else (-1, -1)),
        )
        if out is None:
            raise RuntimeError(
                "FlyDSL a8w8 prefill declined the PS11 prefill "
                f"(q {tuple(q.shape)} {q.dtype}, k {tuple(k8.shape)})"
            )
        return out
