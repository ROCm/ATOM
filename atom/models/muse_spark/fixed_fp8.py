# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Muse's ordinary E4M3 cache has unit scale and carries only K and V bytes."""

import logging

import torch
import triton
import triton.language as tl
from aiter.jit.utils.torch_guard import torch_compile_guard

from atom.model_ops.attention_mha import PagedAttentionImpl
from atom.model_ops.attentions.mha_kv_pool import ShuffleLayout
from atom.model_ops.linear import gemm_a8w8_per_token_fake
from atom.models.muse_spark import flydsl_attn


@torch_compile_guard(gen_fake=gemm_a8w8_per_token_fake, mutates_args=[])
def muse_qkvg_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    # Import the same native AITER operation as ATOM's per-token linear path.
    # Other projections retain the deployment's usual GEMM backend.
    from aiter.ops.triton.gemm.basic.gemm_a8w8 import gemm_a8w8

    return gemm_a8w8(
        x, weight, x_scale.reshape(-1), w_scale.reshape(-1), bias=bias, dtype=dtype
    )


def _muse_qkvg_gemm_flydsl_fake(
    x: torch.Tensor,
    weight_shuffled: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    return torch.empty(
        (x.shape[0], weight_shuffled.shape[0]), dtype=dtype, device=x.device
    )


@torch_compile_guard(gen_fake=_muse_qkvg_gemm_flydsl_fake, mutates_args=[])
def muse_qkvg_gemm_flydsl(
    x: torch.Tensor,
    weight_shuffled: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """FlyDSL preshuffle form of ``muse_qkvg_gemm``: same per-row ``x_scale`` / per-channel
    ``w_scale`` contract over ``weight_shuffled`` = the (16, 16)-preshuffled E4M3 qkvg weight
    from ``qkvg_flydsl.preshuffle_qkvg_weight``; bf16 [M, N] from the public
    ``aiter.ops.gemm_op_a8w8.gemm_a8w8_bpreshuffle`` entry (tuned rows through the strict
    FlyDSL model scope).  The caller only routes here when ``qkvg_flydsl_decision`` accepts; the Triton
    ``muse_qkvg_gemm`` stays the development comparison arm outside strict scope.
    """
    from atom.models.muse_spark.qkvg_flydsl import flydsl_qkvg_gemm

    return flydsl_qkvg_gemm(
        x, weight_shuffled, x_scale, w_scale, bias=bias, dtype=dtype
    )


class MuseUnitScaleLayout(ShuffleLayout):
    tag = "muse-fp8-e4m3fn-unit"

    def scale_fields(self, layers, entry_tokens, num_kv_heads):
        return []


class MuseSwaUnitScaleLayout(MuseUnitScaleLayout):
    """Same bytes as MuseUnitScaleLayout; a different layout *identity* so the sliding-window layers get a pool of their own
    (atom/model_engine/swa_window.py): `KvGeometry` is keyed by the layout, `swa_pool` tells the builder not to price it per block.
    """

    tag = "muse-fp8-e4m3fn-unit-swa"
    swa_pool = True


@triton.jit
def _encode_rows(x, out, scales, width: tl.constexpr, tile: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, tile)
    values = tl.load(x + row * width + col, mask=col < width, other=0).to(tl.float32)
    scale = tl.maximum(tl.div_rn(tl.max(tl.abs(values), axis=0), 448.0), 1e-12)
    codes = tl.clamp(tl.div_rn(values, scale), -448.0, 448.0).to(tl.float8e4nv)
    tl.store(out + row * width + col, codes, mask=col < width)
    tl.store(scales + row, scale)


def encode_rows(x):
    assert x.ndim == 2 and x.dtype == torch.bfloat16
    x = x.contiguous()
    rows, width = x.shape
    out = torch.empty((rows, width), dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
    _encode_rows[(rows,)](x, out, scales, width, triton.next_power_of_2(width))
    return out, scales


# Highest decode / verify row count (B <= 64 at q_len 8) that stays on the fused
# prologue + cache-store and FP8 qkvg paths.  k1_store's prologue kernel and
# encode_verify_qkv address rows in int64 with no small-row limit; the 512 cap
# covers every TP4 decode graph size (c28..c64) without changing the kernels.
FP8_ROWS_MIN = 33
FP8_ROWS_MAX = 512


def fp8_projection_applies(rows, is_prefill):
    return not is_prefill and FP8_ROWS_MIN <= rows <= FP8_ROWS_MAX


@triton.jit
def _scatter_bytes(
    k,
    v,
    k_cache,
    v_cache,
    slots,
    ks0: tl.constexpr,
    vs0: tl.constexpr,
    ks1: tl.constexpr,
    vs1: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    PAGE: tl.constexpr,
    LANES: tl.constexpr,
    TILE: tl.constexpr,
):
    token = tl.program_id(0)
    slot = tl.load(slots + token).to(tl.int64)
    column = tl.arange(0, TILE)
    head = column // DIM
    dim = column % DIM
    block = slot // PAGE
    row = slot % PAGE
    mask = (column < HEADS * DIM) & (slot >= 0)
    code_k = tl.load(k + token * HEADS * DIM + column, mask=mask, other=0)
    code_v = tl.load(v + token * HEADS * DIM + column, mask=mask, other=0)
    p_k = block * ks0 + head * ks1 + (dim // LANES * PAGE + row) * LANES + dim % LANES
    p_v = block * vs0 + head * vs1 + (row // LANES * DIM + dim) * LANES + row % LANES
    tl.store(k_cache + p_k, code_k, mask=mask)
    tl.store(v_cache + p_v, code_v, mask=mask)


def store_muse_fp8(k, v, k_cache, v_cache, slots):
    count, heads, dim = k.shape
    if not count:
        return
    assert k_cache.dtype == v_cache.dtype == torch.float8_e4m3fn
    assert k_cache.ndim == v_cache.ndim == 5 and slots.numel() >= count
    page, lanes = k_cache.shape[-2:]
    assert v_cache.shape[1:] == (heads, page // lanes, dim, lanes)
    # TokenSpeed exposes ordinary torch-E4M3 casts. Copy codes as bytes from
    # here on, including the E4M3 encoding of out-of-range inputs.
    k8 = k.to(k_cache.dtype).contiguous().view(torch.uint8)
    v8 = v.to(v_cache.dtype).contiguous().view(torch.uint8)
    _scatter_bytes[(count,)](
        k8,
        v8,
        k_cache.view(torch.uint8),
        v_cache.view(torch.uint8),
        slots,
        k_cache.stride(0),
        v_cache.stride(0),
        k_cache.stride(1),
        v_cache.stride(1),
        heads,
        dim,
        page,
        lanes,
        triton.next_power_of_2(heads * dim),
    )


@triton.jit
def _bf16_to_e4m3fn_bytes(x):
    # Round BF16 directly to E4M3FN with ties to even. Preserve the sign of
    # zero and NaN. The pinned ROCm PyTorch cast returns signed NaN beyond
    # the 464 midpoint; the midpoint rounds to the even finite code for 448.
    bits = x.to(tl.uint16, bitcast=True).to(tl.int32)
    mag = bits & 0x7FFF
    sign = (bits >> 8) & 0x80
    normal = ((mag + 7 + ((mag >> 4) & 1)) >> 4) - 960
    shift = tl.maximum(1, tl.minimum(8, 125 - (mag >> 7)))
    mantissa = 128 + (mag & 127)
    sub = (mantissa + (1 << (shift - 1)) - 1 + ((mantissa >> shift) & 1)) >> shift
    code = tl.where(mag < 0x3C80, tl.where(mag < 0x3A80, 0, sub), normal)
    return (tl.where(mag > 0x43E8, 127, code) | sign).to(tl.uint8)


@triton.jit
def _muse_verify_qkv_store(
    q,
    k,
    v,
    q8,
    k_cache,
    v_cache,
    slots,
    qs0: tl.constexpr,
    qs1: tl.constexpr,
    qs2: tl.constexpr,
    ks0: tl.constexpr,
    ks1: tl.constexpr,
    ks2: tl.constexpr,
    vs0: tl.constexpr,
    vs1: tl.constexpr,
    vs2: tl.constexpr,
    cache_k0: tl.constexpr,
    cache_k1: tl.constexpr,
    cache_v0: tl.constexpr,
    cache_v1: tl.constexpr,
    QHEADS: tl.constexpr,
    DIM: tl.constexpr,
    PAGE: tl.constexpr,
    LANES: tl.constexpr,
    Q_TILE: tl.constexpr,
    KV_TILE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    qcol = tile * Q_TILE + tl.arange(0, Q_TILE)
    qval = tl.load(q + row * qs0 + (qcol // DIM) * qs1 + (qcol % DIM) * qs2)
    tl.store(q8 + row * QHEADS * DIM + qcol, _bf16_to_e4m3fn_bytes(qval))

    slot = tl.load(slots + row).to(tl.int64)
    col = tile * KV_TILE + tl.arange(0, KV_TILE)
    head, dim = col // DIM, col % DIM
    valid = slot >= 0
    k_val = tl.load(k + row * ks0 + head * ks1 + dim * ks2, mask=valid, other=0)
    v_val = tl.load(v + row * vs0 + head * vs1 + dim * vs2, mask=valid, other=0)
    block, offset = slot // PAGE, slot % PAGE
    k_addr = (
        block * cache_k0
        + head * cache_k1
        + (dim // LANES * PAGE + offset) * LANES
        + dim % LANES
    )
    v_addr = (
        block * cache_v0
        + head * cache_v1
        + (offset // LANES * DIM + dim) * LANES
        + offset % LANES
    )
    tl.store(k_cache + k_addr, _bf16_to_e4m3fn_bytes(k_val), mask=valid)
    tl.store(v_cache + v_addr, _bf16_to_e4m3fn_bytes(v_val), mask=valid)


def encode_verify_qkv(q, k, v, k_cache, v_cache, slots):
    rows, heads, dim = q.shape
    kv_heads = k.shape[1]
    page, lanes = k_cache.shape[-2:]
    assert (heads, kv_heads, dim) == (32, 4, 64)
    assert k.shape == v.shape == (rows, kv_heads, dim)
    assert q.dtype == k.dtype == v.dtype == torch.bfloat16
    assert k_cache.dtype == v_cache.dtype == torch.float8_e4m3fn
    assert k_cache.shape[1:] == (kv_heads, dim // lanes, page, lanes)
    assert v_cache.shape[1:] == (kv_heads, page // lanes, dim, lanes)
    assert slots.ndim == 1 and slots.stride(0) == 1 and slots.numel() >= rows
    q8 = torch.empty((rows, heads, dim), dtype=torch.float8_e4m3fn, device=q.device)
    _muse_verify_qkv_store[(rows, 8)](
        q,
        k,
        v,
        q8.view(torch.uint8),
        k_cache.view(torch.uint8),
        v_cache.view(torch.uint8),
        slots,
        *q.stride(),
        *k.stride(),
        *v.stride(),
        k_cache.stride(0),
        k_cache.stride(1),
        v_cache.stride(0),
        v_cache.stride(1),
        heads,
        dim,
        page,
        lanes,
        256,
        32,
        num_warps=2,
    )
    return q8


def _expand_on_the_fly(meta, k_cache):
    import logging

    from atom.config import get_current_atom_config

    ratio = get_current_atom_config().kv_cache_block_size // k_cache.shape[3]
    src = meta.block_tables
    if not getattr(_expand_on_the_fly, "warned", False):
        _expand_on_the_fly.warned = True
        logging.getLogger("atom").warning(
            "Muse FP8 attention: no builder page table on this metadata; expanding block_tables inline (ok for dummy/warmup only)"
        )
    if ratio == 1:
        return src
    return (
        src.unsqueeze(-1) * ratio
        + torch.arange(ratio, device=src.device, dtype=src.dtype)
    ).reshape(src.shape[0], -1)


class MuseFixedFp8Attention(PagedAttentionImpl):
    def __init__(
        self,
        *args,
        muse_q_scale=None,
        muse_norm_eps=None,
        muse_attn_backend=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        # With the layer's qk scale / norm eps the impl runs the attention prologue itself (see rope_cache):
        # q, k, v arrive as the raw views of the fused projection `qkv`.
        self.muse_q_scale = muse_q_scale
        self.muse_norm_eps = muse_norm_eps
        self.fused_prologue = muse_q_scale is not None
        # "auto" (FlyDSL when eligible, else Triton/Gluon), "flydsl" or "legacy".
        self.attn_backend = flydsl_attn.normalize_attn_backend(muse_attn_backend)
        self._flydsl_entry = (
            None if self.attn_backend == "legacy" else flydsl_attn.load_flydsl_entry()
        )
        # the attention output gate (head RMSNorm x sigmoid) of the call in flight rides in q_scale and is applied here
        self._gate = None
        self._gate_done = False
        if self.kv_cache_dtype != "fp8" or self.kv_scale_float != 1.0:
            raise ValueError("Muse unit-scale E4M3 requires the gfx950 FP8 cache")
        # Development-arm tail-mask/tune hook: the FlyDSL router paths do not
        # call the legacy driver; kept for the dev/draft arms until those arms
        # are removed.
        install_gfx950_fp8_tail_mask()
        # Hybrid KV: a sliding-window layer addresses its own small pool through meta.slot_mapping_swa / meta.page_tables_swa
        self.swa_hybrid = False
        if self.sliding_window > 0:
            try:
                from atom.config import get_current_atom_config
                from atom.model_engine.swa_window import swa_hybrid_enabled

                self.swa_hybrid = swa_hybrid_enabled(get_current_atom_config())
            except Exception:  # no current config (unit tests): single-pool layout
                logging.getLogger("atom").debug(
                    "SWA hybrid KV pool off: no usable ATOM config", exc_info=True
                )
                self.swa_hybrid = False
        self.kv_layout = (
            MuseSwaUnitScaleLayout if self.swa_hybrid else MuseUnitScaleLayout
        )(torch.float8_e4m3fn)
        self.per_token_quant = False
        # The layer's fused-kernel decision (set by MuseSparkTextModel.__init__):
        # whether the packed prologue-store runs its FlyDSL variant; the store
        # itself is bound once to this layer's KV cache, projection and rotary views.
        self.uses_flydsl_prologue_store = False
        self._prologue_store_key = None
        self._prologue_store_plan = None

    def forward(
        self,
        query,
        key,
        value,
        kv_cache=None,
        attn_metadata=None,
        position=None,
        q_scale=None,
        qkv=None,
        output=None,
        **kwargs,
    ):
        """With raw q/k/v views + qkv the op also applies the layer's output gate (head RMSNorm x sigmoid of the gate
        projection, passed in q_scale, which Muse does not otherwise use): in the reduce of the split attention where it
        can, else with `torch.ops.muse_k1.attn_out_gate`.  The result is the gated output either way.
        """
        gate = (
            q_scale
            if (self.fused_prologue and qkv is not None and q_scale is not None)
            else None
        )
        self._gate, self._gate_done = gate, False
        try:
            o = super().forward(
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                position,
                None if gate is not None else q_scale,
                qkv,
                output,
                **kwargs,
            )
            if gate is not None and not self._gate_done:
                o = torch.ops.muse_k1.attn_out_gate(o, gate, self.muse_norm_eps)
        finally:
            self._gate, self._gate_done = None, False
        return o

    def _prologue_store_for(self, cache, qkv, cos, sin):
        """The packed store bound once to this layer's KV cache, projection
        geometry and rotary views (None where they do not fit the kernels).
        They are fixed for the process, so the layout and dtype checks run here
        once at bind; each call then checks only the step's rows and slots."""
        rope = cos is not None
        key = (id(cache.k_cache), id(cache.v_cache), rope)
        if key != self._prologue_store_key:
            from atom.models.muse_spark.k1_store import bind_prologue_store

            self._prologue_store_key = key
            self._prologue_store_plan = bind_prologue_store(
                cache.k_cache,
                cache.v_cache,
                rope,
                self.uses_flydsl_prologue_store,
                qkv,
                cos,
                sin,
            )
        return self._prologue_store_plan

    def rope_cache(self, q, k, v, qkv, position, fwd_ctx):
        # MuseSparkAttention applied QK norm and, where configured, rotary
        # encoding before this layer. It also owns the checkpoint's Q scaling.
        cache = fwd_ctx.kv_cache_data[f"layer_{self.layer_num}"]
        assert cache.k_scale is None and cache.v_scale is None
        meta = fwd_ctx.attn_metadata
        slots = meta.slot_mapping
        if self.swa_hybrid:
            slots = getattr(meta, "slot_mapping_swa", None)
            if (
                slots is None
            ):  # dummy / warm-up metadata without the swa tables: write nowhere (-1 is skipped by the writers)
                slots = torch.full_like(meta.slot_mapping, -1)
        verify = (
            not fwd_ctx.context.is_prefill
            and meta.max_seqlen_q == 8
            and 0 < q.shape[0] <= FP8_ROWS_MAX
            and q.shape[1:] == (32, 64)
            and k.shape[1:] == (4, 64)
            and q.dtype == k.dtype == v.dtype == torch.bfloat16
        )
        if self.fused_prologue and qkv is not None:
            # q, k, v are views of the fused projection; the prologue (qk-norm, q scale, RoPE, v copy) runs here.
            cos = sin = None
            if self.rotary_emb is not None:
                cos = self.rotary_emb.cos_cache.view(
                    self.rotary_emb.cos_cache.shape[0], -1
                )
                sin = self.rotary_emb.sin_cache.view(
                    self.rotary_emb.sin_cache.shape[0], -1
                )
            plan = self._prologue_store_for(cache, qkv, cos, sin)
            if plan is not None:
                rows = qkv.shape[0]
                if verify and q.shape[0] == rows and plan.accepts(qkv, position, slots):
                    q = plan(
                        qkv,
                        position,
                        cos,
                        sin,
                        self.muse_q_scale,
                        self.muse_norm_eps,
                        slots,
                    )
                    self._cache_format = "SHUFFLE"
                    unit = self._pa_decode_bf16_asm_scale
                    return q, k, v, cache.k_cache, cache.v_cache, unit, unit
                # Prefill: the same packed prologue-store writes q8 and the shuffled
                # K/V caches in one kernel instead of attn_prologue -> k/v casts ->
                # scatter -> q cast (5 launches, ~13.4 GiB of extra HBM traffic over
                # 62 layers at M=24k).  Row arithmetic is the head-sharded TP4 Muse
                # layout; anything else falls back to the original chain below.
                prefill_packed = (
                    fwd_ctx.context.is_prefill
                    and not meta.is_mixed
                    and q.shape[0] > 0
                    and rows == q.shape[0]
                    and q.shape[1:] == (32, 64)
                    and k.shape[1:] == (4, 64)
                    and v.shape[1:] == (4, 64)
                    and q.dtype == k.dtype == v.dtype == torch.bfloat16
                )
                if prefill_packed and plan.accepts(qkv, position, slots):
                    q = plan(
                        qkv,
                        position,
                        cos,
                        sin,
                        self.muse_q_scale,
                        self.muse_norm_eps,
                        slots,
                    )
                    self._cache_format = "SHUFFLE"
                    unit = self._pa_decode_bf16_asm_scale
                    return q, k, v, cache.k_cache, cache.v_cache, unit, unit
            q, k, v = torch.ops.muse_k1.attn_prologue(
                qkv, position, cos, sin, self.muse_q_scale, self.muse_norm_eps
            )
            q = q.view(-1, 32, 64)
            k = k.view(-1, 4, 64)
            v = v.view(-1, 4, 64)
        if verify:
            q = encode_verify_qkv(q, k, v, cache.k_cache, cache.v_cache, slots)
        else:
            store_muse_fp8(k, v, cache.k_cache, cache.v_cache, slots)
        self._cache_format = "SHUFFLE"
        unit = self._pa_decode_bf16_asm_scale
        return q, k, v, cache.k_cache, cache.v_cache, unit, unit

    def dispatch_backend(self, fwd_ctx, q, k, v):
        return self._read_fp8_pages

    def _read_fp8_pages(self, q, k, v, k_cache, v_cache, k_scale, v_scale, fwd_ctx):
        meta = fwd_ctx.attn_metadata
        self._reject_per_token_scales_on_unified(k_scale, v_scale, "read")
        # The production gfx950 MHA plan returns prewrite for both full and
        # 2048-wide E4M3 heads: fresh prefill, cached extend, and verification
        # read the stored codes. Context lengths are absolute on the shared pool.
        count = (
            fwd_ctx.context.scheduled_bs
            if fwd_ctx.context.is_prefill
            else meta.context_lens.shape[0]
        )
        out = torch.empty_like(q, dtype=torch.bfloat16)
        self._gate_done = False
        # The gate (head RMSNorm x sigmoid of the layer's gate projection,
        # passed through q_scale) is passed to the FlyDSL router for the
        # kernel to fuse on every covered path (prefill / SW verify / mixed);
        # development-arm legacy calls leave _gate_done False so `forward`
        # applies the standalone epilogue.
        gate = self._gate
        # unified_attention indexes block_table in kernel pages (k_cache.shape[3] tokens); the scheduler's blocks are
        # block_size tokens. The builder keeps a persistent kernel-page table beside block_tables.
        page_tables = getattr(
            meta, "page_tables_swa" if self.swa_hybrid else "page_tables", None
        )
        if page_tables is None:
            # Dummy/warmup metadata: expand on the fly (a graph recorded from here would freeze the table, so say so once).
            page_tables = _expand_on_the_fly(meta, k_cache)
            if self.swa_hybrid:
                page_tables = torch.zeros_like(
                    page_tables
                )  # the SWA pool is not indexed by scheduler block id: read the scratch page
        q8 = q if q.dtype == torch.float8_e4m3fn else q.to(torch.float8_e4m3fn)
        cu_seqlens_q = meta.cu_seqlens_q[: count + 1]
        seqused_k = meta.context_lens[:count]
        window_size = (
            (self.sliding_window - 1, 0) if self.sliding_window > 0 else (-1, -1)
        )
        block_table = page_tables[:count]
        backend = flydsl_attn.normalize_attn_backend(
            getattr(self, "attn_backend", None)
        )
        # Pure decode stays on the legacy arm.  Every other target path
        # (prefill/extend, SW verify q8, full verify q8, mixed) requires the
        # public FlyDSL router in auto/flydsl mode; the router dispatches the
        # full-attention uniform q8 verify to its FlyDSL balanced path (no
        # separate auto balanced branch).
        is_prefill = bool(getattr(fwd_ctx.context, "is_prefill", False))
        is_pure_decode = meta.max_seqlen_q == 1 and not is_prefill
        use_router = backend == "flydsl" or (backend == "auto" and not is_pure_decode)
        if use_router:
            # The public router owns runtime split-KV segments and a persistent
            # partial workspace keyed by (device, current stream, heads).  ATOM's
            # graph capture runs an eager warmup forward on the same capture
            # stream before recording (model_runner.py), so the workspace is
            # allocated outside capture; a cold-capture workspace miss makes the
            # router decline (None or RuntimeError, both reported as
            # FlydslDeclined below) and fails loud (no legacy fallback).
            if hasattr(self, "_flydsl_entry"):
                entry = self._flydsl_entry
            else:
                entry = flydsl_attn.load_flydsl_entry()
            if entry is None:
                raise flydsl_attn.FlydslDeclined(
                    f"Muse attention backend={backend!r} declined: "
                    "aiter public unified_attention router is unavailable"
                )
            fly_kwargs = {
                "q": q8,
                "k": k_cache,
                "v": v_cache,
                "out": out,
                "cu_seqlens_q": cu_seqlens_q,
                "max_seqlen_q": meta.max_seqlen_q,
                "seqused_k": seqused_k,
                "max_seqlen_k": meta.max_seqlen_k,
                "softmax_scale": self.scale,
                "window_size": window_size,
                "block_table": block_table,
                "softcap": 0,
                "q_descale": None,
                "k_descale": k_scale,
                "v_descale": v_scale,
                "sinks": self.sinks,
                "gate": gate,
                "gate_norm_eps": self.muse_norm_eps if gate is not None else None,
            }
            reason = flydsl_attn.flydsl_decline_reason(
                entry, is_prefill=is_prefill, **fly_kwargs
            )
            if reason is not None:
                raise flydsl_attn.FlydslDeclined(
                    f"Muse attention backend={backend!r} declined: {reason}"
                )
            ran = flydsl_attn.run_flydsl_attention(
                entry, is_prefill=is_prefill, **fly_kwargs
            )
            if ran is None:
                raise flydsl_attn.FlydslDeclined(
                    f"Muse attention backend={backend!r}: public router "
                    "declined the call"
                )
            self._gate_done = gate is not None
            return out

        # Explicit development comparison arm only (backend="legacy"): its
        # full-verify path may use the isolated balanced dev arm; auto/flydsl
        # never fall back here.
        from aiter.ops.triton.unified_attention import unified_attention

        if (
            backend == "legacy"
            and not fwd_ctx.context.is_prefill
            and self.sliding_window <= 0
        ):
            # q_len-8 verify over the full-attention layers: work-balanced split (atom/models/muse_spark/balanced_attn.py); False = not a verify batch
            from atom.models.muse_spark.balanced_attn import balanced_verify_attention

            if balanced_verify_attention(
                q8,
                k_cache,
                v_cache,
                out,
                cu_seqlens_q,
                seqused_k,
                meta.max_seqlen_q,
                meta.max_seqlen_k,
                self.scale,
                (-1, -1),
                block_table,
                k_scale,
                v_scale,
                self.sinks,
                gate=gate,
                gate_norm_eps=self.muse_norm_eps,
            ):
                self._gate_done = gate is not None
                return out
        legacy_kwargs = {
            "q": q8,
            "k": k_cache,
            "v": v_cache,
            "out": out,
            "cu_seqlens_q": cu_seqlens_q,
            "seqused_k": seqused_k,
            "max_seqlen_q": meta.max_seqlen_q,
            "max_seqlen_k": meta.max_seqlen_k,
            "softmax_scale": self.scale,
            "causal": True,
            "window_size": window_size,
            "block_table": block_table,
            "softcap": 0,
            "alibi_slopes": None,
            "q_descale": None,
            "k_descale": k_scale,
            "v_descale": v_scale,
            "sinks": self.sinks,
            "shuffled_kv_cache": True,
        }
        # Development arm only: never pass the Muse gate to the Triton/Gluon
        # driver; `forward` applies the gate through the FlyDSL epilogue when
        # _gate_done stays False.
        unified_attention(**legacy_kwargs)
        self._gate_done = False
        return out


_tail_mask_installed = False


def install_gfx950_fp8_tail_mask():
    global _tail_mask_installed
    if _tail_mask_installed:
        return
    from aiter.ops.triton.unified_attention import unified_attention

    from atom.models.muse_spark import gluon, triton

    bindings = unified_attention.__globals__
    kernels = {
        "_unified_attention_kernel_gfx950": gluon._unified_attention_gluon_kernel,
        "kernel_unified_attention": triton.kernel_unified_attention,
    }
    for symbol in kernels:
        if symbol not in bindings:
            raise ValueError("Pinned AITER driver lacks expected kernel " + symbol)
    bindings.update(kernels)
    _install_long_context_verify_split(bindings)
    from atom.models.muse_spark.attn_reduce_tune import install_muse_reduce_tune

    install_muse_reduce_tune(bindings)
    from atom.models.muse_spark.attn_split_tune import install_muse_draft_split

    install_muse_draft_split(bindings)
    _tail_mask_installed = True


# Verify (spec-decode, q_len 8) attention of the full-attention layers over long, ragged contexts.
# aiter sizes the KV split from `num_2d_prgms`, an upper bound that counts every query block of every sequence,
# so at 7-13 sequences it picks 8 / 4 segments (grid of 224 / 208 live programs) and the longest sequence's segment
# decides the kernel time.  64 segments with waves_per_eu=4 (4 waves/EU: the gluon kernel is latency bound at these
# shapes) reduce the longest sequence's segment work.  Only sequences >= 2 and
# only sliding_window <= 0 (the 16 full layers); sliding-window layers, prefill, draft attention and the single
# sequence launch keep aiter's choice.  Numerics: the split changes only the fp32 merge order of the partials.
_LONG_CTX_VERIFY_SEGMENTS = 64
# waves_per_eu 4 caps the kernel at 64 VGPRs but the current kernel needs ~76, so it spilled (rocprof: VGPR 64, scratch 52 B/lane, the balanced
# verify kernel).  3 keeps the kernel in registers (VGPR 76, scratch 0); same instructions and arithmetic, only the register budget changes
# (outputs are bit-identical).
_LONG_CTX_VERIFY_WAVES_PER_EU = 3
_LONG_CTX_VERIFY_MIN_SEQS = 2
_long_ctx_split_logged = False


def _swa_verify_segments(num_seqs, default):
    """KV segments of a sliding-window q_len-8 verify launch (power of two: reduce_segments pads it): measured optimum over the real decode KV sets."""
    if num_seqs <= 4:
        return default
    if num_seqs <= 9:
        return 8
    if num_seqs <= 16:
        return 4
    return 2


def _install_long_context_verify_split(bindings):
    original = bindings["get_unified_attention_config"]
    if getattr(original, "_muse_long_ctx_split", False):
        return

    def get_config(name, params, backend="triton", arch=None):
        config = original(name, params, backend=backend, arch=arch)
        if (
            backend == "gluon"
            and name in ("kv_split", "attn_3d")
            and params.sliding_window <= 0
            and not params.all_decode
            and params.max_seqlen_q == 8
            and params.num_seqs >= _LONG_CTX_VERIFY_MIN_SEQS
            and params.head_size == 64
            and params.num_kv_heads == 4
        ):
            global _long_ctx_split_logged
            if name == "kv_split" and config.get("NUM_SEGMENTS", 1) > 1:
                config["NUM_SEGMENTS"] = max(
                    int(config["NUM_SEGMENTS"]), _LONG_CTX_VERIFY_SEGMENTS
                )
            elif name == "attn_3d":
                config["waves_per_eu"] = _LONG_CTX_VERIFY_WAVES_PER_EU
            if not _long_ctx_split_logged:
                _long_ctx_split_logged = True
                import logging

                logging.getLogger("atom").info(
                    "Muse verify attention: long-context split on (segments>=%d, waves_per_eu=%d) for %d sequences",
                    _LONG_CTX_VERIFY_SEGMENTS,
                    _LONG_CTX_VERIFY_WAVES_PER_EU,
                    params.num_seqs,
                )
        elif (
            backend == "gluon"
            and name == "kv_split"
            and params.sliding_window > 0
            and not params.all_decode
            and params.max_seqlen_q == 8
            and params.head_size == 64
            and params.num_kv_heads == 4
            and getattr(params, "shuffled_kv_cache", False)
        ):
            # Sliding-window verify layers (46 of 62).  aiter's split heuristic picks 2 segments for 10..16 sequences and a much larger split
            # for 17+ (microbench, real KV sets, us per layer: B=10 23.2 -> 17.9, B=13 24.4 -> 19.6, B=28 39.4 -> 26.7; B=7 15.6 -> 14.5).
            config["NUM_SEGMENTS"] = _swa_verify_segments(
                params.num_seqs, int(config["NUM_SEGMENTS"])
            )
        return config

    get_config._muse_long_ctx_split = True
    get_config._original = original
    bindings["get_unified_attention_config"] = get_config


# The row-sharded prefill's layer input in E4M3 for the all-gather and the qkvg projection.
# Per-row scale = max(|row|) / 448 and the E4M3 codes are exactly what ``encode_rows`` produces (the verify step's qkvg path),
# the codes + the fp32 scale of a row travel as one packed byte row [codes | scale | pad to 16 B] so one all-gather carries both.
_PACK_PAD = 16


@triton.jit
def _encode_rows_packed(
    x, out, width: tl.constexpr, ld: tl.constexpr, tile: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, tile)
    values = tl.load(x + row * width + col, mask=col < width, other=0).to(tl.float32)
    scale = tl.maximum(tl.div_rn(tl.max(tl.abs(values), axis=0), 448.0), 1e-12)
    codes = tl.clamp(tl.div_rn(values, scale), -448.0, 448.0).to(tl.float8e4nv)
    tl.store(out + row * ld + col, codes.to(tl.uint8, bitcast=True), mask=col < width)
    tl.store((out + row * ld + width).to(tl.pointer_type(tl.float32)), scale)


def encode_rows_packed(x: torch.Tensor) -> torch.Tensor:
    """bf16 ``[rows, width]`` -> uint8 ``[rows, width + 16]`` = [E4M3 codes | fp32 row scale | pad] (width % 16 == 0)."""
    assert x.ndim == 2 and x.dtype == torch.bfloat16
    x = x.contiguous()
    rows, width = x.shape
    assert width % 16 == 0
    ld = width + _PACK_PAD
    out = torch.empty((rows, ld), dtype=torch.uint8, device=x.device)
    _encode_rows_packed[(rows,)](x, out, width, ld, triton.next_power_of_2(width))
    return out


class Fp8Rows:
    """The gathered layer input of a row-sharded prefill step: E4M3 codes ``[rows, width]`` (a strided view of the gathered packed rows) and
    the fp32 per-row scales ``[rows, 1]``.  Stands in for the bf16 ``x`` of ``MuseSparkAttention.forward_heads``.
    """

    __slots__ = ("codes", "scales", "width")

    def __init__(self, packed_u8: torch.Tensor, rows: int, width: int):
        self.codes = packed_u8[:rows, :width].view(torch.float8_e4m3fn)
        self.scales = (
            packed_u8[:rows, width : width + 4].contiguous().view(torch.float32)
        )
        self.width = width

    @property
    def shape(self):
        return self.codes.shape

    dtype = torch.bfloat16  # the dtype of the activation this replaces


def qkvg_rows_gemm(
    rows: "Fp8Rows", weight_q: torch.Tensor, weight_scales: torch.Tensor
) -> torch.Tensor:
    """``Fp8Rows`` x the E4M3 qkvg weight (per output channel scales, ``encode_rows`` of the bf16 weight) -> bf16 ``[rows, N]``: the same
    products and scales as ``muse_qkvg_gemm`` (hipBLASLt row-wise scaled GEMM here, the Triton a8w8 kernel there; they agree to 1e-5).
    """
    return torch._scaled_mm(
        rows.codes,
        weight_q.t(),
        scale_a=rows.scales,
        scale_b=weight_scales.t(),
        out_dtype=torch.bfloat16,
    )
