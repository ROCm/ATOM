# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

import inspect
import logging
import math
from dataclasses import replace
from functools import cache
from typing import TYPE_CHECKING

import aiter
import torch
from aiter import fused_qk_norm_rope_cache_quant_shuffle
from aiter.jit.utils.chip_info import get_gfx
from aiter.ops.mha import _flash_attn_varlen_forward
from aiter.ops.triton.fused_kv_cache import fused_qk_rope_reshape_and_cache
from aiter.ops.triton.gluon.pa_decode_gluon import pa_decode_gluon_supports_arch
from aiter.ops.triton.unified_attention import unified_attention
from torch import nn

from atom.config import FP4_CACHE_DTYPES, get_current_atom_config
from atom.model_ops import ext_kernels
from atom.model_ops.base_attention import (
    PA_ASM_MAX_QUERY_GROUP_SIZE,
    cp_mha_gather_cache,
    dense_decode_splits,
    flydsl_decode_seqs,
    gluon_decode_over_limit,
    reject_per_token_scales_on_unified,
    run_pa_decode,
    run_pa_fwd_asm,
    window_left,
)
from atom.model_ops.minimax_m3.geometry import SPARSE_BLOCK_SIZE
from atom.model_ops.minimax_m3.index_shards import index_write_slots
from atom.utils import envs
from atom.utils.decorators import mark_trace
from atom.utils.forward_context import ForwardContext, get_forward_context
from atom.utils.tbo.ubatching import tbo_current_ubatch_id

from .attention_mla import MLAModules

if TYPE_CHECKING:
    from atom.model_ops.minimax_m3.sparse_attn import QkvChainCodes
try:
    from aiter import reduce_splitk_partials, splitk_partials
except ImportError:  # not in this aiter; an extension provides it (take_aiter below)
    pass

# names an extension's aiter modules provide (ext_kernels.take_aiter)
ext_kernels.take_aiter(
    globals(),
    "ops.gemm_op_a8w8",
    "reduce_splitk_partials",
    "splitk_partials",
)

logger = logging.getLogger("atom")


def claim_qkv_splitk_partials(qkv: torch.Tensor | None) -> torch.Tensor | None:
    """The fp32 split-K partials a QKV GEMM left unreduced for its consumer
    (`LinearBase.splitk_consumer_max_m`), claimed; None when ``qkv`` holds its
    values. The caller reduces them itself or with ``reduce_splitk_partials``."""
    if qkv is None:
        return None
    return splitk_partials(qkv)


@cache
def _log_once(message: str) -> None:
    logger.info(message)


@cache
def _fly_qk_norm_insert():
    """MiniMax-M3's q / k / index norm + RoPE + NVFP4 insert on its own kernel where
    ATOM_MINIMAX_M3_FLY_QK_NORM is on, else None. Asked once."""
    if not envs.ATOM_MINIMAX_M3_FLY_QK_NORM:
        return None
    from atom.models.minimax_m3.mono.gfx1250.qk_norm_insert import qk_norm_insert

    return qk_norm_insert


@cache
def qkv_gemm_with_insert():
    """MiniMax-M3's QKV GEMM that does that norm, RoPE and insert in its epilogue
    (`qkv_head_norm`), where ATOM_MINIMAX_M3_QKV_HEAD_NORM is on and this host and its
    aiter have it, else None. Asked once."""
    if not envs.ATOM_MINIMAX_M3_QKV_HEAD_NORM:
        return None
    from atom.models.minimax_m3.mono.gfx1250 import qkv_head_norm as host

    return host.qkv_head_norm if host.armed() else None


def aiter_qknorm_takes_partials(qkv: torch.Tensor, partials: torch.Tensor) -> bool:
    """Whether fused_qknorm_idxrqknorm reduces these split-K partials itself
    (it aborts on any it refuses)."""
    row = qkv.shape[-1]
    return (
        qkv.dtype == torch.bfloat16
        and partials.dtype == torch.float32
        and partials.dim() == 3
        and partials.shape[0] in (2, 4, 8)
        and partials.shape[1] >= qkv.shape[0]
        and partials.shape[2] == row
        and partials.stride(2) == 1
        and partials.stride(1) == row
        and partials.stride(0) >= partials.shape[1] * row
        and partials.stride(0) % 4 == 0
        and partials.data_ptr() % 16 == 0
    )


@cache
def use_pa_decode_bf16_asm() -> bool:
    return (
        envs.ATOM_USE_UNIFIED_ATTN
        and not envs.ATOM_FORCE_ATTN_TRITON
        and get_gfx() == "gfx1250"
    )


class PagedAttentionImpl(nn.Module):
    """
    Attention paged implementation
    """

    kv_layout = None  # the pool layout of its pages (a `KvLayout`); None = SHUFFLE
    # Whether forward_impl takes ``quantized_output`` / ``output_scale`` and writes
    # its output there as OCP FP8 plus per-token FP32 descales.
    supports_output_quant = False

    @staticmethod
    def qkv_fields(num_heads, num_kv_heads, head_dim, **kwargs):
        """(heads, head dim) of each column range of the fused qkv, in order."""
        return [(num_heads, head_dim)] + [(num_kv_heads, head_dim)] * 2

    # rope_cache claims the split-K partials of a deferred QKV GEMM
    # (`claim_qkv_splitk_partials`); a subclass overriding it must too, or reset this.
    claims_splitk_partials = True

    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,
        alibi_slopes: list[float] | None,
        sliding_window: int | None = None,
        kv_cache_dtype="bf16",
        logits_soft_cap: float | None = None,
        attn_type=None,
        kv_sharing_target_layer_name: int | None = None,
        layer_num=0,
        mla_modules: MLAModules | None = None,
        sinks: nn.Parameter | None = None,
        rotary_emb: torch.nn.Module | None = None,
        q_norm: torch.nn.Module | None = None,
        k_norm: torch.nn.Module | None = None,
        **kwargs,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        # for upper framework, it uses head_size in built-in methods
        self.head_size = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.alibi_slopes = alibi_slopes
        self.k_cache = self.v_cache = torch.tensor([])
        self.kv_cache_dtype = kv_cache_dtype
        self.logits_soft_cap = logits_soft_cap
        self.max_model_len = 0
        self.k_scale = self.v_scale = None
        self.device = "cuda:" + str(torch.cuda.current_device())
        self.layer_num = layer_num
        self.kv_scale_float = (
            torch.finfo(torch.float8_e4m3fn).max / torch.finfo(aiter.dtypes.fp8).max
            if self.kv_cache_dtype == "fp8"
            else 1.0
        )
        self.kv_scale = torch.tensor(
            self.kv_scale_float, dtype=torch.float32, device=self.device
        )
        # Reuse the KV scale as a 1-D view, created outside CUDA Graph capture.
        self._pa_decode_bf16_asm_scale = self.kv_scale.view(1)
        self.per_token_quant = True
        self.sinks = sinks
        self.sliding_window = sliding_window if sliding_window is not None else -1
        # Fall back to Triton/Gluon for layouts unsupported by AITer PA ASM.
        self.use_triton_attn = (
            envs.ATOM_FORCE_ATTN_TRITON
            or self.sliding_window != -1
            or self.head_dim != 128
        )
        self.rotary_emb = rotary_emb
        self.q_norm = q_norm
        self.k_norm = k_norm
        # Set by the attention backend's build_kv_cache_tensor when KV cache is
        # allocated in flash layout [num_blocks, block_size, num_kv_heads, head_dim]
        # for aiter triton unified_attention. AiterBackend keeps this False.
        self.use_flash_layout = False

        self.supports_quant_query_input = False

    def process_weights_after_loading(self):
        if (
            use_pa_decode_bf16_asm()
            and self.sinks is not None
            and self.sinks.dtype != torch.float32
        ):
            self.sinks.data = self.sinks.data.to(torch.float32).contiguous()

    def _use_asm_cache_layout(
        self,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        *,
        use_triton_attn: bool,
    ) -> bool:
        """Select the native ATOM cache layout.

        Native builders provide a pre-shuffled 5-D cache. A 4-D cache is only
        used by the Triton path and must retain its standard layout.
        """
        return v_cache.dim() == 5 or not use_triton_attn

    def _can_attempt_prefill_sink_asm(self, fwd_ctx: ForwardContext) -> bool:
        if not fwd_ctx.context.is_prefill:
            return False
        if envs.ATOM_FORCE_ATTN_TRITON:
            return False
        if not (self.use_flash_layout or envs.ATOM_USE_UNIFIED_ATTN):
            return False
        attn_metadata = fwd_ctx.attn_metadata
        if attn_metadata is None:
            return False
        if get_gfx() != "gfx1250":
            return False
        if self.head_dim != 64:
            return False
        if self.sinks is None:
            return False
        if self.sliding_window != -1 or self.alibi_slopes is not None:
            return False
        if getattr(attn_metadata, "dropout_p", 0.0) != 0.0:
            return False
        # Prefix-cache hit (has_cached) is supported: prefill_attention gathers
        # the cached+new KV into a dense packed [total_kv, ...] tensor and the
        # gfx1250 sink varlen ASM kernel handles bottom-right causal for
        # sq != sk (chunked-prefill). cu_seqlens_q / cu_seqlens_k carry the
        # per-request new-token vs cached+new lengths, so we no longer require
        # max_seqlen_q == max_seqlen_k.
        return (
            attn_metadata.cu_seqlens_q is not None
            and attn_metadata.cu_seqlens_k is not None
        )

    def _can_use_prefill_sink_asm(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        fwd_ctx: ForwardContext,
    ) -> bool:
        if not self._can_attempt_prefill_sink_asm(fwd_ctx):
            return False
        if (
            q.dtype != torch.bfloat16
            or k.dtype != torch.bfloat16
            or v.dtype != torch.bfloat16
        ):
            return False
        if (
            self.head_dim != 64
            or q.shape[-1] != 64
            or k.shape[-1] != 64
            or v.shape[-1] != 64
        ):
            return False
        if q.shape[0] != k.shape[0] or k.shape[0] != v.shape[0]:
            return False
        return q.shape[1] % k.shape[1] == 0

    def _reject_per_token_scales_on_unified(self, k_scale, v_scale, phase: str):
        reject_per_token_scales_on_unified(self.layer_num, k_scale, v_scale, phase)

    def forward_impl(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        position: torch.Tensor = None,
        q_scale: torch.Tensor = None,
        qkv: torch.Tensor = None,
        quantized_output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
    ):

        fwd_ctx: ForwardContext = get_forward_context()

        # dummy run will skip attention in cuda graph capture phase
        if fwd_ctx.context.is_dummy_run:
            # Release qkv's unreduced split-K partials: nothing reads this output.
            claim_qkv_splitk_partials(qkv)
            if quantized_output is not None:
                from atom.model_ops.base_attention import fill_unit_scale

                quantized_output.zero_()
                fill_unit_scale(output_scale)
                return quantized_output
            o = torch.empty_like(q)
            return o

        o: torch.Tensor
        q = q.view(-1, self.num_heads, self.head_dim)
        k = k.view(-1, self.num_kv_heads, self.head_dim)
        v = v.view(-1, self.num_kv_heads, self.head_dim)

        # rope cache
        q, k, v, k_cache, v_cache, k_scale, v_scale = self.rope_cache(
            q, k, v, qkv, position, fwd_ctx
        )

        attn_impl = self.dispatch_backend(fwd_ctx, q, k, v)
        if quantized_output is None:
            o = attn_impl(q, k, v, k_cache, v_cache, k_scale, v_scale, fwd_ctx)
        else:
            # The FP8 output (`unified_attention_fp8`): only an impl with
            # `supports_output_quant` gets one, and hands it to its backends.
            args = (q, k, v, k_cache, v_cache, k_scale, v_scale, fwd_ctx)
            out = quantized_output.view(-1, self.num_heads, self.head_dim)
            o = attn_impl(*args, quantized_output=out, output_scale=output_scale)

        o = o.view(-1, self.num_heads * self.head_dim)

        return o

    @mark_trace(prefix="rope_cache", torch_compile=False)
    def rope_cache(self, q, k, v, qkv, position, fwd_ctx: ForwardContext):
        attn_metadata = fwd_ctx.attn_metadata
        kv_cache_data = fwd_ctx.kv_cache_data

        k_cache = kv_cache_data[f"layer_{self.layer_num}"].k_cache
        v_cache = kv_cache_data[f"layer_{self.layer_num}"].v_cache
        k_scale = kv_cache_data[f"layer_{self.layer_num}"].k_scale
        v_scale = kv_cache_data[f"layer_{self.layer_num}"].v_scale

        use_triton_attn = self.use_triton_attn

        from atom.model_ops.layernorm import GemmaRMSNorm

        # aiter fused_qknorm_idxrqknorm takes the Gemma q/k norm + RoPE: with the
        # cache insert for decode, before the cache write for long prefill.
        aiter_norm_rope = (
            isinstance(self.q_norm, GemmaRMSNorm)
            and self.k_norm is not None
            and self.rotary_emb is not None
            and qkv is not None
            and self._aiter_gemma_norm_rope(qkv, position, k_cache, v_cache, k_scale)
        )
        aiter_insert = aiter_norm_rope and not fwd_ctx.context.is_prefill
        # Gemma q/k norm, RoPE and the cache write as separate kernels.
        gemma_unfused = (
            not aiter_insert
            and isinstance(self.q_norm, GemmaRMSNorm)
            and (
                q.shape[0]
                > (
                    envs.ATOM_QK_NORM_ROPE_CACHE_FUSION_MAX_TOKENS_AITER
                    if aiter_norm_rope
                    else envs.ATOM_QK_NORM_ROPE_CACHE_FUSION_MAX_TOKENS
                )
                and self._use_asm_cache_layout(
                    k_cache, v_cache, use_triton_attn=use_triton_attn
                )
            )
        )
        # Only the fused Gemma kernels reduce a deferred split-K QKV themselves.
        qkv_partials = claim_qkv_splitk_partials(qkv)
        if qkv_partials is not None and not (
            self.rotary_emb is not None
            and self.k_norm is not None
            and isinstance(self.q_norm, GemmaRMSNorm)
            and not gemma_unfused
            and (not aiter_insert or aiter_qknorm_takes_partials(qkv, qkv_partials))
        ):
            reduce_splitk_partials(qkv, qkv_partials)
            qkv_partials = None

        if (
            self.rotary_emb is not None
            and self.q_norm is not None
            and self.k_norm is not None
        ):
            if isinstance(self.q_norm, GemmaRMSNorm):
                # GemmaRMSNorm (1+w) path — use the Triton fused kernel
                from atom.model_ops.triton_fused_qkv_norm_rope_cache import (
                    triton_fused_norm_rope_cache,
                )

                # qkv is a packed [q, k, v] tensor — split
                q_size = self.num_heads * self.head_dim
                kv_size = self.num_kv_heads * self.head_dim
                q_raw, k_raw, v_raw = torch.split(
                    qkv, [q_size, kv_size, kv_size], dim=-1
                )
            if aiter_insert:
                q, k, v = self._aiter_gemma_norm_rope_cache(
                    qkv,
                    k_raw,
                    v_raw,
                    position,
                    k_cache,
                    v_cache,
                    k_scale,
                    v_scale,
                    attn_metadata,
                    qkv_partials=qkv_partials,
                )
            elif gemma_unfused:
                q, k, v = self._gemma_norm_rope_then_cache(
                    q_raw,
                    k_raw,
                    v_raw,
                    position,
                    k_cache,
                    v_cache,
                    k_scale,
                    v_scale,
                    attn_metadata,
                    qkv=qkv if aiter_norm_rope else None,
                )
            elif isinstance(self.q_norm, GemmaRMSNorm):
                # Reshape V cache to SHUFFLE layout for the Triton kernel
                x = 16 // k_cache.element_size()
                if k_cache.dim() == 5 and v_cache.dim() == 4:
                    n, nh, hd, bs = v_cache.shape
                    v_cache_shuffle = v_cache.view(n, nh, bs // x, hd, x)
                else:
                    v_cache_shuffle = v_cache
                q, k = triton_fused_norm_rope_cache(
                    q_raw,
                    k_raw,
                    v_raw,
                    position,
                    q_norm=self.q_norm,
                    k_norm=self.k_norm,
                    rotary_emb=self.rotary_emb,
                    num_heads=self.num_heads,
                    num_kv_heads=self.num_kv_heads,
                    head_dim=self.head_dim,
                    k_cache=k_cache,
                    v_cache=v_cache_shuffle,
                    k_scale=k_scale,
                    v_scale=v_scale,
                    slot_mapping=attn_metadata.slot_mapping,
                    kv_cache_dtype=self.kv_cache_dtype,
                    qkv_partials=qkv_partials,
                )
                q = q.view(-1, self.num_heads, self.head_dim)
                k = k.view(-1, self.num_kv_heads, self.head_dim)
                v = v_raw.view(-1, self.num_kv_heads, self.head_dim)
            else:
                # Standard RMSNorm — use existing aiter kernel
                # fused_qk_norm_rope_cache_quant_shuffle expects V cache layout
                # [num_blocks, num_kv_heads, block_size//x, head_size, x]
                x = 16 // k_cache.element_size()
                if k_cache.dim() == 5 and v_cache.dim() == 4:
                    n, nh, hd, bs = v_cache.shape
                    v_cache_shuffle = v_cache.view(n, nh, bs // x, hd, x)
                else:
                    v_cache_shuffle = v_cache
                fused_qk_norm_rope_cache_quant_shuffle(
                    q=q,
                    k=k,
                    v=v,
                    num_heads_q=self.num_heads,
                    num_heads_k=self.num_kv_heads,
                    num_heads_v=self.num_kv_heads,
                    head_dim=self.head_dim,
                    eps=self.q_norm.eps,
                    qw=self.q_norm.weight,
                    kw=self.k_norm.weight,
                    cos_sin_cache=self.rotary_emb.cos_sin_cache,
                    is_neox_style=self.rotary_emb.is_neox_style,
                    pos_ids=position,
                    k_cache=k_cache,
                    v_cache=v_cache_shuffle,
                    slot_mapping=attn_metadata.slot_mapping,
                    kv_cache_dtype=(
                        "auto" if self.kv_cache_dtype == "bf16" else self.kv_cache_dtype
                    ),
                    k_scale=k_scale,
                    v_scale=v_scale,
                )

                q = q.view(-1, self.num_heads, self.head_dim)
                k = k.view(-1, self.num_kv_heads, self.head_dim)
                v = v.view(-1, self.num_kv_heads, self.head_dim)
            self._cache_format = "SHUFFLE"
        elif use_triton_attn and self.rotary_emb is not None:
            self.per_token_quant = False
            k_scale = v_scale = self.kv_scale
            if (
                envs.ATOM_USE_UNIFIED_ATTN
                and self.kv_cache_dtype.startswith("fp8")
                and not self._can_attempt_prefill_sink_asm(fwd_ctx)
            ):
                q_out = torch.empty(*q.shape, dtype=k_cache.dtype, device=q.device)
            else:
                q_out = q
            q, k, k_cache, v_cache = fused_qk_rope_reshape_and_cache(
                q,
                k,
                v,
                k_cache,
                v_cache,
                attn_metadata.slot_mapping,
                position,
                self.rotary_emb.cos_cache,
                self.rotary_emb.sin_cache,
                k_scale,
                v_scale,
                self.rotary_emb.is_neox_style,
                flash_layout=self.use_flash_layout,
                apply_scale=self.kv_cache_dtype.startswith("fp8"),
                offs=None,
                q_out=q_out,
                k_out=k,
                output_zeros=False,
            )
            self._cache_format = "NHD"
        else:
            # for asm paged attention
            asm_layout = self._use_asm_cache_layout(
                k_cache, v_cache, use_triton_attn=use_triton_attn
            )
            if self.rotary_emb is not None:
                assert position is not None
                q, k = self.rotary_emb(position, q, k)
            if self.q_norm is not None:
                q = self.q_norm(q)
            if self.k_norm is not None:
                k = self.k_norm(k)
            if self.kv_cache_dtype == "fp8":
                aiter.reshape_and_cache_with_pertoken_quant(
                    k,
                    v,
                    k_cache,
                    v_cache,
                    k_scale,
                    v_scale,
                    attn_metadata.slot_mapping,
                    asm_layout=asm_layout,
                )
            else:
                aiter.reshape_and_cache(
                    k,
                    v,
                    k_cache,
                    v_cache,
                    attn_metadata.slot_mapping,
                    kv_cache_dtype="auto",
                    k_scale=None,
                    v_scale=None,
                    asm_layout=asm_layout,
                )
            self._cache_format = "SHUFFLE" if asm_layout else "NHD"

        # NOTE: on a prefix-cache hit the cached+new KV is gathered into a dense
        # packed tensor inside prefill_attention (the ASM varlen path that needs
        # it). The Triton path reads the paged KV cache directly, so it never
        # gathers. Keeping the gather out of here also means dispatch_backend
        # sees q/k with matching token counts (sq == sk).
        return q, k, v, k_cache, v_cache, k_scale, v_scale

    def _aiter_gemma_norm_rope(self, qkv, position, k_cache, v_cache, k_scale) -> bool:
        """Whether aiter fused_qknorm_idxrqknorm can take the Gemma q/k norm +
        RoPE off the Triton kernel: a contiguous ``[q | k | v]`` row, head_dim
        128, a NeoX RoPE without MRoPE sections over 1-D int64 positions, and a
        5-D SHUFFLE cache, unquantized or per-token FP8. gfx1250 only, the arch
        it was measured on.

        The op aborts on arguments it refuses instead of raising, so whatever
        the KV pool does not already guarantee is checked here."""
        rope = self.rotary_emb
        if self.kv_cache_dtype == "fp8":
            cache_dtype_ok = k_scale is not None
        else:
            cache_dtype_ok = (
                self.kv_cache_dtype == "bf16" and k_cache.dtype == qkv.dtype
            )
        return (
            get_gfx() == "gfx1250"
            and qkv.is_contiguous()
            and qkv.shape[-1]
            == (self.num_heads + 2 * self.num_kv_heads) * self.head_dim
            and self.head_dim == 128
            and self.q_norm.weight.dtype == qkv.dtype
            and self.k_norm.weight.dtype == qkv.dtype
            and position is not None
            and position.dim() == 1
            and position.dtype == torch.int64
            and position.is_contiguous()
            and getattr(rope, "is_neox_style", False)
            and getattr(rope, "mrope_section", None) is None
            and hasattr(rope, "cos_cache")
            and rope.rotary_dim % 8 == 0
            and k_cache.dim() == 5
            and v_cache.dim() == 5
            and cache_dtype_ok
        )

    def _aiter_gemma_norm_rope_cache(
        self,
        qkv,
        k,
        v,
        position,
        k_cache,
        v_cache,
        k_scale,
        v_scale,
        attn_metadata,
        qkv_partials=None,
    ):
        """triton_fused_norm_rope_cache for decode, as one aiter
        fused_qknorm_idxrqknorm insert: q into a new tensor, the normed and roped
        K and V into the cache, with the SHUFFLE layout and per-token FP8 scales
        the Triton kernel writes. ``k`` and ``v`` come back as they were: the
        decode backends read the cache, not these. With ``qkv_partials`` the
        kernel reduces the deferred split-K QKV first, back into ``qkv``."""
        from atom.models.minimax_m3.model import _minimax_m3_cos_sin_cache

        fp8 = self.kv_cache_dtype == "fp8"
        q = torch.empty(
            (qkv.shape[0], self.num_heads * self.head_dim),
            dtype=qkv.dtype,
            device=qkv.device,
        )
        ext_kernels.aiter("ops.fused_qknorm_idxrqknorm").fused_qknorm_idxrqknorm(
            qkv,
            self.q_norm.weight,
            self.k_norm.weight,
            _minimax_m3_cos_sin_cache(self.rotary_emb, qkv),
            position,
            self.num_heads,
            self.num_kv_heads,
            self.rotary_emb.rotary_dim,
            self.q_norm.variance_epsilon,
            slot_mapping=attn_metadata.slot_mapping,
            kv_cache_k=k_cache,
            kv_cache_v=v_cache,
            block_size=k_cache.shape[3],
            q_out=q,
            kv_cache_dtype="fp8" if fp8 else "auto",
            k_scale=k_scale if fp8 else None,
            v_scale=v_scale if fp8 else None,
            asm_layout=True,
            qkv_partials=qkv_partials,
        )
        return (
            q.view(-1, self.num_heads, self.head_dim),
            k.view(-1, self.num_kv_heads, self.head_dim),
            v.view(-1, self.num_kv_heads, self.head_dim),
        )

    def _gemma_norm_rope_then_cache(
        self,
        q,
        k,
        v,
        position,
        k_cache,
        v_cache,
        k_scale,
        v_scale,
        attn_metadata,
        qkv=None,
    ):
        """Unfused twin of triton_fused_norm_rope_cache for long batches.

        The one-kernel version loses at prefill sizes (113 us against 83 us for
        the separate kernels at 16384 tokens, Qwen3.5 TP4 on MI355X), so
        above ATOM_QK_NORM_ROPE_CACHE_FUSION_MAX_TOKENS run them separately:
        Gemma q/k norm in one launch, the Qwen3.5 MRoPE Triton kernel (or the
        module's own rotary when that declines), then the cache write: per-token
        FP8 for an FP8 cache, unquantized otherwise. Same SHUFFLE layout and
        scales the fused kernel writes.

        With ``qkv`` (``_aiter_gemma_norm_rope``), the norm and RoPE are one
        aiter fused_qknorm_idxrqknorm launch instead, q into a new tensor and k
        in place in ``qkv``, above ATOM_QK_NORM_ROPE_CACHE_FUSION_MAX_TOKENS_AITER.
        """
        if qkv is not None:
            from atom.models.minimax_m3.model import _minimax_m3_cos_sin_cache

            q_out = torch.empty(
                (qkv.shape[0], self.num_heads * self.head_dim),
                dtype=qkv.dtype,
                device=qkv.device,
            )
            ext_kernels.aiter("ops.fused_qknorm_idxrqknorm").fused_qknorm_idxrqknorm(
                qkv,
                self.q_norm.weight,
                self.k_norm.weight,
                _minimax_m3_cos_sin_cache(self.rotary_emb, qkv),
                position,
                self.num_heads,
                self.num_kv_heads,
                self.rotary_emb.rotary_dim,
                self.q_norm.variance_epsilon,
                q_out=q_out,
            )
            q = q_out
        else:
            from atom.model_ops.layernorm import DualRMSNorm
            from atom.model_ops.triton_mrope import try_mrope_qk_fused

            if getattr(self, "_dual_qk_norm", None) is None:
                self._dual_qk_norm = DualRMSNorm(
                    self.q_norm,
                    self.k_norm,
                    self.num_heads,
                    self.num_kv_heads,
                    self.head_dim,
                    prefix=f"layer_{self.layer_num}.qk_norm",
                )
            q, k = self._dual_qk_norm(q, k)
            roped = try_mrope_qk_fused(
                self.rotary_emb,
                position,
                q,
                k,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
            )
            q, k = roped if roped is not None else self.rotary_emb(position, q, k)
        q = q.view(-1, self.num_heads, self.head_dim)
        k = k.view(-1, self.num_kv_heads, self.head_dim)
        v = v.view(-1, self.num_kv_heads, self.head_dim)
        if self.kv_cache_dtype == "fp8":
            aiter.reshape_and_cache_with_pertoken_quant(
                k,
                v,
                k_cache,
                v_cache,
                k_scale,
                v_scale,
                attn_metadata.slot_mapping,
                asm_layout=True,
            )
        else:
            aiter.reshape_and_cache(
                k,
                v,
                k_cache,
                v_cache,
                attn_metadata.slot_mapping,
                kv_cache_dtype="auto",
                k_scale=None,
                v_scale=None,
                asm_layout=True,
            )
        return q, k, v

    def _gather_prefix_and_concat_kv(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        k_scale: torch.Tensor,
        v_scale: torch.Tensor,
        attn_metadata,
    ):
        """
        When prefix cache hits, gather full KV (cached + new) from paged cache in
        one pass. New tokens are already written by fused_qk_rope_reshape_and_cache.
        Same flow as gather_kv_b_proj: write new first, then read cached+new together.
        """
        cu_seqlens_k = attn_metadata.cu_seqlens_k
        total_tokens = attn_metadata.total_kv
        num_kv_heads = k.shape[1]
        head_dim = k.shape[2]

        k_full = torch.empty(
            (total_tokens, num_kv_heads, head_dim), dtype=k.dtype, device=k.device
        )
        v_full = torch.empty(
            (total_tokens, num_kv_heads, head_dim), dtype=k.dtype, device=k.device
        )

        # Convert cache for cp_mha_gather_cache
        # The cache format depends on which rope_cache branch wrote the data:
        # - SHUFFLE: fused_qk_norm_rope_cache_quant_shuffle or reshape_and_cache(asm_layout=True)
        #   K [n, nh, hd//x, bs, x], V viewed as [n, nh, bs//x, hd, x]
        # - NHD: fused_qk_rope_reshape_and_cache or reshape_and_cache(asm_layout=False)
        #   K [n, nh, hd//x, bs, x] -> permute to [n, bs, nh, hd], V [n, nh, hd, bs] -> [n, bs, nh, hd]
        use_shuffle = getattr(self, "_cache_format", "SHUFFLE") == "SHUFFLE"
        if k_cache.dim() == 5:
            x = 16 // k_cache.element_size()
            n, nh, _, block_size, _ = k_cache.shape
            if use_shuffle:
                k_cache_gather = k_cache
                v_cache_gather = v_cache.view(n, nh, block_size // x, head_dim, x)
            elif v_cache.dim() == 5:
                # MiMo-V2-Flash per-layer allocator (aiter_attention.py:461) emits
                # v_cache natively as 5D SHUFFLE [n, nh, bs//x, hd, x]; pass through.
                use_shuffle = True
                k_cache_gather = k_cache
                v_cache_gather = v_cache
            else:
                # V is in ASM/NHD format [n, nh, hd, bs], convert to [n, bs, nh, hd]
                k_cache_gather = (
                    k_cache.permute(0, 3, 1, 2, 4)
                    .contiguous()
                    .view(n, block_size, nh, head_dim)
                )
                v_cache_gather = v_cache.permute(0, 3, 1, 2).contiguous()
        else:
            use_shuffle = False
            k_cache_gather = k_cache
            v_cache_gather = v_cache
            block_size = k_cache.shape[1]

        block_tables = attn_metadata.block_tables
        per_token_quant = (
            self.kv_cache_dtype.startswith("fp8")
            and k_scale is not None
            and v_scale is not None
            and k_scale.numel() > 1
            and v_scale.numel() > 1
        )
        cp_mha_gather_cache(
            key_cache=k_cache_gather,
            value_cache=v_cache_gather,
            key=k_full,
            value=v_full,
            block_tables=block_tables,
            k_scales=k_scale,
            v_scales=v_scale,
            cu_seqlens_kv=cu_seqlens_k,
            # Built once per fwd by the prefill builder (same tensor for every
            # layer); a ubatch's with its own metadata.
            batch_id_per_k_token=attn_metadata.batch_id_per_k_token,
            seq_starts=attn_metadata.seq_starts,
            dequant=self.kv_cache_dtype.startswith("fp8"),
            kv_cache_layout="SHUFFLE" if use_shuffle else "NHD",
            total_tokens=total_tokens,
            per_token_quant=per_token_quant,
        )

        return q, k_full, v_full, k_cache, v_cache, k_scale, v_scale

    def _view_v_cache_for_pa_decode_bf16_asm(
        self, v_cache: torch.Tensor, k_cache: torch.Tensor
    ) -> torch.Tensor:
        if v_cache.dim() == 5:
            return v_cache
        n, nh, head_dim, block_size = v_cache.shape
        x = int(k_cache.shape[-1])
        return v_cache.view(n, nh, block_size // x, head_dim, x)

    def _shuffle_v_for_flydsl(self, v_cache, k_cache):
        # FlyDSL on gfx1250 reads a 4D V as the plain layout; this cache is
        # SHUFFLE, so pass its 5D view. gluon takes the 4D view as it always has.
        if pa_decode_gluon_supports_arch() or v_cache.dim() != 4 or k_cache.dim() != 5:
            return v_cache
        return self._view_v_cache_for_pa_decode_bf16_asm(v_cache, k_cache)

    def _flydsl_may_take_decode(self) -> bool:
        """The part of `_flydsl_takes_decode` this layer's configuration
        decides, before the call's shapes."""
        return not (
            envs.ATOM_USE_UNIFIED_ATTN
            or pa_decode_gluon_supports_arch()
            or self.sliding_window > 0
        )

    def decode_reads_ragged_queries(self, max_qlen: int) -> bool:
        """Whether every decode kernel this layer may run at ``max_qlen`` reads
        each sequence's query rows off `cu_seqlens_q`, so sequences of
        different query lengths are safe. `run_pa_decode` (gluon / FlyDSL) and
        the persistent PA kernels lay a sequence's rows ``max_qlen`` apart."""
        runner = self._dispatch_decode(max_qlen)
        if runner == self.paged_attention_asm:
            return True
        if runner == self.paged_attention_unified:
            return not self._flydsl_may_take_decode()
        return False

    def _flydsl_takes_decode(self, q, k_cache, v_cache, attn_metadata) -> bool:
        """Without gluon decode (gfx1250): whether FlyDSL accepts this call.

        ATOM_USE_UNIFIED_ATTN keeps the call on unified_attention.
        """
        if not self._flydsl_may_take_decode():
            return False
        num_seqs = attn_metadata.context_lens.shape[0]
        return bool(
            flydsl_decode_seqs(
                output=q,
                q=q,
                k_cache=k_cache,
                v_cache=self._shuffle_v_for_flydsl(v_cache, k_cache),
                block_tables=attn_metadata.block_tables,
                context_lens=attn_metadata.context_lens,
                max_seqlen_q=attn_metadata.max_seqlen_q,
                max_context_partition_num=dense_decode_splits(
                    num_seqs, k_cache.shape[1]
                ),
                context_partition_size=256,
                compute_type=(
                    torch.bfloat16
                    if self.kv_cache_dtype == "bf16"
                    else aiter.dtypes.fp8
                ),
                q_scale=None,
                alibi_slopes=None,
                sinks=self.sinks,
                sliding_window=self.sliding_window,
                ps=True,
            )
        )

    @mark_trace(prefix="paged_attention_unified", torch_compile=False)
    def paged_attention_unified(
        self, q, k, v, k_cache, v_cache, k_scale, v_scale, fwd_ctx: ForwardContext
    ):
        """Decode through unified_attention: the widest envelope, no q-len cap.

        _dispatch_decode sends every shape here that the paged kernels decline,
        so the per-token check belongs to arriving here rather than to any one
        of the reasons for it.
        """
        attn_metadata = fwd_ctx.attn_metadata
        if self._flydsl_takes_decode(q, k_cache, v_cache, attn_metadata):
            return self.paged_attention_triton(
                q, k, v, k_cache, v_cache, k_scale, v_scale, fwd_ctx
            )
        self._reject_per_token_scales_on_unified(k_scale, v_scale, "decode")

        if envs.ATOM_USE_UNIFIED_ATTN and self.kv_cache_dtype.startswith("fp8"):
            o = torch.empty(*q.shape, dtype=torch.bfloat16, device=q.device)
        else:
            o = torch.empty_like(q)

        left = window_left(self.sliding_window)
        sliding_window = (left, 0) if left >= 0 else (-1, -1)
        unified_attention(
            q,
            k_cache,
            v_cache,
            o,
            cu_seqlens_q=attn_metadata.cu_seqlens_q,
            seqused_k=attn_metadata.context_lens,
            max_seqlen_q=attn_metadata.max_seqlen_q,
            max_seqlen_k=attn_metadata.max_seqlen_k,
            softmax_scale=self.scale,
            causal=True,
            alibi_slopes=None,
            window_size=sliding_window,
            block_table=attn_metadata.block_tables,
            softcap=0,
            q_descale=None,
            k_descale=self.kv_scale,
            v_descale=self.kv_scale,
            sinks=self.sinks,
            shuffled_kv_cache=not self.use_flash_layout,
        )
        return o

    @mark_trace(prefix="paged_attention_triton", torch_compile=False)
    def paged_attention_triton(
        self, q, k, v, k_cache, v_cache, k_scale, v_scale, fwd_ctx: ForwardContext
    ):
        """Decode through ``run_pa_decode``: gluon, or opted-in FlyDSL.

        Callers must have cleared ``gluon_decode_over_limit`` in
        ``_dispatch_decode`` or, on a GPU without gluon, established through
        ``_flydsl_takes_decode`` that FlyDSL accepts the call.
        """

        attn_metadata = fwd_ctx.attn_metadata

        o = torch.empty_like(q)

        num_seqs = attn_metadata.context_lens.shape[0]

        _, num_q_heads_total, _ = q.shape
        _, num_kv_heads, _, _, _ = k_cache.shape
        assert num_q_heads_total % num_kv_heads == 0

        max_context_partition_num = dense_decode_splits(num_seqs, num_kv_heads)

        context_partition_size = 256
        # Left after the split so a sliding-window layer still overrides both.
        if self.sliding_window > 0:
            max_context_partition_num = 1
            context_partition_size = 128

        if k_scale is not None and k_scale.numel() > 1:
            k_scale = k_scale.unsqueeze(-1)
            v_scale = v_scale.unsqueeze(-1)

        compute_type = (
            torch.bfloat16 if self.kv_cache_dtype == "bf16" else aiter.dtypes.fp8
        )
        run_pa_decode(
            output=o,
            q=q,
            k_cache=k_cache,
            v_cache=self._shuffle_v_for_flydsl(v_cache, k_cache),
            context_lens=attn_metadata.context_lens,
            block_tables=attn_metadata.block_tables,
            softmax_scale=self.scale,
            max_seqlen_q=attn_metadata.max_seqlen_q,
            max_context_partition_num=max_context_partition_num,
            context_partition_size=context_partition_size,
            compute_type=compute_type,
            q_scale=None,
            k_scale=None if self.kv_cache_dtype == "bf16" else k_scale,
            v_scale=None if self.kv_cache_dtype == "bf16" else v_scale,
            alibi_slopes=None,
            sinks=self.sinks,
            sliding_window=self.sliding_window,
            ps=True,
            # The capture-owned dense plan, read off the context this call
            # already holds, never the thread-local one: a TBO worker thread
            # that never installed its own shares the other ubatch's. No
            # max_context_length: the block-table bound is the same in graph
            # and eager, so both pick the same kernel specialization.
            work_plan=getattr(attn_metadata, "flydsl_work_plan", None),
        )

        return o

    @mark_trace(prefix="paged_attention_asm", torch_compile=False)
    def paged_attention_asm(
        self, q, k, v, k_cache, v_cache, k_scale, v_scale, fwd_ctx: ForwardContext
    ):
        # run_pa_fwd_asm has no sink support; route sink layers through the
        # Triton/bf16-ASM paths instead of silently dropping the sink.
        if self.sinks is not None:
            raise RuntimeError(
                "paged_attention_asm does not support attention sinks; "
                "use the Triton path (ATOM_FORCE_ATTN_TRITON=1) or the gfx1250 "
                "pa_decode_bf16_asm path for sink layers."
            )

        attn_metadata = fwd_ctx.attn_metadata
        o = run_pa_fwd_asm(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            block_tables=attn_metadata.block_tables,
            context_lens=attn_metadata.context_lens,
            k_scale=k_scale,
            v_scale=v_scale,
            max_qlen=attn_metadata.max_seqlen_q,
            qo_indptr=attn_metadata.cu_seqlens_q,
        )

        return o

    @mark_trace(prefix="paged_attention_persistent_asm", torch_compile=False)
    def paged_attention_persistent_asm(
        self, q, k, v, k_cache, v_cache, k_scale, v_scale, fwd_ctx: ForwardContext
    ):
        attn_metadata = fwd_ctx.attn_metadata

        if self.sinks is None:
            output = torch.empty_like(q)

            aiter.pa_persistent_fwd(
                Q=q,
                K=k_cache,
                V=v_cache,
                output=output,
                max_qlen=attn_metadata.max_seqlen_q,
                qo_indptr=attn_metadata.cu_seqlens_q,
                kv_indptr=attn_metadata.kv_indptr,
                kv_indices=attn_metadata.kv_indices,
                context_lens=attn_metadata.context_lens,
                K_QScale=k_scale,
                V_QScale=v_scale,
                work_indptr=attn_metadata.work_indptr,
                work_info=attn_metadata.work_info_set,
                reduce_indptr=attn_metadata.reduce_indptr,
                reduce_final_map=attn_metadata.reduce_final_map,
                reduce_partial_map=attn_metadata.reduce_partial_map,
                softmax_scale=self.scale,
                mask=1,
            )

            return output
        else:
            batch_size = int(attn_metadata.context_lens.shape[0])
            max_seqlen_q = int(attn_metadata.max_seqlen_q)
            page_size = int(k_cache.shape[3])
            gqa = self.num_heads // self.num_kv_heads

            q_5d = q.view(
                batch_size, max_seqlen_q, self.num_kv_heads, gqa, self.head_dim
            )
            if q_5d.dtype == aiter.dtypes.fp8:
                q_fp8 = q_5d.contiguous()
            else:
                q_fp8 = (q_5d / self.kv_scale_float).to(aiter.dtypes.fp8).contiguous()
            v_cache_5d = self._view_v_cache_for_pa_decode_bf16_asm(v_cache, k_cache)

            output = torch.empty(q_5d.shape, dtype=torch.bfloat16, device=q.device)
            # CUDAGraph decode pads scheduled_bs up to running_bs. PA ASM has no
            # work for padded rows (context_len == 0); zero output so padded rows
            # stay deterministic.
            split_rows = max(
                1,
                int(attn_metadata.reduce_partial_map.numel()) * max_seqlen_q,
            )
            split_o = torch.empty(
                (split_rows, 1, self.num_heads, self.head_dim),
                dtype=torch.float32,
                device=q.device,
            )
            split_lse = torch.empty(
                (split_rows, 1, self.num_heads, 1),
                dtype=torch.float32,
                device=q.device,
            )

            aiter.pa_decode_bf16_asm(
                Q=q_fp8,
                K=k_cache,
                V=v_cache_5d,
                kv_indices=attn_metadata.kv_indices,
                context_lens=attn_metadata.context_lens,
                softmax_scale=self.scale,
                kv_indptr=attn_metadata.kv_indptr,
                gqa=gqa,
                mtp=max_seqlen_q - 1,
                query_scale=self._pa_decode_bf16_asm_scale,
                key_scale=self._pa_decode_bf16_asm_scale,
                value_scale=self._pa_decode_bf16_asm_scale,
                qo_indptr=attn_metadata.cu_seqlens_q,
                work_indptr=attn_metadata.work_indptr,
                work_info=attn_metadata.work_info_set,
                split_o=split_o,
                split_lse=split_lse,
                sink=self.sinks,
                out=output,
            )

            if int(attn_metadata.max_seqlen_k) > page_size:
                final_lse = torch.empty(
                    (q.shape[0], self.num_heads),
                    dtype=torch.float32,
                    device=q.device,
                )
                aiter.pa_reduce_v1(
                    split_o,
                    split_lse,
                    attn_metadata.reduce_indptr,
                    attn_metadata.reduce_final_map,
                    attn_metadata.reduce_partial_map,
                    max_seqlen_q,
                    output.view(q.shape[0], self.num_heads, self.head_dim),
                    final_lse,
                )

            return output.view(q.shape[0], self.num_heads, self.head_dim)

    def _can_use_fp8_prefill_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        fwd_ctx: ForwardContext,
    ) -> bool:
        attn_metadata = fwd_ctx.attn_metadata
        # A prefix-cache hit is allowed: by now k/v hold the gathered cached+new
        # rows, so k can be longer than q, and the asm kernel's bottom-right
        # causal mask handles sq < sk through cu_seqlens_q / cu_seqlens_k.
        return (
            envs.ATOM_AITER_FP8_PREFILL_ATTN
            and get_gfx() == "gfx950"
            and self.head_dim == 256
            and self.kv_cache_dtype.startswith("fp8")
            and self.sliding_window == -1
            and self.sinks is None
            and (self.logits_soft_cap is None or self.logits_soft_cap == 0.0)
            and getattr(attn_metadata, "dropout_p", 0.0) == 0.0
            and k.shape[0] == v.shape[0]
            and q.shape[-1] == k.shape[-1] == v.shape[-1] == 256
        )

    @mark_trace(prefix="prefill_attention", torch_compile=False)
    def prefill_attention(
        self, q, k, v, k_cache, v_cache, k_scale, v_scale, fwd_ctx: ForwardContext
    ):

        # variable lenth attention use key value as input
        attn_metadata = fwd_ctx.attn_metadata
        # Prefix-cache hit: gather cached+new KV from the paged cache into a
        # dense packed [total_kv, ...] tensor (new tokens were already written
        # during rope_cache). The varlen kernel below (FP8 asm or BF16) then
        # attends over the full sequence; cu_seqlens_q / cu_seqlens_k carry the
        # new vs cached+new lengths (sq < sk), handled via bottom-right causal.
        if attn_metadata.has_cached:
            q, k, v, k_cache, v_cache, k_scale, v_scale = (
                self._gather_prefix_and_concat_kv(
                    q, k, v, k_cache, v_cache, k_scale, v_scale, attn_metadata
                )
            )
        if self._can_use_fp8_prefill_attention(q, k, v, fwd_ctx):
            output_dtype = q.dtype
            # On gfx950, kv_scale is 1.0; FMHA requires a 1-D per-tensor scale.
            scale = self.kv_scale.view(1)
            # Use aiter's FMHA v3 varlen dispatcher (ROCm/aiter#4657) instead of
            # flash_attn_varlen_fp8_pertensor_func, which hardcodes return_lse=False
            # and can divert to Triton when ENABLE_CK=0.
            o, _, _, _ = _flash_attn_varlen_forward(
                q.contiguous().to(aiter.dtypes.fp8),
                k.contiguous().to(aiter.dtypes.fp8),
                v.contiguous().to(aiter.dtypes.fp8),
                attn_metadata.cu_seqlens_q,
                attn_metadata.cu_seqlens_k,
                None,
                None,
                attn_metadata.max_seqlen_q,
                attn_metadata.max_seqlen_k,
                attn_metadata.min_seqlen_q,
                0.0,
                self.scale,
                causal=True,
                logits_soft_cap=0.0,
                window_size_left=-1,
                window_size_right=-1,
                sink_size=0,
                bias=None,
                alibi_slopes=None,
                q_descale=scale,
                k_descale=scale,
                v_descale=scale,
                return_lse=False,
                return_softmax=False,
            )
            return o if o.dtype == output_dtype else o.to(output_dtype)

        left = window_left(self.sliding_window)
        sliding_window = (left, 0, 0) if left >= 0 else (-1, -1, 0)
        o = aiter.flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q=attn_metadata.cu_seqlens_q,
            cu_seqlens_k=attn_metadata.cu_seqlens_k,
            max_seqlen_q=attn_metadata.max_seqlen_q,
            max_seqlen_k=attn_metadata.max_seqlen_k,
            min_seqlen_q=attn_metadata.min_seqlen_q,
            dropout_p=attn_metadata.dropout_p,
            softmax_scale=self.scale,
            causal=True,
            window_size=sliding_window,
            sink_ptr=self.sinks,
        )
        return o

    def prefill_attention_triton(
        self, q, k, v, k_cache, v_cache, k_scale, v_scale, fwd_ctx: ForwardContext
    ):
        # unified_attention supports both prefill and decode, over either the 4D
        # flash layout (shuffled_kv_cache=False) or the 5D SHUFFLE layout
        # (shuffled_kv_cache=True):
        #
        # flash    K/V: [num_blocks, block_size, num_kv_heads, head_size]
        # shuffle  K:   [num_blocks, num_kv_heads, head_size // x, block_size, x]
        # shuffle  V:   [num_blocks, num_kv_heads, block_size // x, head_size, x]
        #
        # For pure prefill (no cached tokens), raw key/value are passed as a
        # block_size=1 flash-layout cache with a fake block_table:
        #
        # key:    [num_tokens, 1, num_kv_heads, head_size]
        # value:  [num_tokens, 1, num_kv_heads, head_size]

        attn_metadata = fwd_ctx.attn_metadata

        if envs.ATOM_USE_UNIFIED_ATTN and self.kv_cache_dtype.startswith("fp8"):
            o = torch.empty(*q.shape, dtype=torch.bfloat16, device=q.device)
        else:
            o = torch.empty_like(q)

        left = window_left(self.sliding_window)
        sliding_window = (left, 0) if left >= 0 else (-1, -1)

        # `block_tables` is always populated by TritonMHAMetadataBuilder.
        # For pure prefill (no cached tokens) it is, by default, the fake table
        # built in its `finish_prefill` that maps seq i to token indices
        # [cu_seqlens_k[i], ..., cu_seqlens_k[i+1]-1], paired with raw K/V
        # treated as kv_cache with block_size=1.
        #
        # Under ATOM_USE_UNIFIED_ATTN, `stage_prefill` uploads the real per-seq
        # block_table (`_prefill_block_table_rows`) and reads from KV cache, the new tokens
        # already written into the paged flash-layout cache during rope_cache
        # are read straight from `k_cache`/`v_cache`, identical to the
        # prefix-cache-hit path.
        if envs.ATOM_USE_UNIFIED_ATTN or attn_metadata.has_cached:
            # Only this branch reads the quantized cache; the else below passes
            # raw bf16 K/V, where a per-token scale never reaches the kernel.
            self._reject_per_token_scales_on_unified(k_scale, v_scale, "prefill")
            k_for_attn = k_cache
            v_for_attn = v_cache
            # Reads the paged KV cache, which is 5D SHUFFLE unless the (default)
            # 4D flash layout is in use.
            shuffled_kv_cache = not self.use_flash_layout
        else:
            #   k: [total_tokens, num_kv_heads, head_size]
            #     -> [total_tokens, 1, num_kv_heads, head_size]
            k_for_attn = k.unsqueeze(1)
            v_for_attn = v.unsqueeze(1)
            # Raw K/V is fed as a block_size=1 flash-layout cache, never shuffled.
            shuffled_kv_cache = False

        # Requests this step scheduled: the width prepare_prefill fills in
        # cu_seqlens_q and context_lens before padding the tail to running_bs.
        #
        # context.scheduled_bs is batch.total_seqs_num, while the builder sized
        # these arrays by total_seqs_num_prefill. The two differ only on a batch
        # carrying decode rows, and such a batch leaves total_tokens_num_prefill
        # at 0 -- hence is_prefill False, which is the branch this method is
        # reached from. Every is_prefill batch sets the two counts equal.
        n_seqs = fwd_ctx.context.scheduled_bs
        unified_attention(
            q,
            k_for_attn,
            v_for_attn,
            o,
            # Cut to the requests actually scheduled: the prefill builder pads
            # both of these past them.
            cu_seqlens_q=attn_metadata.cu_seqlens_q[: n_seqs + 1],
            seqused_k=attn_metadata.context_lens[:n_seqs],
            max_seqlen_q=attn_metadata.max_seqlen_q,
            max_seqlen_k=attn_metadata.max_seqlen_k,
            softmax_scale=self.scale,
            causal=True,
            alibi_slopes=None,
            window_size=sliding_window,
            block_table=attn_metadata.block_tables,
            softcap=0,
            q_descale=None,
            k_descale=self.kv_scale,
            v_descale=self.kv_scale,
            sinks=self.sinks,
            shuffled_kv_cache=shuffled_kv_cache,
        )

        return o

    def _dispatch_decode(self, max_qlen: int = 1):
        """Select the coarse decode runner from model shape and configuration.

        Cache-dependent dispatch happens later: on a GPU without gluon,
        ``paged_attention_unified`` hands FlyDSL calls inside its supported
        domain and keeps the rest on unified attention. The vLLM bridge shares
        the constants and predicate, not this order -- its arms differ (no
        unified fallback, no sliding-window arm). Both
        paged kernels stop short of unified, at different points, and drafting
        multiplies the query group into both limits. ASM is the one that must be
        checked here rather than inside its runner: past its envelope
        get_heuristic_kernel silently re-runs with mtp=1, a kernel built for
        another query length, and computes a wrong answer instead of refusing.

        The no-gluon FlyDSL check needs the cache and metadata, which this
        method does not see.
        """
        # Clamped once here so both gates see the same value; the predicate
        # clamps internally too, and a sentinel would otherwise split them.
        max_qlen = max(1, int(max_qlen))
        # No gluon decode (gfx1250): unified, which hands FlyDSL what it takes.
        over_gluon = not pa_decode_gluon_supports_arch() or gluon_decode_over_limit(
            max_qlen, self.num_heads, self.num_kv_heads
        )
        over_asm = (
            max_qlen * (self.num_heads // self.num_kv_heads)
            > PA_ASM_MAX_QUERY_GROUP_SIZE
        )

        # unified takes any shape; the two paged kernels do not. Kept as one
        # expression because a sliding-window layer needs the same answer, and
        # it returns before the env checks below.
        wants_unified = (
            envs.ATOM_USE_UNIFIED_ATTN or self.use_flash_layout or over_gluon
        )

        # Sliding-window layers must use triton (ASM paths don't support it)
        if self.sliding_window != -1:
            return (
                self.paged_attention_unified
                if wants_unified
                else self.paged_attention_triton
            )

        atom_config = get_current_atom_config()

        if envs.ATOM_USE_UNIFIED_ATTN:
            if envs.ATOM_FORCE_ATTN_TRITON:
                return self.paged_attention_unified
            if atom_config.kv_cache_block_size == 256:
                return self.paged_attention_persistent_asm
            return self.paged_attention_unified

        if wants_unified:
            return self.paged_attention_unified
        if self.use_triton_attn:
            return self.paged_attention_triton

        # use_pa_decode_bf16_asm() requires ATOM_USE_UNIFIED_ATTN, which the
        # block above has already returned on, so it cannot be reached here.
        # Only run_pa_fwd_asm is bounded here. The persistent paths above call
        # pa_persistent_fwd / pa_decode_bf16_asm, different kernels with their
        # own tables, so this envelope does not describe them.
        if over_asm:
            return self.paged_attention_triton
        return self.paged_attention_asm

    def dispatch_backend(
        self,
        fwd_ctx: ForwardContext,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ):
        if fwd_ctx.context.is_prefill:
            # q/k/v here still hold only the new tokens (the prefix gather happens
            # inside prefill_attention), so the q.shape[0] == k.shape[0] check in
            # _can_use_prefill_sink_asm is valid.
            if self._can_use_prefill_sink_asm(q, k, v, fwd_ctx):
                return self.prefill_attention
            if envs.ATOM_USE_UNIFIED_ATTN or self.use_flash_layout:
                return self.prefill_attention_triton
            return self.prefill_attention
        attn_metadata = fwd_ctx.attn_metadata
        max_qlen = 1 if attn_metadata is None else attn_metadata.max_seqlen_q
        return self._dispatch_decode(max_qlen)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor = None,
        attn_metadata=None,
        position: torch.Tensor = None,
        q_scale: torch.Tensor | None = None,
        qkv: torch.Tensor = None,
        output: torch.Tensor = None,
        **kwargs,
    ):
        return self.forward_impl(
            q=query,
            k=key,
            v=value,
            position=position,
            q_scale=q_scale,
            qkv=qkv,
        )


class MiniMaxM3DenseAttentionImpl(PagedAttentionImpl):
    """MiniMax-M3's dense attention layers (those its `sparse_attention_freq`
    marks 0; M3's original checkpoints have them): the shared paged attention,
    whose prefill attention, on a prefill padded to a token-graph bucket,
    attends the step's scheduled rows, as the eager step does, and hands the
    bucket back with zeros past them. The cache write before it takes the
    bucket's rows and skips the pads' -1 slots, as on a padded decode step. A
    decode step runs the shared impl's code alone."""

    def _attend_scheduled_rows(self, attend, q, k, v, *args):
        """``attend``, a prefill backend of the shared impl, on the scheduled
        rows of ``q``, ``k`` and ``v``; ``args`` are the caches, their scales
        and the forward context a backend takes after them."""
        rows, height = args[-1].context.scheduled_tokens, q.shape[0]
        if not 0 < rows < height:
            return attend(q, k, v, *args)
        out = attend(q[:rows], k[:rows], v[:rows], *args)
        return torch.cat((out, out.new_zeros((height - rows, *out.shape[1:]))))

    def prefill_attention(self, q, k, v, *args):
        return self._attend_scheduled_rows(super().prefill_attention, q, k, v, *args)

    def prefill_attention_triton(self, q, k, v, *args):
        return self._attend_scheduled_rows(
            super().prefill_attention_triton, q, k, v, *args
        )


# What aiter's fused QK-norm / rope / cache writer calls a cache format (anything
# else it takes as "auto"): ATOM's `fp4` is its "mxfp4". One table for both caches.
_AITER_WRITER_DTYPE = {"fp8": "fp8", "fp4": "mxfp4", "nvfp4": "nvfp4"}


def _step_stage(stage: torch.Tensor, num_tokens: int, page_dim: int) -> torch.Tensor:
    """The leading pages of a token-major staging buffer that a step's
    ``num_tokens`` rows occupy (``page_dim`` is the buffer's page-row axis)."""
    return stage[: -(-num_tokens // stage.shape[page_dim])]


# The full AQ launch's count of bounded waits that gave up, a word a device, where
# the candidate mailbox keeps none (`SparseMHAPagedAttentionImpl._aq_exchange`).
_AQ_TIMEOUTS: dict = {}


def _aq_timeouts(device) -> torch.Tensor:
    key = device.index if device.index is not None else torch.cuda.current_device()
    word = _AQ_TIMEOUTS.get(key)
    if word is None:
        word = _AQ_TIMEOUTS[key] = torch.zeros(1, dtype=torch.int32, device=device)
    return word


class SparseMHAPagedAttentionImpl(PagedAttentionImpl):
    """MiniMax-M3 sparse attention as a first-class ``PagedAttentionImpl``.

    Plugged into the standard ``Attention`` layer via ``impl_cls=`` so it reuses
    the generic per-layer custom op (``unified_attention_with_output_base``, or
    ``unified_attention_fp8`` when ``supports_output_quant`` turns on the FP8
    output) for its torch.compile boundary, and the standard
    ``AiterAttentionMetadataBuilder`` for KV-cache allocation/binding. Only two
    framework hooks are overridden:

    * :meth:`rope_cache` — MiniMax-M3 fused qk-norm + rope + page-16 SHUFFLE
      KV-insert + indexer-key insert (``aiter.fused_qknorm_idxrqknorm`` /
      ``minimax_m3_fused_qknorm_rope_kv_insert_shuffle``). Returns the rotated
      query in the parent's 7-tuple contract and stashes the rotated indexer
      query on ``self._index_q`` for :meth:`dispatch_backend` (the parent tuple
      has no slot for it; per-layer forward is single-threaded behind the op).
    * :meth:`dispatch_backend` — selects the M3 sparse prefill/decode runners
      (index top-k -> page-16 sparse block table -> paged attention), with fp8
      vs bf16 chosen by the KV cache dtype.

    All indexer state (norms, rope, top-k params, index_cache handle) lives on
    this impl instance — the model holds no sparse-attention runtime state.
    """

    is_indexed_sparse_attention = True
    # MiniMax-M3: the model's ``_attn_qout`` turns this on for a layer whose
    # o_proj takes the attention's MXFP8 codes (``attn_qout.oproj_input``); each NVFP4
    # decode call then parks ``(codes, scales, rows)`` in ``oproj_input_result``.
    writes_oproj_input = False
    oproj_input_result = None
    # Decided once the weights are final (`note_score_bound`): whether this layer's
    # scores stay near enough to 0 for P = 2**score, and whether its query then gets
    # the softmax scale.
    _free_p = False
    _scales_query = False
    # What rope_cache's q heads were multiplied by (`_query_gain`), for the attention of
    # the same forward, as `_index_q`; and whether that forward is `forward_rows`'.
    _q_gain = 1.0
    _few_rows = False

    @staticmethod
    def qkv_fields(
        num_heads,
        num_kv_heads,
        head_dim,
        index_head_dim=0,
        skip_index_topk=False,
        **kwargs,
    ):
        fields = PagedAttentionImpl.qkv_fields(num_heads, num_kv_heads, head_dim)
        if skip_index_topk:
            return fields
        # The indexer's queries (one head per kv head), then its one key head.
        return fields + [(num_kv_heads, index_head_dim), (1, index_head_dim)]

    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,
        alibi_slopes: list[float] | None = None,
        sliding_window: int | None = None,
        kv_cache_dtype="bf16",
        logits_soft_cap: float | None = None,
        attn_type=None,
        kv_sharing_target_layer_name: int | None = None,
        layer_num=0,
        mla_modules: MLAModules | None = None,
        sinks: nn.Parameter | None = None,
        rotary_emb: torch.nn.Module | None = None,
        q_norm: torch.nn.Module | None = None,
        k_norm: torch.nn.Module | None = None,
        # --- MiniMax-M3 sparse-attention indexer kwargs (all impl-local) ---
        index_q_norm: torch.nn.Module | None = None,
        index_k_norm: torch.nn.Module | None = None,
        index_rotary_emb: torch.nn.Module | None = None,
        index_head_dim: int = 0,
        topk: int = 0,
        init_blocks: int = 0,
        local_blocks: int = 0,
        skip_index_topk: bool = False,
        sparse_layer_ordinal: int = -1,
        index_cache_dtype: str | None = None,
        **kwargs,
    ):
        super().__init__(
            num_heads=num_heads,
            head_dim=head_dim,
            scale=scale,
            num_kv_heads=num_kv_heads,
            alibi_slopes=alibi_slopes,
            sliding_window=sliding_window,
            kv_cache_dtype=kv_cache_dtype,
            logits_soft_cap=logits_soft_cap,
            attn_type=attn_type,
            kv_sharing_target_layer_name=kv_sharing_target_layer_name,
            layer_num=layer_num,
            mla_modules=mla_modules,
            sinks=sinks,
            rotary_emb=rotary_emb,
            q_norm=q_norm,
            k_norm=k_norm,
            **kwargs,
        )
        # Indexer submodules + top-k parameters (impl-local state).
        self.index_q_norm = index_q_norm
        self.index_k_norm = index_k_norm
        # MiniMax-M3 shares the main rope with the indexer; default to it.
        self.index_rotary_emb = (
            index_rotary_emb if index_rotary_emb is not None else rotary_emb
        )
        self.index_head_dim = index_head_dim
        # Under TP, M3 has one index head per kv head. Under indexer-only CP
        # every rank projects ALL index heads and shards the CONTEXT instead, so
        # the group's world size is the full index-head count. Resolved once
        # here so no per-forward branch reaches the compiled model.
        from atom.distributed.indexer_cp import (
            get_indexer_cp_group,
            get_indexer_cp_rank,
            get_indexer_cp_world_size,
            indexer_cp_enabled,
        )

        self.indexer_cp_group = None
        self.indexer_cp_rank = 0
        self.indexer_cp_world = 1
        if indexer_cp_enabled():
            self.indexer_cp_group = get_indexer_cp_group()
            self.indexer_cp_rank = get_indexer_cp_rank()
            self.indexer_cp_world = get_indexer_cp_world_size()
        self.num_idx_heads = (
            self.indexer_cp_world if self.indexer_cp_group is not None else num_kv_heads
        )
        self.index_q_size = self.num_idx_heads * index_head_dim
        self.topk = topk
        self.init_blocks = init_blocks
        self.local_blocks = local_blocks
        self.skip_index_topk = skip_index_topk
        self.sparse_layer_ordinal = sparse_layer_ordinal
        self.index_cache_dtype = (
            index_cache_dtype if index_cache_dtype is not None else kv_cache_dtype
        )
        # The selection's block-table shape follows the KV layout: one page-128 page a
        # block for MXFP4 KV, the page-16 SHUFFLE defaults otherwise.
        self._select_page_kwargs = {}
        if self.kv_cache_dtype == "fp4":
            from atom.model_ops.minimax_m3.mxfp4_pages import Mxfp4KvLayout
            from atom.model_ops.minimax_m3.sparse_attn_mxfp4 import sparse_pa_mxfp4

            self.kv_layout = Mxfp4KvLayout()

            # here, not per call: it needs FlyDSL, which other caches / families lack
            self._sparse_pa_mxfp4 = sparse_pa_mxfp4
            self._select_page_kwargs = {"pages_per_block": 1, "block_page_stride": 1}
        elif self.kv_cache_dtype == "nvfp4":
            from aiter.ops.flydsl import sparse_pa_nvfp4_decode, sparse_pa_nvfp4_prefill

            from atom.model_ops.minimax_m3.nvfp4_pages import Nvfp4KvLayout

            self.kv_layout = Nvfp4KvLayout()
            # The layer's fp32 global K / V scale, bound with the cache by
            # AiterAttentionMetadataBuilder.build_kv_cache_tensor.
            self.nvfp4_k_scale: torch.Tensor | None = None
            self.nvfp4_v_scale: torch.Tensor | None = None
            # here, not per call: it needs FlyDSL, which other caches / families lack
            from aiter.ops.flydsl.kernels.sparse_pa_nvfp4_decode import (
                decode_select_supported,
            )

            self._sparse_pa_nvfp4_decode = sparse_pa_nvfp4_decode
            self._sparse_pa_nvfp4_prefill = sparse_pa_nvfp4_prefill
            # aiter selects the top-16 inside the attention (ROCm/aiter#8575, merged);
            # the per-step shape gate is _fused_index_select.
            self._decode_select_supported = decode_select_supported
        # The sparse PA writes o_proj's per-token FP8 input itself (aiter #7401)
        # on a GPU without gluon, whose sparse PA is FlyDSL's on every call, and
        # over an FP8 KV cache, the one measured. One KV head: a token's row is
        # then one PA sequence, which its one descale must cover.
        self.supports_output_quant = (
            self.kv_cache_dtype == "fp8"
            and num_kv_heads == 1
            and not pa_decode_gluon_supports_arch()
        )
        # Bound by AiterAttentionMetadataBuilder.build_kv_cache_tensor (Task 6):
        # the page-128 indexer-key cache. None until the runner binds it.
        self.index_cache: torch.Tensor | None = None
        # `--index-cache-dtype fp4`: index_cache is the FP4 payload plane and
        # index_scale its E4M3 scales. With NVFP4 K/V the fused cache write
        # quantizes the key into them itself (aiter's NVFP4 index rows); with
        # FP8/BF16 K/V it lands the step's model-dtype keys in index_stage
        # (token-major, index_stage_slots = identity) and index_fp4_store
        # quantizes them in (minimax_m3/index_fp4.py).
        self.index_scale: torch.Tensor | None = None
        self.index_stage: torch.Tensor | None = None
        self.index_stage_slots: torch.Tensor | None = None
        # The K/V format this layer's pool is built in ("nvfp4", or "" for the
        # cache dtype's own), fixed here: the metadata builder sizes and binds
        # the pool by it (`_module_kinds`), and a forward traced before the
        # cache is bound (torch.compile's, in the warmup run) can branch on it.
        self.kv_format = "nvfp4" if envs.ATOM_M3_SPARSE_KV_NVFP4 else ""
        # ATOM_M3_SPARSE_KV_NVFP4: the bound k/v caches are NVFP4 payload planes
        # and k/v_scale their E4M3 scale planes; the fused qk-norm/rope/cache
        # write quantizes K/V into them (aiter's NVFP4 row layout). Set when
        # the cache is bound.
        self.kv_nvfp4: bool = False
        self._nvfp4_attention_checked = False
        # Optional shared dict bound by the metadata builder. It is scoped to the
        # current sparse metadata object and carries the last full layer top-k.
        self.index_topk_cache_state: dict | None = None
        self._index_q_cache_key_info: tuple | None = None
        # Rotated indexer query produced by rope_cache, consumed (and cleared) by
        # dispatch_backend within the same single-threaded layer forward.
        self._index_q: torch.Tensor | None = None
        # MiniMax-M3 QKV chain: the activation codes this layer's qkv front parked
        # for this forward (`MiniMaxM3SparseAttention.qkv_front`), consumed by the
        # next rope_cache; one slot per TBO micro-batch (two threads run the layer).
        self.qkv_chain_codes: dict[int, QkvChainCodes] = {}
        # ATOM_M3_FUSED_QKV_CHAIN, ATOM_MINIMAX_M3_QKV_HEAD_NORM: the layer's QKV
        # linear (a 1-tuple, set by the model), and the MXFP8 activation's scales
        # between forward_impl and rope_cache of one call.
        self.fused_qkv_linear: tuple | None = None
        # ATOM_M3_L0_AQ: this layer's chain sums its QKV in the plain GEMM's K order (8 splits)
        self.aq_split8 = False
        self._fused_x_scale: torch.Tensor | None = None

    def forward_impl(self, q, k, v, position=None, q_scale=None, qkv=None, **kwargs):
        # An e4m3 `qkv` is the QKV GEMM's MXFP8 input (`fused_qkv_linear`) and
        # `q_scale` its E8M0 scales, for rope_cache; the attention takes no q scale.
        # Set on every call: a dummy run returns before rope_cache consumes it.
        fused = (
            self.fused_qkv_linear is not None
            and qkv is not None
            and qkv.dtype == torch.float8_e4m3fn
        )
        self._fused_x_scale = q_scale if fused else None
        if fused:
            if q_scale is None:
                raise RuntimeError(
                    "an MXFP8 qkv reached the attention without its scales"
                )
            q_scale = None
        return super().forward_impl(
            q, k, v, position=position, q_scale=q_scale, qkv=qkv, **kwargs
        )

    def forward_rows(self, q, k, v, position, qkv, q_scale, rows, mxfp8_out):
        """`forward_impl` of a prefill whose output only ``rows`` read
        (`last_rows.LayerRows`; None: nobody): the cache writes of every row, then the
        block selection and attention of those rows, by the decode's or the prefill's
        kernels as their metadata is. O_proj's MXFP8 input ``(codes, scales)`` with
        ``mxfp8_out``, else the BF16 output, a row of ``rows`` each. ``q_scale`` comes
        with an MXFP8 ``qkv`` only."""
        fwd_ctx = get_forward_context()
        self._fused_x_scale = q_scale
        self._few_rows = True
        try:
            q, k, v, *caches = self.rope_cache(
                q.view(-1, self.num_heads, self.head_dim),
                k.view(-1, self.num_kv_heads, self.head_dim),
                v.view(-1, self.num_kv_heads, self.head_dim),
                qkv,
                position,
                fwd_ctx,
            )
        finally:
            self._few_rows = False
        index_q = self._index_q
        self._index_q = self._index_q_cache_key_info = None
        if rows is None:
            return None
        q = q.index_select(0, rows.index)
        index_q = index_q.index_select(0, rows.index)
        self._stash_index_q(index_q, q.shape[0], index_q.dtype, q.device)
        args = (q, k, v, *caches, replace(fwd_ctx, attn_metadata=rows.metadata))
        prefill = rows.metadata.prefill is not None
        attend = self._sparse_prefill if prefill else self._sparse_decode
        width = self.num_heads * self.head_dim
        if not mxfp8_out:
            return attend(*args).view(-1, width)
        codes = q.new_empty((q.shape[0], width), dtype=aiter.dtypes.fp8)
        scales = q.new_empty((q.shape[0], width // 32), dtype=torch.float8_e8m0fnu)
        attend(*args, quantized_output=codes.view(q.shape), output_scale=scales)
        return codes, scales

    def _aq1_decode(self, num_tokens):
        """(decode metadata, max_seq_len, local) when this step's QKV chain and
        its index scores can run as one launch (``flydsl_aq1``): a decode step of
        one request with ``num_tokens`` query rows, the CP indexer with four index
        heads on FP4 keys; else None. ``local``: a step that scores its own head
        only (the indexer CP gated by context length), which the launch's local
        mode takes (ATOM_M3_AQ_LOCAL), for up to the extension's LOCAL_MAX_REQS
        requests (2 with plugin_poc#422; one without aq_local_rows_supported).
        ATOM_M3_AQ_LOCAL_REQS (N > 0): a local step of at most N requests takes
        the local launch on its own (ATOM_M3_AQ off: the CP steps keep production)."""
        local_reqs = envs.ATOM_M3_AQ_LOCAL_REQS
        if (
            not (envs.ATOM_M3_AQ or local_reqs > 0)
            or self.indexer_cp_group is None
            or self.num_idx_heads != 4
        ):
            return None
        try:
            aq_mod = ext_kernels.load("minimax_m3.gfx1250.aq")
        except ImportError:
            return None
        sm = self._sparse_metadata(get_forward_context())
        decode_md = getattr(sm, "decode", None)
        if decode_md is None or getattr(sm, "prefill", None) is not None:
            return None
        if getattr(decode_md, "index_block_table", None) is not None:
            # a sharded index cache (M3.1 DCP, `index_shards`): the launch writes
            # the index keys at ``slot_mapping`` and scores the K/V block table,
            # not the rank's own index pages
            return None
        local = bool(getattr(sm, "index_local", False))
        if local and not (envs.ATOM_M3_AQ_LOCAL or local_reqs > 0):
            # a step that scores its own head only (indexer CP gated by context
            # length), the local launch switched off: production's chain runs
            return None
        if not local and not envs.ATOM_M3_AQ:
            # an indexer-CP step: the AQ's CP modes only under ATOM_M3_AQ
            # (ATOM_M3_AQ_LOCAL_REQS switches the local steps alone)
            return None
        seq_lens, block_table = decode_md.seq_lens, decode_md.block_table
        if local and local_reqs > 0 and seq_lens.numel() > local_reqs:
            # more requests than ATOM_M3_AQ_LOCAL_REQS: production's chain runs
            return None
        max_query_len = getattr(decode_md, "max_query_len", 1)
        # the requests and rows the launch takes: a local step asks the extension's
        # local check where it has one (several requests: aq_local_rows_supported),
        # else the one-request check
        rows_ok = getattr(aq_mod, "aq_local_rows_supported", None) if local else None
        if rows_ok is not None:
            rows_why = rows_ok(
                num_tokens, self.num_idx_heads, seq_lens.numel(), max_query_len
            )
        else:
            rows_why = aq_mod.aq1_supported(
                num_tokens,
                self.num_idx_heads,
                seq_lens.numel(),
                max_query_len,
                self.num_idx_heads,
            )
        if (
            seq_lens.dtype != torch.int32
            or block_table.dtype != torch.int32
            or block_table.stride(1) != 1
            or not envs.ATOM_M3_CP_SCORE_FLYDSL
            or self.index_cache.dtype != torch.uint8
            or rows_why is not None
        ):
            return None
        return decode_md, int(sm.max_seq_len), local

    def _aq_local(self, num_tokens, device, max_query_len):
        """The output buffers of the local AQ (``flydsl_aq1`` with ``local``: this
        rank's own index head over every block, the selection in the launch, no
        mailbox) when it takes this call, else None. Shapes and the config only,
        so every rank takes the same path. ``ctx_cap``: the context length below
        which a step goes local (`indexer_cp_local_min_ctx`), i.e. the longest
        context the launch can meet."""
        try:
            aq_local_supported = ext_kernels.load(
                "minimax_m3.gfx1250.aq"
            ).aq_local_supported
        except (ImportError, AttributeError):
            # no extension, or one whose AQ launch has no local mode
            return None
        if not self.kv_nvfp4:
            return None
        ctx_cap = int(
            getattr(get_current_atom_config().dcp_config, "indexer_cp_local_min_ctx", 0)
        )
        emit = self._nvfp4_emit_kwargs()
        pages = emit.get("emit_pages_per_block", emit.get("pages_per_block"))
        if (
            not emit["emit_sparse_block_table"]
            or pages is None
            or aq_local_supported(
                self.num_idx_heads,
                self.indexer_cp_rank,
                self.topk,
                max_query_len,
                pages,
                ctx_cap,
            )
            is not None
        ):
            return None
        return dict(
            topk=self.topk,
            init_blocks=self.init_blocks,
            local_keep=self.local_blocks,
            pages_per_block=pages,
            ctx_cap=ctx_cap,
            indices=torch.empty(
                (1, num_tokens, self.topk), dtype=torch.int32, device=device
            ),
            sparse_bt=torch.empty(
                (num_tokens, self.topk), dtype=torch.int32, device=device
            ),
            sparse_ctx=torch.empty((num_tokens,), dtype=torch.int32, device=device),
        )

    def _aq_local_check(self, mine, production) -> None:
        """ATOM_M3_AQ_LOCAL_CHECK: log how the local launch's selection differs
        from production's local top-k (indices, sparse block table, ctx)."""
        import logging

        prod = self._selection_triple(production)
        parts = []
        for name, a, b in zip(("indices", "sparse_bt", "sparse_ctx"), mine, prod):
            if b is None:
                parts.append(f"{name} not emitted by production")
            elif tuple(a.shape) != tuple(b.shape) or a.dtype != b.dtype:
                parts.append(
                    f"{name} shape {tuple(a.shape)} {a.dtype} vs {tuple(b.shape)} {b.dtype}"
                )
            else:
                d = int((a != b).sum().item())
                parts.append(f"{name} {d} / {a.numel()} words differ")
                if d and name == "indices":
                    row = int((a != b).reshape(-1, a.shape[-1]).any(dim=1).nonzero()[0])
                    parts.append(
                        f"first row {row}: mine {a.reshape(-1, a.shape[-1])[row].tolist()} "
                        f"production {b.reshape(-1, b.shape[-1])[row].tolist()}"
                    )
        logging.getLogger("atom").warning(
            "MiniMax-M3 local AQ check (layer %s): %s",
            getattr(self, "layer_num", "?"),
            "; ".join(parts),
        )

    def _aq_exchange(self, num_tokens, max_seq_len, device):
        """The mailbox and output buffers of the full AQ (aiter ``flydsl_aq1``
        with ``exchange``: _cp_index_topk_decode's candidate exchange inside the
        AQ1 launch) when it takes this call: the one-launch exchange's mailbox,
        the NVFP4 page-128 table (one page a block); else None. Every rank takes
        the same path: it depends on the shape only."""
        from atom.distributed.indexer_cp import candidate_mailbox

        try:
            aq_exchange_supported = ext_kernels.load(
                "minimax_m3.gfx1250.aq"
            ).aq_exchange_supported
        except ImportError:
            return None
        mailbox = candidate_mailbox()
        if mailbox is None or not self.kv_nvfp4 or not envs.ATOM_M3_AQ_EXCHANGE:
            return None
        # One wire protocol (2 banks, `(bank * world + rank) * max_rows + row`
        # slots of 64 keys, call tags, the send / recv call counters); the
        # mailboxes differ in their fit test's arguments and in whether they count
        # bounded waits.
        fit = (
            (num_tokens, self.topk)
            if len(inspect.signature(mailbox.fits).parameters) == 2
            else (self.indexer_cp_world, num_tokens, self.topk)
        )
        if not mailbox.fits(*fit):
            return None
        timeouts = getattr(mailbox, "timeouts", None)
        if timeouts is None:
            # a mailbox whose own exchange waits without a bound keeps no count:
            # the launch's bounded waits count in a word of this module's
            timeouts = _aq_timeouts(device)
        emit = self._nvfp4_emit_kwargs()
        # the page count's key: `pages_per_block` here, `emit_pages_per_block` on
        # the branch the launch was written on
        pages = emit.get("emit_pages_per_block", emit.get("pages_per_block"))
        if (
            not emit["emit_sparse_block_table"]
            or pages is None
            or aq_exchange_supported(
                self.num_idx_heads,
                self.indexer_cp_world,
                self.topk,
                max_seq_len,
                num_tokens,
                mailbox.max_rows,
                mailbox.MAX_TOPK,
                pages,
            )
            is not None
        ):
            return None
        return dict(
            peers=mailbox.peers,
            send_calls=mailbox.send_calls,
            recv_calls=mailbox.recv_calls,
            timeouts=timeouts,
            max_rows=mailbox.max_rows,
            slot_keys=mailbox.MAX_TOPK,
            topk=self.topk,
            init_blocks=self.init_blocks,
            local_keep=self.local_blocks,
            pages_per_block=pages,
            indices=torch.empty(
                (1, num_tokens, self.topk), dtype=torch.int32, device=device
            ),
            sparse_bt=torch.empty(
                (num_tokens, self.topk), dtype=torch.int32, device=device
            ),
            sparse_ctx=torch.empty((num_tokens,), dtype=torch.int32, device=device),
        )

    def note_score_bound(self) -> None:
        """Decide what rests on how far from 0 this layer's scores can lie, by its q and k
        norms (`score_bound`): ``p_bf16``, and the softmax scale in the query
        (ATOM_MINIMAX_M3_QKV_SCALED_QUERY). Once the weights are final and outside any
        forward: it waits for the device."""
        self._free_p = self._scales_query = False
        if self.kv_format != "nvfp4" or self.q_norm is None or self.k_norm is None:
            return
        from atom.model_ops.minimax_m3.sparse_attn_nvfp4 import (
            free_p_limit,
            score_bound,
        )

        limit = free_p_limit()
        if limit is None:
            return
        gains = (1.0 + n.weight.data.float() for n in (self.q_norm, self.k_norm))
        bound = score_bound(*gains, self.scale)
        self._free_p = bound <= limit  # False for a NaN
        if self._free_p:
            self._scales_query = envs.ATOM_MINIMAX_M3_QKV_SCALED_QUERY
            _log_once("sparse prefill p_bf16 armed: the layers' scores are bounded")
        else:
            logger.warning(
                "layer %d: attention scores up to 2**%.0f by its q and k norms: p_bf16 "
                "stays off here",
                self.layer_num,
                bound,
            )

    def _query_gain(self, rows: int, fwd_ctx) -> float:
        """What the QKV GEMM multiplies this step's q heads by (ATOM_MINIMAX_M3_QKV_SCALED_QUERY):
        softmax_scale * log2(e) on a prefill whose attention then takes P = 2**score,
        else 1. The attention divides its softmax_scale by the same number
        (`_nvfp4_attention`), so whichever kernel runs computes the same function."""
        if not (
            self._scales_query and fwd_ctx.context.is_prefill and not self._few_rows
        ):
            return 1.0
        from atom.model_ops.minimax_m3.sparse_attn_nvfp4 import runs_v3

        if not runs_v3(rows, self.num_kv_heads):
            return 1.0
        _log_once(
            "ATOM_MINIMAX_M3_QKV_SCALED_QUERY armed: softmax_scale goes into the query"
        )
        return self.scale * math.log2(math.e)

    def _qkv_head_norm(self, codes, x_scale, position, sparse_metadata, q_gain=1.0):
        """The QKV GEMM with this layer's norms, RoPE and inserts in its epilogue
        (`qkv_gemm_with_insert`), which the insert's host side runs in place of its
        own kernel; None: the plain GEMM. ``q_gain``: `_query_gain`."""
        launch = qkv_gemm_with_insert()
        if launch is None or not self.kv_nvfp4 or self.index_scale is None:
            return None
        from atom.models.minimax_m3.model import _minimax_m3_cos_sin_cache

        return launch(
            codes,
            x_scale,
            self.fused_qkv_linear[0],
            _minimax_m3_cos_sin_cache(self.rotary_emb, self.q_norm.weight),
            position,
            num_heads=self.num_heads,
            step=sparse_metadata,
            layer=self.layer_num,
            **({} if q_gain == 1.0 else {"q_gain": q_gain}),
        )

    def _fused_qkv_chain(self, x, x_scale, q, position, k_cache, v_cache, k_scale,
                         v_scale, slot_mapping, index_slot_mapping):  # fmt: skip
        """The QKV GEMM + norm / RoPE + NVFP4 K/V and index inserts in one aiter
        launch, writing what fused_qknorm_idxrqknorm writes; (q_out, index_q), or
        None where the chain does not take the call."""
        mxfp8_qkv_chain_supported = ext_kernels.aiter(
            "ops.flydsl.mxfp8_qkv_rope_nvfp4_gfx1250"
        ).mxfp8_qkv_chain_supported
        mxfp8_qkv_norm_rope_nvfp4_insert = ext_kernels.aiter(
            "ops.flydsl.mxfp8_qkv_rope_nvfp4_gfx1250"
        ).mxfp8_qkv_norm_rope_nvfp4_insert

        self._aq1_scores = None
        linear = self.fused_qkv_linear[0]
        num_tokens = x.shape[0]
        if not (
            self.kv_nvfp4
            and self.index_scale is not None
            and not self.skip_index_topk
            and x_scale.dtype in (torch.float8_e8m0fnu, torch.uint8)
            and linear.weight.dtype == torch.float8_e4m3fn
            and getattr(linear.weight, "is_shuffled", False)
            and getattr(linear, "native_a8_group_rows", None) == 1
            and linear.weight.shape[0]
            == self.num_heads * self.head_dim
            + 2 * self.num_kv_heads * self.head_dim
            + self.index_q_size
            + self.index_head_dim
            and mxfp8_qkv_chain_supported(
                num_tokens,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                self.rotary_emb.rotary_dim,
                x.shape[1],
                num_index_heads=self.num_idx_heads,
            )
        ):
            return None
        from atom.models.minimax_m3.model import _minimax_m3_cos_sin_cache

        q_out = torch.empty(
            (num_tokens, self.num_heads * self.head_dim),
            dtype=torch.bfloat16,
            device=x.device,
        )
        index_q = torch.empty(
            (num_tokens, self.index_q_size), dtype=torch.bfloat16, device=x.device
        )
        aq1 = self._aq1_decode(num_tokens)
        aq_split8 = getattr(self, "aq_split8", False)
        if aq_split8 and (
            aq1 is None or num_tokens > 16 or aq1[0].seq_lens.numel() > 1
        ):
            return None  # the plain GEMM: no other chain has its K order
        exchange = None
        if aq1 is not None and aq1[2]:
            # a local step: the launch's local mode, or production's chain and
            # local top-k where it does not take the call
            # a request's rows, from the step's own shape: num_tokens itself at one
            # request (the value the one-request wiring passes)
            exchange = self._aq_local(
                num_tokens, x.device, num_tokens // aq1[0].seq_lens.numel()
            )
            if exchange is None:
                aq1 = None
        if aq1 is not None:
            # A decode step under the indexer CP (one request; a local step up to the
            # extension's LOCAL_MAX_REQS requests): the chain and this rank's index
            # scores in one launch (the extension's flydsl_aq1, the same bytes); a CP
            # step's scores or exchange selection go to _cp_index_topk_decode, a local
            # step's selection to _sparse_decode.
            flydsl_aq1 = ext_kernels.load("minimax_m3.gfx1250.aq").flydsl_aq1

            decode_md, max_seq_len, aq_local = aq1
            if not aq_local:
                # full AQ: the candidate exchange in the same launch (its
                # selection replaces the scores)
                exchange = self._aq_exchange(num_tokens, max_seq_len, x.device)
            scores = None
            if exchange is None:
                blocks = -(-max_seq_len // 128)
                local = -(-blocks // self.indexer_cp_world)
                scores = torch.empty(
                    (self.num_idx_heads, num_tokens, local),
                    dtype=torch.float32,
                    device=x.device,
                )
            flydsl_aq1(
                x,
                x_scale.view(torch.float8_e8m0fnu),
                linear.weight,
                linear.weight_scale,
                self.q_norm.weight,
                self.k_norm.weight,
                self.index_q_norm.weight,
                self.index_k_norm.weight,
                _minimax_m3_cos_sin_cache(self.rotary_emb, q),
                position,
                slot_mapping,
                # the index keys' slots: ``slot_mapping`` itself here, as a sharded
                # index cache never takes this launch (`_aq1_decode`)
                index_slot_mapping,
                k_cache,
                v_cache,
                k_scale,
                v_scale,
                self.index_cache,
                self.index_scale,
                q_out,
                index_q,
                self.q_norm.variance_epsilon,
                num_index_heads=self.num_idx_heads,
                block_table=decode_md.block_table,
                seq_lens=decode_md.seq_lens,
                max_seq_len=max_seq_len,
                rank=self.indexer_cp_rank,
                world=self.indexer_cp_world,
                # a request's rows, from the step's own shape: num_tokens itself at one
                # request (every CP step and a 1-request local step), as before
                max_query_len=num_tokens // decode_md.seq_lens.numel(),
                sm_scale=self.scale,
                scores=scores,
                exchange=exchange,
                # the launch's local mode is the extension's newer argument: named
                # only on a local step, so an extension without it still serves
                # the CP steps
                **({"local": True} if aq_local else {}),
                **({"split8": True} if aq_split8 else {}),
            )
            self._aq1_scores = (
                index_q.data_ptr(),
                decode_md.block_table.data_ptr(),
                decode_md.seq_lens.data_ptr(),
                scores,
                None
                if exchange is None
                else (
                    exchange["pages_per_block"],
                    (
                        exchange["indices"],
                        exchange["sparse_bt"],
                        exchange["sparse_ctx"],
                    ),
                ),
                aq_local,
            )
            return q_out, index_q
        operands = (
            x,
            x_scale.view(torch.float8_e8m0fnu),
            linear.weight,
            linear.weight_scale,
            self.q_norm.weight,
            self.k_norm.weight,
            self.index_q_norm.weight,
            self.index_k_norm.weight,
            _minimax_m3_cos_sin_cache(self.rotary_emb, q),
            position,
            slot_mapping,
            index_slot_mapping,
            k_cache,
            v_cache,
            k_scale,
            v_scale,
            self.index_cache,
            self.index_scale,
            q_out,
            index_q,
            self.q_norm.variance_epsilon,
        )
        if envs.ATOM_M3_QKV_SCORE:
            # the chain and this rank's index scores in one launch, where it serves
            from atom.model_ops.minimax_m3.indexer_cp_qkv_score import chain_and_score

            if chain_and_score(self, operands, index_q):
                return q_out, index_q
        mxfp8_qkv_norm_rope_nvfp4_insert(*operands, num_index_heads=self.num_idx_heads)
        return q_out, index_q

    @mark_trace(prefix="rope_cache", torch_compile=False)
    def rope_cache(self, q, k, v, qkv, position, fwd_ctx: ForwardContext):
        """MiniMax-M3 fused qk-norm + partial-NeoX-RoPE + page-16 SHUFFLE KV insert
        + indexer-key insert, via ``aiter.fused_qknorm_idxrqknorm``.

        Consumes the packed ``qkv`` tensor laid out as
        ``[q | k | v | index_q | index_k]``. Writes:
          * normed+roped main K/V          -> the K/V cache: SHUFFLE (asm_layout=True),
                                              or one MXFP4 page per (page, kv head)
                                              under ``kv_cache_dtype == "fp4"``
          * normed+roped index_k           -> index_cache (page-128, or FP4 pages)
          * fp8 per-token dequant scales   -> k_scale / v_scale (fp8 SHUFFLE only;
                                              FP4 pages carry their own scales)
        and outputs the normed+roped main ``q`` (returned in the parent 7-tuple)
        and index ``q`` (stashed on ``self._index_q`` for dispatch_backend).

        Returns the parent contract tuple
        ``(q, k, v, k_cache, v_cache, k_scale, v_scale)``. ``k``/``v`` are returned
        unchanged (already inserted into the cache); the sparse backends read the
        cache, not these tensors.
        """
        if self._q_gain != 1.0:  # the last step's
            self._q_gain = 1.0
        if self.qkv_chain_codes:
            codes = self.qkv_chain_codes.pop(tbo_current_ubatch_id(), None)
            if codes is not None:
                return self.rope_cache_chain(q, k, v, codes, position, fwd_ctx)
        attn_metadata = fwd_ctx.attn_metadata
        kv_cache_data = fwd_ctx.kv_cache_data

        # The KV cache is bound by the STANDARD MHA path: page-128 SHUFFLE views
        #   K: [N, nkv, hd//x, 128, x]   V: [N, nkv, 128//x, hd, x]
        #   scale (fp8): [N, nkv, 128]
        # The M3 paged kernels index it as page-16 SHUFFLE (each 128-block is 8
        # contiguous 16-pages, a zero-copy re-view done here, not at bind time). Under
        # `kv_cache_dtype` fp4 the pages are [N, nkv, 8704] uint8 (data + e8m0 scales),
        # under nvfp4 [N, 2 * nkv * 9216] uint8 (K side then V side, data + e4m3 scales);
        # both are used as they are.
        from atom.model_ops.minimax_m3.sparse_attn import to_page16_shuffle

        layer = kv_cache_data[f"layer_{self.layer_num}"]
        if self.kv_nvfp4:
            # the gfx1250 NVFP4 pool: payload and E4M3 scale planes, used as bound
            k_cache, v_cache, k_scale, v_scale = (
                layer.k_cache,
                layer.v_cache,
                layer.k_scale,
                layer.v_scale,
            )
            self._cache_format = "SHUFFLE"
        elif self.kv_cache_dtype in ("fp4", "nvfp4"):
            # nvfp4: one page buffer [K side | V side], k_cache and v_cache are the same
            k_cache, v_cache, k_scale, v_scale = (
                layer.k_cache,
                layer.v_cache,
                None,
                None,
            )
        else:
            k_cache, v_cache, k_scale, v_scale = to_page16_shuffle(
                layer.k_cache, layer.v_cache, layer.k_scale, layer.v_scale
            )
            # the layout the base class's SHUFFLE readers assume (MXFP4 pages are
            # read only by `sparse_pa_mxfp4`, which does not look)
            self._cache_format = "SHUFFLE"

        sparse_metadata = getattr(attn_metadata, "sparse_attention_metadata", None)
        if sparse_metadata is None:
            sparse_metadata = attn_metadata
        slot_mapping = sparse_metadata.slot_mapping
        # A sharded index cache (M3.1 DCP) writes only the keys of blocks this
        # rank owns, at their own slots; else the K/V slots.
        index_slots = index_write_slots(sparse_metadata)
        x_scale, self._fused_x_scale = self._fused_x_scale, None
        gemm = None  # the QKV GEMM with the insert in it, not run yet
        if x_scale is not None:
            # ATOM_M3_FUSED_QKV_CHAIN, ATOM_MINIMAX_M3_QKV_HEAD_NORM: `qkv` is the
            # QKV GEMM's MXFP8 input.
            codes = qkv
            fused = envs.ATOM_M3_FUSED_QKV_CHAIN and self._fused_qkv_chain(
                qkv, x_scale, q, position, k_cache, v_cache, k_scale, v_scale,
                slot_mapping, index_slots,
            )  # fmt: skip
            if fused:
                q_out, index_q = fused
                self._stash_index_q(index_q, x_scale.shape[0], index_q.dtype, q.device)
                q = q_out.view(-1, self.num_heads, self.head_dim)
                return q, k, v, k_cache, v_cache, k_scale, v_scale
            gain = self._query_gain(codes.shape[0], fwd_ctx)
            gemm = self._qkv_head_norm(codes, x_scale, position, sparse_metadata, gain)
            if gemm is None:
                qkv = self.fused_qkv_linear[0](codes, x_scale=x_scale)
            else:
                qkv = gemm.qkv

        # A deferred split-K QKV is contiguous; claim its partials before any copy.
        qkv_partials = claim_qkv_splitk_partials(qkv)
        qkv = qkv.contiguous()
        num_tokens = qkv.shape[0]
        from atom.models.minimax_m3.model import _minimax_m3_cos_sin_cache

        cos_sin_cache = _minimax_m3_cos_sin_cache(self.rotary_emb, qkv)

        is_fp8 = self.kv_cache_dtype == "fp8"
        kv_cache_dtype = _AITER_WRITER_DTYPE.get(self.kv_cache_dtype, "auto")
        # fp8: the fused op computes per-token dynamic quant and writes the
        # per-token dequant scales into k_scale / v_scale (outputs).
        fused_k_scale = k_scale if is_fp8 else None
        fused_v_scale = v_scale if is_fp8 else None
        if self.kv_cache_dtype == "nvfp4":
            # the layer's fp32 [1] global K / V scales, which the reader takes as well
            fused_k_scale, fused_v_scale = self.nvfp4_k_scale, self.nvfp4_v_scale
        fused_index_cache_dtype = (
            "auto"  # no index branch
            if self.skip_index_topk
            else _AITER_WRITER_DTYPE.get(self.index_cache_dtype, "auto")
        )
        index_fp4 = self.index_scale is not None
        # NVFP4 K/V + FP4 index: one launch writes all three in the row layout.
        index_fp4_fused = index_fp4 and self.kv_nvfp4
        fused_index_scale = None
        fused_k_cache, fused_v_cache = k_cache, v_cache
        fused_kv_slot_mapping = slot_mapping
        if index_fp4_fused:
            fused_index_cache = self.index_cache
            fused_index_scale = self.index_scale
            fused_index_cache_dtype = "nvfp4"
            fused_index_slot_mapping = index_slots
        elif index_fp4:
            fused_index_cache = _step_stage(self.index_stage, num_tokens, page_dim=1)
            fused_index_slot_mapping = self.index_stage_slots[:num_tokens]
        else:
            fused_index_cache = self.index_cache
            fused_index_slot_mapping = index_slots

        if self.kv_nvfp4:
            # The gfx1250 NVFP4 pool, written straight: payload [pages, Hkv, 128,
            # D/2] and E4M3 scale planes [pages, Hkv, 128, D/16].
            fused_kv_block_size = k_cache.shape[2]
            kv_cache_dtype = "nvfp4"
            fused_k_scale, fused_v_scale = k_scale, v_scale
        elif self.kv_cache_dtype in FP4_CACHE_DTYPES:
            fused_kv_block_size = SPARSE_BLOCK_SIZE
        else:
            # SHUFFLE page size (== ASM_PAGE_SIZE == 16)
            fused_kv_block_size = k_cache.shape[3]
        # e4m3 (cast as is) for an FP4 index's fp8-q scorer; the top-k reuse key
        # records it, so a reusing layer finds what a producing layer stored
        index_q_dtype = (
            torch.float8_e4m3fn
            if self.index_cache_dtype in FP4_CACHE_DTYPES
            else qkv.dtype
        )

        if self.skip_index_topk and self.kv_cache_dtype not in FP4_CACHE_DTYPES:
            from atom.model_ops.triton_fused_qkv_norm_rope_cache import (
                triton_fused_norm_rope_cache,
            )

            # This path leaves the index columns unread, so it cannot reduce
            # the whole row itself.
            if qkv_partials is not None:
                reduce_splitk_partials(qkv, qkv_partials)

            q_size = self.num_heads * self.head_dim
            kv_size = self.num_kv_heads * self.head_dim
            # The unread index columns trail, except after a Ulysses exchange
            # (`qkv_fields`).
            q_raw, k_raw, v_raw = qkv[..., : q_size + 2 * kv_size].split(
                [q_size, kv_size, kv_size], dim=-1
            )
            q_out, k_out = triton_fused_norm_rope_cache(
                q_raw,
                k_raw,
                v_raw,
                position,
                q_norm=self.q_norm,
                k_norm=self.k_norm,
                rotary_emb=self.rotary_emb,
                num_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
                k_cache=k_cache,
                v_cache=v_cache,
                k_scale=fused_k_scale,
                v_scale=fused_v_scale,
                slot_mapping=slot_mapping,
                kv_cache_dtype=self.kv_cache_dtype,
            )
            q = q_out.view(-1, self.num_heads, self.head_dim)
            k = k_out.view(-1, self.num_kv_heads, self.head_dim)
            v = v_raw.view(-1, self.num_kv_heads, self.head_dim)
            self._stash_index_q(None, num_tokens, index_q_dtype, qkv.device)
            return q, k, v, k_cache, v_cache, k_scale, v_scale

        # MXFP4 KV: an e4m3 q_out makes the kernel write the main q as e4m3 (cast
        # as is, scale 1.0) and no bf16 copy of it, nor write it back into qkv.
        q_out = torch.empty(
            (num_tokens, self.num_heads * self.head_dim),
            dtype=torch.float8_e4m3fn if self.kv_cache_dtype == "fp4" else qkv.dtype,
            device=qkv.device,
        )
        index_q = None
        if not self.skip_index_topk:
            index_q = torch.empty(
                (num_tokens, self.index_q_size),
                dtype=index_q_dtype,
                device=qkv.device,
            )
        if index_fp4_fused and qkv_partials is None and not self.skip_index_topk:
            fly = _fly_qk_norm_insert()
            if fly is not None and fly(
                qkv,
                self.q_norm.weight,
                self.k_norm.weight,
                self.index_q_norm.weight,
                self.index_k_norm.weight,
                cos_sin_cache,
                position,
                fused_kv_slot_mapping,
                fused_index_slot_mapping,
                fused_k_cache,
                fused_v_cache,
                fused_k_scale,
                fused_v_scale,
                fused_index_cache,
                fused_index_scale,
                q_out,
                index_q,
                self.q_norm.variance_epsilon,
                num_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
                num_index_heads=self.num_idx_heads,
                gemm=gemm,
            ):
                if gemm is not None:
                    self._q_gain = gemm.q_gain
                self._stash_index_q(index_q, num_tokens, index_q_dtype, qkv.device)
                q = q_out.view(-1, self.num_heads, self.head_dim)
                return q, k, v, k_cache, v_cache, k_scale, v_scale
        if gemm is not None:
            # declined, so nothing ran yet: the plain GEMM, and then its reader
            qkv = self.fused_qkv_linear[0](codes, x_scale=x_scale)
            return self.rope_cache(q, k, v, qkv, position, fwd_ctx)
        ext_kernels.aiter("ops.fused_qknorm_idxrqknorm").fused_qknorm_idxrqknorm(
            qkv,
            self.q_norm.weight,
            self.k_norm.weight,
            cos_sin_cache,
            position,
            self.num_heads,
            self.num_kv_heads,
            self.rotary_emb.rotary_dim,
            self.q_norm.variance_epsilon,
            self.index_q_norm.weight,
            self.index_k_norm.weight,
            self.num_idx_heads,
            fused_kv_slot_mapping,
            fused_k_cache,
            fused_v_cache,
            None if self.skip_index_topk else fused_index_cache,
            fused_kv_block_size,
            q_out,
            index_q,
            None if self.skip_index_topk else fused_index_slot_mapping,
            kv_cache_dtype=kv_cache_dtype,
            index_cache_dtype=fused_index_cache_dtype,
            k_scale=fused_k_scale,
            v_scale=fused_v_scale,
            asm_layout=not self.kv_nvfp4
            and self.kv_cache_dtype not in FP4_CACHE_DTYPES,
            skip_index_branch=self.skip_index_topk,
            **({} if qkv_partials is None else {"qkv_partials": qkv_partials}),
            **({} if fused_index_scale is None else {"index_scale": fused_index_scale}),
        )
        if index_fp4 and not index_fp4_fused and not self.skip_index_topk:
            from atom.model_ops.minimax_m3.index_fp4 import index_fp4_store

            index_fp4_store(
                self.index_stage.view(-1, self.index_head_dim),
                index_slots,
                self.index_cache,
                self.index_scale,
            )

        q = q_out.view(-1, self.num_heads, self.head_dim)
        self._stash_index_q(index_q, num_tokens, index_q_dtype, qkv.device)
        return q, k, v, k_cache, v_cache, k_scale, v_scale

    def park_qkv_chain_codes(self, codes: "QkvChainCodes") -> None:
        """The qkv front of this layer took the QKV chain: its codes for the next
        rope_cache of the same micro-batch."""
        self.qkv_chain_codes[tbo_current_ubatch_id()] = codes

    def rope_cache_chain(self, q, k, v, codes, position, fwd_ctx: ForwardContext):
        """M3 QKV chain: QKV MXFP8 GEMM + q / k / index norm + RoPE + NVFP4 K / V /
        index-K insert (aiter ``qkv_chain_insert``) on the codes this layer's qkv
        front parked (`park_qkv_chain_codes`); ``q`` / ``k`` / ``v`` are views of
        an uncomputed qkv and are not read.

        Slot contract, narrower than `fused_qknorm_idxrqknorm`'s (any distinct
        slots): the fused insert writes the rows whose slots share one 8-slot
        octet as ONE run of consecutive slots starting at the first row's slot
        (aiter#8607, ``aiter/ops/gemm_a8w8_qkv_front.py``). A gapped mapping
        inside an octet (rows to slots 0 and 2), or one octet reached by two
        separate runs, puts a row in the wrong slot with no error. Slot -1 (a
        padding row) is skipped. ATOM decode meets this: each request's rows
        take consecutive slots of its own blocks and padding rows are -1. A
        slot layout that breaks it must not take the chain (`takes_chain`)."""
        from atom.model_ops.minimax_m3.qkv_chain import qkv_chain_insert
        from atom.models.minimax_m3.model import _minimax_m3_cos_sin_cache

        num_tokens = q.shape[0]
        if codes.codes.shape[0] != num_tokens:
            raise RuntimeError(
                f"qkv chain: parked codes for {codes.codes.shape[0]} rows, "
                f"attention has {num_tokens}"
            )
        layer = fwd_ctx.kv_cache_data[f"layer_{self.layer_num}"]
        k_cache = layer.k_cache
        sparse_metadata = fwd_ctx.attn_metadata.sparse_attention_metadata
        q_out = torch.empty(
            (num_tokens, self.num_heads * self.head_dim),
            dtype=torch.bfloat16,
            device=q.device,
        )
        cos_sin_cache = _minimax_m3_cos_sin_cache(self.rotary_emb, q_out)
        index_q = torch.empty(
            (num_tokens, self.index_q_size), dtype=torch.float8_e4m3fn, device=q.device
        )
        # ATOM's NVFP4 pools as the kernel's page views (same bytes): K side then V side per block, one index page each
        kv_pages = torch.as_strided(
            k_cache,
            (k_cache.shape[0], 2 * self.num_kv_heads, 128, 72),
            (k_cache.stride(0), 128 * 72, 72, 1),
        )
        qkv_chain_insert(
            codes.codes.view(torch.float8_e4m3fn),
            codes.scales,
            codes.weight,
            codes.weight_scale,
            num_tokens,  # positional: aiter dispatches on args[4]
            self.q_norm.weight,
            self.k_norm.weight,
            self.index_q_norm.weight,
            self.index_k_norm.weight,
            cos_sin_cache,
            position,
            sparse_metadata.slot_mapping,
            index_write_slots(sparse_metadata),
            kv_pages,
            self.index_cache.view(-1, 128, 72),
            self.nvfp4_k_scale,
            self.nvfp4_v_scale,
            q_out,
            index_q,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            num_index_heads=self.num_idx_heads,
            eps=self.q_norm.variance_epsilon,
        )
        self._stash_index_q(index_q, num_tokens, torch.float8_e4m3fn, q.device)
        q = q_out.view(-1, self.num_heads, self.head_dim)
        return q, k, v, k_cache, layer.v_cache, None, None

    def _stash_index_q(self, index_q, num_tokens, index_q_dtype, device) -> None:
        """Keep the rotated indexer query for dispatch_backend (same-forward,
        single-threaded; cleared after the sparse backend consumes it). A top-k
        reusing layer has none: only what its top-k reuse key records."""
        if index_q is None:
            self._index_q = None
            self._index_q_cache_key_info = (
                (num_tokens, self.num_idx_heads, self.index_head_dim),
                index_q_dtype,
                device,
            )
            return
        self._index_q = index_q.view(-1, self.num_idx_heads, self.index_head_dim)
        self._index_q_cache_key_info = (
            tuple(self._index_q.shape),
            self._index_q.dtype,
            self._index_q.device,
        )

    def dispatch_backend(
        self,
        fwd_ctx: ForwardContext,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ):
        """Return the MiniMax-M3 sparse backend callable matching the parent
        contract ``fn(q, k, v, k_cache, v_cache, k_scale, v_scale, fwd_ctx)``,
        plus the optional ``quantized_output=`` / ``output_scale=`` keywords
        ``forward_impl`` adds only when the layer takes the FP8 output.

        Prefill and decode both: select per-(token/request) top-k index blocks
        (fusing the page-16 sparse block-table emit), then run the selected
        paged-attention backend over the cache (SHUFFLE, or the MXFP4 pages through
        ``sparse_pa_mxfp4``). fp8 vs bf16 follows the
        cache dtype inside the runners. Consumes ``self._index_q`` from rope_cache.
        """
        if fwd_ctx.context.is_prefill:
            return self._sparse_prefill
        return self._sparse_decode

    def decode_reads_ragged_queries(self, max_qlen: int) -> bool:
        """No: the sparse decode (top-k and attention) takes one
        ``max_query_len`` for every sequence."""
        return False

    def _nvfp4_attention(
        self,
        q,
        k_cache,
        k_scale,
        v_cache,
        v_scale,
        topk_idx,
        block_table,
        row_req,
        row_seq,
        page_table,
        plan_step_owner=None,
        plan_cache_owner=None,
        quantized_output=None,
        output_scale=None,
        quantized_direct=True,
        rows_per_request=0,
    ):
        from atom.model_ops.minimax_m3.sparse_attn_nvfp4 import (
            check_nvfp4_sparse_attention,
            nvfp4_sparse_attention,
        )

        if not self._nvfp4_attention_checked:
            check_nvfp4_sparse_attention(
                q, k_cache, k_scale, v_cache, v_scale, topk_idx
            )
            self._nvfp4_attention_checked = True
        return nvfp4_sparse_attention(
            q,
            k_cache,
            k_scale,
            v_cache,
            v_scale,
            topk_idx,
            block_table,
            row_req,
            row_seq,
            # A query with a factor in it (`_query_gain`): the rest of the scale.
            self.scale if self._q_gain == 1.0 else self.scale / self._q_gain,
            page_table=page_table,
            plan_step_owner=plan_step_owner,
            plan_cache_owner=plan_cache_owner,
            quantized_output=quantized_output,
            output_scale=output_scale,
            quantized_direct=quantized_direct,
            rows_per_request=rows_per_request,
            bounded=self._free_p,
        )

    def _nvfp4_emit_kwargs(self) -> dict:
        """Selector kwargs for the NVFP4 attention's page table: the page-128
        table of `nvfp4_page_table`, emitted by the launch that selects
        (gfx1250). gfx950's attention reads the top-k ids: no table."""
        from atom.model_ops.minimax_m3.index_topk import NVFP4_PAGES_PER_BLOCK
        from atom.model_ops.minimax_m3.sparse_attn_nvfp4 import (
            reads_page_table,
        )

        if not reads_page_table():
            return {"emit_sparse_block_table": False}
        return {
            "emit_sparse_block_table": True,
            "pages_per_block": NVFP4_PAGES_PER_BLOCK,
            "block_page_stride": NVFP4_PAGES_PER_BLOCK,
        }

    def _select_kwargs(self) -> dict:
        """Every selector's emitted-table keywords: the gfx1250 NVFP4 pool's
        page-128 table (`_nvfp4_emit_kwargs`); none for the NVFP4 page cache,
        whose attention reads the logical block ids; else the page-16 SHUFFLE
        or MXFP4 page table (`_select_page_kwargs`)."""
        if self.kv_nvfp4:
            return self._nvfp4_emit_kwargs()
        return {
            "emit_sparse_block_table": self.kv_cache_dtype != "nvfp4",
            **self._select_page_kwargs,
        }

    def _fused_verify_topk(self, index_q, max_query_len: int) -> bool:
        """Decode score + top-k in one fused kernel: NVFP4 KV and FP4 index (the
        attention then needs top-k ids only), and the kernel's own shape and
        batch-size bounds."""
        if not (
            self.kv_nvfp4
            and self.index_scale is not None
            and self.indexer_cp_group is None
        ):
            return False
        from atom.model_ops.minimax_m3.nvfp4_kernels.nvfp4 import Nvfp4Cache
        from atom.model_ops.minimax_m3.nvfp4_kernels.verify_topk import (
            can_fuse_verify_topk,
        )
        from atom.model_ops.minimax_m3.sparse_attn import SPARSE_BLOCK_SIZE

        return can_fuse_verify_topk(
            index_q,
            Nvfp4Cache(payload=self.index_cache, scales=self.index_scale),
            max_query_len,
            self.topk,
            self.local_blocks,
            SPARSE_BLOCK_SIZE,
            SPARSE_BLOCK_SIZE,
        )

    def _sparse_metadata(self, fwd_ctx: ForwardContext):
        attn_metadata = fwd_ctx.attn_metadata
        sm = getattr(attn_metadata, "sparse_attention_metadata", None)
        return sm if sm is not None else attn_metadata

    def _row_map(self, metadata, key: tuple, compute):
        """The NVFP4 row map (row -> request, causal length) of this forward,
        computed by its first sparse layer and reused by the later ones. A layer
        number at or below the one that stored it means a new forward (or a
        graph capture after a warmup on the same metadata): recompute."""
        entry = getattr(metadata, "_nvfp4_row_map", None)
        if entry is not None and entry[0] < self.layer_num and entry[1] == key:
            return entry[2]
        rows = compute()
        metadata._nvfp4_row_map = (self.layer_num, key, rows)
        return rows

    def _decode_score_plan(self, decode_md):
        """This layer's handle on the forward's shared FlyDSL decode-scorer
        plan (``ATOM_M3_DECODE_INDEX_SHARED_PLAN``), None when off."""
        if not envs.ATOM_M3_DECODE_INDEX_SHARED_PLAN:
            return None
        from atom.model_ops.minimax_m3.index_topk import DecodeScorePlan

        return DecodeScorePlan(decode_md, self.layer_num)

    def _topk_cache_state(self, sparse_metadata):
        if self.index_topk_cache_state is None:
            return None
        state = getattr(sparse_metadata, "_index_topk_cache_state", None)
        if state is None:
            state = {}
            sparse_metadata._index_topk_cache_state = state
        return state

    def _topk_cache_key(
        self,
        mode: str,
        index_q: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        max_query_len: int,
        max_seq_len: int,
    ) -> tuple:
        if index_q is None:
            if self._index_q_cache_key_info is None:
                raise RuntimeError(
                    "MiniMax-M3 index cache key missing index_q metadata"
                )
            index_q_shape, index_q_dtype, index_q_device = self._index_q_cache_key_info
        else:
            index_q_shape = tuple(index_q.shape)
            index_q_dtype = index_q.dtype
            index_q_device = index_q.device
        return (
            mode,
            index_q_shape,
            index_q_dtype,
            index_q_device,
            tuple(block_table.shape),
            tuple(block_table.stride()),
            tuple(seq_lens.shape),
            self.topk,
            self.init_blocks,
            self.local_blocks,
            self.num_kv_heads,
            max_query_len,
            max_seq_len,
            # index_q_shape already separates CP (T,4,128) from TP (T,1,128),
            # but the arm is what decides the value's meaning; keep it explicit.
            # A CP layer's TP-local step keys (T,4,128) too, taken before its
            # head slice: its mode tells it apart ("decode_local").
            self.indexer_cp_group is not None,
        )

    def _load_cached_topk(self, sparse_metadata, key: tuple):
        if not self.skip_index_topk:
            return None
        state = self._topk_cache_state(sparse_metadata)
        if state is None:
            return None
        entry = state.get("topk")
        if entry is None or entry.get("key") != key:
            return None
        return entry["value"]

    def _store_cached_topk(self, sparse_metadata, key: tuple, value: tuple):
        state = self._topk_cache_state(sparse_metadata)
        if state is not None:
            state["topk"] = {
                "key": key,
                "value": value,
                "layer_num": self.layer_num,
                "sparse_layer_ordinal": self.sparse_layer_ordinal,
            }

    def _index_scorer(self, sparse_metadata):
        """The step's FP4 index scorer record, None for any other index cache; a layer
        of an FP4 index whose metadata has none raises (Triton would read uint8 pages).
        """
        if self.index_cache_dtype not in FP4_CACHE_DTYPES:
            return None
        if sparse_metadata.index_scorer is None:
            raise ValueError(
                "the FP4 index cache needs the step's index_scorer on the sparse "
                "metadata"
            )
        return sparse_metadata.index_scorer

    def _selection_triple(self, selected):
        """``(topk_idx, sparse_block_table, sparse_ctx)`` of the selector's result. A
        selector that emits no table (the NVFP4 page cache's attention reads the logical
        block ids; gfx950's NVFP4 pool reads the top-k ids) returns ``topk_idx`` alone,
        and the other two are None."""
        return selected if isinstance(selected, tuple) else (selected, None, None)

    def _metadata_rows(self, q, covered: int) -> int:
        """The rows of ``q`` this prefill's sparse metadata covers: what the selector
        writes and so all attention may read. A prefill padded to a token-graph bucket
        hands ``q`` more: the cache write skips those rows' -1 slots, the selector and
        the attention keep to the covered ones. A PCP rank's ``q`` is a shard of them
        (never with an FP4 cache: `minimax_m3.config`)."""
        if self.index_cache_dtype in FP4_CACHE_DTYPES:
            assert covered <= q.shape[0], (covered, q.shape)
        return min(covered, q.shape[0])

    @staticmethod
    def _prefill_score_reserve() -> tuple[int, int] | None:
        """The indexer's block-score bound: a step's rows by the longest
        context's 128-blocks, so the warmup allocates it at full size."""
        from atom.model_ops.minimax_m3.index_topk import SPARSE_BLOCK_SIZE

        config = get_current_atom_config()
        if not config.max_model_len:
            return None
        return (
            config.max_num_batched_tokens,
            -(-config.max_model_len // SPARSE_BLOCK_SIZE),
        )

    @mark_trace(prefix="sparse_attention_prefill", torch_compile=False)
    def _sparse_prefill(
        self,
        q,
        k,
        v,
        k_cache,
        v_cache,
        k_scale,
        v_scale,
        fwd_ctx: ForwardContext,
        quantized_output=None,
        output_scale=None,
    ):
        from atom.model_ops.minimax_m3.index_topk import minimax_m3_index_topk
        from atom.model_ops.minimax_m3.sparse_attn import (
            minimax_m3_sparse_attn_prefill_asm,
        )

        index_q = self._index_q
        sparse_metadata = self._sparse_metadata(fwd_ctx)
        prefill_md = sparse_metadata.prefill
        assert prefill_md is not None, "sparse prefill metadata missing"
        cu_seqlens_q = prefill_md.cu_seqlens_q
        seq_lens = prefill_md.seq_lens
        prefix_lens = prefill_md.context_lens
        block_tables = prefill_md.block_table

        topk_key = self._topk_cache_key(
            "prefill",
            index_q,
            block_tables,
            seq_lens,
            prefill_md.max_query_len,
            prefill_md.max_seq_len,
        )
        # after the cache key: skip-index layers hold only the full shape; one entry
        # of `qo_indptr` per prefill token
        rows = self._metadata_rows(q, prefill_md.qo_indptr.shape[0])
        cached_topk = self._load_cached_topk(sparse_metadata, topk_key)
        if self.kv_nvfp4:
            from atom.model_ops.minimax_m3.sparse_attn_nvfp4 import prefill_rows

            # Built on first use only: with the emitted page table (gfx1250)
            # nothing reads it.
            def nvfp4_rows():
                return self._row_map(
                    prefill_md,
                    ("prefill", rows),
                    lambda: prefill_rows(cu_seqlens_q, prefix_lens, rows),
                )

        if cached_topk is None:
            if index_q is None:
                raise RuntimeError("MiniMax-M3 index cache miss on a skip-index layer")
            index_q = index_q[:rows]
            if self.indexer_cp_group is not None:
                # Prefill stays TP: its scorer is causal-tiled over ragged
                # chunks with per-token prefix_lens, which the decode-shaped CP
                # kernels do not model. Head r of the replicated projection is
                # exactly the head this rank would have projected alone, so the
                # slice is an identity, not an approximation.
                index_q = index_q[:, self.indexer_cp_rank : self.indexer_cp_rank + 1]
            index_cache, index_scale, score_table = (
                self.index_cache,
                self.index_scale,
                None,
            )
            if prefill_md.index_gather is not None:
                # A sharded index cache (M3.1 DCP): the TP scorer reads every block
                # of its requests, so the owners' pages are gathered first, once a
                # layer, and the scorer reads them where the plan's table says.
                from atom.model_ops.minimax_m3.index_shards import gather_index_pages

                index_cache, index_scale = gather_index_pages(
                    self.index_cache,
                    self.index_scale,
                    prefill_md.index_gather,
                    self.indexer_cp_group.device_group,
                )
                score_table = prefill_md.index_gather.table
            selected = minimax_m3_index_topk(
                index_q,
                index_cache,
                block_tables,
                cu_seqlens_q,
                seq_lens,
                prefix_lens,
                prefill_md.max_query_len,
                prefill_md.max_seq_len,
                self.topk,
                self.init_blocks,
                self.local_blocks,
                self.num_kv_heads,
                self.scale,
                n_valid_column_per_row=sparse_metadata.n_valid_column_per_row,
                index_scorer=self._index_scorer(sparse_metadata),
                index_kv_scale=index_scale,
                score_reserve=self._prefill_score_reserve(),
                score_block_table=score_table,
                step_rows=prefill_md.step_rows,
                **self._select_kwargs(),
            )
            topk_idx, sparse_bt, sparse_ctx = self._selection_triple(selected)
            if envs.ATOM_M3_DUMP_PREFILL_TOPK:
                from atom.model_ops.minimax_m3.prefill_topk_dump import (
                    maybe_dump_prefill_topk,
                )

                maybe_dump_prefill_topk(
                    self.layer_num,
                    topk_idx,
                    sparse_bt,
                    sparse_ctx,
                    cu_seqlens_q,
                    prefix_lens,
                    seq_lens,
                )
            self._store_cached_topk(
                sparse_metadata, topk_key, (topk_idx, sparse_bt, sparse_ctx)
            )
        else:
            topk_idx, sparse_bt, sparse_ctx = cached_topk
        fp4_kv = self.kv_cache_dtype == "fp4"
        if self.kv_nvfp4:
            # The gfx1250 NVFP4 pool (ATOM_M3_SPARSE_KV_NVFP4). With an FP8
            # output it also writes the pad rows past `rows` (as FP8 zeros with a
            # unit descale), like `sparse_pa_fp8_per_row`.
            output = self._nvfp4_attention(
                q[:rows],
                k_cache,
                k_scale,
                v_cache,
                v_scale,
                topk_idx,
                block_tables,
                *(nvfp4_rows() if sparse_bt is None else (None, None)),
                (sparse_bt, sparse_ctx),
                # As the FP8 path: one plan refresh a step while the tail
                # block is forced; the plan and scratch live with the step.
                plan_step_owner=prefill_md if self.local_blocks >= 1 else None,
                plan_cache_owner=prefill_md,
                quantized_output=quantized_output,
                output_scale=output_scale,
                # Short causal rows: one task a token, as the FP8 path.
                quantized_direct=True,
            )
            if quantized_output is not None:
                output = quantized_output
            elif rows < q.shape[0]:
                output = torch.cat(
                    (output, output.new_zeros((q.shape[0] - rows, *output.shape[1:])))
                )
        elif quantized_output is not None:
            # the FP8 output (`supports_output_quant`: an FP8 KV); the BF16
            # tensor only gives it the layout, and aiter writes its pad rows
            from atom.model_ops.minimax_m3.sparse_attn import sparse_pa_fp8_per_row

            sparse_pa_fp8_per_row(
                q[:rows],
                k_cache,
                v_cache,
                sparse_bt,
                sparse_ctx,
                self.scale,
                torch.empty_like(q[:rows]),
                k_scale,
                v_scale,
                quantized_output,
                output_scale,
                plan_step_owner=prefill_md if self.local_blocks >= 1 else None,
                plan_cache_owner=prefill_md,
            )
            output = quantized_output
        else:
            # one output, its rows past the metadata's zero, written in place (as decode)
            output = torch.empty_like(q, dtype=v.dtype if fp4_kv else None)
            if rows < q.shape[0]:
                output[rows:].zero_()
            if self.kv_cache_dtype == "nvfp4":
                # every layer of the step has the same rows: built once, with the metadata
                row_req_id, row_kv_lens = prefill_md.nvfp4_row_info
                self._sparse_pa_nvfp4_prefill(
                    q[:rows],
                    k_cache,
                    topk_idx,
                    block_tables,
                    row_req_id,
                    row_kv_lens,
                    self.scale,
                    out=output[:rows],
                    k_scale=self.nvfp4_k_scale,
                    v_scale=self.nvfp4_v_scale,
                )
            elif fp4_kv:
                # plan-free: a prefill chunk's row count is new almost every forward
                self._sparse_pa_mxfp4(
                    q[:rows],
                    k_cache,
                    v_cache,
                    sparse_bt,
                    sparse_ctx,
                    self.num_kv_heads,
                    self.scale,
                    v.dtype,
                    out=output[:rows],
                )
            else:
                minimax_m3_sparse_attn_prefill_asm(
                    q[:rows],
                    k_cache,
                    v_cache,
                    topk_idx,
                    block_tables,
                    None,  # query_req_id -> sync-free on-device fallback
                    None,  # query_abs_pos -> sync-free on-device fallback
                    prefill_md.qo_indptr,  # qo_indptr -> arange(total_q+1)
                    self.num_kv_heads,
                    self.scale,
                    output[:rows],
                    k_scale=k_scale,
                    v_scale=v_scale,
                    cu_seqlens_q=cu_seqlens_q,
                    prefix_lens=prefix_lens,
                    sparse_bt=sparse_bt,
                    sparse_ctx=sparse_ctx,
                    plan_step_owner=prefill_md if self.local_blocks >= 1 else None,
                    plan_cache_owner=prefill_md,
                )
        output = output.view(*q.shape)
        self._index_q = None
        self._index_q_cache_key_info = None
        from atom.utils.tbo.ubatching import tbo_active

        if tbo_active():
            from atom.utils.tbo.ubatching import tbo_yield

            tbo_yield()
        return output

    def _cp_index_topk_decode(
        self,
        index_q,
        block_table,
        seq_lens,
        max_seq_len,
        max_query_len,
        index_scorer=None,
        index_block_table=None,
        attend=None,
    ):
        """Decode top-k with the context sharded across the indexer-CP group.

        Score all index heads over this rank's 1/P of the blocks, reduce to this
        shard's own top-k, exchange, then merge to the global top-k for the one
        head this rank owns. The result is bit-identical to the TP path, so this
        is an exact swap and not an approximation.

        ``index_block_table``: each block's index page where the index cache is
        sharded (M3.1 DCP: this rank keeps only the blocks it scores, at
        `index_shards.index_block_table`'s pages); ``block_table`` stays the K/V
        pages the selection emits.

        Only the shard's own top-k crosses the wire, so the payload is
        world*topk keys per token at any context length.

        ``index_scorer`` (an FP4 index cache's, the step's record of this shard)
        scores with aiter's FlyDSL scorer into its workspace; without one the
        Triton scorer reads the BF16/FP8 cache.

        ``attend`` (`ExchangingAttention`): offered the scores before the exchange
        launch; where it takes them there is no selection to return, only None.
        """
        from atom.distributed.indexer_cp import (
            candidate_mailbox,
            exchange_candidates,
        )
        from atom.model_ops.minimax_m3.indexer_candidate_exchange import (
            local_candidate_keys,
            merge_candidate_keys,
            select_exchanged_candidates,
        )
        from atom.model_ops.minimax_m3.indexer_context_parallel import (
            indexer_context_scores,
            indexer_context_scores_fp4,
        )

        global_blocks = block_table.shape[1]
        score_table = block_table if index_block_table is None else index_block_table
        aq1, self._aq1_scores = getattr(self, "_aq1_scores", None), None
        scores = None
        if aq1 is not None and aq1[:3] == (
            index_q.data_ptr(),
            block_table.data_ptr(),
            seq_lens.data_ptr(),
        ):
            # this layer's QKV chain launch computed the scores already (AQ1),
            # or ran the whole exchange (full AQ: its selection, this table)
            if aq1[4] is not None and aq1[4][0] == self._nvfp4_emit_kwargs().get(
                "pages_per_block"
            ):
                return aq1[4][1]
            scores = aq1[3]
        if scores is not None:
            pass  # the AQ1 launch's scores
        elif index_scorer is not None:
            scores = indexer_context_scores_fp4(
                index_q,
                self.index_cache,
                score_table,
                seq_lens,
                max_seq_len,
                max_query_len,
                self.scale,
                index_scorer,
            )
        else:
            scores = indexer_context_scores(
                index_q,
                self.index_cache,
                score_table,
                seq_lens,
                max_seq_len,
                self.indexer_cp_rank,
                self.indexer_cp_world,
                max_query_len,
                self.scale,
                index_scale=self.index_scale,
            )
        # The shape decides the path, so every rank takes the same one.
        mailbox = candidate_mailbox()
        if mailbox is not None and mailbox.fits(
            scores.shape[0], scores.shape[1], self.topk
        ):
            if attend is not None and attend(scores, mailbox):
                return None
            return select_exchanged_candidates(
                scores,
                seq_lens,
                block_table,
                self.topk,
                self.indexer_cp_rank,
                self.indexer_cp_world,
                max_query_len,
                self.init_blocks,
                self.local_blocks,
                mailbox,
                **self._select_kwargs(),
            )
        # Forced blocks are pinned in BOTH passes on purpose: one that lost its
        # owner shard's top-k would never arrive at the merge to be pinned.
        keys = local_candidate_keys(
            scores,
            seq_lens,
            self.topk,
            self.indexer_cp_rank,
            self.indexer_cp_world,
            max_query_len,
            global_blocks,
            self.init_blocks,
            self.local_blocks,
        )
        return merge_candidate_keys(
            exchange_candidates(keys),
            block_table,
            seq_lens,
            self.topk,
            self.init_blocks,
            self.local_blocks,
            max_query_len,
            **self._select_kwargs(),
        )

    def _qout_buffers(self, q, rows: int):
        """(codes, scales) byte buffers for the attention to write o_proj's MXFP8 input into, parked in
        ``oproj_input_result`` for the layer's o_proj (``attn_qout.oproj_input``); None keeps the bf16 output.
        Only when every row of q is a metadata row (no pad rows), at the decode rows where the hand-off is
        faster (``attn_qout.ROWS``): a captured graph has one row count, so its choice is fixed.
        """
        self.oproj_input_result = None
        if not self.writes_oproj_input or rows != q.shape[0]:
            return None
        from atom.model_ops.minimax_m3 import attn_qout

        if not attn_qout.ROWS[0] <= rows <= attn_qout.ROWS[1]:
            return None

        codes = torch.empty(
            (rows, q.shape[1] * q.shape[2]), dtype=torch.uint8, device=q.device
        )
        scales = torch.empty(
            (rows, q.shape[1] * q.shape[2] // 32), dtype=torch.uint8, device=q.device
        )
        self.oproj_input_result = (
            codes.view(attn_qout.FP8_DTYPE),
            scales.view(torch.float8_e8m0fnu),
            rows,
        )
        return codes, scales

    def _fused_index_select(self, rows: int, sparse_metadata) -> bool:
        """Whether this decode step lets the NVFP4 attention select the top-16 itself:
        an NVFP4 KV cache with a one-GPU NVFP4 index and a non-empty context, at a row
        count aiter's ``decode_select_supported`` admits (it also enforces topk == 16).
        Anything else keeps scorer + selector, which also serves an all-empty step
        (an idle DP rank's eager decode has ``max_seq_len == 0``; the fused route needs
        a positive ``index_max_seq_len``).
        """
        if (
            self.kv_cache_dtype != "nvfp4"
            or sparse_metadata.max_seq_len <= 0
            or self.indexer_cp_group is not None
            or self.index_cache_dtype not in FP4_CACHE_DTYPES
            or sparse_metadata.index_scorer is None
            or not sparse_metadata.index_scorer.nvfp4
        ):
            return False
        return self._decode_select_supported(rows, self.topk)

    @mark_trace(prefix="sparse_attention_decode", torch_compile=False)
    def _sparse_decode(
        self,
        q,
        k,
        v,
        k_cache,
        v_cache,
        k_scale,
        v_scale,
        fwd_ctx: ForwardContext,
        quantized_output=None,
        output_scale=None,
    ):
        from atom.model_ops.minimax_m3.index_topk import minimax_m3_index_topk_decode
        from atom.model_ops.minimax_m3.sparse_attn import (
            minimax_m3_sparse_attn_decode_asm,
        )

        index_q = self._index_q
        sparse_metadata = self._sparse_metadata(fwd_ctx)
        decode_md = sparse_metadata.decode
        assert decode_md is not None, "sparse decode metadata missing"
        max_query_len = getattr(decode_md, "max_query_len", 1)
        # Under indexer CP, the step's mode (`index_local_step`, one for every
        # rank): a TP-local step scores this rank's own head over every block,
        # with no candidate exchange.
        index_local = self.indexer_cp_group is not None and getattr(
            sparse_metadata, "index_local", False
        )

        topk_key = self._topk_cache_key(
            "decode_local" if index_local else "decode",
            index_q,
            decode_md.block_table,
            decode_md.seq_lens,
            max_query_len,
            sparse_metadata.max_seq_len,
        )
        # after the cache key: skip-index layers hold only the full shape. Every index
        # cache runs the rows the decode metadata covers (`finish_decode`).
        rows = decode_md.seq_lens.shape[0] * max_query_len
        assert rows <= q.shape[0], (rows, q.shape)
        cached_topk = self._load_cached_topk(sparse_metadata, topk_key)
        if self.kv_nvfp4:
            from atom.model_ops.minimax_m3.sparse_attn_nvfp4 import decode_rows

            # One mapping per forward, read by the fused top-k, the page table
            # where the selector emits none and gfx950's attention; built on
            # first use only.
            def nvfp4_rows():
                return self._row_map(
                    decode_md,
                    ("decode", rows, max_query_len),
                    lambda: decode_rows(decode_md.seq_lens, rows, max_query_len),
                )

        fused_scores = None
        fused_select = False
        attended = None
        if cached_topk is None:
            if index_q is None:
                raise RuntimeError("MiniMax-M3 index cache miss on a skip-index layer")
            index_q = index_q[:rows]
            aq_selected = None
            if index_local:
                aq1 = getattr(self, "_aq1_scores", None)
                if (
                    aq1 is not None
                    and len(aq1) > 5
                    and aq1[5]
                    and aq1[4] is not None
                    and aq1[:3]
                    == (
                        index_q.data_ptr(),
                        decode_md.block_table.data_ptr(),
                        decode_md.seq_lens.data_ptr(),
                    )
                    and aq1[4][0] == self._nvfp4_emit_kwargs().get("pages_per_block")
                ):
                    # this layer's QKV chain launch scored this rank's head and
                    # selected already (the local AQ): its triple
                    self._aq1_scores = None
                    aq_selected = aq1[4][1]
                # head r of the replicated projection, as prefill reads it
                index_q = index_q[:, self.indexer_cp_rank : self.indexer_cp_rank + 1]
            if aq_selected is not None:
                selected = aq_selected
                if (
                    envs.ATOM_M3_AQ_LOCAL_CHECK
                    and not torch.cuda.is_current_stream_capturing()
                ):
                    # diagnostic (eager calls only): production's local top-k on
                    # the same inputs, compared word for word with the launch's
                    self._aq_local_check(
                        aq_selected,
                        minimax_m3_index_topk_decode(
                            index_q,
                            self.index_cache,
                            decode_md.block_table,
                            decode_md.seq_lens,
                            sparse_metadata.max_seq_len,
                            self.topk,
                            self.init_blocks,
                            self.local_blocks,
                            self.num_kv_heads,
                            self.scale,
                            max_query_len=max_query_len,
                            n_valid_column_per_row=sparse_metadata.n_valid_column_per_row,
                            index_scorer=self._index_scorer(sparse_metadata),
                            index_kv_scale=self.index_scale,
                            score_plan=self._decode_score_plan(decode_md),
                            **self._select_kwargs(),
                        ),
                    )
            elif self._fused_verify_topk(index_q, max_query_len):
                # gfx950, the NVFP4 pool: the attention reads top-k ids only.
                from atom.model_ops.minimax_m3.nvfp4_kernels.nvfp4 import Nvfp4Cache
                from atom.model_ops.minimax_m3.nvfp4_kernels.verify_topk import (
                    fused_verify_topk_idx,
                )

                row_req, row_seq = nvfp4_rows()
                topk_idx = fused_verify_topk_idx(
                    index_q.contiguous(),
                    Nvfp4Cache(payload=self.index_cache, scales=self.index_scale),
                    decode_md.block_table,
                    row_seq,
                    sparse_metadata.max_seq_len,
                    row_req,
                    max_query_len,
                    128,
                    self.topk,
                    self.init_blocks,
                    self.local_blocks,
                    self.scale,
                    1.0,
                )
                fused_select = True
                sparse_bt = sparse_ctx = None
            elif self._fused_index_select(rows, sparse_metadata):
                # scorer only: the attention below selects the top-16 itself,
                # unless aiter's fused four-GPU scorer + top-16 takes the step
                from atom.model_ops.minimax_m3.index_topk import (
                    minimax_m3_index_score_decode,
                    minimax_m3_index_split4_topk_decode,
                )

                index_args = (
                    index_q,
                    self.index_cache,
                    decode_md.block_table,
                    decode_md.seq_lens,
                    sparse_metadata.max_seq_len,
                    self.num_kv_heads,
                    self.scale,
                    max_query_len,
                    self._index_scorer(sparse_metadata),
                )
                topk_idx = torch.empty(
                    (self.num_kv_heads, rows, self.topk),
                    dtype=torch.int32,
                    device=index_q.device,
                )
                if not (
                    self.topk == 16
                    and minimax_m3_index_split4_topk_decode(
                        *index_args, topk_idx, self.init_blocks, self.local_blocks
                    )
                ):
                    fused_scores = minimax_m3_index_score_decode(*index_args)
                fused_select = True
                sparse_bt = sparse_ctx = None
            elif self.indexer_cp_group is not None and not index_local:
                offer = {}
                if envs.ATOM_M3_CP_PA_EXCHANGE:
                    from atom.model_ops.minimax_m3.indexer_cp_attention import (
                        ExchangingAttention,
                    )

                    offer["attend"] = ExchangingAttention(
                        self,
                        q,
                        (k_cache, k_scale, v_cache, v_scale),
                        decode_md,
                        max_query_len,
                        fwd_ctx.in_hipgraph,
                        quantized_output,
                        output_scale,
                    )
                selected = self._cp_index_topk_decode(
                    index_q,
                    decode_md.block_table,
                    decode_md.seq_lens,
                    sparse_metadata.max_seq_len,
                    max_query_len,
                    index_scorer=self._index_scorer(sparse_metadata),
                    index_block_table=decode_md.index_block_table,
                    **offer,
                )
                if selected is None:
                    # exchanged and attended in one launch: nobody reads a selection
                    attended, fused_select = offer["attend"].output, True
                    topk_idx = sparse_bt = sparse_ctx = None
            elif decode_md.index_block_table is not None:
                # `Config` keeps indexer CP on under a sharded index; the TP
                # scorer below would read pages this rank does not hold.
                raise RuntimeError(
                    "a sharded MiniMax-M3 index cache is read by the CP scorer only"
                )
            else:
                selected = minimax_m3_index_topk_decode(
                    index_q,
                    self.index_cache,
                    decode_md.block_table,
                    decode_md.seq_lens,
                    sparse_metadata.max_seq_len,
                    self.topk,
                    self.init_blocks,
                    self.local_blocks,
                    self.num_kv_heads,
                    self.scale,
                    max_query_len=max_query_len,
                    n_valid_column_per_row=sparse_metadata.n_valid_column_per_row,
                    index_scorer=self._index_scorer(sparse_metadata),
                    index_kv_scale=self.index_scale,
                    score_plan=self._decode_score_plan(decode_md),
                    **self._select_kwargs(),
                )
            if not fused_select:
                topk_idx, sparse_bt, sparse_ctx = self._selection_triple(selected)
            if self.kv_nvfp4 and sparse_bt is None and attended is None:
                # The gfx1250 NVFP4 pool without an emitted table (the fused
                # verify top-k): build the paged decode's page-128 table. It is
                # shared with the skip-index layers through the top-k cache.
                from atom.model_ops.minimax_m3.sparse_attn_nvfp4 import (
                    nvfp4_page_table,
                )

                sparse_bt, sparse_ctx = nvfp4_page_table(
                    topk_idx, decode_md.block_table, *nvfp4_rows()
                )
            self._store_cached_topk(
                sparse_metadata, topk_key, (topk_idx, sparse_bt, sparse_ctx)
            )
        else:
            topk_idx, sparse_bt, sparse_ctx = cached_topk
        fp4_kv = self.kv_cache_dtype == "fp4"
        if attended is not None:
            output = attended
        elif self.kv_nvfp4:
            # The gfx1250 NVFP4 pool (ATOM_M3_SPARSE_KV_NVFP4); pads as prefill.
            output = self._nvfp4_attention(
                q[:rows],
                k_cache,
                k_scale,
                v_cache,
                v_scale,
                topk_idx,
                decode_md.block_table,
                *(nvfp4_rows() if sparse_bt is None else (None, None)),
                (sparse_bt, sparse_ctx),
                # Once per step only when the tail block is forced (see sparse_attn).
                plan_step_owner=decode_md if self.local_blocks >= 1 else None,
                quantized_output=quantized_output,
                output_scale=output_scale,
                # A full top-k window a row: keep the split (cluster of 8).
                quantized_direct=False,
                rows_per_request=max_query_len,
            )
            if quantized_output is not None:
                output = quantized_output
            elif rows < q.shape[0]:
                output = torch.cat(
                    (output, output.new_zeros((q.shape[0] - rows, *output.shape[1:])))
                )
        elif quantized_output is not None:
            # the FP8 output (`supports_output_quant`: an FP8 KV); the BF16
            # tensor only gives it the layout, and aiter writes its pad rows
            from atom.model_ops.minimax_m3.sparse_attn import sparse_pa_fp8_per_row

            sparse_pa_fp8_per_row(
                q[:rows],
                k_cache,
                v_cache,
                sparse_bt,
                sparse_ctx,
                self.scale,
                torch.empty_like(q[:rows]),
                k_scale,
                v_scale,
                quantized_output,
                output_scale,
                plan_step_owner=decode_md if self.local_blocks >= 1 else None,
            )
            output = quantized_output
        else:
            # one output, its pad rows (past the metadata's) zero, written in place; the
            # MXFP4 KV's q is e4m3, so its output takes the value dtype instead
            output = torch.empty_like(q, dtype=v.dtype if fp4_kv else None)
            if rows < q.shape[0]:
                output[rows:].zero_()
            if self.kv_cache_dtype == "nvfp4":
                fused_kw = (
                    {}
                    if fused_scores is None
                    else {
                        "index_score": fused_scores,
                        "index_max_seq_len": sparse_metadata.max_seq_len,
                        "init_blocks": self.init_blocks,
                        "local_blocks": self.local_blocks,
                    }
                )
                qout = self._qout_buffers(q, rows)
                if qout is not None:
                    fused_kw["quant_out"] = qout
                self._sparse_pa_nvfp4_decode(
                    q[:rows],
                    k_cache,
                    topk_idx,
                    decode_md.block_table,
                    decode_md.seq_lens,
                    self.scale,
                    out=output[:rows] if qout is None else None,
                    k_scale=self.nvfp4_k_scale,
                    v_scale=self.nvfp4_v_scale,
                    query_len=max_query_len,
                    **fused_kw,
                )
            elif fp4_kv:
                self._sparse_pa_mxfp4(
                    q[:rows],
                    k_cache,
                    v_cache,
                    sparse_bt,
                    sparse_ctx,
                    self.num_kv_heads,
                    self.scale,
                    v.dtype,
                    planned=True,
                    plan_step_owner=sparse_metadata if self.local_blocks >= 1 else None,
                    out=output[:rows],
                )
            else:
                minimax_m3_sparse_attn_decode_asm(
                    q[:rows],
                    k_cache,
                    v_cache,
                    topk_idx,
                    decode_md.block_table,
                    decode_md.seq_lens,
                    self.num_kv_heads,
                    self.scale,
                    output[:rows],
                    k_scale=k_scale,
                    v_scale=v_scale,
                    sparse_bt=sparse_bt,
                    sparse_ctx=sparse_ctx,
                    # Once per step only when the tail block is forced (see sparse_attn).
                    plan_step_owner=decode_md if self.local_blocks >= 1 else None,
                )
        self._index_q = None
        self._index_q_cache_key_info = None
        output = output.view(*q.shape)
        return output
