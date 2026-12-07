# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MiniMax-M3's attention impls: the dense layers' (`MiniMaxM3DenseAttentionImpl`)
and the indexed sparse layers' (`SparseMHAPagedAttentionImpl`), both on the shared
`PagedAttentionImpl` (`atom.model_ops.attention_mha`)."""

from typing import TYPE_CHECKING

import aiter
import torch
from aiter.ops.triton.gluon.pa_decode_gluon import pa_decode_gluon_supports_arch
from torch import nn

from atom.config import FP4_CACHE_DTYPES
from atom.model_ops.attention_mha import PagedAttentionImpl
from atom.model_ops.attention_mla import MLAModules
from atom.model_ops.minimax_m3.geometry import SPARSE_BLOCK_SIZE
from atom.utils.decorators import mark_trace
from atom.utils.forward_context import ForwardContext
from atom.utils.tbo.ubatching import tbo_current_ubatch_id

if TYPE_CHECKING:
    from atom.model_ops.minimax_m3.sparse_attn import QkvChainCodes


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
        if self.kv_cache_dtype in ("fp4", "nvfp4"):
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

        if self.kv_cache_dtype in FP4_CACHE_DTYPES:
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
        aiter.fused_qknorm_idxrqknorm(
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
            slot_mapping,
            k_cache,
            v_cache,
            None if self.skip_index_topk else self.index_cache,
            fused_kv_block_size,
            q_out,
            index_q,
            None if self.skip_index_topk else slot_mapping,
            kv_cache_dtype=kv_cache_dtype,
            index_cache_dtype=fused_index_cache_dtype,
            k_scale=fused_k_scale,
            v_scale=fused_v_scale,
            asm_layout=self.kv_cache_dtype not in FP4_CACHE_DTYPES,
            skip_index_branch=self.skip_index_topk,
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
            sparse_metadata.slot_mapping,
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

    def _sparse_metadata(self, fwd_ctx: ForwardContext):
        attn_metadata = fwd_ctx.attn_metadata
        sm = getattr(attn_metadata, "sparse_attention_metadata", None)
        return sm if sm is not None else attn_metadata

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
        """``(topk_idx, sparse_block_table, sparse_ctx)`` of the selector's result. With
        an NVFP4 KV it emits only ``topk_idx`` (the attention reads the logical block ids,
        no page-16 table), so the other two are None."""
        return (selected, None, None) if self.kv_cache_dtype == "nvfp4" else selected

    def _metadata_rows(self, q, covered: int) -> int:
        """The rows of ``q`` this prefill's sparse metadata covers: what the selector
        writes and so all attention may read. A prefill padded to a token-graph bucket
        hands ``q`` more: the cache write skips those rows' -1 slots, the selector and
        the attention keep to the covered ones. A PCP rank's ``q`` is a shard of them
        (never with an FP4 cache: `minimax_m3.config`)."""
        if self.index_cache_dtype in FP4_CACHE_DTYPES:
            assert covered <= q.shape[0], (covered, q.shape)
        return min(covered, q.shape[0])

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
            nvfp4 = self.kv_cache_dtype == "nvfp4"
            selected = minimax_m3_index_topk(
                index_q,
                self.index_cache,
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
                # the NVFP4 attention reads the logical block ids, no page-16 table
                emit_sparse_block_table=not nvfp4,
                n_valid_column_per_row=sparse_metadata.n_valid_column_per_row,
                index_scorer=self._index_scorer(sparse_metadata),
                **self._select_page_kwargs,
            )
            topk_idx, sparse_bt, sparse_ctx = self._selection_triple(selected)
            self._store_cached_topk(
                sparse_metadata, topk_key, (topk_idx, sparse_bt, sparse_ctx)
            )
        else:
            topk_idx, sparse_bt, sparse_ctx = cached_topk
        fp4_kv = self.kv_cache_dtype == "fp4"
        if quantized_output is not None:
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
    ):
        """Decode top-k with the context sharded across the indexer-CP group.

        Score all index heads over this rank's 1/P of the blocks, reduce to this
        shard's own top-k, exchange, then merge to the global top-k for the one
        head this rank owns. The result is bit-identical to the TP path, so this
        is an exact swap and not an approximation.

        Only the shard's own top-k crosses the wire, so the payload is
        world*topk keys per token at any context length.

        ``index_scorer`` (an FP4 index cache's, the step's record of this shard)
        scores with aiter's FlyDSL scorer into its workspace; without one the
        Triton scorer reads the BF16/FP8 cache.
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
        if index_scorer is not None:
            scores = indexer_context_scores_fp4(
                index_q,
                self.index_cache,
                block_table,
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
                block_table,
                seq_lens,
                max_seq_len,
                self.indexer_cp_rank,
                self.indexer_cp_world,
                max_query_len,
                self.scale,
            )
        # The shape decides the path, so every rank takes the same one.
        mailbox = candidate_mailbox()
        if mailbox is not None and mailbox.fits(
            scores.shape[0], scores.shape[1], self.topk
        ):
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
                emit_sparse_block_table=self.kv_cache_dtype != "nvfp4",
                **self._select_page_kwargs,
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
            # the NVFP4 attention reads the logical block ids, no page-16 table
            emit_sparse_block_table=self.kv_cache_dtype != "nvfp4",
            **self._select_page_kwargs,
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

        topk_key = self._topk_cache_key(
            "decode",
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
        fused_scores = None
        fused_select = False
        if cached_topk is None:
            if index_q is None:
                raise RuntimeError("MiniMax-M3 index cache miss on a skip-index layer")
            index_q = index_q[:rows]
            if self._fused_index_select(rows, sparse_metadata):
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
            elif self.indexer_cp_group is not None:
                selected = self._cp_index_topk_decode(
                    index_q,
                    decode_md.block_table,
                    decode_md.seq_lens,
                    sparse_metadata.max_seq_len,
                    max_query_len,
                    index_scorer=self._index_scorer(sparse_metadata),
                )
            else:
                nvfp4 = self.kv_cache_dtype == "nvfp4"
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
                    emit_sparse_block_table=not nvfp4,
                    max_query_len=max_query_len,
                    n_valid_column_per_row=sparse_metadata.n_valid_column_per_row,
                    index_scorer=self._index_scorer(sparse_metadata),
                    **self._select_page_kwargs,
                )
            if not fused_select:
                topk_idx, sparse_bt, sparse_ctx = self._selection_triple(selected)
            self._store_cached_topk(
                sparse_metadata, topk_key, (topk_idx, sparse_bt, sparse_ctx)
            )
        else:
            topk_idx, sparse_bt, sparse_ctx = cached_topk
        fp4_kv = self.kv_cache_dtype == "fp4"
        if quantized_output is not None:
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
