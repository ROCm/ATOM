# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""AITER's fused full-head RoPE and BF16 paged-cache writer for Muse Spark."""

import torch
from aiter.ops.triton.rope.fused_qkv_split_qk_norm_rope_cache import (
    fused_qkv_split_qk_norm_rope_cache,
)

from atom.model_ops.attention_mha import PagedAttentionImpl
from atom.model_ops.base_attention import cp_mha_gather_cache


class MuseSparkPagedAttention(PagedAttentionImpl):
    # The cache write below takes its slots from `_slot_mapping`, and every read
    # is the base class's, from `_block_tables`.
    follows_swa_window_pool = True

    def __init__(
        self,
        *args,
        muse_q_scale: float,
        muse_norm_eps: float,
        muse_reuse_v: bool = False,
        muse_max_model_len: int = 1,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.muse_q_scale = muse_q_scale
        self.muse_norm_eps = muse_norm_eps
        # get_rope shares one table across layers of the same geometry. Widen
        # its already-rounded BF16 coefficients once: the separate HIP RoPE
        # accumulates the rotation in FP32, then writes BF16.
        rope = self.rotary_emb
        self.muse_reuse_v = muse_reuse_v
        self.muse_max_model_len = muse_max_model_len
        half = self.head_dim // 2
        if rope is None:
            self.register_buffer(
                "identity_cos",
                torch.ones(1, half, dtype=torch.float32, device="cuda"),
                persistent=False,
            )
            self.register_buffer(
                "identity_sin",
                torch.zeros(1, half, dtype=torch.float32, device="cuda"),
                persistent=False,
            )
        elif not hasattr(rope, "muse_cos_fp32"):
            rope.register_buffer(
                "muse_cos_fp32", rope.cos_cache.view(-1, half).float(), persistent=False
            )
            rope.register_buffer(
                "muse_sin_fp32", rope.sin_cache.view(-1, half).float(), persistent=False
            )
        # AITER uses 1 + weight. Muse's Q and K norms have unit gain.
        self.register_buffer(
            "zero_gain",
            torch.zeros(
                self.head_dim,
                dtype=torch.bfloat16,
                device="cuda" if rope is None else rope.cos_cache.device,
            ),
            persistent=False,
        )

    def warmup_prefix_gather(self, key, value, block_table_cols):
        # A first HIP module load during TP traffic can stall a rank while
        # its peers wait in a collective. Use the real cache views at bind
        # time: Triton specializes on their backing allocations' address range.
        # Read one token from page zero into private scratch on this device.
        output = key.new_empty((1, self.num_kv_heads, self.head_dim))
        table = torch.zeros((1, block_table_cols), dtype=torch.int32, device=key.device)
        offsets = torch.arange(2, dtype=torch.int32, device=key.device)
        cp_mha_gather_cache(
            key,
            value,
            output,
            torch.empty_like(output),
            table,
            None,
            None,
            offsets,
            offsets[:1],
            offsets[:1],
            dequant=False,
            kv_cache_layout="SHUFFLE",
            total_tokens=1,
            per_token_quant=False,
        )

    def rope_cache(self, q, k, v, qkv, position, fwd_ctx):
        cache = fwd_ctx.kv_cache_data[f"layer_{self.layer_num}"]
        key, value = cache.k_cache, cache.v_cache
        # Expose each shuffled page as [block, token, head, dim]. AITER
        # addresses its packed K/V lanes internally and honors the page stride.
        blocks, heads, _, page, _ = key.shape
        shape = (blocks, page, heads, self.head_dim)
        if self.rotary_emb is None:
            cos = self.identity_cos.expand(self.muse_max_model_len, -1)
            sin = self.identity_sin.expand(self.muse_max_model_len, -1)
        else:
            cos, sin = self.rotary_emb.muse_cos_fp32, self.rotary_emb.muse_sin_fp32
        qkv_options = {}
        if self.muse_reuse_v:
            rows = qkv.shape[0]
            block_t = 4 if rows <= 64 else 32 if rows >= 16384 else None
            qkv_options = {"block_t": block_t, "return_v": False}
        q, k, cache_v = fused_qkv_split_qk_norm_rope_cache(
            qkv,
            self.zero_gain,
            self.zero_gain,
            cos,
            sin,
            position,
            key.view(shape),
            value.view(shape),
            self._slot_mapping(fwd_ctx.attn_metadata),
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            eps=self.muse_norm_eps,
            q_scale=self.muse_q_scale,
            kv_cache_layout="SHUFFLE",
            **qkv_options,
        )
        self._cache_format = "SHUFFLE"
        return (
            q,
            k,
            v if self.muse_reuse_v else cache_v,
            key,
            value,
            cache.k_scale,
            cache.v_scale,
        )
