# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MLA decode q writers: strategies that write the decode query straight into
the RoPE/cache kernel's q_out instead of a separate K-up buffer.

`select_decode_q_writer` picks one per layer at init (None keeps the default
path); `MLAAttention.forward_impl` calls its `prepare` each step.
"""

from typing import NamedTuple

import torch
from aiter.ops.triton.fusions.fused_kv_cache import q_nope_prestored_supported

from atom.utils import envs


class DecodeQ(NamedTuple):
    """What a writer produced: q_out with its NoPE slice written, and the
    projections the RoPE/cache kernel still takes, or with `rope_cache_done`
    the whole q_out and the KV-cache write."""

    q_nope: torch.Tensor | None
    q_rope: torch.Tensor | None
    q_out: torch.Tensor
    rope_cache_done: bool = False


class PrestoredQOut:
    """BF16 absorb with shuffled KV (ATOM_MLA_ABSORB_BF16_FUSE_QOUT): the K-up
    GEMM stores q_nope, cast to the q dtype, straight into q_out[..., :L], so
    the RoPE/cache kernel (`q_nope_prestored=True`) skips the K-up buffer write
    and re-read. An FP8 q_out rounds through BF16. The M >= 64 floor has not
    been swept."""

    @staticmethod
    def eligible(q, kv_cache, attn_metadata) -> bool:
        return (
            q.shape[0] >= 64
            and kv_cache.numel() > 0
            and attn_metadata.slot_mapping.numel() == q.shape[0]
        )

    @staticmethod
    def q_out(layer, q, attn_metadata) -> torch.Tensor:
        return torch.empty(
            (q.shape[0], layer.num_heads, layer.kv_lora_rank + layer.qk_rope_head_dim),
            dtype=attn_metadata.dtype_q,
            device=q.device,
        )

    def prepare(
        self,
        layer,
        *,
        q,
        q_scale,
        k_nope,
        k_rope,
        positions,
        kv_cache,
        attn_metadata,
        use_qrep,
    ):
        if not self.eligible(q, kv_cache, attn_metadata):
            return None
        q_out = self.q_out(layer, q, attn_metadata)
        q_nope, q_rope = layer._q_proj_and_k_up_proj(
            q,
            x_scale=q_scale,
            group=use_qrep,
            q_nope_out=q_out[..., : layer.kv_lora_rank],
        )
        return DecodeQ(q_nope, q_rope, q_out)


def select_decode_q_writer(layer):
    """The decode q writer for `layer`, decided once at init; None keeps the
    default path. BF16 absorb without FP4 BMM is what
    `MLAAttention.process_weights_after_loading` turns into an unscaled W_K;
    aiter's query decides which archs take a prestored q_nope."""
    if (
        envs.ATOM_MLA_ABSORB_BF16_FUSE_QOUT
        and envs.ATOM_MLA_ABSORB_BF16
        and not envs.ATOM_USE_TRITON_MXFP4_BMM
        and layer.kv_shuffled
        and q_nope_prestored_supported()
    ):
        return PrestoredQOut()
    return None
