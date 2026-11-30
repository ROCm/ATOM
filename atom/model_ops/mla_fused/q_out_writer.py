# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MLA decode q writers: strategies that write the decode query straight into
the RoPE/cache kernel's q_out instead of a separate K-up buffer.

`select_decode_q_writer` picks one per layer at init (None keeps the default
path); `MLAAttention.forward_impl` calls its `prepare` each step.
"""

import logging
from typing import NamedTuple

import torch
from aiter.ops.triton.fusions.fused_kv_cache import q_nope_prestored_supported
from aiter.ops.triton.utils._triton import arch_info

from atom.model_ops.mla_fused import kup_qpe_static_reason, kup_qpe_step_reason
from atom.utils import envs

logger = logging.getLogger("atom")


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
    and re-read. An FP8 q_out rounds through BF16. M >= 64 is provisional,
    pending an isolated GPU sweep."""

    @staticmethod
    def eligible(layer, q, kv_cache, attn_metadata) -> bool:
        return (
            layer.W_K_scale is None
            and q.shape[0] >= 64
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
        is_prefill,
    ):
        if not self.eligible(layer, q, kv_cache, attn_metadata):
            return None
        q_out = self.q_out(layer, q, attn_metadata)
        q_nope, q_rope = layer._q_proj_and_k_up_proj(
            q,
            x_scale=q_scale,
            group=use_qrep,
            q_nope_out=q_out[..., : layer.kv_lora_rank],
        )
        return DecodeQ(q_nope, q_rope, q_out)


_kup_qpe_logged: set[str] = set()


def _log_kup_qpe(reason: str, num_tokens: int | None = None) -> None:
    """Each prerequisite, activation and decline reason, once per process."""
    if reason in _kup_qpe_logged:
        return
    _kup_qpe_logged.add(reason)
    logger.info(
        "MLA K-up/q_pe fusion: %s (ATOM_MLA_FUSED_KUP_QPE=1, M=%s): %s",
        "FUSED" if reason == "eligible" else "two-kernel fallback",
        num_tokens if num_tokens is not None else "not yet running",
        reason,
    )


class FusedKupQpe(PrestoredQOut):
    """ATOM_MLA_FUSED_KUP_QPE (gfx1250 B0): one Gluon kernel for the K-up GEMM
    into q_out[..., :L], q_pe RoPE into q_out[..., L:] and the shuffled KV-cache
    write, on pure decode. Anything else takes the prestored two-kernel path.
    The kernel contracts that cannot change between steps are checked on the
    layer's first decode step."""

    def __init__(self):
        self._static_reason: str | None = None
        self._static_checked = False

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
        is_prefill,
    ):
        reason = "prefill" if is_prefill else None
        if reason is None and self.eligible(layer, q, kv_cache, attn_metadata):
            kv_view = layer._shuffled_kv_view(kv_cache)
            if not self._static_checked:
                self._static_reason = kup_qpe_static_reason(
                    q_dtype=attn_metadata.dtype_q,
                    w_k=layer.W_K,
                    cos_cache=layer.rotary_emb.cos_cache,
                    sin_cache=layer.rotary_emb.sin_cache,
                    rope_dim=layer.qk_rope_head_dim,
                    kv_cache=kv_view,
                    k_scale=layer._k_scale,
                )
                self._static_checked = True
            reason = self._static_reason or kup_qpe_step_reason(
                use_qrep=use_qrep,
                positions=positions,
                num_tokens=q.shape[0],
                q_out_row=layer.num_heads
                * (layer.kv_lora_rank + layer.qk_rope_head_dim),
            )
            if reason is None:
                _log_kup_qpe("eligible", q.shape[0])
                q_out = self.q_out(layer, q, attn_metadata)
                self.launch(
                    layer,
                    x=q,
                    x_scale=q_scale,
                    k_nope=k_nope,
                    k_rope=k_rope,
                    positions=positions,
                    kv_view=kv_view,
                    slot_mapping=attn_metadata.slot_mapping,
                    q_out=q_out,
                )
                return DecodeQ(None, None, q_out, rope_cache_done=True)
        if reason is not None:
            _log_kup_qpe(reason, q.shape[0])
        return super().prepare(
            layer,
            q=q,
            q_scale=q_scale,
            k_nope=k_nope,
            k_rope=k_rope,
            positions=positions,
            kv_cache=kv_cache,
            attn_metadata=attn_metadata,
            use_qrep=use_qrep,
            is_prefill=is_prefill,
        )

    @staticmethod
    def launch(
        layer, *, x, x_scale, k_nope, k_rope, positions, kv_view, slot_mapping, q_out
    ):
        """q_proj, then one kernel for the K-up into q_out[..., :L], the q_pe
        RoPE into q_out[..., L:] and the shuffled KV-cache write."""
        from atom.model_ops.mla_fused.fused_kup_qpe import kup_qpe_fused

        # DCP=1 (shuffled KV) without query replication: this rank's heads.
        q = layer.q_proj(x, x_scale).view(-1, layer.num_heads, layer.qk_head_dim)
        q_nope, q_pe = q.split([layer.qk_nope_head_dim, layer.qk_rope_head_dim], dim=-1)
        kup_qpe_fused(
            q_nope=q_nope.transpose(0, 1),
            w_k=layer.W_K,
            q_pe=q_pe,
            k_nope=k_nope.view(-1, layer.num_kv_heads, layer.kv_lora_rank),
            k_pe=k_rope.view(-1, layer.num_kv_heads, layer.qk_rope_head_dim),
            kv_cache=kv_view,
            slot_mapping=slot_mapping,
            positions=positions,
            cos=layer.rotary_emb.cos_cache,
            sin=layer.rotary_emb.sin_cache,
            k_scale=layer._k_scale,
            is_neox=layer.rotary_emb.is_neox_style,
            q_out=q_out,
        )


def select_decode_q_writer(layer):
    """The decode q writer for `layer`, decided once at init; None keeps the
    default path. aiter's query decides which archs take a prestored q_nope."""
    fuse = envs.ATOM_MLA_FUSED_KUP_QPE
    prestored = (
        envs.ATOM_MLA_ABSORB_BF16_FUSE_QOUT
        and layer.kv_shuffled
        and not envs.ATOM_USE_TRITON_MXFP4_BMM
        and q_nope_prestored_supported()
    )
    if fuse:
        reasons = []
        if not arch_info.is_tdm_avail():
            reasons.append(f"no TDM on {arch_info.get_arch()}")
        if not envs.ATOM_MLA_ABSORB_BF16:
            reasons.append("ATOM_MLA_ABSORB_BF16=0")
        if not layer.kv_shuffled:
            reasons.append("ATOM_MLA_KV_SHUFFLED=0")
        if not envs.ATOM_MLA_ABSORB_BF16_FUSE_QOUT:
            reasons.append("ATOM_MLA_ABSORB_BF16_FUSE_QOUT=0")
        if not prestored:
            reasons.append("no prestored q_out writer (FP4 BMM or aiter query)")
        _log_kup_qpe(
            "; ".join(reasons)
            if reasons
            else "waiting for pure decode M>=64 with unscaled BF16 W_K"
        )
        if prestored and arch_info.is_tdm_avail():
            return FusedKupQpe()
    return PrestoredQOut() if prestored else None
