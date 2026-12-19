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

from atom.distributed.dcp_utils import _runs_on_gfx950
from atom.model_ops.mla_fused import kup_qpe_static_reason, kup_qpe_step_reason
from atom.model_ops.rotary_embedding import NoPositionalRotaryEmbedding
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
    ):
        if not self.eligible(q, kv_cache, attn_metadata):
            return None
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
            q_out_row=layer.num_heads * (layer.kv_lora_rank + layer.qk_rope_head_dim),
        )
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
            )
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


class NopeQTail:
    """A NoPE layer's QREP decode query in one AITER launch
    (`fused_bf16_bmm_rope_cat_quant_pad_cache_mla`): the BF16 W_K absorb, the
    FP8 q_out with its identity-rope half, and the step's KV-cache rows, in
    place of the W_K BMM and `fused_qk_rope_concat_and_cache_mla`. Byte for
    byte the same q_out and cache: the absorb rounds to BF16 first in both,
    and the rope is the identity (AITER ropes only owned rows, which NoPE
    makes moot). A step without the BF16 absorb into an FP8 q_out
    (`MLAAttention._absorb_into_q_out`) returns None and keeps the default
    path."""

    _logged = False

    def __init__(self):
        from aiter.ops.triton.fusions.fused_bf16_bmm_cat_quant_pad_mla import (
            fused_bf16_bmm_rope_cat_quant_pad_cache_mla,
        )

        self._op = fused_bf16_bmm_rope_cat_quant_pad_cache_mla

    @staticmethod
    def eligible(layer, q, positions, kv_cache, attn_metadata, use_qrep) -> bool:
        return (
            use_qrep
            and not layer._fused_q_head_pad
            and layer._absorb_into_q_out(kv_cache, attn_metadata.dtype_q)
            and kv_cache.dtype == attn_metadata.dtype_q
            and attn_metadata.slot_mapping.numel() == q.shape[0]
            and positions.numel() == q.shape[0]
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
        if not self.eligible(layer, q, positions, kv_cache, attn_metadata, use_qrep):
            return None
        if not NopeQTail._logged:
            NopeQTail._logged = True
            logger.info("MLA decode q tail: q_out and the KV rows in one kernel")
        q_nope, q_pe = layer._q_proj_and_k_up_proj(
            q, x_scale=q_scale, group=True, k_up_proj=False
        )
        rows, lora = q_nope.shape[0], layer.kv_lora_rank
        q_out = torch.empty(
            (rows, q_nope.shape[1], lora + layer.qk_rope_head_dim),
            dtype=attn_metadata.dtype_q,
            device=q.device,
        )
        self._op(
            q_nope.transpose(0, 1),
            layer.W_K_qrep.transpose(1, 2),
            q_pe,
            layer._q_scale,
            k_nope.reshape(rows, lora),
            k_rope.reshape(rows, layer.qk_rope_head_dim),
            kv_cache.view(kv_cache.shape[0], -1, q_out.shape[-1]),
            attn_metadata.slot_mapping,
            layer._k_scale,
            positions,
            layer.rotary_emb.cos_sin_row,
            layer.rotary_emb.is_neox_style,
            out=q_out,
        )
        return DecodeQ(None, None, q_out, rope_cache_done=True)


def select_decode_q_writer(layer):
    """The decode q writer for `layer`, decided once at init; None keeps the
    default path. BF16 absorb without FP4 BMM is what
    `MLAAttention.process_weights_after_loading` turns into an unscaled W_K;
    aiter's query decides which archs take a prestored q_nope."""
    if (
        layer.qrep_enabled
        and isinstance(layer.rotary_emb, NoPositionalRotaryEmbedding)
        # The fixed half of `MLAAttention._absorb_into_q_out`: a BF16 absorb
        # into an FP8 q_out over an FP8 cache.
        and envs.ATOM_MLA_ABSORB_BF16
        and not envs.ATOM_USE_TRITON_MXFP4_BMM
        and layer.kv_cache_dtype == "fp8"
        and not layer.kv_shuffled
        and not layer.use_seg_mla
        # AITER's op takes a power-of-two rope width of at least 2.
        and layer.qk_rope_head_dim >= 2
        and layer.qk_rope_head_dim & (layer.qk_rope_head_dim - 1) == 0
        # Where its byte test runs, and where the absorb it needs is enabled
        # (`MLAAttention._configure_dcp_prefill_routes`); elsewhere the writers
        # below decide, as before.
        and _runs_on_gfx950()
    ):
        return NopeQTail()
    fuse = envs.ATOM_MLA_FUSED_KUP_QPE
    prestored = (
        envs.ATOM_MLA_ABSORB_BF16_FUSE_QOUT
        and envs.ATOM_MLA_ABSORB_BF16
        and not envs.ATOM_USE_TRITON_MXFP4_BMM
        and layer.kv_shuffled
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
        if envs.ATOM_USE_TRITON_MXFP4_BMM:
            reasons.append("ATOM_USE_TRITON_MXFP4_BMM=1")
        if not prestored and not reasons:
            reasons.append("aiter q_nope_prestored_supported() is False")
        _log_kup_qpe(
            "; ".join(reasons) if reasons else "waiting for pure decode with M>=64"
        )
        if prestored and arch_info.is_tdm_avail():
            return FusedKupQpe()
    return PrestoredQOut() if prestored else None
