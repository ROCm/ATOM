# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Trainable Qwen3 GQA backbone for the official DSpark draft checkpoint."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from atomrl.draft_capture import DSparkTeacherBatch
from atomrl.models.dspark import DSparkMLP, DSparkModel
from atomrl.models.eagle3 import RMSNorm


def _local_tensor(value: Any) -> Any:
    """Unwrap an FSDP2 DTensor view before mixing it with captured tensors."""
    to_local = getattr(value, "to_local", None)
    return to_local() if callable(to_local) else value


def _rotate_half(x: Tensor) -> Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


class Qwen3DSparkAttention(nn.Module):
    """Qwen3 GQA attention over teacher context and draft block states."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rms_norm_eps: float,
        rope_theta: float,
        max_position_embeddings: int,
        rope_scaling: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        if num_heads % num_kv_heads:
            raise ValueError("Qwen3 DSpark query heads must divide by KV heads")
        if head_dim % 2:
            raise ValueError("Qwen3 DSpark head_dim must be even for RoPE")
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        self.q_norm = RMSNorm(head_dim, eps=rms_norm_eps)
        self.k_norm = RMSNorm(head_dim, eps=rms_norm_eps)
        self.rope_attention_scaling = 1.0
        rope_type = (rope_scaling or {}).get("rope_type", "default")
        if rope_type == "default":
            inv_freq = 1.0 / (
                rope_theta
                ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
            )
        elif rope_type == "yarn":
            from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
            from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

            rope_config = Qwen3Config(
                hidden_size=hidden_size,
                num_attention_heads=num_heads,
                num_key_value_heads=num_kv_heads,
                head_dim=head_dim,
                max_position_embeddings=max_position_embeddings,
                rope_parameters=rope_scaling,
            )
            inv_freq, self.rope_attention_scaling = ROPE_INIT_FUNCTIONS["yarn"](
                rope_config
            )
        else:
            raise ValueError(f"unsupported Qwen3 DSpark rope_type={rope_type!r}")
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._softmax_scale = head_dim**-0.5

    def _apply(self, fn, *args, **kwargs):
        # ``Module.to(dtype=bf16)`` also casts floating buffers. Rounding
        # ``inv_freq`` to bf16 perturbs RoPE phases by several radians at long
        # positions and no longer matches serving, so keep it in fp32 and only
        # follow device moves.
        inv_freq = self.inv_freq
        module = super()._apply(fn, *args, **kwargs)
        if not inv_freq.is_meta:
            self.inv_freq = inv_freq.to(device=self.inv_freq.device)
        return module

    def _apply_rope_by_position(self, x: Tensor, position_ids: Tensor) -> Tensor:
        if position_ids.shape != (x.shape[0], x.shape[-2]):
            raise ValueError("Qwen3 DSpark position_ids must match [batch, sequence]")
        if position_ids.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise TypeError("Qwen3 DSpark position_ids must have integer dtype")
        frequencies = position_ids.float().unsqueeze(-1) * self.inv_freq
        angles = torch.cat([frequencies, frequencies], dim=-1).unsqueeze(1)
        cos = (angles.cos() * self.rope_attention_scaling).to(dtype=x.dtype)
        sin = (angles.sin() * self.rope_attention_scaling).to(dtype=x.dtype)
        return x * cos + _rotate_half(x) * sin

    def forward(
        self,
        draft_hidden: Tensor,
        context_hidden: Tensor,
        draft_position_ids: Tensor,
        context_position_ids: Tensor,
        attn_mask: Tensor | None = None,
        block_mask: Any = None,
        keep_rows: Tensor | None = None,
        flex_attention_fn: Callable[..., Tensor] | None = None,
    ) -> Tensor:
        batch_size, draft_len, _ = draft_hidden.shape
        context_len = context_hidden.shape[1]

        q = self.q_proj(draft_hidden).view(
            batch_size, draft_len, self.num_heads, self.head_dim
        )
        q = self.q_norm(q).transpose(1, 2)
        all_hidden = torch.cat([context_hidden, draft_hidden], dim=1)
        kv_len = context_len + draft_len
        k = self.k_proj(all_hidden).view(
            batch_size, kv_len, self.num_kv_heads, self.head_dim
        )
        k = self.k_norm(k).transpose(1, 2)
        v = self.v_proj(all_hidden).view(
            batch_size, kv_len, self.num_kv_heads, self.head_dim
        )
        v = v.transpose(1, 2)

        q = self._apply_rope_by_position(q, draft_position_ids)
        full_position_ids = torch.cat([context_position_ids, draft_position_ids], dim=1)
        k = self._apply_rope_by_position(k, full_position_ids)

        enable_gqa = self.num_heads != self.num_kv_heads

        if block_mask is not None:
            if flex_attention_fn is None:
                from atomrl.models.dspark import _flex_kernel

                kernel = _flex_kernel()
                if kernel is None:
                    raise RuntimeError(
                        "Qwen3 DSpark block mask requires flex attention"
                    )
                flex_attention_fn = kernel[1]
            output = flex_attention_fn(
                q,
                k,
                v.contiguous(),
                block_mask=block_mask,
                scale=self._softmax_scale,
                enable_gqa=enable_gqa,
            )
            if keep_rows is not None:
                output = output * keep_rows
        else:
            output = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=0.0,
                is_causal=False,
                scale=self._softmax_scale,
                enable_gqa=enable_gqa,
            )
        output = output.transpose(1, 2).reshape(
            batch_size, draft_len, self.num_heads * self.head_dim
        )
        return self.o_proj(output)


class Qwen3DSparkDecoderLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        intermediate_size: int,
        head_dim: int,
        rms_norm_eps: float,
        rope_theta: float,
        max_position_embeddings: int,
        rope_scaling: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.self_attn = Qwen3DSparkAttention(
            hidden_size,
            num_heads,
            num_kv_heads,
            head_dim,
            rms_norm_eps,
            rope_theta,
            max_position_embeddings,
            rope_scaling,
        )
        self.mlp = DSparkMLP(hidden_size, intermediate_size)
        self.input_layernorm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(hidden_size, eps=rms_norm_eps)

    def forward(
        self,
        draft_hidden: Tensor,
        context_hidden: Tensor,
        draft_position_ids: Tensor,
        context_position_ids: Tensor,
        attn_mask: Tensor | None = None,
        block_mask: Any = None,
        keep_rows: Tensor | None = None,
        flex_attention_fn: Callable[..., Tensor] | None = None,
    ) -> Tensor:
        residual = draft_hidden
        draft_hidden = self.input_layernorm(draft_hidden)
        draft_hidden = self.self_attn(
            draft_hidden,
            context_hidden,
            draft_position_ids,
            context_position_ids,
            attn_mask,
            block_mask,
            keep_rows,
            flex_attention_fn,
        )
        draft_hidden = residual + draft_hidden
        residual = draft_hidden
        draft_hidden = self.post_attention_layernorm(draft_hidden)
        return residual + self.mlp(draft_hidden)


class Qwen3DSparkModel(DSparkModel):
    """Official Qwen3 DSpark topology with shared policy weights passed by value."""

    def __init__(
        self,
        hidden_dim: int = 4096,
        vocab_size: int = 151936,
        num_heads: int = 32,
        num_kv_heads: int = 8,
        num_layers: int = 5,
        target_layer_ids: tuple[int, ...] = (1, 9, 17, 25, 33),
        block_size: int = 7,
        ffn_dim: int = 12288,
        head_dim: int = 128,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 1_000_000.0,
        max_position_embeddings: int = 40960,
        anchor_num: int = 32,
        markov_rank: int = 256,
        enable_confidence_head: bool = True,
        confidence_head_with_markov: bool = True,
        mask_token_id: int = 151669,
        loss_denominator: str = "decay_weight",
        ce_label: str = "data",
        loss_chunk_anchors: int = 0,
        require_compiled_flex: bool = False,
        rope_scaling: dict[str, Any] | None = None,
    ) -> None:
        if not target_layer_ids:
            raise ValueError("Qwen3 DSpark target_layer_ids cannot be empty")
        super().__init__(
            hidden_dim=hidden_dim,
            vocab_size=vocab_size,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            num_layers=0,
            num_target_layers=len(target_layer_ids),
            block_size=block_size,
            ffn_dim=ffn_dim,
            rms_norm_eps=rms_norm_eps,
            rope_theta=rope_theta,
            anchor_num=anchor_num,
            markov_rank=markov_rank,
            enable_confidence_head=enable_confidence_head,
            confidence_head_with_markov=confidence_head_with_markov,
            mask_token_id=mask_token_id,
            block_causal=False,
            loss_denominator=loss_denominator,
            ce_label=ce_label,
            loss_chunk_anchors=loss_chunk_anchors,
            require_compiled_flex=require_compiled_flex,
        )
        self.target_layer_ids = tuple(target_layer_ids)
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.layers = nn.ModuleList(
            [
                Qwen3DSparkDecoderLayer(
                    hidden_dim,
                    num_heads,
                    num_kv_heads,
                    ffn_dim,
                    head_dim,
                    rms_norm_eps,
                    rope_theta,
                    max_position_embeddings,
                    rope_scaling,
                )
                for _ in range(num_layers)
            ]
        )

    @staticmethod
    def _batch_dim(tensor: Tensor, name: str, unbatched_ndim: int) -> Tensor:
        if tensor.ndim == unbatched_ndim:
            tensor = tensor.unsqueeze(0)
        if tensor.shape[0] != 1:
            raise ValueError(f"Qwen3 DSpark packed {name} must have one batch row")
        return tensor

    def forward(
        self,
        teacher_batch: DSparkTeacherBatch,
        *,
        lm_head_weight: Tensor,
        embed_weight: Tensor | None = None,
        ce_alpha: float = 0.1,
        l1_alpha: float = 0.9,
        conf_alpha: float = 1.0,
        decay_gamma: float = 4.0,
        loss_metadata: dict[str, Tensor] | None = None,
        global_denominator: Tensor | None = None,
    ) -> dict[str, Tensor | list[Tensor]]:
        """Train on a packed teacher batch.

        Only the anchor selection in ``loss_metadata`` is reusable; all derived
        masks and its local denominator are rebuilt from ``teacher_batch``.
        The caller may provide a validated train-batch denominator while the
        derived masks and local denominator are still rebuilt for safety.
        """
        input_ids = self._batch_dim(teacher_batch.packed_input_ids, "input IDs", 1)
        loss_mask = self._batch_dim(teacher_batch.draft_loss_mask, "loss mask", 1)
        document_ids = self._batch_dim(teacher_batch.document_ids, "document IDs", 1)
        position_ids = self._batch_dim(
            teacher_batch.packed_position_ids, "position IDs", 1
        )
        aux_hidden = self._batch_dim(
            teacher_batch.aux_hidden_states, "aux hidden states", 2
        )
        final_hidden = self._batch_dim(
            teacher_batch.final_hidden_states, "final hidden states", 2
        )
        if loss_metadata is None:
            loss_metadata = self.prepare_loss_metadata(
                input_ids,
                loss_mask,
                decay_gamma,
                document_ids=document_ids,
                position_ids=position_ids,
            )
        else:
            try:
                anchors = loss_metadata["anchors"]
                block_keep_mask = loss_metadata["block_keep_mask"]
            except KeyError as exc:
                raise ValueError(
                    "Qwen3 DSpark loss_metadata requires anchors and block_keep_mask"
                ) from exc
            loss_metadata = self.prepare_loss_metadata(
                input_ids,
                loss_mask,
                decay_gamma,
                anchors=anchors,
                block_keep_mask=block_keep_mask,
                document_ids=document_ids,
                position_ids=position_ids,
            )
        detached_head = lm_head_weight.detach()
        token_embeds = teacher_batch.token_embeddings
        mask_embedding = teacher_batch.mask_embedding
        if token_embeds is None or mask_embedding is None:
            if embed_weight is None:
                raise ValueError(
                    "Qwen3 online forward requires captured token_embeddings and "
                    "mask_embedding when embed_weight is absent"
                )
            detached_embed = embed_weight.detach()
            token_embeds = F.embedding(input_ids, detached_embed)
            mask_embedding = None
        else:
            detached_embed = None
            token_embeds = self._batch_dim(token_embeds, "token embeddings", 2)
            mask_embedding = _local_tensor(mask_embedding.detach())
        return super().forward(
            input_ids=input_ids,
            token_embeds=token_embeds,
            aux_hidden_states=aux_hidden,
            teacher_lm_head_weight=detached_head,
            embed_weight=detached_embed,
            mask_embedding=mask_embedding,
            loss_mask=loss_mask,
            target_hidden_states=final_hidden,
            ce_alpha=ce_alpha,
            l1_alpha=l1_alpha,
            conf_alpha=conf_alpha,
            decay_gamma=decay_gamma,
            loss_metadata=loss_metadata,
            global_denominator=global_denominator,
        )


__all__ = [
    "Qwen3DSparkAttention",
    "Qwen3DSparkDecoderLayer",
    "Qwen3DSparkModel",
]
