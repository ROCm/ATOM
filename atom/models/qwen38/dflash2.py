# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Profile-driven native DFlash2 draft model."""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar

import torch
from aiter.rotary_embedding import get_rope
from torch import nn

from atom.model_loader.weight_names import WeightsMapper
from atom.model_ops.dflash2_attention import dflash2_paged_block_attention
from atom.model_ops.dflash2_conv import dflash2_grouped_conv
from atom.model_ops.dflash2_kv_write import (
    dflash2_norm_rope_cache,
    layer_stride,
    positions_in_range,
)
from atom.model_ops.layernorm import DualRMSNorm, RMSNorm
from atom.model_ops.linear import QKVParallelLinear, ReplicatedLinear, RowParallelLinear
from atom.model_ops.utils import atom_parameter
from atom.models.dspark_draft import (
    AllocationCap,
    DSparkDraftModel,
    DSparkGQADecoderLayer,
    KVCacheBinding,
    draft_quant_config,
    draft_rope_kwargs,
    linear_out,
)
from atom.models.qwen3 import Qwen3MLP
from atom.models.qwen38 import dflash2_contract
from atom.models.qwen38.dflash2_selector import (
    DFlash2SamplingBinding,
    select_candidate_path,
    selector_edge_scores,
)
from atom.models.qwen38.dflash2_taps import (
    glm53_flash_target_post_layer_hidden,
    glm53_target_post_layer_hidden,
    kimi_k31_attn_res_extract,
    kimi_k31_target_attn_res_hidden,
    minimax_m31_target_post_layer_hidden,
    qwen38_target_post_layer_hidden,
)
from atom.spec_decode.draft_kv import DraftKvPoolSpec, draft_kv_dtype
from atom.spec_decode.drafter import AuxCaptureSpec

validate_qwen38_dflash2_config = dflash2_contract.validate_dflash2_admission
validate_text_only_request = dflash2_contract.validate_text_only_request
reject_qwen38_mono = dflash2_contract.reject_qwen38_mono
_TARGET_LAYER_IDS = dflash2_contract.TARGET_LAYER_IDS
_TAP_ADAPTERS = {
    "qwen38_post_layer": qwen38_target_post_layer_hidden,
    "minimax_m31_post_layer": minimax_m31_target_post_layer_hidden,
    "glm53_flash_post_layer": glm53_flash_target_post_layer_hidden,
    "glm53_post_layer": glm53_target_post_layer_hidden,
    "kimi_k31_attn_res": kimi_k31_target_attn_res_hidden,
}


def dflash2_tap_adapter(profile: dflash2_contract.DFlash2Profile):
    """Return a registered target tap adapter or fail before model allocation."""
    adapter = _TAP_ADAPTERS.get(profile.tap_adapter_id)
    if adapter is None:
        raise NotImplementedError(
            f"DFlash2 profile {profile.profile_id!r} requires tap adapter "
            f"{profile.tap_adapter_id!r}, which is not registered in this build"
        )
    return adapter


def validate_dflash2_rope_bound(
    max_model_len: int, block_rows: int, rope_rows: int
) -> None:
    required_rows = max_model_len + block_rows
    if required_rows > rope_rows:
        raise ValueError(
            f"max_model_len {max_model_len} + a {block_rows}-row block past the "
            f"anchor requires {required_rows} RoPE rows, but the DFlash2 RoPE "
            f"cache has {rope_rows}"
        )


def validate_dflash2_positions(
    positions: torch.Tensor, rope_max_row: int
) -> torch.Tensor:
    if positions.is_cuda:
        torch._assert_async(
            positions_in_range(positions, rope_max_row),
            f"DFlash2 positions exceed RoPE cache maximum {rope_max_row}",
        )
        return positions
    valid = torch.all((positions >= 0) & (positions <= rope_max_row))
    if not bool(valid):
        observed = int(positions.max()) if positions.numel() else -1
        raise RuntimeError(
            f"DFlash2 position {observed} exceeds RoPE cache maximum {rope_max_row}"
        )
    return positions


def normalize_dflash2_text_positions(positions: torch.Tensor) -> torch.Tensor:
    """Collapse Qwen3.8's equal text MRoPE planes to scalar token positions."""
    if positions.ndim == 1:
        return positions
    message = (
        "DFlash2 is text-only; non-identical Qwen3.8 MRoPE position planes "
        "require non-speculative multimodal serving"
    )
    if positions.ndim != 2 or positions.shape[0] != 3:
        raise ValueError(f"{message}, got shape {tuple(positions.shape)}")
    equal_planes = torch.all(positions == positions[0:1])
    if positions.is_cuda:
        torch._assert_async(equal_planes, message)
    elif not bool(equal_planes):
        raise ValueError(message)
    return positions[0]


class DFlash2GroupedConv(nn.Module):
    """Checkpoint-compatible dynamic two-tap convolution."""

    def __init__(
        self,
        hidden_size: int,
        *,
        taps: int,
        group_size: int,
        block_size: int,
        quant_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if taps != 2:
            raise ValueError(f"DFlash2 convolution kernel size must be 2, got {taps}")
        if hidden_size % group_size:
            raise ValueError(
                f"conv_group_size={group_size} must divide hidden_size={hidden_size}"
            )
        self.block_size = block_size
        self.group_size = group_size
        self.num_groups = hidden_size // group_size
        self.base_kernel = atom_parameter(torch.empty(2, taps, hidden_size))
        self.kernel_projection = ReplicatedLinear(
            hidden_size,
            2 * taps * self.num_groups,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.kernel_projection",
        )

    def _convolve(
        self, hidden_states: torch.Tensor, delta: torch.Tensor, side: int
    ) -> torch.Tensor:
        return dflash2_grouped_conv(
            hidden_states,
            delta,
            self.base_kernel[side],
            self.block_size,
            self.group_size,
        )

    def prepare(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        coefficients = linear_out(self.kernel_projection(hidden_states)).view(
            hidden_states.shape[0], 2, 2, self.num_groups
        )
        return self._convolve(hidden_states, coefficients[:, 0], 0), coefficients[:, 1]

    def finish(
        self, hidden_states: torch.Tensor, coefficients: torch.Tensor
    ) -> torch.Tensor:
        return self._convolve(hidden_states, coefficients, 1)


class DFlash2Attention(nn.Module):
    """Qwen3 GQA projection/cache contract used by the DFlash2 block."""

    def __init__(
        self, config, layer_num: int, quant_config=None, prefix="", block_size=None
    ):
        super().__init__()
        self.hidden_size = int(config.hidden_size)
        self.total_num_heads = int(config.num_attention_heads)
        self.total_num_kv_heads = int(config.num_key_value_heads)
        self.block_size = int(block_size or config.dflash_config["block_size"])
        self.head_dim = int(
            getattr(
                config,
                "head_dim",
                self.hidden_size // self.total_num_heads,
            )
        )
        self.qkv_proj = QKVParallelLinear(
            self.hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=bool(getattr(config, "attention_bias", False)),
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.num_heads = self.qkv_proj.num_heads
        self.num_kv_heads = self.qkv_proj.num_kv_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.qk_norm = DualRMSNorm(
            self.q_norm,
            self.k_norm,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            prefix=f"{prefix}.qk_norm",
        )
        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            **draft_rope_kwargs(config, is_neox_style=True),
        )
        self.kv = KVCacheBinding(layer_num)
        self.block_attn = None

    def use_block_read(self, block_attn) -> None:
        self.block_attn = block_attn
        self.kv.check_cache = block_attn.check_cache

    def _qkv(self, hidden_states):
        qkv = linear_out(self.qkv_proj(hidden_states))
        return qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

    def forward(self, positions, hidden_states):
        from atom.utils.forward_context import get_forward_context

        q, k, v = self._qkv(hidden_states)
        if not self.kv.bound:
            q, k = self.qk_norm(q, k)
            q, k = self.rotary_emb(positions, q, k)
            output = q.new_zeros((q.shape[0], self.num_heads * self.head_dim))
            return linear_out(self.o_proj(output))
        metadata = get_forward_context().attn_metadata
        q = self.norm_rope_write(
            q, k, v, 0, 1, positions, metadata.slot_mapping[: q.shape[0]]
        )
        output = self.block_attn(
            q.view(-1, self.num_heads, self.head_dim),
            self.kv.k_cache,
            self.kv.v_cache,
            metadata.block_tables,
            metadata.context_lens[: metadata.block_tables.shape[0]],
            metadata.cu_seqlens_q,
            metadata.max_seqlen_q,
            metadata.max_seqlen_k,
            self.kv.k_scale,
            self.kv.v_scale,
        )
        return linear_out(self.o_proj(output.flatten(1)))

    def _write_kv(self, k, v, slots):
        import aiter

        if k.shape[0] != slots.numel():
            raise ValueError(
                "DFlash2 writes the KV of every context or block row: got "
                f"{k.shape[0]} rows for {slots.numel()} slots"
            )
        k_cache, v_cache = self.kv.k_cache, self.kv.v_cache
        if k_cache.dtype.itemsize == 1:
            maximum = torch.finfo(k_cache.dtype).max
            k, v = k.clamp(-maximum, maximum), v.clamp(-maximum, maximum)
        aiter.reshape_and_cache_flash(
            k.view(-1, self.num_kv_heads, self.head_dim),
            v.view(-1, self.num_kv_heads, self.head_dim),
            k_cache,
            v_cache,
            slots,
            "fp8" if k_cache.dtype.itemsize == 1 else "auto",
            self.kv.k_scale,
            self.kv.v_scale,
        )

    def norm_rope_write(
        self,
        q,
        k,
        v,
        kv_stride_l,
        num_layers,
        positions,
        slots,
        k_weight=None,
        cache_stride_l=0,
    ):
        """q/k norm + RoPE and the K/V write of ``num_layers`` layers from
        this one's (`dflash2_norm_rope_cache`); returns the query, if any."""
        if k.shape[0] != slots.numel():
            raise ValueError(
                "DFlash2 writes the KV of every context or block row: got "
                f"{k.shape[0]} rows for {slots.numel()} slots"
            )
        rope = self.rotary_emb
        return dflash2_norm_rope_cache(
            q,
            k,
            v,
            kv_stride_l,
            num_layers,
            positions,
            slots,
            None if q is None else self.q_norm.weight,
            self.k_norm.weight if k_weight is None else k_weight,
            0 if k_weight is None else k_weight.stride(0),
            self.qk_norm._eps,
            rope.cos_cache.squeeze(-2).squeeze(-2),
            rope.sin_cache.squeeze(-2).squeeze(-2),
            self.kv.k_cache,
            self.kv.v_cache,
            cache_stride_l,
            self.kv.k_scale,
            self.kv.v_scale,
        )

    def write_context_kv(self, ctx_hidden, positions, slot_mapping):
        from aiter.tuned_gemm import tgemm

        kv = tgemm.mm(ctx_hidden, self.context_kv_weight(), None)
        self.write_context_rows(kv, 1, positions, slot_mapping)

    def context_kv_weight(self) -> torch.Tensor:
        """The rows of the projection a context row's KV comes from."""
        return self.qkv_proj.weight[self.q_size :]

    def context_norm_weight(self) -> torch.Tensor:
        return self.k_norm.weight

    def write_context_rows(
        self, kv, num_layers, positions, slots, norm_weight=None, cache_stride_l=0
    ) -> None:
        """Write ``num_layers`` layers' context KV, laid out side by side in
        ``kv``, from this layer's cache at ``cache_stride_l``."""
        self.norm_rope_write(
            None,
            kv[:, : self.kv_size],
            kv[:, self.kv_size : 2 * self.kv_size],
            2 * self.kv_size,
            num_layers,
            positions,
            slots,
            k_weight=norm_weight,
            cache_stride_l=cache_stride_l,
        )


class DFlash2DecoderLayer(DSparkGQADecoderLayer):
    def __init__(
        self,
        config,
        layer_num: int,
        quant_config=None,
        prefix: str = "",
        block_size=None,
    ) -> None:
        nn.Module.__init__(self)
        self.self_attn = DFlash2Attention(
            config,
            layer_num,
            quant_config,
            prefix=f"{prefix}.self_attn",
            block_size=block_size,
        )
        self.mlp = Qwen3MLP(
            config.hidden_size,
            config.intermediate_size,
            config.hidden_act,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        conv = config.dflash_config
        args = {
            "hidden_size": int(config.hidden_size),
            "taps": int(conv["conv_kernel_size"]),
            "group_size": int(conv["conv_group_size"]),
            "block_size": int(block_size or conv["block_size"]),
            "quant_config": quant_config,
        }
        self.attention_conv = DFlash2GroupedConv(
            **args, prefix=f"{prefix}.attention_conv"
        )
        self.mlp_conv = DFlash2GroupedConv(**args, prefix=f"{prefix}.mlp_conv")

    def forward(self, positions, hidden_states, residual=None):
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states, coefficients = self.attention_conv.prepare(hidden_states)
        hidden_states = self.self_attn(positions, hidden_states)
        hidden_states = self.attention_conv.finish(hidden_states, coefficients)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states, coefficients = self.mlp_conv.prepare(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.mlp_conv.finish(hidden_states, coefficients)
        return hidden_states, residual


class CandidateSelector(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
        rank: int,
        top_k: int,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.top_k = top_k
        self.predecessor_codebook = atom_parameter(torch.empty(vocab_size, rank))
        self.successor_codebook = atom_parameter(torch.empty(vocab_size, rank))
        self.hidden_projection = ReplicatedLinear(
            hidden_size,
            rank,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.hidden_projection",
        )

    def forward(self, candidate_ids, unary_logits, hidden_states, anchor_token_ids):
        hidden = linear_out(self.hidden_projection(hidden_states))
        return selector_edge_scores(
            self.predecessor_codebook,
            self.successor_codebook,
            candidate_ids,
            unary_logits,
            hidden,
            anchor_token_ids,
        )


def global_topk_candidates(lm_head, hidden_states, top_k: int):
    """Top-k from the TP-global vocabulary with only O(TP*K) communication."""
    return lm_head.global_topk_candidates(hidden_states, top_k)


def dflash2_block_attention_mask(
    query_positions: torch.Tensor,
    key_positions: torch.Tensor,
    *,
    block_start: int,
    block_size: int,
    sliding_window: int,
) -> torch.Tensor:
    """Exact DFlash2 visibility: sliding context plus the whole draft block."""
    queries = query_positions[:, None]
    keys = key_positions[None, :]
    block = (keys >= block_start) & (keys < block_start + block_size)
    context = (keys < block_start) & (keys >= queries - sliding_window + 1)
    return block | context


def dflash2_masked_attention_reference(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    query_positions: torch.Tensor,
    key_positions: torch.Tensor,
    block_start: int,
    block_size: int,
    sliding_window: int,
) -> torch.Tensor:
    """Small PyTorch reference for the per-query DFlash2 attention mask."""
    mask = dflash2_block_attention_mask(
        query_positions,
        key_positions,
        block_start=block_start,
        block_size=block_size,
        sliding_window=sliding_window,
    )
    scores = query.float() @ key.float().transpose(-1, -2)
    scores.masked_fill_(~mask, float("-inf"))
    return (scores.softmax(-1) @ value.float()).to(query.dtype)


class _DFlash2SlidingBlockAttention:
    """Host wrapper for ATOM's dynamic-width DFlash2 block read."""

    def __init__(self, *args, sliding_window: int, **kwargs) -> None:
        self.block_size = int(kwargs["block_rows"])
        self.num_kv_heads = int(kwargs["num_kv_heads"])
        self.head_size = int(kwargs["head_size"])
        self.cache_block_size = int(kwargs["block_size"])
        self.kv_dtype = kwargs["kv_dtype"]
        self.sliding_window = int(sliding_window)
        self.softmax_scale = float(kwargs["softmax_scale"])
        self.causal_block = bool(kwargs.get("causal_block", False))

    def check_cache(self, k_cache, v_cache) -> None:
        built = (self.cache_block_size, self.num_kv_heads, self.head_size)
        for name, cache in (("K", k_cache), ("V", v_cache)):
            if (tuple(cache.shape[1:]), cache.dtype) != (built, self.kv_dtype):
                raise ValueError(
                    f"DFlash2 block attention was built for [entries, *{built}] "
                    f"in {self.kv_dtype}, but is bound to a {name} cache of "
                    f"{tuple(cache.shape)} in {cache.dtype}"
                )

    def __call__(
        self,
        q,
        k_cache,
        v_cache,
        block_tables,
        kv_lens,
        query_start_loc,
        max_query_len,
        max_kv_len,
        k_descale,
        v_descale,
    ):
        batch = kv_lens.shape[0]
        if max_query_len != self.block_size or q.shape[0] != batch * self.block_size:
            raise ValueError(
                f"DFlash2 attention needs uniform active width {self.block_size}, "
                f"got max_query_len={max_query_len} and {q.shape[0]} rows for "
                f"B={batch}"
            )
        return dflash2_paged_block_attention(
            q,
            k_cache,
            v_cache,
            block_tables,
            kv_lens,
            query_start_loc,
            max_query_len,
            max_kv_len,
            k_descale,
            v_descale,
            self.cache_block_size,
            self.sliding_window,
            softmax_scale=self.softmax_scale,
            causal_block=self.causal_block,
        )


class DFlash2Model(DSparkDraftModel):
    """Profile-driven native draft compatible with the shared block ABI."""

    block_attention_is_mla = False
    # [bonus, mask x (block_size - 1)] at the bonus position onward, every
    # row's KV written: the block the checkpoint was trained on.
    block_starts_at_bonus = True
    kv_pool_spec = DraftKvPoolSpec()
    supports_lossless_draft = True
    supports_dflash2_lossless = True
    lossless_block_verify = False
    dflash2_sampling: DFlash2SamplingBinding | None = None
    # `_context_kv_plan`'s (cache binding, plan or None); None until built.
    _ctx_kv: tuple | None = None

    packed_modules_mapping: ClassVar[dict[str, tuple]] = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }
    weights_mapper = WeightsMapper(
        orig_to_new_substr={
            "encoder.output_norm_enc.": "hidden_norm.",
            "encoder.fc.": "fc.",
        },
        orig_to_new_prefix={"norm.": "final_norm."},
    )
    skip_weight_prefixes: ClassVar[list[str]] = ["embed_tokens.", "lm_head."]
    decoder_layer_class: ClassVar[type] = DFlash2DecoderLayer

    def __new__(cls, atom_config=None, *args, **kwargs):
        # One public architecture for both attention kinds: an MLA config
        # (re-declared by `_normalize_dflash2_config`) builds the MLA draft.
        hf_config = getattr(atom_config, "hf_config", None)
        model_class = cls
        if cls is DFlash2Model and getattr(hf_config, "dflash2_mla", None):
            from atom.models.kimi_k3_dflash2 import KimiK3DFlash2

            model_class = KimiK3DFlash2
        return super().__new__(model_class)

    def __init__(self, atom_config, layer_offset: int = 0) -> None:
        super().__init__()
        config = atom_config.hf_config
        target_config = getattr(atom_config, "dflash2_target_hf_config", None)
        if target_config is None:
            raise ValueError(
                "DFlash2 model construction requires dflash2_target_hf_config"
            )
        self.profile = dflash2_contract.resolve_dflash2_profile(config, target_config)
        self._tap_adapter = dflash2_tap_adapter(self.profile)
        quant_config = draft_quant_config(
            config, draft=f"{self.profile.profile_id} DFlash2"
        )
        self.config = config
        self.vocab_size = self.profile.vocab_size
        self.hidden_size = self.profile.hidden_size
        self.noise_token_id = self.profile.mask_token_id
        self.target_layer_ids = self.profile.target_layer_ids
        self.max_block_size = self.profile.block_size
        self.block_size = 1 + int(atom_config.speculative_config.num_speculative_tokens)
        self.fc = ReplicatedLinear(
            self.profile.tap_width,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix="fc",
        )
        self.hidden_norm = RMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.layers = nn.ModuleList(
            [
                self.decoder_layer_class(
                    config,
                    layer_offset + index,
                    quant_config,
                    prefix=f"layers.{index}",
                    block_size=self.block_size,
                )
                for index in range(self.profile.num_hidden_layers)
            ]
        )
        self.final_norm = RMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.candidate_selector = CandidateSelector(
            self.hidden_size,
            self.vocab_size,
            self.profile.selector_rank,
            self.profile.selector_top_k,
            prefix="candidate_selector",
        )
        self.embed_tokens = None
        self.lm_head = None
        self.dflash2_sampling = None
        self._alloc_cap = AllocationCap(
            int(atom_config.max_num_seqs), torch.get_default_device()
        )
        attn = self.layers[0].self_attn
        block_attn = _DFlash2SlidingBlockAttention(
            torch.get_default_device(),
            max_bs=int(atom_config.max_num_seqs),
            max_model_len=int(atom_config.max_model_len),
            num_heads=attn.num_heads,
            num_kv_heads=attn.num_kv_heads,
            block_rows=self.block_size,
            head_size=attn.head_dim,
            block_size=int(self.kv_pool_spec.entry_tokens(atom_config)),
            kv_dtype=draft_kv_dtype(atom_config),
            softmax_scale=getattr(attn, "softmax_scale", attn.head_dim**-0.5),
            sliding_window=self.profile.sliding_window,
            causal_block=self.profile.causal_block,
        )
        for layer in self.layers:
            layer.self_attn.use_block_read(block_attn)
        self._rope_max_row = int(attn.rotary_emb.cos_cache.shape[0]) - 1
        validate_dflash2_rope_bound(
            int(atom_config.max_model_len), self.block_size, self._rope_max_row + 1
        )

    def prepare_paged_block(
        self,
        attn_metadata,
        block_tables,
        block_positions,
        slots,
        ctx_lens,
        allocated_pages,
        scheduled_bs,
        entry_tokens,
    ) -> None:
        del attn_metadata, block_tables
        allocation = self._alloc_cap.apply(
            allocated_pages,
            scheduled_bs,
            block_positions,
            slots,
            entry_tokens,
        )
        torch.minimum(ctx_lens, allocation, out=ctx_lens)

    def target_aux_capture_spec(self, layer_ids, hidden_size, target_layers):
        ids = tuple(int(value) for value in layer_ids)
        if ids != self.profile.target_layer_ids:
            raise ValueError(
                "DFlash2 target_layer_ids must be "
                f"{self.profile.target_layer_ids}, got {ids}"
            )
        if int(hidden_size) != self.profile.hidden_size:
            raise ValueError(
                f"DFlash2 profile {self.profile.profile_id!r} requires target "
                f"hidden size {self.profile.hidden_size}, got {hidden_size}"
            )
        if len(target_layers) != self.profile.num_target_layers:
            raise ValueError(
                f"DFlash2 profile {self.profile.profile_id!r} requires a "
                f"{self.profile.num_target_layers}-layer target, got "
                f"{len(target_layers)}"
            )
        for layer_id in ids:
            layer = target_layers[layer_id]
            if self.profile.tap_adapter_id == "minimax_m31_post_layer":
                if not callable(getattr(layer, "aux_hidden_state", None)):
                    raise TypeError(
                        f"DFlash2 {self.profile.profile_id} target layer "
                        f"{layer_id} does not expose its aux_hidden_state contract"
                    )
                continue
            if self.profile.tap_adapter_id == "glm53_post_layer" and not callable(
                getattr(layer, "aux_hidden_state", None)
            ):
                raise TypeError(
                    f"DFlash2 {self.profile.profile_id} target layer "
                    f"{layer_id} does not expose its aux_hidden_state contract"
                )
            layer_index_attr = (
                "layer_num"
                if self.profile.tap_adapter_id == "glm53_flash_post_layer"
                else "layer_idx"
            )
            observed = getattr(layer, layer_index_attr, None)
            if observed != layer_id:
                raise ValueError(
                    f"DFlash2 target stack layer {layer_id} has {layer_index_attr} "
                    f"{observed!r}, expected {layer_id}"
                )
        if self.profile.tap_adapter_id == "kimi_k31_attn_res":
            return AuxCaptureSpec(
                ids, hidden_size, kimi_k31_attn_res_extract(target_layers, ids)
            )
        return AuxCaptureSpec(ids, hidden_size, self._tap_adapter)

    def checkpoint_weight_names(self) -> tuple[str, ...]:
        names = ["fc.weight", "hidden_norm.weight", "final_norm.weight"]
        for index in range(self.profile.num_hidden_layers):
            prefix = f"layers.{index}"
            names.extend(
                (
                    f"{prefix}.attention_conv.base_kernel",
                    f"{prefix}.attention_conv.kernel_projection.weight",
                    f"{prefix}.mlp_conv.base_kernel",
                    f"{prefix}.mlp_conv.kernel_projection.weight",
                )
            )
        names.extend(
            (
                "candidate_selector.predecessor_codebook",
                "candidate_selector.successor_codebook",
                "candidate_selector.hidden_projection.weight",
            )
        )
        return tuple(names)

    def load_weights(self, weights) -> set[str]:
        """Load an iterable of public checkpoint tensors with strict coverage."""
        parameters = dict(self.named_parameters())
        loaded: set[str] = set()
        packed_expected: dict[str, set] = {}
        for parameter_name in parameters:
            for packed, shard_id in self.packed_modules_mapping.values():
                if f".{packed}." in parameter_name:
                    packed_expected.setdefault(parameter_name, set()).add(shard_id)
        packed_loaded: dict[str, set] = {}
        duplicate_shards: list[tuple[str, object]] = []
        duplicate_weights: list[str] = []
        unexpected: list[str] = []
        for checkpoint_name, tensor in weights:
            if any(
                checkpoint_name.startswith(prefix)
                for prefix in self.skip_weight_prefixes
            ):
                continue
            mapped = self.weights_mapper.apply_list([checkpoint_name])
            if not mapped:
                continue
            name = mapped[0]
            shard_id = None
            for source, (
                packed,
                candidate_shard,
            ) in self.packed_modules_mapping.items():
                marker = f".{source}."
                if marker in name:
                    name = name.replace(marker, f".{packed}.", 1)
                    shard_id = candidate_shard
                    break
            parameter = parameters.get(name)
            if parameter is None:
                unexpected.append(checkpoint_name)
                continue
            if shard_id is None and name in loaded:
                duplicate_weights.append(name)
                continue
            loader = getattr(parameter, "weight_loader", None)
            if loader is None:
                parameter.data.copy_(
                    tensor.to(device=parameter.device, dtype=parameter.dtype)
                )
            elif shard_id is None:
                loader(parameter, tensor)
            else:
                shards = packed_loaded.setdefault(name, set())
                if shard_id in shards:
                    duplicate_shards.append((name, shard_id))
                    continue
                loader(parameter, tensor, shard_id)
                shards.add(shard_id)
            if shard_id is None:
                loaded.add(name)

        expected = {
            name
            for name in parameters
            if not any(name.startswith(prefix) for prefix in self.skip_weight_prefixes)
        }
        incomplete_packed = []
        for name, expected_shards in packed_expected.items():
            missing_shards = expected_shards - packed_loaded.get(name, set())
            if missing_shards:
                incomplete_packed.append((name, sorted(missing_shards, key=str)))
            else:
                loaded.add(name)
        missing = sorted(expected - loaded)
        if missing or unexpected or duplicate_shards or duplicate_weights:
            details = []
            for name, shards in incomplete_packed:
                details.append(f"{name} missing packed shards {shards}")
            for name, shard in duplicate_shards:
                details.append(f"duplicate packed shard {shard!r} for {name}")
            for name in duplicate_weights:
                details.append(f"duplicate checkpoint weight {name}")
            if missing:
                unpacked_missing = [
                    name for name in missing if name not in packed_expected
                ]
                if unpacked_missing:
                    details.append(f"missing checkpoint weights: {unpacked_missing}")
            if unexpected:
                details.append(f"unexpected checkpoint weights: {sorted(unexpected)}")
            raise ValueError("; ".join(details))
        self._ctx_kv = None
        return loaded

    def project_context(self, taps: Sequence[torch.Tensor]) -> torch.Tensor:
        return self.hidden_norm(linear_out(self.fc(self.concat_taps(taps))))

    def write_context_kv(
        self, taps, positions, slot_mapping=None, pcp_num_tokens=None
    ) -> None:
        from atom.utils.forward_context import get_forward_context

        positions = self.rope_positions(positions)
        plan = None
        if (
            pcp_num_tokens is None
            and slot_mapping is not None
            and not get_forward_context().context.is_dummy_run
        ):
            plan = self._context_kv_plan()
        if plan is None:
            super().write_context_kv(taps, positions, slot_mapping, pcp_num_tokens)
            return
        from aiter.tuned_gemm import tgemm

        weight, norm_weight, cache_stride_l = plan
        kv = tgemm.mm(self.project_context(taps), weight, None)
        self.context_layers[0].self_attn.write_context_rows(
            kv,
            len(self.context_layers),
            positions,
            slot_mapping,
            norm_weight,
            cache_stride_l,
        )

    def _context_kv_plan(self):
        """``(every layer's `context_kv_weight` as one weight, the layers'
        `context_norm_weight` stacked, element stride between layers'
        caches)``, so one GEMM and one `write_context_rows` write every
        layer's context K/V; None where the caches are not at one fixed stride.

        Built eagerly, outside capture, once per cache binding; `load_weights`
        drops it, since the weight is a copy."""
        attns = [layer.self_attn for layer in self.context_layers]
        if not attns[0].kv.bound:
            return None
        binding = tuple(
            t.data_ptr() for a in attns for t in (a.kv.k_cache, a.kv.v_cache)
        )
        if self._ctx_kv is None or self._ctx_kv[0] != binding:
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                return None
            stride = layer_stride([a.kv.k_cache for a in attns])
            plan = None
            if (
                stride >= 0
                and stride == layer_stride([a.kv.v_cache for a in attns])
                and all(a.kv.k_scale is attns[0].kv.k_scale for a in attns)
                and all(a.kv.v_scale is attns[0].kv.v_scale for a in attns)
            ):
                weight = torch.cat([a.context_kv_weight() for a in attns])
                norm_weight = torch.stack([a.context_norm_weight() for a in attns])
                plan = (weight.contiguous(), norm_weight.contiguous(), stride)
            self._ctx_kv = (binding, plan)
        return self._ctx_kv[1]

    def write_projected_context_kv(self, hidden, positions, slot_mapping):
        for layer in self.context_layers:
            layer.write_context_kv(hidden, positions, slot_mapping)

    def rope_positions(self, positions):
        return validate_dflash2_positions(positions, self._rope_max_row)

    def compute_candidates(self, hidden_states):
        return global_topk_candidates(
            self.lm_head, hidden_states, self.candidate_selector.top_k
        )

    def bind_dflash2_sampling(self, binding: DFlash2SamplingBinding) -> None:
        """Bind runtime-owned sampled-selector state before graph capture."""
        if not isinstance(binding, DFlash2SamplingBinding):
            raise TypeError(
                "DFlash2 sampling binding must be DFlash2SamplingBinding, got "
                f"{type(binding).__name__}"
            )
        self.dflash2_sampling = binding

    def stage_dflash2_sampling_positions(
        self, anchor_positions: torch.Tensor, num_draft: int
    ) -> None:
        """Refresh graph-owned per-request proposal counters from staged anchors."""
        if num_draft != self.block_size - 1:
            raise ValueError(
                f"DFlash2 active block expects {self.block_size - 1} proposals, "
                f"got {num_draft}"
            )
        binding = self.dflash2_sampling
        if binding is None:
            return
        batch = anchor_positions.shape[0]
        torch.add(
            anchor_positions[:, None],
            binding.position_offsets[None, :num_draft],
            out=binding.positions[:batch],
        )

    def block_query_rows(self, num_draft: int) -> int:
        if num_draft != self.block_size - 1:
            raise ValueError(
                f"DFlash2 active block expects {self.block_size - 1} proposals, "
                f"got {num_draft}"
            )
        return num_draft + 1

    def block_backbone(self, input_ids, positions, num_draft):
        if num_draft != self.block_size - 1:
            raise ValueError(
                f"DFlash2 active block expects {self.block_size - 1} proposals, "
                f"got {num_draft}"
            )
        batch = input_ids.shape[0]
        block_positions = positions.view(batch, self.block_size).flatten()
        block_ids = input_ids.new_full((batch, self.block_size), self.noise_token_id)
        block_ids[:, 0] = input_ids
        hidden = self.embed_tokens(block_ids.flatten())
        residual = None
        rope_positions = self.rope_positions(block_positions)
        for layer in self.layers:
            hidden, residual = layer(rope_positions, hidden, residual)
        hidden, _ = self.final_norm(hidden, residual)
        proposal_hidden = hidden.view(batch, self.block_size, -1)[:, 1:]
        return proposal_hidden.flatten(0, 1), proposal_hidden

    def head_and_sample(
        self, out, anchor_ids: torch.Tensor, num_draft: int, *, greedy: bool = False
    ):
        if num_draft != self.block_size - 1:
            raise ValueError(
                f"DFlash2 active block expects {self.block_size - 1} proposals, "
                f"got {num_draft}"
            )
        head_hidden, selector_hidden = out
        candidate_ids, unary_logits = self.compute_candidates(head_hidden)
        batch = anchor_ids.shape[0]
        candidate_ids = candidate_ids.view(batch, num_draft, -1)
        unary_logits = unary_logits.view(batch, num_draft, -1)
        edges = self.candidate_selector(
            candidate_ids, unary_logits, selector_hidden, anchor_ids
        )
        binding = self.dflash2_sampling
        if greedy or binding is None:
            path = select_candidate_path(candidate_ids, edges, greedy=True)
        else:
            path = binding.sample_and_publish(candidate_ids, edges)
        return path.token_ids.to(torch.int32), None


class Qwen38DFlash2(DFlash2Model):
    """Backward-compatible Qwen3.8 import surface."""

    @classmethod
    def target_aux_capture_spec(cls, layer_ids, hidden_size, target_layers):
        ids = tuple(int(value) for value in layer_ids)
        if ids != _TARGET_LAYER_IDS:
            raise ValueError(
                f"DFlash2 target_layer_ids must be {_TARGET_LAYER_IDS}, got {ids}"
            )
        if len(target_layers) != 64:
            raise ValueError(
                f"DFlash2 requires a 64-layer Qwen3.5 target, got {len(target_layers)}"
            )
        for layer_id in ids:
            observed = getattr(target_layers[layer_id], "layer_idx", None)
            if observed != layer_id:
                raise ValueError(
                    f"DFlash2 target stack layer {layer_id} has layer_idx "
                    f"{observed!r}, expected {layer_id}"
                )
        return AuxCaptureSpec(ids, hidden_size, qwen38_target_post_layer_hidden)

    @classmethod
    def checkpoint_weight_names(cls) -> tuple[str, ...]:
        names = ["fc.weight", "hidden_norm.weight", "final_norm.weight"]
        for index in range(5):
            prefix = f"layers.{index}"
            names.extend(
                (
                    f"{prefix}.attention_conv.base_kernel",
                    f"{prefix}.attention_conv.kernel_projection.weight",
                    f"{prefix}.mlp_conv.base_kernel",
                    f"{prefix}.mlp_conv.kernel_projection.weight",
                )
            )
        names.extend(
            (
                "candidate_selector.predecessor_codebook",
                "candidate_selector.successor_codebook",
                "candidate_selector.hidden_projection.weight",
            )
        )
        return tuple(names)
