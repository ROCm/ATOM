"""Qwen3.8-Flash-Next full-attention layer: QSA sparse paged GQA with an index side branch.

Port of `qwen3_8_flash_next/nvidia/qsa.py:Qwen3_8FlashNextQSAAttention`.

12 of Qwen3.8-Flash-Next's 48 layers are full attention, and every one of them replaces
dense attention with Query-Sparse Attention: a 4-head MQA "indexer" scores
mean-pooled groups of 4 past keys, keeps the best 512 groups, and the real
24-head GQA reads only the ~2051 token positions those groups expand to. Below
`indexer_budget` tokens of context the selection covers everything visible, so
the result is exactly dense attention; above it, it is the model's intended
sparse approximation.

Three paged caches per layer, all riding the SAME block table as the main pool:

  * `k_cache` / `v_cache` -- the ordinary BF16 K/V, one row per token;
  * `raw_key_cache` -- the indexer's key BEFORE normalization. It has to be
    cached raw because a group's mean must be taken over raw keys, and a
    group can straddle a prefill chunk boundary. Only an open group reads it,
    so a page keeps a window of `raw_rows_per_page` rows
    (`qsa_raw_rows_per_page`; token `t` in row `t % raw_rows_per_page`), or
    one row per token with the window off;
  * `compressed_key_cache` -- the pooled, normalized, rotated group key, one
    row per COMPLETE group, i.e. `block_size / compress_ratio` rows per block.

Everything is addressed by the flat slot index ATOM already computes for the
main pool, so no second block allocator is involved.

RoPE is mRoPE (`mrope_section [11, 11, 10]`, interleaved). Text requests hand
it three identical position rows, which makes it identical to 1D RoPE, so the
same code path serves both. Image and video requests hand it three genuinely
different rows, and then the compressed key -- which is rotated at the
position of its group's FIRST token -- can no longer recover that position
arithmetically once the group is behind the current chunk. That is what
`rope_position_cache` is for: the per-token 3-axis positions ride alongside the
raw index keys so pooling can read them back.
"""

import functools
import logging
from types import SimpleNamespace

import aiter
import torch
from aiter.ops import qsa as aiter_qsa
from aiter.ops.qsa import (
    qsa_sparse_prefill,
    qsa_sparse_prefill_supports_selection,
    qsa_sparse_prefill_widths,
)
from aiter.rotary_embedding import get_rope
from torch import nn

from atom.model_ops.layernorm import DualRMSNorm, GemmaRMSNorm
from atom.model_ops.linear import (
    QKVGParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from atom.model_ops.qwen4_exp.ops.gated import (
    is_per_token_fp8_linear,
    sigmoid_mul,
    sigmoid_mul_quant,
)
from atom.model_ops.qwen4_exp.ops.qsa import (
    qsa_apply_mrope,
    qsa_cache_row_layout,
    qsa_compress_groups,
    qsa_expand_block_indices,
    qsa_select_paged_groups,
    qsa_select_paged_tokens,
    qsa_selection_widths,
    qsa_sparse_paged_gqa,
    qsa_store_quantized_rows,
    qsa_store_rows,
    qsa_store_window_rows,
)
from atom.model_ops.qwen4_exp.ops.qsa_prologue import (
    qsa_gqa_prologue_fp8,
    qsa_gqa_prologue_supported,
    qsa_norm_rope,
    qsa_norm_rope_store_rows,
    qsa_norm_rope_supported,
)
from atom.model_ops.qwen4_exp.qsa_cache_rules import (
    QSA_ROWS,
    qsa_cache_formats,
    qsa_raw_rows_per_page,
    qsa_row_space,
)
from atom.plugin.prepare import is_plugin_mode
from atom.utils import envs
from atom.utils.forward_context import get_forward_context
from atom.utils.region_graph import (
    eager_region,
    on_scheduled_rows,
    scheduled_rows,
    takes_region,
)

logger = logging.getLogger(__name__)


def records_token_graphs(atom_config) -> bool:
    """Whether this deployment records prefill token graphs: one rank of one
    (DP, TP, SP and PCP 1) on ATOM's own runner, not a plugin host's
    (`Qwen4ExpMetadataBuilder.supports_token_graph` says why). The QSA and
    PLE layers bind it at load: where it is False nothing ever records or
    pads, so they call their host-data work directly, as main did, without
    asking `takes_region` per forward."""
    return (
        not is_plugin_mode()
        and atom_config.parallel_config.data_parallel_size == 1
        and atom_config.tensor_parallel_size == 1
        and atom_config.sequence_parallel_size == 1
        and atom_config.prefill_context_parallel_size == 1
    )


def qsa_rank_heads(
    num_attention_heads: int, num_key_value_heads: int, tp_size: int
) -> tuple[int, int]:
    """Per-rank (query heads, KV heads) under TP. With fewer KV heads than
    ranks each rank keeps one replicated KV head."""
    if num_attention_heads % tp_size:
        raise ValueError(f"TP={tp_size} must divide {num_attention_heads} q heads")
    if num_key_value_heads >= tp_size:
        if num_key_value_heads % tp_size:
            raise ValueError(f"TP={tp_size} must divide the KV heads")
        return num_attention_heads // tp_size, num_key_value_heads // tp_size
    if tp_size % num_key_value_heads:
        raise ValueError("TP size must be a multiple of the KV head count")
    return num_attention_heads // tp_size, 1


def flydsl_fallback_reason(
    compress_ratio: int,
    token_topk: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    *,
    kv_bf16: bool,
) -> str | None:
    """Why QSA layers with this indexer, per-rank head shape and KV format
    cannot take the aiter FlyDSL attention, or None if they can. The kernel
    expects min(v // 4, T) blocks for a row with v visible tokens (width
    4T + 3); another budget or ratio selects a different number, so padding
    its selection would give wrong output. The one authority for the layer's
    fallback and the SGLang bridge's layout build; the per-call conditions
    (host layout, selection byte span, graph capture, query dtype) stay with
    the layer. `ATOM_QSA_FLYDSL_ATTN` is checked by the callers."""
    if not kv_bf16:
        return "the KV cache is not BF16"
    widths = qsa_sparse_prefill_widths()
    if not widths:
        return "aiter's FlyDSL QSA prefill does not run on this GPU"
    if compress_ratio != 4 or token_topk + 3 not in widths:
        return f"indexer compress ratio {compress_ratio} / budget {token_topk}"
    if num_kv_heads != 1 or num_heads not in (12, 6, 3) or head_dim != 256:
        return (
            f"per-rank head shape {num_heads} q / {num_kv_heads} kv heads "
            f"x {head_dim} (needs 12, 6 or 3 q / 1 kv x 256)"
        )
    return None


@functools.cache
def log_flydsl_fallback(reason: str) -> None:
    """Warn once per distinct reason, so a server with the FlyDSL QSA attention
    enabled shows whether, and why, QSA attention stays on the native kernel."""
    logger.warning(
        "FlyDSL QSA prefill attention is enabled, but QSA attention uses the "
        "native kernel: %s",
        reason,
    )


@functools.cache
def _log_flydsl_active() -> None:
    logger.info("QSA attention runs eager prefill on the aiter FlyDSL kernel")


def _flydsl_call_fallback_reason(query, width, qsa) -> str | None:
    """Why this one laid-out prefill call cannot take the FlyDSL attention, or None."""
    if width is None:
        return f"selection wider than {qsa_sparse_prefill_widths()[-1]} columns"
    if not qsa_sparse_prefill_supports_selection(query.shape[0], width):
        return f"aiter does not take a {query.shape[0]} x {width} selection"
    if torch.cuda.is_current_stream_capturing():
        return "graph capture"
    if query.dtype != torch.bfloat16:
        return f"query dtype {query.dtype}"
    if sum(qsa.host_lens[0]) != query.shape[0]:
        return "host query lengths do not cover the query rows"
    return None


class _FlyDSLPrefill:
    """One prefill forward's FlyDSL attention layout, for its QSA layers.

    Every QSA layer of a forward has the same rows, selection width and host
    lengths, so the first one makes the checks, the per-request prefix lengths
    and the kernel-width selection buffer, and leaves them on the forward's
    QSA metadata. `key` holds what the decision reads from the layer and the
    query; a layer with another key makes its own. What it reads from `qsa`
    (the host lengths, and the block table width and longest sequence that set
    the selection width) is not in the key. That is safe because the layout
    lives on one forward's metadata: the SGLang bridge builds a new
    `Qwen4ExpQSAMetadata` every forward (`build_qsa_metadata` in
    `qwen4_exp_bridge.py`), and a `for_tokens` that trims rows returns a copy
    without the layout.
    """

    __slots__ = (
        "indices",
        "key",
        "laid_out",
        "prefix_lens",
        "query_lens",
        "reason",
        "rows",
        "width",
    )

    def __init__(self, key, layer, query, qsa) -> None:
        ratio, topk, heads, kv_heads, head_dim, kv_bf16 = key[:6]
        self.key = key
        self.rows = query.shape[0]
        self.laid_out = False
        self.reason = self.width = self.query_lens = self.prefix_lens = None
        self.indices = None
        if not envs.ATOM_QSA_FLYDSL_ATTN:
            return
        # The prefixed path reads raw cache rows; the kernel takes BF16 only.
        reason = flydsl_fallback_reason(
            ratio, topk, heads, kv_heads, head_dim, kv_bf16=kv_bf16
        )
        if reason is None and qsa.host_lens is None:
            # Not laid out for FlyDSL (target verify, warmup, ATOM's own
            # runner); the SGLang bridge logs its own reasons for skipping.
            return
        self.laid_out = True
        if reason is None:
            selection_width = qsa_selection_widths(
                layer.compressed_key_cache,
                qsa.block_tables,
                topk,
                ratio,
                qsa.max_seq_len,
            )[2]
            width = next(
                (w for w in qsa_sparse_prefill_widths() if w >= selection_width),
                None,
            )
            reason = _flydsl_call_fallback_reason(query, width, qsa)
        self.reason = reason
        if reason is None:
            self.width = width
            self.query_lens, seq_lens = qsa.host_lens
            self.prefix_lens = tuple(s - q for q, s in zip(self.query_lens, seq_lens))

    @property
    def ready(self) -> bool:
        """Laid out and supported: this forward's QSA layers run FlyDSL."""
        return self.laid_out and self.reason is None

    @classmethod
    def of(cls, layer, query, qsa) -> "_FlyDSLPrefill":
        """The forward's layout for `layer`, made by its first QSA layer and
        kept on `qsa`."""
        key = (
            layer.indexer.compress_ratio,
            layer.indexer.token_topk,
            layer.num_heads,
            layer.num_kv_heads,
            layer.head_dim,
            layer.k_scale_cache is None,
            query.shape[0],
            query.dtype,
            layer.compressed_key_cache.shape[1],
        )
        plan = qsa.flydsl_prefill
        if plan is None or plan.key != key:
            plan = cls(key, layer, query, qsa)
            qsa.flydsl_prefill = plan
        return plan

    def selection_out(self, device) -> torch.Tensor:
        """`[rows, width]` int32, -1 past the selection. The selection writes its
        leading columns; the kernel reads the whole buffer. The expansion drops
        columns no row can reach (short contexts select every complete block,
        then the tail, left-aligned), so the -1 tail keeps each row's layout.
        Layers of the forward reuse it: each rewrites the same columns and
        nothing writes the rest."""
        if self.indices is None:
            self.indices = torch.full(
                (self.rows, self.width), -1, dtype=torch.int32, device=device
            )
        return self.indices


def build_qwen4_exp_rope(config, head_size: int):
    """mRoPE over the leading `rotary_dim` channels of `head_size`.

    Both the attention heads (256) and the indexer heads (128) rotate the same
    64 leading dimensions, so the two instances share an identical cos/sin
    cache and differ only in the head size they reshape by. Built as mRoPE
    even for text-only serving: with three equal position rows it reduces
    exactly to 1D RoPE, so one path covers both.
    """
    rope_parameters = getattr(config, "rope_parameters", None) or {}
    rope_theta = float(rope_parameters.get("rope_theta", 10000.0))
    partial = float(rope_parameters.get("partial_rotary_factor", 1.0))
    rotary_dim = int(int(config.head_dim) * partial)
    # `get_rope` only reaches its mRoPE branch when the scaling dict names both
    # a rope type and the sections; anything else must go through as None or it
    # trips over the missing keys.
    scaling = (
        dict(rope_parameters)
        if rope_parameters.get("mrope_section")
        and (rope_parameters.get("rope_type") or rope_parameters.get("type"))
        else None
    )
    return get_rope(
        head_size=head_size,
        rotary_dim=rotary_dim,
        max_position=int(config.max_position_embeddings),
        base=rope_theta,
        is_neox_style=True,
        rope_scaling=scaling,
    )


def canonical_rope_positions(positions: torch.Tensor) -> torch.Tensor:
    """Per-token positions as `[tokens, 1, 3]` int64, for the position cache."""
    if positions.ndim == 1:
        positions = positions.unsqueeze(0).expand(3, -1)
    elif positions.shape[0] == 1:
        positions = positions.expand(3, -1)
    return positions.transpose(0, 1).unsqueeze(1).to(torch.int64)


class Qwen4ExpIndexer(nn.Module):
    """Replicated index Q/K projection plus the QSA selection contract."""

    def __init__(
        self,
        config,
        rotary_emb: nn.Module | None = None,
        quant_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.index_n_heads = int(config.indexer_n_heads)
        self.index_kv_heads = int(config.indexer_kv_heads)
        self.index_head_dim = int(config.indexer_head_dim)
        self.token_topk = int(config.indexer_budget)
        self.compress_ratio = int(config.indexer_compress_ratio)
        if self.index_kv_heads != 1:
            raise ValueError("the QSA MQA operators require indexer_kv_heads=1")
        if (
            self.compress_ratio <= 0
            or self.token_topk <= 0
            or self.token_topk % self.compress_ratio
        ):
            raise ValueError(
                "QSA budget must be positive and divisible by its compression ratio"
            )
        self.rotary_emb = rotary_emb
        self.prefix = prefix

        eps = float(getattr(config, "rms_norm_eps", 1e-6))
        self.index_qk_proj = ReplicatedLinear(
            int(config.hidden_size),
            (self.index_n_heads + self.index_kv_heads) * self.index_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.index_qk_proj" if prefix else "index_qk_proj",
        )
        self.q_layernorm = GemmaRMSNorm(self.index_head_dim, eps=eps)
        self.k_layernorm = GemmaRMSNorm(self.index_head_dim, eps=eps)
        # Norm + RoPE of the index Q, and of the pooled keys with their store
        # into a BF16 compressed cache, in one launch each (`qsa_norm_rope`,
        # `qsa_norm_rope_store_rows`), on every step.
        self.is_norm_rope_fused = qsa_norm_rope_supported(rotary_emb)

    def project_qk(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Normalized+rotated index Q, and RAW index K for later pooling."""
        otype = hidden_states.dtype
        qk = self.index_qk_proj(hidden_states, otype=otype)
        q_raw, token_k = qk.split(
            (
                self.index_n_heads * self.index_head_dim,
                self.index_kv_heads * self.index_head_dim,
            ),
            dim=-1,
        )
        if self.is_norm_rope_fused:
            q = qsa_norm_rope(
                q_raw.view(-1, self.index_n_heads, self.index_head_dim),
                self.q_layernorm.weight,
                self.q_layernorm.variance_epsilon,
                self.rotary_emb,
                positions,
            )
            return q, token_k.reshape(-1, 1, self.index_head_dim)
        q = self.q_layernorm(q_raw.reshape(-1, self.index_head_dim))
        q, _ = qsa_apply_mrope(
            self.rotary_emb,
            positions,
            q.view(-1, self.index_n_heads, self.index_head_dim),
        )
        return q, token_k.reshape(-1, 1, self.index_head_dim)

    def normalize_compressed_keys(
        self,
        compressed_keys: torch.Tensor,
        first_rope_positions: torch.Tensor,
    ) -> torch.Tensor:
        """Normalize pooled K and rotate it at its group's first-token position."""
        keys = compressed_keys.reshape(-1, self.index_head_dim)
        if getattr(self.rotary_emb, "mrope_section", None):
            # `[groups, 3]` -> the `[3, groups]` row layout mRoPE expects.
            positions = first_rope_positions.transpose(0, 1)
        else:
            positions = first_rope_positions[:, 0]
        keys = self.k_layernorm(keys).view(-1, 1, self.index_head_dim)
        keys, _ = qsa_apply_mrope(self.rotary_emb, positions, keys)
        return keys

    def store_compressed_keys(
        self,
        compressed_keys: torch.Tensor,
        first_rope_positions: torch.Tensor,
        cache: torch.Tensor,
        slots: torch.Tensor,
    ) -> None:
        """`normalize_compressed_keys`, stored at `slots` of the BF16
        compressed key cache, in one launch. Only for an indexer with
        `is_norm_rope_fused` (`Qwen4ExpAttention.is_compressed_key_store_fused`)."""
        qsa_norm_rope_store_rows(
            compressed_keys.view(-1, 1, self.index_head_dim),
            self.k_layernorm.weight,
            self.k_layernorm.variance_epsilon,
            self.rotary_emb,
            first_rope_positions.transpose(0, 1),
            cache,
            slots,
        )


class Qwen4ExpAttention(nn.Module):
    """Full attention with QSA selection, owning its three paged caches."""

    # Marker read by `Qwen4ExpMetadataBuilder.build_kv_cache_tensor`: this
    # layer does not go through ATOM's `Attention` wrapper, so the binder
    # cannot recognize it by `base_attention`.
    is_qsa_attention = True

    def __init__(
        self,
        config,
        atom_config,
        quant_config=None,
        prefix: str = "",
        layer_num: int = 0,
    ) -> None:
        super().__init__()
        from aiter.dist.parallel_state import get_tensor_model_parallel_world_size

        tp_size = get_tensor_model_parallel_world_size()
        self.config = config
        self.prefix = prefix
        self.layer_num = layer_num
        self.total_num_heads = int(config.num_attention_heads)
        self.total_num_kv_heads = int(config.num_key_value_heads)
        self.num_heads, self.num_kv_heads = qsa_rank_heads(
            self.total_num_heads, self.total_num_kv_heads, tp_size
        )
        self.head_dim = int(config.head_dim)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5

        # The checkpoint's q_proj is [24 heads x 2*head_dim] with q and the
        # sigmoid output gate INTERLEAVED per head. QKVGParallelLinear
        # de-interleaves at load into a contiguous [Gate, Q, K, V].
        self.qkv_proj = QKVGParallelLinear(
            int(config.hidden_size),
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            int(config.hidden_size),
            bias=False,
            # The decoder layer all-reduces once for the whole sub-layer.
            reduce_results=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.q_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        # Both norms in one launch. It reads `add_unit_offset` off the norms
        # themselves, so the Gemma `(1 + w)` these carry survives the fusion.
        self.qk_norm = DualRMSNorm(
            self.q_norm,
            self.k_norm,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            prefix=f"{prefix}.qk_norm",
        )

        self.rotary_emb = build_qwen4_exp_rope(config, self.head_dim)
        self.indexer = Qwen4ExpIndexer(
            config,
            rotary_emb=build_qwen4_exp_rope(config, int(config.indexer_head_dim)),
            quant_config=quant_config,
            prefix=f"{prefix}.indexer",
        )

        # `reshape_and_cache_flash` takes a K and a V scale even when it is
        # not quantizing. The pool is bf16, so both are a fixed 1.0 -- a
        # buffer rather than a per-step tensor so the decode graph captures
        # one address.
        self.register_buffer(
            "_unit_scale", torch.ones(1, dtype=torch.float32), persistent=False
        )

        # Selection scratch is forward-local; sequential layers can reuse the
        # allocator/graph pool instead of retaining one full workspace each.
        # Bound by the metadata builder once the pool is sized.
        self.k_cache: torch.Tensor | None = None
        self.v_cache: torch.Tensor | None = None
        self.raw_key_cache: torch.Tensor | None = None
        self.compressed_key_cache: torch.Tensor | None = None
        # Tokens a page, and whether the raw cache keeps only a window of
        # each page (`qsa_cache_rules.qsa_raw_rows_per_page`): fixed by `bind_caches`.
        self.cache_page_size = 0
        self.is_raw_key_windowed = False
        # Only allocated for multimodal serving; None means group positions are
        # derived arithmetically, which is exact while all three mRoPE rows
        # hold the linear position (i.e. text).
        self.rope_position_cache: torch.Tensor | None = None
        # Scale planes of the quantized caches; None while a cache is BF16.
        self.k_scale_cache: torch.Tensor | None = None
        self.v_scale_cache: torch.Tensor | None = None
        self.compressed_key_scale: torch.Tensor | None = None
        # Plugin hosts allocate and bind BF16 caches of their own.
        self.kv_format = self.index_format = "bf16"
        self.qsa_row_space = QSA_ROWS
        if not is_plugin_mode():
            formats = qsa_cache_formats(atom_config)
            # The MTP draft layer sits past the target stack. It keeps BF16
            # caches under quantized target caches, in a row space of its own:
            # an FP8 draft KV costs ~3.5% of the real acceptance length, a BF16
            # one none.
            self.qsa_row_space = qsa_row_space(
                formats, layer_num, int(config.num_hidden_layers)
            )
            if self.qsa_row_space == QSA_ROWS:
                self.kv_format, self.index_format = formats
        self.profile_block_size = getattr(atom_config, "kv_cache_block_size", 64)
        # False where nothing can record or pad: `forward` then calls the core
        # directly, as main did (`records_token_graphs`).
        self.may_take_region = records_token_graphs(atom_config)
        # Set by `bind_caches`: a decode step runs its Q/K norm, RoPE and FP8
        # K/V cache write as one launch (`_gqa_prologue`); the pooled keys'
        # norm, RoPE and store into a BF16 compressed cache are one launch
        # (`Qwen4ExpIndexer.store_compressed_keys`).
        self.is_gqa_prologue_fused = False
        self.is_compressed_key_store_fused = False
        self._flydsl_scorer = None

    def bind_caches(
        self,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        raw_key_cache: torch.Tensor,
        compressed_key_cache: torch.Tensor,
        rope_position_cache: torch.Tensor | None = None,
        *,
        k_scale_cache: torch.Tensor | None = None,
        v_scale_cache: torch.Tensor | None = None,
        compressed_key_scale: torch.Tensor | None = None,
    ) -> None:
        self.k_cache = k_cache
        self.v_cache = v_cache
        self.raw_key_cache = raw_key_cache
        self.compressed_key_cache = compressed_key_cache
        self._flydsl_scorer = None
        self.cache_page_size, self.is_raw_key_windowed = 0, False
        if compressed_key_cache is not None:
            # The compressed cache keeps one row a group of `compress_ratio`
            # tokens; a raw cache with fewer rows than the page's tokens
            # keeps a window of each page.
            self.cache_page_size = (
                compressed_key_cache.shape[1] * self.indexer.compress_ratio
            )
            self.is_raw_key_windowed = raw_key_cache.shape[1] != self.cache_page_size
        self.rope_position_cache = rope_position_cache
        self.k_scale_cache = k_scale_cache
        self.v_scale_cache = v_scale_cache
        self.compressed_key_scale = compressed_key_scale
        self.is_gqa_prologue_fused = qsa_gqa_prologue_supported(
            self.rotary_emb, k_scale_cache
        )
        self.is_compressed_key_store_fused = (
            self.indexer.is_norm_rope_fused and compressed_key_scale is None
        )

    def _store_kv(self, key, value, slots) -> None:
        if self.k_scale_cache is None:
            aiter.reshape_and_cache_flash(
                key,
                value,
                self.k_cache,
                self.v_cache,
                slots,
                "auto",
                self._unit_scale,
                self._unit_scale,
            )
            return
        qsa_store_quantized_rows(
            self.k_cache,
            self.k_scale_cache,
            slots,
            key,
            self.v_cache,
            self.v_scale_cache,
            value,
        )

    def _attend(self, query, selected, block_tables, token_to_req, decode_reqs):
        return qsa_sparse_paged_gqa(
            query,
            self.k_cache,
            self.v_cache,
            selected,
            block_tables,
            token_to_req,
            softmax_scale=self.scaling,
            num_decode_requests=decode_reqs,
            k_scale=self.k_scale_cache,
            v_scale=self.v_scale_cache,
        )

    def _select_tokens(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        qsa,
        rows=None,
        out: torch.Tensor | None = None,
        selected_rows: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Update both index caches, then return the per-token selection.

        `selected_rows`: every row updates the index caches, but only
        these rows (indices into the forward's rows) are scored and selected.

        The indexer is replicated, so with `rows` (the caller's token sharding:
        `start`, `chunk`, `num_tokens` and a row `gather`) each rank scores and
        selects only its own query rows and the selected groups are
        all-gathered before the (cheap) expansion. Every row's selection
        depends only on its own query, so the result is the same.

        `out`, a `[tokens, >= width]` int32 buffer, receives the selection in
        its leading columns; the returned selection is then a view of it.
        """
        index_q, raw_key = self.indexer.project_qk(hidden_states, positions)
        page_size, windowed = self.cache_page_size, self.is_raw_key_windowed
        if not windowed:
            qsa_store_rows(self.raw_key_cache, qsa.slot_mapping, raw_key)
        if self.rope_position_cache is not None:
            qsa_store_rows(
                self.rope_position_cache,
                qsa.slot_mapping,
                canonical_rope_positions(positions[..., : hidden_states.shape[0]]),
            )

        pooled, first_positions = qsa_compress_groups(
            self.raw_key_cache,
            qsa.block_tables,
            qsa.token_to_req,
            qsa.logical_positions,
            qsa.compressed_slot_mapping,
            self.indexer.compress_ratio,
            position_cache=self.rope_position_cache,
            # Draft RoPE is one ahead of its logical cache slots.
            rope_position_offset=int(get_forward_context().context.is_draft),
            page_size=page_size,
            step_raw_key=raw_key if windowed else None,
        )
        if windowed:
            # Stored after the pooling, which read this step's rows from
            # `raw_key` and the earlier steps' from the window. A long prefill
            # chunk's rows share window rows: only each request's newest
            # window rows of the step are kept.
            qsa_store_window_rows(
                self.raw_key_cache,
                qsa.slot_mapping,
                qsa.token_to_req,
                qsa.logical_positions,
                page_size,
                raw_key,
            )
        if self.is_compressed_key_store_fused:
            self.indexer.store_compressed_keys(
                pooled,
                first_positions,
                self.compressed_key_cache,
                qsa.compressed_slot_mapping,
            )
        else:
            normalized = self.indexer.normalize_compressed_keys(pooled, first_positions)
            if self.compressed_key_scale is None:
                qsa_store_rows(
                    self.compressed_key_cache, qsa.compressed_slot_mapping, normalized
                )
            else:
                qsa_store_quantized_rows(
                    self.compressed_key_cache,
                    self.compressed_key_scale,
                    qsa.compressed_slot_mapping,
                    normalized,
                )

        allow_flydsl = get_forward_context().context.is_prefill
        if selected_rows is not None:
            # One selected row per request: a decode-shaped batch, which the
            # FlyDSL prefill scorer must not take.
            return qsa_select_paged_tokens(
                index_q.index_select(0, selected_rows),
                self.compressed_key_cache,
                qsa.block_tables,
                qsa.token_to_req.index_select(0, selected_rows),
                qsa.logical_positions.index_select(0, selected_rows),
                qsa.seq_lens,
                self.indexer.token_topk,
                self.indexer.compress_ratio,
                max_seq_len=qsa.max_seq_len,
                allow_flydsl=False,
                compressed_k_scale=self.compressed_key_scale,
            )
        if rows is not None:
            local = slice(rows.start, min(rows.start + rows.chunk, rows.num_tokens))
            index_q = index_q[local]
        if (
            allow_flydsl
            and index_q.shape[0] > 256
            and self.compressed_key_scale is None
            and index_q.dtype == torch.bfloat16
            and self.compressed_key_cache.dtype == torch.bfloat16
            and index_q.stride(2) == 1
            and self.compressed_key_cache.stride(3) == 1
            and qsa.block_tables.stride(1) == 1
            and index_q.shape[2] >= 16
            and self._flydsl_scorer is None
        ):
            self._flydsl_scorer = aiter_qsa.bind_qsa_paged_mqa_logits_flydsl(
                index_q, self.compressed_key_cache, self.indexer.compress_ratio
            )
        if rows is None:
            return qsa_select_paged_tokens(
                index_q,
                self.compressed_key_cache,
                qsa.block_tables,
                qsa.token_to_req,
                qsa.logical_positions,
                qsa.seq_lens,
                self.indexer.token_topk,
                self.indexer.compress_ratio,
                out=out,
                max_seq_len=qsa.max_seq_len,
                allow_flydsl=allow_flydsl,
                compressed_k_scale=self.compressed_key_scale,
                flydsl_scorer=self._flydsl_scorer,
            )
        groups, width = qsa_select_paged_groups(
            index_q,
            self.compressed_key_cache,
            qsa.block_tables,
            qsa.token_to_req[local],
            qsa.logical_positions[local],
            qsa.seq_lens,
            self.indexer.token_topk,
            self.indexer.compress_ratio,
            max_seq_len=qsa.max_seq_len,
            allow_flydsl=allow_flydsl,
            compressed_k_scale=self.compressed_key_scale,
            flydsl_scorer=self._flydsl_scorer,
        )
        if groups.shape[0] < rows.chunk:
            groups = nn.functional.pad(groups, (0, 0, 0, rows.chunk - groups.shape[0]))
        return qsa_expand_block_indices(
            rows.gather(groups),
            qsa.logical_positions,
            qsa.seq_lens,
            qsa.token_to_req,
            self.indexer.compress_ratio,
            self.indexer.token_topk,
            None if out is None else out[:, :width],
            output_width=width,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        quantized: tuple[torch.Tensor, torch.Tensor] | None = None,
        rows=None,
        selected_rows: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`quantized` is an optional `(fp8, scale)` copy of `hidden_states`
        that an FP8 `qkv_proj` takes instead of quantizing it again; the
        indexer still reads the BF16 `hidden_states`. `rows`: the decoder's
        token sharding, see `_select_tokens`. `selected_rows` (the MTP
        draft's prefill): every row writes its K/V and index keys, only the
        selected rows attend, and the output has one row per entry."""
        num_tokens = hidden_states.shape[0]
        qkv = (
            self.qkv_proj(hidden_states)
            if quantized is None
            else self.qkv_proj(quantized[0], x_scale=quantized[1])
        )
        gate, q, k, v = qkv.split(
            [self.q_size, self.q_size, self.kv_size, self.kv_size], -1
        )
        value = v.view(num_tokens, self.num_kv_heads, self.head_dim)
        # Nothing records and every row is scheduled: the region and the row
        # cut would only call `_core_rows` on these tensors.
        direct = selected_rows is None and not (
            self.may_take_region and takes_region(num_tokens)
        )
        query = forward_context = None
        if self.is_gqa_prologue_fused and direct and rows is None:
            # The step's context, read once here and handed to `_core_rows`.
            forward_context = get_forward_context()
            if not forward_context.context.is_prefill:
                query = self._gqa_prologue(
                    q, k, value, positions, forward_context.attn_metadata.qsa_metadata
                )
        if query is not None:
            # The prologue wrote K / V to the cache, the only reader of a
            # decode step's normalized key: `_core_rows` stores nothing.
            key = None
        else:
            # Normalization and cache writes accept packed token strides without copies.
            q, k = self.qk_norm(q, k)
            query, key = qsa_apply_mrope(
                self.rotary_emb,
                positions,
                q.view(num_tokens, self.num_heads, self.head_dim),
                k.view(num_tokens, self.num_kv_heads, self.head_dim),
            )
        if selected_rows is not None:
            assert rows is None, "selected_rows runs without token sharding"
            attn_out = self._core_selected_rows(
                query, key, value, hidden_states, positions, selected_rows
            )
            gate = gate.index_select(0, selected_rows)
            num_tokens = selected_rows.shape[0]
        elif direct:
            attn_out = self._core_rows(
                query, key, value, hidden_states, positions, rows, forward_context
            )
        elif rows is None:
            attn_out = _qsa_core_region(
                self, query, key, value, hidden_states, positions
            )
        else:
            attn_out = self._core(query, key, value, hidden_states, positions, rows)

        if is_per_token_fp8_linear(self.o_proj):
            gated, gated_scale = sigmoid_mul_quant(
                attn_out.reshape(num_tokens, -1), gate, self.o_proj.params_dtype
            )
            return self.o_proj(gated, x_scale=gated_scale)
        gated = sigmoid_mul(attn_out.reshape(num_tokens, -1), gate)
        return self.o_proj(gated)

    def _gqa_prologue(self, q, k, value, positions, qsa):
        """On a layer with `is_gqa_prologue_fused` (an FP8 KV cache, gfx950),
        a decode step's Gemma RMSNorm of the Q / K heads, mRoPE and FP8 K/V
        cache write in one launch: the rotated query, or None on a profile
        step (no `qsa` metadata), where the separate kernels run. `forward`
        calls it on decode steps only."""
        if qsa is None:
            return None
        return qsa_gqa_prologue_fp8(
            q,
            k,
            value,
            self.q_norm.weight,
            self.k_norm.weight,
            self.q_norm.variance_epsilon,
            self.rotary_emb,
            positions,
            qsa.for_tokens(q.shape[0]).slot_mapping,
            self.k_cache,
            self.k_scale_cache,
            self.v_cache,
            self.v_scale_cache,
        )

    def _core(self, query, key, value, hidden_states, positions, rows=None):
        """Cache writes, token selection and sparse attention: the part of the
        layer whose launches depend on host data, so a token graph's eager
        region (`_qsa_core_region`).

        A prefill padded to a token-graph bucket runs its scheduled rows,
        which lead the bucket and are the rows its metadata covers
        (`on_scheduled_rows`); the pad rows' output is zero."""
        return on_scheduled_rows(
            self._core_rows,
            query,
            key,
            value,
            hidden_states,
            positions=positions,
            rows=rows,
        )

    def _core_rows(
        self,
        query,
        key,
        value,
        hidden_states,
        positions,
        rows=None,
        forward_context=None,
    ):
        """`_core` over rows its metadata covers, every one of them. `key`
        None: `_gqa_prologue` already wrote K / V. `forward_context`: the
        step's, where `forward` already read it."""
        num_tokens = hidden_states.shape[0]
        if forward_context is None:
            forward_context = get_forward_context()
        qsa = forward_context.attn_metadata.qsa_metadata
        if qsa is None:
            attn_out = self._profile_attention(
                query, key, value, hidden_states, positions
            )
        else:
            qsa = qsa.for_tokens(num_tokens)
            if key is not None:
                self._store_kv(key, value, qsa.slot_mapping)
            plan = out = None
            if forward_context.context.is_prefill:
                plan = _FlyDSLPrefill.of(self, query, qsa)
                if plan.ready:
                    # FlyDSL reads the selection at its kernel width: select
                    # straight into that buffer.
                    out = plan.selection_out(query.device)
            selected = self._select_tokens(hidden_states, positions, qsa, rows, out)
            attn_out = None
            if plan is not None:
                attn_out = self._flydsl_attention(query, key, value, plan, qsa)
            if attn_out is None:
                attn_out = self._attend(
                    query,
                    selected,
                    qsa.block_tables,
                    qsa.token_to_req,
                    (
                        None
                        if forward_context.context.is_prefill
                        else qsa.block_tables.shape[0]
                    ),
                )
        return attn_out

    def _core_selected_rows(
        self, query, key, value, hidden_states, positions, selected_rows
    ):
        """`_core_rows` with the cache writes over every scheduled
        row and the selection and attention over the `selected_rows` only.
        Each row's attention reads only the caches, so the selected rows
        select what the full pass selects for them up to the index scorer's
        FP32 rounding (the scorer kernel follows the row count, and the
        selected rows, one per request, never take the FlyDSL prefill scorer,
        so the full pass and the selected rows can be scored by different
        kernels); the attention output can differ in the last BF16 bit (the
        KV split count follows the row count)."""
        live = scheduled_rows(hidden_states.shape[0])
        if live != hidden_states.shape[0]:
            query, key, value, hidden_states = (
                t[:live] for t in (query, key, value, hidden_states)
            )
            positions = positions[..., :live]
        qsa = get_forward_context().attn_metadata.qsa_metadata
        if qsa is None:
            out = self._profile_attention(query, key, value, hidden_states, positions)
            return out.index_select(0, selected_rows)
        qsa = qsa.for_tokens(live)
        self._store_kv(key, value, qsa.slot_mapping)
        selected = self._select_tokens(
            hidden_states, positions, qsa, selected_rows=selected_rows
        )
        return self._attend(
            query.index_select(0, selected_rows),
            selected,
            qsa.block_tables,
            qsa.token_to_req.index_select(0, selected_rows),
            None,
        )

    def _flydsl_attention(self, query, key, value, plan, qsa):
        """aiter FlyDSL sparse attention for an eager prefill, or None for the
        native kernel. `plan` is the forward's layout; when it is ready the
        selection was written into `plan.indices`. With the flag on, the first
        FlyDSL call and each distinct fallback reason are logged once."""
        if not plan.laid_out:
            return None
        if plan.reason is not None:
            log_flydsl_fallback(plan.reason)
            return None
        _log_flydsl_active()
        kv_slots = qsa.context_slots
        if kv_slots is None:
            k, v = key.contiguous(), value.contiguous()
        else:
            # With a prefix the kernel reads the context rows in place through
            # the bridge's slot table.
            k, v = self.k_cache.flatten(0, 1), self.v_cache.flatten(0, 1)
        return qsa_sparse_prefill(
            query.contiguous(),
            k,
            v,
            plan.indices,
            query_lens=plan.query_lens,
            prefix_lens=plan.prefix_lens,
            softmax_scale=self.scaling,
            kv_slots=kv_slots,
        )

    def _profile_attention(self, query, key, value, hidden_states, positions):
        """Exercise real indexer, cache and sparse workspaces before pool sizing.

        A synthetic request has local pages; no persistent cache may survive
        this pass. This deliberately uses the same operators as serving.
        """
        tokens = query.shape[0]
        block = self.profile_block_size
        ratio = self.indexer.compress_ratio
        pages = max(1, (tokens + block - 1) // block)
        device = query.device
        logical = torch.arange(tokens, device=device, dtype=torch.int64)
        metadata = SimpleNamespace(
            slot_mapping=logical,
            compressed_slot_mapping=torch.where(
                (logical + 1) % ratio == 0, logical // ratio, -1
            ),
            logical_positions=logical,
            token_to_req=torch.zeros(tokens, device=device, dtype=torch.int32),
            block_tables=torch.arange(pages, device=device, dtype=torch.int32)[None],
            seq_lens=torch.tensor([tokens], device=device, dtype=torch.int32),
            max_seq_len=tokens,
        )
        names = (
            "k_cache",
            "v_cache",
            "raw_key_cache",
            "compressed_key_cache",
            "rope_position_cache",
        )
        scale_names = ("k_scale_cache", "v_scale_cache", "compressed_key_scale")
        saved = [getattr(self, name) for name in names]
        saved_scales = {name: getattr(self, name) for name in scale_names}

        def paged(rows, heads, fmt, head_dim):
            dim, dtype, scale_tail, scale_dtype = qsa_cache_row_layout(fmt, head_dim)
            values = torch.zeros((pages, rows, heads, dim), device=device, dtype=dtype)
            if scale_tail is None:
                return values, None
            return values, torch.ones(
                (pages, rows, heads, *scale_tail), device=device, dtype=scale_dtype
            )

        k_cache, k_scale = paged(
            block, self.num_kv_heads, self.kv_format, self.head_dim
        )
        v_cache, v_scale = paged(
            block, self.num_kv_heads, self.kv_format, self.head_dim
        )
        compressed, compressed_scale = paged(
            block // ratio, 1, self.index_format, self.indexer.index_head_dim
        )
        self.bind_caches(
            k_cache,
            v_cache,
            query.new_zeros(
                (
                    pages,
                    qsa_raw_rows_per_page(block, ratio),
                    1,
                    self.indexer.index_head_dim,
                )
            ),
            compressed,
            torch.zeros((pages, block, 1, 3), device=device, dtype=torch.int64),
            k_scale_cache=k_scale,
            v_scale_cache=v_scale,
            compressed_key_scale=compressed_scale,
        )
        try:
            self._store_kv(key, value, logical)
            selected = self._select_tokens(hidden_states, positions, metadata)
            return self._attend(
                query, selected, metadata.block_tables, metadata.token_to_req, None
            )
        finally:
            self.bind_caches(*saved, **saved_scales)


def live_ple_delta(ple, hidden_states, input_ids):
    """The stateful PLE contribution, or None for a forward without PLE
    metadata (a profiling or capture pass). A prefill padded to a
    token-graph bucket hands ``ple`` its scheduled rows, which lead the
    bucket (`on_scheduled_rows`); the pad rows' contribution is zero."""
    ple_metadata = get_forward_context().attn_metadata.ple_metadata
    if ple_metadata is None:
        return None
    return on_scheduled_rows(
        ple.forward_with_state, hidden_states, input_ids, ple_metadata
    )


@eager_region()
def _qsa_core_region(layer, query, key, value, hidden_states, positions):
    """`Qwen4ExpAttention._core` as one break in a recorded forward."""
    return layer._core(query, key, value, hidden_states, positions)
