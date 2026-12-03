# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3.1 DSpark semi-autoregressive block drafter for ATOM.

The same algorithm as the Kimi-K3 draft (``kimi_k3_dspark.py``) -- the target's
aux hidden states are projected once into a context, every draft layer writes
its own K/V rows for that context into a paged cache, and one non-causal block
pass over ``[anchor, MASK, ...]`` drafts the whole block before a Markov head
samples it left to right -- on a MiniMax-M3 backbone instead of MLA. The
reference is NeMo AutoModel ``speculative/dspark/draft_minimax_m3.py``:

  * Attention is plain GQA (64 q / 4 kv heads, head_dim 128) with per-head
    Gemma RMSNorm on Q and K, partial neox RoPE on the first 64 lanes, and no
    norm or RoPE on V. The K/V of the context and of the block are projected
    separately and attended together, non-causally: every block position sees
    the whole context and the whole block.
  * Every norm is Gemma style, ``x * (1 + w)``; the MLP is dense SwiGLU-OAI.
    There is no indexer and no MoE -- both belong to the target.
  * The context is ``hidden_norm(fc(concat(taps)))`` and goes straight into each
    layer's K/V projection, never through ``input_layernorm``.

KV lives in a sibling pool of its own (an MHA draft cannot share the target's
latent pool the way K3's MLA draft does): ``draft_kv_builder`` resolves this
config to the MHA backend, which owns a pool laid out like the target's and
binds it onto each layer's ``KVCacheBinding``. Both writes -- context rows and the
block's own rows -- go through ``triton_fused_norm_rope_cache`` with an explicit
slot mapping, the kernel the target's dense layers use for the same norm, RoPE
and per-token fp8 cache format. A TP1 rank writes every layer's context rows in one
stacked K/V GEMM and one launch of the same math instead (``dspark_ctx_kv``).

The block attention is ``B * T`` independent q_len=1 paged decode rows --
non-causal by construction -- over each request's ``[context | block]``,
through the per-row ASM / Gluon decode the target's sparse layers run and a
page-16 table ``prepare_paged_block`` builds outside the graph; the block's own K/V
are written into the cache first, except at positions past the request's
allocated pages. No host sync and fixed shapes, so the block pass is CUDA-graph
captured like the other drafts. The per-row decode takes one KV head a row: a
rank that holds several (all 4 at TP1, e.g. under DP + EP; 2 at TP2) decodes
each block position as one row per KV head. The draft runs at any TP that
divides its 64 attention heads (TP1: 4 KV heads a rank, TP2: 2, TP >= 4: one).

Checkpoint layout (``<draft>/dspark``, MXFP8 [1, 32] linears, BF16 rest):
  language_model.model.dspark.fc.weight                       [6144, 5 * 6144]
  language_model.model.dspark.{hidden_norm,final_norm}.weight [6144]
  language_model.model.dspark.layers.{0..4}.decoder_layer.
      {input_layernorm,post_attention_layernorm}.weight
      self_attn.{q,k,v,o}_proj.weight(_scale_inv)             -> qkv_proj
      self_attn.{q,k}_norm.weight                             [128]
      mlp.{gate,up,down}_proj.weight(_scale_inv)              -> gate_up_proj
  language_model.model.dspark.markov_head.markov_w{1,2}.weight [200064, 256]
  language_model.model.dspark.confidence_head.proj.{weight,bias} [1, 6400]
The draft ships no embedding or LM head; both are the target's.
"""

import logging
from typing import TYPE_CHECKING, ClassVar

import torch
from aiter import QuantType, dtypes
from aiter.dist.parallel_state import (
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.rotary_embedding import get_rope
from aiter.tuned_gemm import tgemm
from torch import nn

from atom.config import QuantizationConfig
from atom.distributed.ulysses_sp import sp_is_enabled
from atom.kv_transfer.disaggregation import kv_config_has_producer
from atom.model_ops.dspark_markov_argmax import (
    dspark_markov_block_argmax_tp,
    markov_block_packed,
    markov_weights_unsupported,
)
from atom.model_ops.layernorm import GemmaRMSNorm
from atom.model_ops.linear import QKVParallelLinear, ReplicatedLinear, RowParallelLinear
from atom.model_ops.minimax_m3.dspark_ctx_kv import (
    CtxKvWriter,
    ctx_kv_gemm,
    layer_mismatch,
    stack_kv_rows,
)
from atom.model_ops.minimax_m3.sparse_attn import (
    ASM_PAGE_SIZE,
    PAGES_PER_SPARSE_BLOCK,
    sparse_pa_per_row,
    to_page16_shuffle,
)
from atom.model_ops.triton_fused_qkv_norm_rope_cache import (
    triton_fused_norm_rope_cache,
)
from atom.models.dspark_draft import (
    AllocationCap,
    DSparkConfidenceHead,
    DSparkDraftModel,
    DSparkGQADecoderLayer,
    KVCacheBinding,
    draft_quant_config,
    linear_out,
)
from atom.models.minimax_m3.model import MiniMaxM3MLP
from atom.utils import envs
from atom.utils.forward_context import get_forward_context

logger = logging.getLogger("atom")

if TYPE_CHECKING:
    from atom.config import Config


def _draft_rope_theta(config) -> float:
    # transformers 5 moves rope_theta into rope_parameters on the M3 VL text
    # config class this draft loads as; the plain-dict target keeps it flat.
    params = getattr(config, "rope_parameters", None) or {}
    theta = params.get("rope_theta") or getattr(config, "rope_theta", None)
    if not theta:
        raise ValueError("MiniMax-M3 DSpark draft config names no rope_theta.")
    return float(theta)


def _page16_table(
    block_tables: torch.Tensor,  # [rb, W] page-128 ids
    out: torch.Tensor,  # [rb, 8 * W]
    sub_pages: torch.Tensor,  # [8] = arange(8)
) -> torch.Tensor:
    """Page-16 ids of a page-128 table: page p covers ``p * 8 + 0..7``.

    Through ``copy_`` of an expanded view: an ``out=`` of the ``[rb, W, 1]``
    product would be resized to that shape rather than broadcast over the
    eight sub-pages, leaving ``[8p0, 8p1+1, 8p2+2, ...]``.
    """
    rb, W = block_tables.shape
    out3 = out.view(rb, W, PAGES_PER_SPARSE_BLOCK)
    out3.copy_(block_tables.unsqueeze(-1).expand(rb, W, PAGES_PER_SPARSE_BLOCK))
    out3.mul_(PAGES_PER_SPARSE_BLOCK).add_(sub_pages)
    return out


def _window_rows(
    bt16_flat: torch.Tensor,  # [(rb + 1) * P] request tables, then P of slack
    ctx_eff: torch.Tensor,  # [rb] keys each request can read
    positions: torch.Tensor,  # [rb * T] each row's own position
    row_req: torch.Tensor,  # [rb * T * H] the request each (row, KV head) belongs to
    window: int,  # 0: attend the whole context
    real_rows: int,  # rows past this are padding
    start16: torch.Tensor,  # [rb * T * H] int64 scratch
    out_tables: torch.Tensor,  # [rb * T * H, P]
    out_lens: torch.Tensor,  # [rb * T * H]
    kv_heads: torch.Tensor | None = None,  # [H] = arange(H), when H > 1
) -> None:
    """Each block row's page-16 table and length under the sliding window.

    A row at position p attends the keys from ``p - window + 1`` on, as the
    reference does (the whole block is inside that window). The per-row
    decode starts a row at a page boundary, so the row starts at the page-16
    holding that key and also reads up to 15 keys before it. Its table is
    the P-wide window of its request's table from that page on, taken from
    the flat buffer; its length ends it within its own request's columns,
    so what that window runs into past them is never read.

    With H > 1 KV heads a rank, every row is written once per KV head,
    position-major, its pages KV-head encoded (page p of head h is
    ``p * H + h``, what the target's fused top-k emits), straight into the
    ``[rows * H, P]`` tables ``sparse_pa_per_row`` reads.
    """
    P = out_tables.shape[1]
    rows = positions.numel()
    H = out_tables.shape[0] // rows
    if window:
        torch.sub(
            positions.view(rows, 1).expand(rows, H),
            window - 1,
            out=start16.view(rows, H),
        )
        start16.clamp_(min=0).div_(ASM_PAGE_SIZE, rounding_mode="floor")
        # Pad rows read one page.
        start16[real_rows * H :].zero_()
    else:
        start16.zero_()
    torch.index_select(ctx_eff, 0, row_req, out=out_lens)
    out_lens.sub_(start16, alpha=ASM_PAGE_SIZE)
    start16.add_(row_req, alpha=P)  # each row's first entry in the flat buffer
    torch.index_select(bt16_flat.unfold(0, P, 1), 0, start16, out=out_tables)
    if H > 1:
        out_tables.view(rows, H, P).mul_(H).add_(kv_heads.view(1, H, 1))


class M3DSparkAttention(nn.Module):
    """GQA attention for one draft layer, with a second entry point for the
    target-derived context rows."""

    def __init__(
        self,
        atom_config: "Config",
        config,
        quant_config: QuantizationConfig,
        layer_num: int,
        prefix: str = "",
    ) -> None:
        super().__init__()
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = config.num_attention_heads
        self.total_num_kv_heads = config.num_key_value_heads
        if self.total_num_heads % tp_size:
            raise ValueError(
                f"DSpark draft has {self.total_num_heads} attention heads, which "
                f"is not divisible by TP size {tp_size}."
            )
        self.num_heads = self.total_num_heads // tp_size
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = config.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.kv_cache_dtype = atom_config.kv_cache_dtype

        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            config.hidden_size,
            bias=False,
            reduce_results=True,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.q_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        rotary_dim = int(
            getattr(config, "rotary_dim", 0)
            or self.head_dim * getattr(config, "partial_rotary_factor", 1.0)
        )
        # neox (half-split) rotation of the first `rotary_dim` lanes -- the
        # gpt_oss rotary the reference uses, and what the fused kernel applies.
        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=rotary_dim,
            max_position=config.max_position_embeddings,
            base=_draft_rope_theta(config),
            rope_scaling=None,
        )
        self.kv = KVCacheBinding(layer_num, page_tokens=ASM_PAGE_SIZE)
        # 0: every block row attends the whole context (see `_window_rows`).
        self.sliding_window = int(getattr(config, "sliding_window", 0) or 0)

    def _bound_cache(self):
        """This layer's KV cache in the layout every access of it uses.

        The block reads through the page-16 SHUFFLE views the per-row decode
        kernels take, so the cache must also be WRITTEN through them: a page-128
        SHUFFLE view puts the 128 in-page rows inside the head-dim tiles, and
        reading that memory as eight 16-row pages scrambles it. Slot numbers are
        the same in both (page * 128 + off == (page * 8 + off // 16) * 16 +
        off % 16), only the view differs.
        """
        kv = self.kv
        if not kv.bound:
            return None
        return to_page16_shuffle(kv.k_cache, kv.v_cache, kv.k_scale, kv.v_scale)

    def _norm_rope_write(self, q, k, v, num_heads, positions, slot_mapping, cache):
        k_cache, v_cache, k_scale, v_scale = cache
        return triton_fused_norm_rope_cache(
            q,
            k,
            v,
            positions,
            q_norm=self.q_norm,
            k_norm=self.k_norm,
            rotary_emb=self.rotary_emb,
            num_heads=num_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            k_cache=k_cache,
            v_cache=v_cache,
            k_scale=k_scale,
            v_scale=v_scale,
            slot_mapping=slot_mapping,
            kv_cache_dtype=self.kv_cache_dtype,
        )

    def write_context_kv(
        self,
        ctx_hidden: torch.Tensor,  # [N, hidden] projected + normed target hidden
        positions: torch.Tensor,  # [N]
        slot_mapping: torch.Tensor,  # [N] the target forward's slots
    ) -> None:
        """K/V rows for the target context: k_norm + RoPE on K, V as is.

        The q third of the fused projection is computed and dropped; the kernel
        writes K/V only when told it has zero query heads.
        """
        cache = self._bound_cache()
        if cache is None:
            return
        qkv = linear_out(self.qkv_proj(ctx_hidden))
        _, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        self._norm_rope_write(k, k, v, 0, positions, slot_mapping, cache)

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor):
        """The block pass: non-causal attention over ``[context | block]``.

        Write the block's K/V at the block slots the proposer masked to the
        request's allocated pages -- an unallocated column reads as page 0, a
        page another request owns (under prefix caching, a shared prefix) --
        then decode per row.
        """
        qkv = linear_out(self.qkv_proj(hidden_states))
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        cache = self._bound_cache()
        if cache is None:
            # warmup_model() runs before the pool exists; the pass only sizes
            # activations then, so shapes are all that must be right.
            out = q.new_zeros(q.shape[0], self.q_size)
            return linear_out(self.o_proj(out))

        md = get_forward_context().attn_metadata
        # The block's K/V go into the cache at the block's slots (positions
        # past the allocated pages are -1, dropped), then every block position
        # decodes as its own q_len=1 row.
        q, _ = self._norm_rope_write(
            q, k, v, self.num_heads, positions, md.slot_mapping, cache
        )
        out = self._block_attention_paged(q, md, cache)
        return linear_out(self.o_proj(out))

    def _block_attention_paged(self, q: torch.Tensor, md, cache) -> torch.Tensor:
        """``[context | block]`` attention as ``B * T`` q_len=1 paged decode rows.

        A length-1 query sees its whole context, so per-row decode is the
        non-causal block attention by construction. The rows read the request's
        page-16 table and capped length that ``prepare_paged_block`` built
        (``dspark_bt16_rows`` / ``dspark_ctx_rows``, sliding window applied
        there), through the same per-row ASM / Gluon decode the target's sparse
        layers run -- no host sync, fixed shapes, so the block can be captured.
        The context is read once per block position and KV head: with several
        KV heads on the rank the tables hold a row per (position, KV head), which
        `sparse_pa_per_row` folds into the row dimension as the target's sparse
        layers do.
        """
        k16, v16, ks16, vs16 = cache  # page-16 views, see _bound_cache
        rows = q.shape[0]
        q = q.view(rows, self.num_heads, self.head_dim)
        out = torch.empty_like(q)
        sparse_pa_per_row(
            q,
            k16,
            v16,
            md.dspark_bt16_rows,
            md.dspark_ctx_rows,
            num_kv_heads=self.num_kv_heads,
            sm_scale=self.scaling,
            output=out,
            k_scale=ks16,
            v_scale=vs16,
            # Every layer of the pass reads the same rows and lengths: one plan
            # refresh per pass (the target's decode layers do the same).
            plan_step_owner=md,
            # A row reads at most the window, the page-16 start rounding and
            # the block: the splits follow that instead of the legacy cap.
            max_context_length=(
                self.sliding_window + ASM_PAGE_SIZE + int(md.max_seqlen_q)
                if self.sliding_window
                else None
            ),
        )
        return out.view(rows, -1)


class M3DSparkDecoderLayer(DSparkGQADecoderLayer):
    """One draft layer: pre-norm attention + pre-norm dense SwiGLU-OAI MLP."""

    def __init__(
        self,
        atom_config: "Config",
        config,
        quant_config: QuantizationConfig,
        layer_num: int,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.self_attn = M3DSparkAttention(
            atom_config, config, quant_config, layer_num, prefix=f"{prefix}.self_attn"
        )
        self.mlp = MiniMaxM3MLP(
            config=config,
            intermediate_size=int(config.dspark_ffn_hidden_size),
            quant_config=quant_config,
            reduce_results=True,
            prefix=f"{prefix}.mlp",
            # The checkpoint says `swigluoai`, and the reference draft MLP is
            # SwiGLU-OAI whatever the field says; transformers'
            # MiniMaxM3VLTextConfig, which this config loads as, rewrites the
            # field to its `silu` default.
            hidden_act="swigluoai",
        )
        self.input_layernorm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = GemmaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )


class MiniMaxM3DSpark(DSparkDraftModel):
    """Top-level standalone DSpark draft for MiniMax-M3.1 (GQA backbone +
    Markov head + confidence head).

    The block is the base ``block_backbone``, with no embedding scale: the
    reference embeds with the target's table as is.
    """

    # Per-row MHA decode; its tables are built in `prepare_paged_block`.
    block_attention_is_mla = False

    weights_mapping: ClassVar[dict[str, str]] = {
        "language_model.model.dspark.": "",
        ".decoder_layer.": ".",
    }
    packed_modules_mapping: ClassVar[dict[str, tuple[str, str | int]]] = {
        ".q_proj": (".qkv_proj", "q"),
        ".k_proj": (".qkv_proj", "k"),
        ".v_proj": (".qkv_proj", "v"),
        ".gate_proj": (".gate_up_proj", 0),
        ".up_proj": (".gate_up_proj", 1),
    }

    def __init__(self, atom_config: "Config", layer_offset: int = 0) -> None:
        super().__init__()
        if atom_config.decode_context_parallel_size > 1:
            raise NotImplementedError(
                "The MiniMax-M3.1 DSpark draft does not support DCP."
            )
        config = atom_config.hf_config
        self.hf_config = config
        # The draft checkpoint is MXFP8 (``[1, 32]`` blocks) whatever the
        # target is -- the M3.1 targets come as MXFP8 + NVFP4 experts, Quark
        # MXFP4, or BF16.
        quant_config = draft_quant_config(
            config,
            draft="MiniMax-M3 DSpark",
            accepted={(QuantType.per_1x32, dtypes.fp8)},
        )

        self.hidden_size = config.hidden_size
        self.vocab_size = int(config.vocab_size)

        # Replicated: the aux hidden states arrive replicated, and the
        # checkpoint keeps this projection BF16 (an ignored layer).
        self.fc = ReplicatedLinear(
            self.hidden_size * len(config.dspark_target_layer_ids),
            self.hidden_size,
            bias=False,
            quant_config=None,
            prefix="fc",
        )
        self.hidden_norm = GemmaRMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.layers = nn.ModuleList(
            [
                M3DSparkDecoderLayer(
                    atom_config,
                    config,
                    quant_config,
                    layer_offset + i,
                    prefix=f"layers.{i}",
                )
                for i in range(config.num_hidden_layers)
            ]
        )
        self.final_norm = GemmaRMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        # KV heads a rank holds: 4 at TP1, 2 at TP2, one at TP >= the KV head count.
        self.kv_heads_per_rank = self.layers[0].self_attn.num_kv_heads
        self.init_block_fields(config)
        # 0 or absent: every block row attends the whole context.
        self.sliding_window = int(getattr(config, "sliding_window", 0) or 0)
        self.confidence_head = (
            DSparkConfidenceHead(self.hidden_size, self.markov_head.rank, bias=True)
            if getattr(config, "enable_confidence_head", False)
            else None
        )
        self.emit_confidence = self.emits_confidence(
            self.confidence_head, atom_config.dspark
        )

        # Bound by share_with_target(); the checkpoint ships neither.
        self.embed_tokens = None
        self.lm_head = None

        # `prepare_paged_block`'s buffers, sized here and allocated on its
        # first call.
        self.max_num_seqs = atom_config.max_num_seqs
        self._bt16 = None
        # The sharded Markov block's per-position packed bests, allocated with
        # the block rows (`markov_block_packed`)
        self._mk_packed = None
        # (layer 0's k cache address, what `_build_fused_ctx_kv` built for it)
        self._ctx_kv = None
        # Set once the stacked GEMM refuses a tuned row (see `write_context_rows`).
        self._ctx_kv_off = False
        # Only a P/D producer writes stacked (`_build_fused_ctx_kv`).
        self._kv_transfer_config = atom_config.kv_transfer_config

    def write_context_rows(self, ctx_hidden, positions, slot_mapping) -> None:
        """Every layer's context K/V in one GEMM over the stacked K/V weight rows and
        one cache write, the q columns never computed; else layer by layer."""
        cache = self.layers[0].self_attn._bound_cache()
        fused = self._fused_ctx_kv(cache)
        if fused is not None:
            weight, scale, qkv_rows, writer = fused
            try:
                kv = ctx_kv_gemm(ctx_hidden, weight, scale, qkv_rows)
            except ValueError as exc:
                # The stacked N is padded to `CTX_KV_ROW_PAD`; a tuned qkv row whose
                # tile does not divide it is refused before launch. Speed, not a crash.
                logger.warning(
                    f"DSpark context K/V written layer by layer from now on: {exc}"
                )
                self._ctx_kv_off = True
                kv = None
            if kv is not None:
                writer(kv, positions, slot_mapping, cache)
                return
        super().write_context_rows(ctx_hidden, positions, slot_mapping)

    def _fused_ctx_kv(self, cache):
        """`_build_fused_ctx_kv`'s result for the pool ``cache`` is in, built once per
        pool address."""
        if cache is None or self._ctx_kv_off:
            return None
        key = cache[0].data_ptr()
        if self._ctx_kv is None or self._ctx_kv[0] != key:
            self._ctx_kv = (key, self._build_fused_ctx_kv())
        return self._ctx_kv[1]

    def _build_fused_ctx_kv(self):
        """(stacked K/V weight, its scale, qkv rows, writer), or None where the layers
        do not take it: measured on gfx950 at TP1 on native MXFP8 weights and an fp8
        cache. Elsewhere aiter may refuse a tuned tile with an error other than the
        ValueError `write_context_rows` falls back on. A decode server (TP1 under
        DP+EP builds the draft too) keeps the per-layer path: its first-hit weight
        build and small-M kernel compiles inside live decode steps are unmeasured."""
        attns = [layer.self_attn for layer in self.layers]
        first = attns[0]
        if (
            not kv_config_has_producer(self._kv_transfer_config)
            or get_gfx_runtime() != "gfx950"
            or get_tensor_model_parallel_world_size() != 1
            or first.kv_cache_dtype != "fp8"
        ):
            return None
        for attn in attns:
            weight = attn.qkv_proj.weight
            if (
                attn.qkv_proj.native_a8_group_rows != 1
                or weight.dtype != torch.float8_e4m3fn
                or not getattr(weight, "is_shuffled", False)
            ):
                return None
        mismatch = layer_mismatch(attns)
        if mismatch is not None:
            # The writer and the stacked rows take layer 0's geometry, eps and RoPE.
            logger.warning(f"DSpark context K/V written layer by layer: {mismatch}")
            return None
        try:
            writer = CtxKvWriter(
                [a._bound_cache() for a in attns],
                [a.k_norm.weight for a in attns],
                first.rotary_emb,
                first.k_norm.variance_epsilon,
            )
        except ValueError as exc:
            logger.warning(f"DSpark context K/V written layer by layer: {exc}")
            return None
        weight, scale = stack_kv_rows(
            [a.qkv_proj.weight.data for a in attns],
            [a.qkv_proj.weight_scale.data for a in attns],
            slice(first.q_size, first.q_size + 2 * first.kv_size),
        )
        return weight, scale, first.qkv_proj.weight.shape[0], writer

    # ---- drafting entry points (called by the proposer) --------------------

    def _alloc_block_rows(self, P: int, T: int, device) -> None:
        """The first call is the warmup, ahead of any capture: these addresses
        are the ones every recording bakes in."""
        max_bs = self.max_num_seqs
        self._alloc_cap = AllocationCap(max_bs, device)
        # One row of slack past the last request: `_window_rows` reads every
        # row as a P-wide window of this buffer.
        self._bt16_flat = torch.zeros(
            (max_bs + 1) * P, dtype=torch.int32, device=device
        )
        self._bt16 = self._bt16_flat[: max_bs * P].view(max_bs, P)
        # A row per (block position, KV head), as `sparse_pa_per_row` reads them.
        H = self.kv_heads_per_rank
        rows = max_bs * T * H
        self._bt16_rows = torch.zeros(rows, P, dtype=torch.int32, device=device)
        self._ctx_rows = torch.zeros(rows, dtype=torch.int32, device=device)
        self._row_req = torch.arange(
            max_bs, dtype=torch.int64, device=device
        ).repeat_interleave(T * H)
        self._sub_pages = torch.arange(
            PAGES_PER_SPARSE_BLOCK, dtype=torch.int32, device=device
        )
        self._start16 = torch.zeros(rows, dtype=torch.int64, device=device)
        self._ctx_eff = torch.zeros(max_bs, dtype=torch.int32, device=device)
        self._kv_heads = torch.arange(H, dtype=torch.int32, device=device)
        self._alloc_markov_packed(T, device)

    def _alloc_markov_packed(self, num_draft: int, device) -> None:
        self._mk_packed = markov_block_packed(num_draft, self.max_num_seqs, device)

    def prepare_paged_block(
        self,
        attn_metadata,
        block_tables: torch.Tensor,  # [running_bs, W] page ids (page-128)
        block_positions: torch.Tensor,  # [running_bs, T]
        slots: torch.Tensor,  # [running_bs, T] -- the block's KV write slots
        ctx_lens: torch.Tensor,  # [running_bs] anchor + 1 + T
        allocated_pages,  # [>= scheduled_bs] host, pages each request holds
        scheduled_bs: int,
        entry_tokens: int,  # tokens one page id spans, the slots' unit
    ) -> None:
        """Per-row paged decode tables for the block.

        The block is attended as ``running_bs * T`` independent q_len=1 decode
        rows -- non-causal by construction -- each over its request's
        ``[context | block]`` through a page-16 block table, the layout the
        target's sparse decode kernels read. Everything lands in buffers sized at
        ``max_num_seqs`` and is only sliced, so a captured block replays against
        this step's numbers.

        Block positions can run past the pages the scheduler has allocated for
        the request (it allocates through the verify window, the block reaches
        up to T past the accepted anchor). A table column that was never
        allocated reads as page 0, which is some other request's page -- under
        prefix caching, a prefix every request shares. Such positions are
        neither written (slot -1) nor read (the row's context is capped at what
        is allocated): their draft rows simply miss a few of their own keys.
        """
        running_bs, T = block_positions.shape
        P = PAGES_PER_SPARSE_BLOCK * block_tables.shape[1]
        if self._bt16 is None or self._bt16.shape[1] != P:
            self._alloc_block_rows(P, T, block_tables.device)

        alloc = self._alloc_cap.apply(
            allocated_pages, scheduled_bs, block_positions, slots, entry_tokens
        )
        # The rows' own lengths; `ctx_lens` is left as the proposer built it.
        ctx_eff = self._ctx_eff[:running_bs]
        torch.minimum(ctx_lens, alloc, out=ctx_eff)

        bt16 = _page16_table(block_tables, self._bt16[:running_bs], self._sub_pages)
        if running_bs > scheduled_bs:
            # A pad row reads one page: page 0.
            bt16[scheduled_bs:, :PAGES_PER_SPARSE_BLOCK].copy_(self._sub_pages)

        rows = running_bs * T * self.kv_heads_per_rank
        _window_rows(
            self._bt16_flat,
            ctx_eff,
            block_positions.view(-1),
            self._row_req[:rows],
            self.sliding_window,
            scheduled_bs * T,
            self._start16[:rows],
            self._bt16_rows[:rows],
            self._ctx_rows[:rows],
            self._kv_heads,
        )
        attn_metadata.dspark_bt16_rows = self._bt16_rows[:rows]
        attn_metadata.dspark_ctx_rows = self._ctx_rows[:rows]

    @staticmethod
    def emits_confidence(confidence_head, dspark_config) -> bool:
        """Whether the block computes the confidence head: only a
        confidence-scheduled verify reads it (the proposer drops it otherwise),
        so without the schedule the block skips its GEMM and may take the
        sharded greedy path (`_sharded_markov_sample`)."""
        return confidence_head is not None and bool(dspark_config.confidence_schedule)

    def _sharded_markov_sample(self) -> bool:
        """Whether the block is sampled off this rank's vocab shard: the ranks
        exchange each position's ``(max, id)`` instead of all-gathering the
        ``[B * T, V]`` logits, and each reads ``1/tp`` of ``W2`` per position
        (see ``DeepseekV41DSpark._sharded_markov_sample``). Not with the
        confidence head on, which reads each position's ``W1[prev]`` row: that
        block keeps the all-gathered path."""
        head, markov = self.lm_head, self.markov_head
        return (
            head is not None
            and not self.emit_confidence
            and head.tp_size > 1
            and head.bias is None
            # `_head_and_sample_sharded` multiplies the raw shard, so the head
            # must be the plain TP-sharded one, with no sequence-parallel logits
            # path. (`VocabParallelEmbedding` always splits the vocab evenly and
            # unpadded -- `num_embeddings % tp_size == 0`, `num_embeddings //
            # tp_size` rows -- so no even/unpadded guard is needed here.)
            and not sp_is_enabled()
            and markov.fused_sample
            and markov_weights_unsupported(
                markov.markov_w1.weight, markov.markov_w2.weight
            )
            is None
        )

    def _head_and_sample_sharded(self, hidden, anchor_ids, num_draft):
        """``head_and_sample`` with the LM head left sharded
        (`dspark_markov_block_argmax_tp`); the same ids as the whole-vocab op."""
        bs = anchor_ids.shape[0]
        head, markov = self.lm_head, self.markov_head
        base_logits = tgemm.mm(hidden, head.weight).view(bs, num_draft, -1)
        # Sized with the block buffers ahead of graph capture; a forward that
        # runs before them (the profile pass) sizes it on first use.
        if self._mk_packed is None:
            self._alloc_markov_packed(num_draft, base_logits.device)
        out_ids = anchor_ids.new_empty(bs, num_draft)
        dspark_markov_block_argmax_tp(
            base_logits,
            anchor_ids,
            markov.markov_w1.weight,
            markov.markov_w2.weight,
            out_ids,
            head.vocab_start_idx,
            get_tp_group(),
            self._mk_packed,
            use_custom=envs.ATOM_USE_CUSTOM_ALL_GATHER,
        )
        return out_ids, None

    def head_and_sample(self, hidden, anchor_ids, num_draft):
        if self._sharded_markov_sample():
            return self._head_and_sample_sharded(hidden, anchor_ids, num_draft)
        bs = anchor_ids.shape[0]
        base_logits = self.lm_head(hidden).view(bs, num_draft, -1)
        out_ids = anchor_ids.new_empty(bs, num_draft + 1)
        out_ids[:, 0] = anchor_ids
        markov_embeds = []
        for k in range(num_draft):
            # Greedy: sampling temperature is the target verify's business.
            markov_embeds.append(
                self.markov_head.sample_next(
                    out_ids[:, k], base_logits[:, k], out_ids[:, k + 1]
                )
            )
        confidence = None
        if self.emit_confidence:
            confidence = self.confidence_head(
                hidden.view(bs, num_draft, -1), torch.stack(markov_embeds, dim=1)
            )
        return out_ids[:, 1:], confidence
