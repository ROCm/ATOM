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
and per-token fp8 cache format.

The block attention is ``B * T`` independent q_len=1 paged decode rows --
non-causal by construction -- over each request's ``[context | block]``,
through the per-row ASM / Gluon decode the target's sparse layers run and a
page-16 table built outside the graph (``build_block_metadata``, one launch, with
a sliding window; ``prepare_paged_block`` without one); the block's own K/V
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

from typing import TYPE_CHECKING, ClassVar

import torch
import triton
import triton.language as tl
from aiter import QuantType, dtypes
from aiter.dist.communication_op import tensor_model_parallel_all_gather
from aiter.dist.parallel_state import (
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from aiter.rotary_embedding import get_rope
from aiter.tuned_gemm import tgemm
from torch import nn

from atom.config import QuantizationConfig
from atom.distributed.ulysses_sp import sp_is_enabled
from atom.model_ops import dspark_draft_mono
from atom.model_ops.blockscale import native_quant_linear
from atom.model_ops.dspark_markov_argmax import (
    dspark_markov_block_argmax_local,
    dspark_markov_block_argmax_tp,
    markov_block_local_fits,
    markov_block_packed,
    markov_block_packed_local,
    markov_weights_unsupported,
)
from atom.model_ops.dspark_markov_persistent import MarkovPersistent
from atom.model_ops.embed_norm_mxfp8 import embed_norm_into, embed_norm_mxfp8
from atom.model_ops.gemma_rmsnorm_mxfp8 import gemma_rmsnorm_mxfp8
from atom.model_ops.layernorm import (
    GemmaRMSNorm,
    fused_allreduce_gemma_rms_norm_mxfp8_served,
)
from atom.model_ops.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from atom.model_ops.minimax_m3 import indexer_cp_qkv_score
from atom.model_ops.minimax_m3.sparse_attn import (
    ASM_PAGE_SIZE,
    PAGES_PER_SPARSE_BLOCK,
    sparse_pa_per_row,
    to_page16_shuffle,
)
from atom.model_ops.stream_gate import StreamGate
from atom.model_ops.triton_fused_qkv_norm_rope_cache import (
    LayersKvNormRopeCache,
    triton_fused_norm_rope_cache,
)
from atom.models.dspark_draft import (
    AllocationCap,
    DSparkConfidenceHead,
    DSparkDraftModel,
    DSparkGQADecoderLayer,
    KVCacheBinding,
    _pre_norm,
    concat_row_shards,
    draft_quant_config,
    linear_out,
    mxfp8_input_config,
)
from atom.models.minimax_m3.model import MiniMaxM3MLP
from atom.spec_decode.dspark_proposer import stage_anchor_row
from atom.utils import envs
from atom.utils.forward_context import get_forward_context
from atom.model_ops import ext_kernels

# names an extension's aiter modules provide (ext_kernels.take_aiter)
ext_kernels.take_aiter(
    globals(),
    "dist.communication_op",
    "tensor_model_parallel_all_gather",
)
ext_kernels.take_aiter(globals(), "dist.parallel_state", "get_tp_group")
ext_kernels.take_aiter(globals(), "tuned_gemm", "tgemm")

if TYPE_CHECKING:
    from atom.config import Config
    from atom.spec_decode.draft_window_state import RingRows


def _next_pow2(n: int) -> int:
    """``triton.next_power_of_2`` as a plain int expression, for host code on
    the per-step path (the Triton helper costs ~2 us a call there)."""
    return 1 << (n - 1).bit_length()


def _draft_rope_theta(config) -> float:
    # transformers 5 moves rope_theta into rope_parameters on the M3 VL text
    # config class this draft loads as; the plain-dict target keeps it flat.
    params = getattr(config, "rope_parameters", None) or {}
    theta = params.get("rope_theta") or getattr(config, "rope_theta", None)
    if not theta:
        raise ValueError("MiniMax-M3 DSpark draft config names no rope_theta.")
    return float(theta)


def _page16_table(
    block_tables: torch.Tensor,  # [rb, W] entry ids (page-128 at 128 tokens an entry)
    out: torch.Tensor,  # [rb, S * W]
    sub_pages: torch.Tensor,  # [S] = arange(S), S page-16 pages an entry (8 at 128)
) -> torch.Tensor:
    """Page-16 ids of an entry table: entry p covers ``p * S + 0..S-1``, S the
    entry's tokens over 16 (8 for a page-128 entry; more where a scheduler block
    spans several sparse pages, e.g. under MiniMax-M3.1's DCP).

    Through ``copy_`` of an expanded view: an ``out=`` of the ``[rb, W, 1]``
    product would be resized to that shape rather than broadcast over the
    sub-pages, leaving ``[Sp0, Sp1+1, Sp2+2, ...]``.
    """
    rb, W = block_tables.shape
    sub = sub_pages.shape[0]
    out3 = out.view(rb, W, sub)
    out3.copy_(block_tables.unsqueeze(-1).expand(rb, W, sub))
    out3.mul_(sub).add_(sub_pages)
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


# Request counts, table widths and ids vary per step: no per-value variants
# (Triton would otherwise specialize on ==1 and divisibility by 16 and compile
# a new one mid-serving or mid-capture). Likewise the inputs the step hands over
# (the staged anchors' sources, the allocation) start wherever the runner
# sliced them: no variant per 16-byte alignment.
@triton.jit(
    do_not_specialize=["bt_stride", "vocab_max", "scheduled_bs", "W", "gate_number"],
    do_not_specialize_on_alignment=[
        "alloc_ptr",
        "next_ids_ptr",
        "positions_ptr",
        "rows_ptr",
    ],
)
def _block_meta_kernel(
    anchor_ptr,  # [running_bs] int64 out: each row's anchor position
    bt_ptr,  # [running_bs, W] int32 page-128 ids, row stride bt_stride
    bt_stride,
    alloc_ptr,  # [running_bs] int32, pages each row holds (pad rows: read as 1)
    next_ids_ptr,  # [scheduled_bs] each row's verified anchor token
    positions_ptr,  # the target step's positions
    rows_ptr,  # [scheduled_bs] each anchor's row in them
    ids_out_ptr,  # [running_bs] out: the block's anchor ids (0 on pad rows)
    vocab_max,
    pos_ptr,  # [running_bs, T] int64 out: the block's positions
    slot_ptr,  # [running_bs, T] int64 out: its KV slots, -1 dropped
    ctx_ptr,  # [running_bs] int32 out: anchor + 1 + T (PAD_CTX on pad rows)
    rows_bt_ptr,  # [running_bs * T * H, PW] int32 out: each row's page-16 window table
    rows_len_ptr,  # [running_bs * T * H] int32 out: each row's key count from its table start
    scheduled_bs,
    W,
    T: tl.constexpr,
    TP: tl.constexpr,
    ENTRY: tl.constexpr,
    WINDOW: tl.constexpr,
    PW: tl.constexpr,
    PWP: tl.constexpr,
    PAD_CTX: tl.constexpr,
    SUB: tl.constexpr,  # page-16 pages an entry: ENTRY // PAGE (8 at 128 tokens)
    PAGE: tl.constexpr,  # tokens per page-16 page (ASM_PAGE_SIZE)
    H: tl.constexpr,  # KV heads on the rank: H rows per block position
    gate_ptr=None,  # [1] int32 out: the context write the block pass waits for
    gate_number=0,  # its number (`StreamGate.issued`)
):
    """One request row of the block's metadata, everything the generic torch
    path (``DSparkProposer._build_paged_block_metadata`` + ``prepare_paged_block``)
    builds in ~30 launches: positions, slots (dropped past the table, past the
    allocation and on pad rows), the context length, and each block row's
    page-16 table from the page holding its window's first key, with its key
    count. The tables hold only the ``PW`` pages a window can span rather than
    the whole context's; the per-row decode reads a row's table up to its key
    count, so the read is the same. With ``H`` KV heads on the rank each block
    position is ``H`` rows, position-major, over the cache view that folds the
    KV head into the page (page = phys16 * H + head), as `prepare_paged_block`
    builds them. It first stages the row's anchor id and position
    (``stage_anchor_row``, as ``_stage_anchors_kernel``), then uses them.
    With a ``gate_ptr`` it also stores the number the pass's recorded wait
    reads (`StreamGate.wait`)."""
    i = tl.program_id(0)
    if gate_ptr is not None:
        tl.store(gate_ptr, gate_number, mask=i == 0)
    real = i < scheduled_bs
    anchor = stage_anchor_row(
        ids_out_ptr,
        anchor_ptr,
        next_ids_ptr,
        positions_ptr,
        rows_ptr,
        i,
        real,
        vocab_max,
    ).to(tl.int64)
    # `real` selects but does not suppress the load, so a padded program
    # (i >= scheduled_bs) must not read past a device `allocated_pages` that
    # only holds the scheduled rows: mask the load and fall back to 1 page,
    # like the staged loads above.
    alloc_tok = (
        tl.where(real, tl.maximum(tl.load(alloc_ptr + i, mask=real, other=1), 1), 1).to(
            tl.int64
        )
        * ENTRY
    )
    j = tl.arange(0, TP)
    jm = j < T
    pos = anchor + 1 + j
    tl.store(pos_ptr + i * T + j, pos, mask=jm)
    page = pos // ENTRY
    in_table = page < W
    bt_row = bt_ptr + i.to(tl.int64) * bt_stride
    pg = tl.load(bt_row + tl.minimum(page, W - 1), mask=jm, other=0).to(tl.int64)
    slot = pg * ENTRY + pos % ENTRY
    slot = tl.where(in_table & real & (pos < alloc_tok), slot, -1)
    tl.store(slot_ptr + i * T + j, slot, mask=jm)
    ctx = tl.where(real, anchor + 1 + T, PAD_CTX)
    tl.store(ctx_ptr + i, ctx.to(tl.int32))
    ctx_eff = tl.minimum(ctx, alloc_tok)
    start16 = tl.maximum(pos - (WINDOW - 1), 0) // PAGE
    start16 = tl.where(real, start16, 0)
    row_len = (ctx_eff - start16 * PAGE).to(tl.int32)
    e = tl.arange(0, PWP)
    p16 = start16[:, None] + e[None, :]
    p128 = p16 // SUB
    em = jm[:, None] & (e[None, :] < PW)
    pgs = tl.load(bt_row + p128, mask=em & (p128 < W), other=0)
    entry = tl.where(real, pgs * SUB + (p16 % SUB), e[None, :] % SUB)
    for h in tl.static_range(H):
        r = (i * T + j).to(tl.int64) * H + h
        tl.store(rows_len_ptr + r, row_len, mask=jm)
        out = r[:, None] * PW + e[None, :]
        tl.store(rows_bt_ptr + out, (entry * H + h).to(tl.int32), mask=em)


@triton.jit(do_not_specialize=["vocab_start", "vocab_end", "noise_id"])
def _block_embed_kernel(
    anchor_ptr,  # [B] anchor ids
    weight_ptr,  # [V / tp, D] this rank's rows of the table
    out_ptr,  # [B * T, D]
    vocab_start,
    vocab_end,
    noise_id,
    stride_w,
    D,
    T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    r = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    tok = tl.where(r % T == 0, tl.load(anchor_ptr + r // T), noise_id)
    in_range = (tok >= vocab_start) & (tok < vocab_end)
    emb = tl.load(
        weight_ptr + (tok - vocab_start).to(tl.int64) * stride_w + cols,
        mask=in_range & (cols < D),
        other=0.0,
    )
    tl.store(out_ptr + r.to(tl.int64) * D + cols, emb, mask=cols < D)


class M3DSparkAttention(nn.Module):
    """GQA attention for one draft layer, with a second entry point for the
    target-derived context rows."""

    # The first layer's where the block pass waits for the step's context write
    # itself (`MiniMaxM3DSpark.arm_context_gate`).
    context_gate: StreamGate | None = None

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
        # ATOM_DSPARK_CTX_KV_ONLY, read once: the context write runs every step.
        self.context_kv_only = envs.ATOM_DSPARK_CTX_KV_ONLY

    def _context_kv_proj(self):
        """``qkv_proj`` narrowed to its K/V rows: a row view of the same weight
        and scales, built on first use (after the weights are loaded and laid
        out) and again if the weight's storage is ever rebound."""
        weight_ptr = self.qkv_proj.weight.data_ptr()
        cached = self.__dict__.get("_kv_rows")
        if cached is None or cached[0] != weight_ptr:
            # Kept out of the module tree: the view is not a parameter owner.
            cached = self.__dict__["_kv_rows"] = (
                weight_ptr,
                self.qkv_proj.make_row_view(self.q_size, 2 * self.kv_size),
            )
        return cached[1]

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

    def await_context_kv(self) -> None:
        """Ahead of the block's K/V write: the pass waits for the step's context
        write where that may still be running on another stream. The order of the
        two writes decides what the cache holds: the block's first positions are
        those of the context's rejected rows."""
        if self.context_gate is not None:
            self.context_gate.wait()

    def write_context_kv(
        self,
        ctx_hidden: torch.Tensor,  # [N, hidden] projected + normed target hidden
        positions: torch.Tensor,  # [N]
        slot_mapping: torch.Tensor,  # [N] the target forward's slots
    ) -> None:
        """K/V rows for the target context: k_norm + RoPE on K, V as is.

        Only the K/V rows of the fused projection are computed under
        ATOM_DSPARK_CTX_KV_ONLY; otherwise the q third is computed and dropped.
        Either way the kernel writes K/V only when told it has zero query heads.
        """
        cache = self._bound_cache()
        if cache is None:
            return
        if self.context_kv_only:
            kv = linear_out(self._context_kv_proj()(ctx_hidden))
            k, v = kv.split([self.kv_size, self.kv_size], dim=-1)
        else:
            qkv = linear_out(self.qkv_proj(ctx_hidden))
            _, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        self._norm_rope_write(k, k, v, 0, positions, slot_mapping, cache)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        x_scale: torch.Tensor | None = None,
    ):
        """The block pass: non-causal attention over ``[context | block]``.

        Write the block's K/V at the block slots the proposer masked to the
        request's allocated pages -- an unallocated column reads as page 0, a
        page another request owns (under prefix caching, a shared prefix) --
        then decode per row. ``x_scale``: ``hidden_states`` is already MXFP8.
        """
        qkv = linear_out(self.qkv_proj(hidden_states, x_scale=x_scale))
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
        self.await_context_kv()
        q, _ = self._norm_rope_write(
            q, k, v, self.num_heads, positions, md.slot_mapping, cache
        )
        out = self._block_attention_paged(q, md, cache)
        return linear_out(self.o_proj(out))

    def _block_attention_paged(self, q: torch.Tensor, md, cache) -> torch.Tensor:
        """``[context | block]`` attention as ``B * T`` q_len=1 paged decode rows.

        A length-1 query sees its whole context, so per-row decode is the
        non-causal block attention by construction. The rows read the request's
        page-16 table and capped length that ``build_block_metadata`` (or,
        unfused, ``prepare_paged_block``) built (``dspark_bt16_rows`` /
        ``dspark_ctx_rows``, sliding window applied there), through the same
        per-row ASM / Gluon decode the target's sparse layers run -- no host
        sync, fixed shapes, so the block can be captured. The context is read
        once per block position and KV head: with several KV heads on the rank
        the tables hold a row per (position, KV head), which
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


def agree_draft_fold(layers) -> bool:
    """Whether the draft's layers fold their TP all-reduces into their norms
    (`M3DSparkDecoderLayer.fused_ar`), and so its final norm folds the last
    one. Only all of them or none: a layer's input norm folds the previous
    layer's down_proj sum. Where they disagree (layers quantized differently),
    every folding layer is unfolded back to the linears' own all-reduces."""
    fold = bool(layers) and all(layer.fused_ar for layer in layers)
    if not fold:
        for layer in layers:
            if layer.fused_ar:
                layer.unfold_all_reduce()
    return fold


class M3DSparkDecoderLayer(DSparkGQADecoderLayer):
    """One draft layer: pre-norm attention + pre-norm dense SwiGLU-OAI MLP."""

    def __init__(
        self,
        atom_config: "Config",
        config,
        quant_config: QuantizationConfig,
        layer_num: int,
        prefix: str = "",
        *,
        first: bool,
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
            # a draft block has a few rows a request: never enough for that GEMM
            fuse_gate_up=False,
        )
        # Each norm writes the quantized input of the native MXFP8 linear it
        # feeds (qkv_proj, gate_up_proj) instead of bf16 + a quantize pass.
        attn_in = mxfp8_input_config(self.self_attn.qkv_proj)
        mlp_in = mxfp8_input_config(self.mlp.gate_up_proj)
        # Under TP, where aiter's AR + Gemma RMSNorm + MXFP8 serves both linears,
        # o_proj and down_proj leave their sums partial and the next norm folds
        # the all-reduce in (the first layer's input norm has none to fold: its
        # input is the replicated block embedding; the last layer's down_proj is
        # folded into the draft's final norm, `MiniMaxM3DSpark`).
        self.fused_ar = (
            get_tensor_model_parallel_world_size() > 1
            # a TBO split step routes the TP all-reduce through its own op
            and not getattr(atom_config, "enable_tbo", False)
            and attn_in is not None
            and mlp_in is not None
            and fused_allreduce_gemma_rms_norm_mxfp8_served(self.self_attn.qkv_proj)
            and fused_allreduce_gemma_rms_norm_mxfp8_served(self.mlp.gate_up_proj)
        )
        if self.fused_ar:
            # From here on `self_attn` and `mlp` return TP-partial sums: only
            # this layer's norms (and the draft's final norm) reduce them.
            self.self_attn.o_proj.reduce_results = False
            self.mlp.down_proj.reduce_results = False
        self.input_layernorm = GemmaRMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            quant_config=attn_in,
            mxfp8_out=attn_in is not None,
            fused_allreduce=self.fused_ar and not first,
        )
        self.post_attention_layernorm = GemmaRMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            quant_config=mlp_in,
            mxfp8_out=mlp_in is not None,
            fused_allreduce=self.fused_ar,
        )

    def unfold_all_reduce(self) -> None:
        """Back to the linears' own TP all-reduces and plain MXFP8 norms (see
        `agree_draft_fold`)."""
        self.fused_ar = False
        self.self_attn.o_proj.reduce_results = True
        self.mlp.down_proj.reduce_results = True
        self.input_layernorm.fused_allreduce = False
        self.post_attention_layernorm.fused_allreduce = False

    def forward_launches(
        self, positions, hidden_states, residual, normed, next_norm, next_mxfp8
    ):
        """`forward` as two launches around the production paged attention where
        they serve the block (`dspark_draft_mono`): qkv + q / k norm + RoPE + K/V
        cache write, then -- after production's o_proj and post-attention AR +
        norm -- the MLP + all-reduce + residual + ``next_norm`` (the next layer's
        input norm, MXFP8 with ``next_mxfp8``, or the draft's final norm). Only
        on a folded draft (`agree_draft_fold`): every all-reduce is a norm's.

        ``normed``: ``(x, x_scale, residual)`` when the previous layer's launch
        already all-reduced and normed this layer's input. Returns ``(hidden,
        residual, normed)``: ``normed`` set when the MLP launch ran (the next
        layer's input, or the final normed hidden); else ``hidden`` is this
        layer's TP-partial MLP output, as `forward` returns it."""
        if normed is not None:
            x, x_scale, residual = normed
        else:
            x, x_scale, residual = _pre_norm(
                self.input_layernorm, hidden_states, residual
            )
        attn = self.self_attn
        rows = x.shape[0]
        cache = attn._bound_cache()
        q = o = None
        if x_scale is not None and dspark_draft_mono.usable(self, rows, cache):
            md = get_forward_context().attn_metadata
            attn.await_context_kv()
            o = dspark_draft_mono.pre_attend_launch(
                attn, x, x_scale, positions, md, cache
            )
            if o is None:
                q = dspark_draft_mono.pre_launch(
                    attn, x, x_scale, positions, md.slot_mapping, cache
                )
        if q is None and o is None:
            h = (
                attn(positions, x)
                if x_scale is None
                else attn(positions, x, x_scale=x_scale)
            )
        else:
            if o is None:
                o = attn._block_attention_paged(q.view(rows, -1), md, cache)
            out = dspark_draft_mono.layer_launch(
                o, attn.o_proj, self.mlp, residual, self.post_attention_layernorm,
                next_norm, next_mxfp8,
            )  # fmt: skip
            if out is not None:
                return None, out[2], out
            h = linear_out(attn.o_proj(o))
        x, x_scale, residual = _pre_norm(self.post_attention_layernorm, h, residual)
        out = None
        if o is not None and x_scale is not None:
            out = dspark_draft_mono.mlp_launch(
                x, x_scale, self.mlp, residual, next_norm, next_mxfp8
            )
        if out is not None:
            return None, out[2], out
        h = self.mlp(x) if x_scale is None else self.mlp(x, x_scale=x_scale)
        return h, residual, None


class MiniMaxM3DSpark(DSparkDraftModel):
    """Top-level standalone DSpark draft for MiniMax-M3.1 (GQA backbone +
    Markov head + confidence head).

    The block is the base ``block_backbone``, with no embedding scale: the
    reference embeds with the target's table as is.
    """

    # Per-row MHA decode; its tables are built in `build_block_metadata` (with
    # a sliding window) or `prepare_paged_block`.
    block_attention_is_mla = False
    # `arm_context_gate`'s, once armed.
    context_gate: StreamGate | None = None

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
        # checkpoint keeps this projection BF16 (an ignored layer). Under
        # ATOM_DSPARK_FC_TP each rank computes 1/TP of the output columns and
        # `_fc_rows` all-gathers them.
        self.fc_column_parallel = envs.ATOM_DSPARK_FC_TP
        fc_kind = ColumnParallelLinear if self.fc_column_parallel else ReplicatedLinear
        self.fc = fc_kind(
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
                    first=i == 0,
                )
                for i in range(config.num_hidden_layers)
            ]
        )
        # The last layer's down_proj sum arrives partial where the layers fold
        # their all-reduces into the norms (`M3DSparkDecoderLayer.fused_ar`).
        self.final_norm = GemmaRMSNorm(
            self.hidden_size,
            eps=config.rms_norm_eps,
            fused_allreduce=agree_draft_fold(self.layers),
        )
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
        # page-16 pages one block-table entry spans (`prepare_paged_block`)
        self._entry_sub_pages = PAGES_PER_SPARSE_BLOCK
        # `_context_kv_weight`, built on first use (after the weights load)
        self._ctx_kv = None
        # `build_block_metadata`'s buffers and launch widths: keyed by T (the
        # window is fixed), allocated on its first call.
        self._meta_key = None
        self._meta_widths = None
        self._meta_cap = None
        # The sharded Markov block's per-position packed bests, allocated with
        # the block rows (`markov_block_packed`)
        self._mk_packed = None
        # the TP 1 block's (`dspark_markov_block_argmax_local`), allocated with it
        self._mk_packed_local = None
        # the whole block in one launch (`_alloc_markov_block`, which keeps
        # one per block length), or None
        self._mk_persistent = None
        # the context fc of one block split over the TP ranks (`_alloc_markov_block`), or None
        self._ctx_fc_shard = None
        # the gather .. cache write of that block in one launch (`write_context_kv`), or None
        self._ctx_kv_tail = None

    def block_backbone(self, input_ids, positions, num_draft):
        """The base block (embed, the layers, ``final_norm``); on a folded
        draft (`agree_draft_fold`: every all-reduce a norm's) each layer as
        two launches where they serve the block (`forward_launches`,
        `dspark_draft_mono.usable`: gfx1250, TP4, 1..8 rows, 16 or 32 with
        ATOM_DSPARK_DRAFT_ROWS)."""
        if not (
            self.final_norm.fused_allreduce
            and envs.ATOM_DSPARK_DRAFT_LAUNCHES
            and 0 < input_ids.shape[0] * num_draft <= dspark_draft_mono.max_rows()
        ):
            return super().block_backbone(input_ids, positions, num_draft)
        full = getattr(self.embed_tokens, "full_weight", None)
        norm = self.layers[0].input_layernorm
        hidden = residual = normed = None
        if self._block_in is not None and self.block_input_early(
            input_ids.shape[0] * num_draft
        ):
            normed = self._block_in  # `prepare_block_input` wrote it, outside this pass
        elif envs.ATOM_M3_EMBED_NORM and full is not None and norm.mxfp8_quant:
            # the lookup and the first layer's norm + MXFP8 in one launch, the same bytes
            normed = embed_norm_mxfp8(
                input_ids, full, norm.weight, norm.variance_epsilon,
                num_draft, self.noise_token_id,
            )  # fmt: skip
        else:
            hidden = self.embed_block(input_ids, num_draft)
        positions = self.rope_positions(positions)
        n = len(self.layers)
        if normed is not None:
            self.layers[0].self_attn.await_context_kv()
            out = dspark_draft_mono.block_launch(
                self.layers, normed, positions, self.final_norm
            )
            if out is not None:
                return out
        for i, layer in enumerate(self.layers):
            last = i + 1 == n
            next_norm = self.final_norm if last else self.layers[i + 1].input_layernorm
            # the next layer's input norm writes its qkv's MXFP8 input
            next_mxfp8 = not last and bool(getattr(next_norm, "mxfp8_quant", False))
            hidden, residual, normed = layer.forward_launches(
                positions, hidden, residual, normed, next_norm, next_mxfp8
            )
        if normed is not None:
            return normed[0]
        hidden, _ = self.final_norm(hidden, residual)
        return hidden

    _block_in = None

    def block_input_early(self, rows: int) -> bool:
        """ATOM_DSPARK_LATE_JOIN: a one-request block's lookup + first norm run ahead of the captured pass, beside the
        context K/V write (they read none of it)."""
        return (
            envs.ATOM_DSPARK_LATE_JOIN
            and envs.ATOM_M3_EMBED_NORM
            and 0 < rows <= dspark_draft_mono.MAX_ROWS
            and getattr(self.embed_tokens, "full_weight", None) is not None
            and self.final_norm.fused_allreduce
            and bool(envs.ATOM_DSPARK_DRAFT_LAUNCHES)
            and self.layers[0].input_layernorm.mxfp8_quant
        )

    def prepare_block_input(self, anchor_ids, num_draft) -> None:
        """The first layer's input for `block_backbone`, into buffers of its own (made on the first, eager call)."""
        rows = anchor_ids.shape[0] * num_draft
        if not self.block_input_early(rows):
            return
        table, norm = self.embed_tokens.full_weight, self.layers[0].input_layernorm
        if self._block_in is None or self._block_in[0].shape[0] != rows:
            assert (
                not torch.cuda.is_current_stream_capturing() and self._block_in is None
            )
            k = table.shape[1]
            self._block_in = (
                torch.empty(rows, k, dtype=torch.float8_e4m3fn, device=table.device),
                torch.empty(
                    rows, k // 32, dtype=torch.float8_e8m0fnu, device=table.device
                ),
                torch.empty(rows, k, dtype=table.dtype, device=table.device),
            )
        embed_norm_into(
            self._block_in, anchor_ids, table, norm.weight, norm.variance_epsilon,
            num_draft, self.noise_token_id,
        )  # fmt: skip

    def _context_kv_weight(self):
        """The K/V rows of every context layer's qkv_proj as one MXFP8 weight
        ``[layers * 2 * kv, hidden]`` (`concat_row_shards`): one GEMM gives
        every layer's context K/V, the q rows each layer's projection would
        compute and drop are not read. The bytes are the layers' own, copied
        (``make_row_view`` slices whole tiles; a shuffled native 1x32 view
        needs 32-row offsets). None where a layer's projection does not take an
        MXFP8 input, or the offsets are not 32-row aligned at this TP size. The
        copy is made once, after the weights load; weights are not updated in
        place afterwards."""
        if self._ctx_kv is None:
            if torch.cuda.is_current_stream_capturing():
                # built only eagerly: a recording would put it in its private pool
                return None
            attns = [layer.self_attn for layer in self.context_layers]
            projs = [a.qkv_proj for a in attns]
            a0 = attns[0]
            fused = None
            if all(
                mxfp8_input_config(p) is not None and not p.is_output_padded
                for p in projs
            ):
                try:
                    views = [p.make_row_view(a0.q_size, 2 * a0.kv_size) for p in projs]
                except ValueError:  # offsets not 32-row aligned at this TP size
                    views = None
                if views is not None:
                    fused = concat_row_shards(views)
            self._ctx_kv = fused or ()
        return self._ctx_kv or None

    def _context_kv_write(self):
        """The context layers' K/V write in one launch
        (`LayersKvNormRopeCache`): built once the caches are bound, eagerly
        (its tables are device tensors), or None where the layers do not fit
        it or ``ATOM_DSPARK_CTX_KV_ONE_LAUNCH`` is off. Each layer's cache
        offset is taken at the build: the pool does not move after binding."""
        if not envs.ATOM_DSPARK_CTX_KV_ONE_LAUNCH:
            return None
        built = self.__dict__.get("_ctx_kv_write")
        if built is None:
            if torch.cuda.is_current_stream_capturing():
                return None
            attns = [layer.self_attn for layer in self.context_layers]
            a0 = attns[0]
            caches = [a._bound_cache() for a in attns]
            if any(c is None for c in caches):
                return None  # not bound yet: built on a later call
            # the per-layer write's eps is its q_norm's (`triton_fused_norm_rope_cache`)
            fits = all(
                a.kv_cache_dtype == a0.kv_cache_dtype
                and a.num_kv_heads == a0.num_kv_heads
                and a.head_dim == a0.head_dim
                and a.q_norm.variance_epsilon == a.k_norm.variance_epsilon
                for a in attns
            )
            built = (
                LayersKvNormRopeCache.of(
                    [a.k_norm for a in attns],
                    [a.rotary_emb for a in attns],
                    caches,
                    a0.num_kv_heads,
                    a0.head_dim,
                    a0.kv_cache_dtype,
                )
                if fits
                else None
            ) or ()
            self.__dict__["_ctx_kv_write"] = built
        return built or None

    takes_ring_rows = True

    def write_context_kv(
        self,
        taps,
        positions,
        slot_mapping=None,
        pcp_num_tokens=None,
        ring_rows: "RingRows | None" = None,
    ) -> None:
        """The context K/V of every layer from one GEMM over one quantized
        ``hidden_norm(fc(taps))`` (see ``_context_kv_weight``).

        After a PCP split prefill the taps are this rank's stripe only:
        ``super()`` gathers them (``write_split_context_kv``) and calls back
        here with every row and ``pcp_num_tokens=None``, which this GEMM then
        serves. The clause below routes the stripe to that gather; it is not a
        fallback.

        ``ring_rows`` (ATOM_DSPARK_CTX_RING_ROWS): the rows whose slot is not
        -1. They are then all that is computed, to the bytes they have among
        every row: the fc keeps the kernel of the whole step (`_fc_rows`), the
        norm and the cache write work a row at a time, and the K/V GEMM sums a
        row over K in one order whatever its tiles (it splits K only at far
        fewer rows than a ring holds). ``super()``'s projection a layer still
        takes every row."""
        kv_weight = None
        if (
            pcp_num_tokens is None
            and not get_forward_context().context.is_dummy_run
            and self.layers[0].self_attn.kv.bound
        ):
            kv_weight = self._context_kv_weight()
        if kv_weight is None:
            return super().write_context_kv(
                taps, positions, slot_mapping, pcp_num_tokens
            )
        weight, scale, group_rows, _ = kv_weight
        norm = self.hidden_norm
        main = getattr(self, "ctx_fc_stream", None)
        if (
            self._ctx_kv_tail is not None
            and main is None
            and ring_rows is None
            and self._context_kv_tail(kv_weight, taps, positions, slot_mapping)
        ):
            return
        if ring_rows is not None:
            positions, slot_mapping = ring_rows.positions, ring_rows.slots
        if main is None:
            ctx_rows = self._fc_rows(taps, ring_rows)
        else:
            # ATOM_DSPARK_CTX_FC_FIRST: the FC in order on the forward's stream, ahead of the LM head; the rest
            # of the write stays on this side stream
            side = torch.cuda.current_stream()
            with torch.cuda.stream(main):
                ctx_rows = self._fc_rows(taps, ring_rows)
            side.wait_stream(main)
            ctx_rows.record_stream(side)
        xq, xs, _ = gemma_rmsnorm_mxfp8(
            ctx_rows,
            norm.weight,
            norm.variance_epsilon,
        )
        kv = native_quant_linear(
            xq,
            weight,
            scale,
            x_scale=xs,
            weight_group_rows=group_rows,
            weight_preshuffled=weight.is_shuffled,
        )
        layers_write = self._context_kv_write()
        if layers_write is not None:
            # every layer's k_norm + RoPE + cache write in one launch, the
            # bytes of the per-layer calls below
            layers_write.write(kv, positions, slot_mapping)
            return
        for i, layer in enumerate(self.context_layers):
            attn = layer.self_attn
            k = kv[:, (2 * i) * attn.kv_size : (2 * i + 1) * attn.kv_size]
            v = kv[:, (2 * i + 1) * attn.kv_size : (2 * i + 2) * attn.kv_size]
            attn._norm_rope_write(
                k, k, v, 0, positions, slot_mapping, attn._bound_cache()
            )

    def _context_kv_tail(self, kv_weight, taps, positions, slot_mapping) -> bool:
        """ATOM_DSPARK_CTX_KV_TAIL: one block's write as the fc shard and one launch (`CtxKvTail`), the bytes of the
        launches in `write_context_kv`. False: another row count, or context layers it does not take.
        """
        tail, write = self._ctx_kv_tail, self._context_kv_write()
        if write is None or positions.shape[0] != self._ctx_fc_shard.rows:
            return False
        if tail.args is None:
            if torch.cuda.is_current_stream_capturing():
                return False  # its buffers are made eagerly
            if not tail.bind(kv_weight, self.hidden_norm, write):
                self._ctx_kv_tail = (
                    None  # every rank alike: the layers and the shapes are the same
                )
                return False
        tail(self.concat_taps(taps), positions, slot_mapping)
        return True

    # ---- drafting entry points (called by the proposer) --------------------

    def _fc_rows(self, taps, ring_rows=None) -> torch.Tensor:
        """``fc(concat(taps))``, every output column. Under ATOM_DSPARK_FC_TP
        ``fc`` is column-parallel: this rank's columns -> the whole row, in rank
        order (the loader gives rank r rows r * hidden / TP on of the weight).
        RCCL: a prefill chunk's rows exceed the custom all-gather's buffer, and
        this runs eagerly after the target forward, never under capture.
        ``ring_rows``: those rows alone, by the kernel the tuned table picks for
        the step's own row count, whose bits they then have."""
        if ring_rows is None:
            x = self.concat_taps(taps)
            if self._ctx_fc_shard is not None and x.shape[0] == self._ctx_fc_shard.rows:
                return self._ctx_fc_shard(x)
            ctx = linear_out(self.fc(x))
        else:
            from aiter.tuned_gemm import gemm_a16w16_rows_of

            x = self.concat_taps(taps, ring_rows.index)
            ctx = gemm_a16w16_rows_of(x, self.fc.weight, ring_rows.step_rows)
        if self.fc_column_parallel:
            ctx = tensor_model_parallel_all_gather(ctx, use_custom=False, dim=-1)
        return ctx

    def project_context(self, taps) -> torch.Tensor:
        return self.hidden_norm(self._fc_rows(taps))

    @property
    def context_kv_collective_free(self) -> bool:
        """`write_context_kv` issues no collective outside a PCP split (which
        the proposer asks about itself): the one collective on its paths is
        `_fc_rows`' all-gather of a column-parallel ``fc`` over a TP group of
        more than one rank. The rest -- ``hidden_norm``, the context K/V GEMM
        (or each layer's column-parallel K/V rows), the K norm / RoPE / cache
        write -- is rank-local. `DSparkProposer.context_kv_overlappable`."""
        return (
            not self.fc_column_parallel or get_tensor_model_parallel_world_size() == 1
        )

    def arm_context_gate(self, device, name: str) -> StreamGate:
        """The gate the context write of a step posts to and the block pass waits
        at, in front of its first K/V write (the first layer's: every other one
        follows it on the pass's stream). `build_block_metadata` stores the number
        a pass waits for. Called once, ahead of any capture."""
        gate = self.context_gate = StreamGate(device, name)
        self.layers[0].self_attn.context_gate = gate
        # built here: a served step's post compiles nothing
        gate.post()
        return gate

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
            self._entry_sub_pages, dtype=torch.int32, device=device
        )
        self._start16 = torch.zeros(rows, dtype=torch.int64, device=device)
        self._ctx_eff = torch.zeros(max_bs, dtype=torch.int32, device=device)
        self._kv_heads = torch.arange(H, dtype=torch.int32, device=device)
        self._alloc_markov_block(T, device)

    def _alloc_markov_block(self, num_draft: int, device) -> None:
        self._mk_packed = markov_block_packed(num_draft, self.max_num_seqs, device)
        self._mk_packed_local = (
            markov_block_packed_local(num_draft, self.max_num_seqs, device)
            if envs.ATOM_DSPARK_LOCAL_MARKOV_BLOCK
            else None
        )
        # Collective (the slot buffers' IPC exchange): every rank allocates the
        # block buffers at the same point, eagerly. Built once per block length
        # and kept: a captured graph holds its buffers.
        by_t = self.__dict__.setdefault("_mk_persistent_by_t", {})
        if (
            envs.ATOM_DSPARK_MARKOV_PERSISTENT
            and num_draft not in by_t
            # the LM head is the target's, bound after the draft is built
            and getattr(self, "lm_head", None) is not None
            and self._sharded_markov_sample()
        ):
            by_t[num_draft] = MarkovPersistent.build(num_draft, get_tp_group(), device)
        self._mk_persistent = by_t.get(num_draft)
        # ATOM_DSPARK_HEAD_MARKOV: the draft head and the block in one launch at one request (`lm_head_markov`);
        # collective as above, once a block length
        one_by_t = self.__dict__.setdefault("_head_markov_by_t", {})
        if (
            envs.ATOM_DSPARK_HEAD_MARKOV
            and num_draft not in one_by_t
            and num_draft >= 2
            and getattr(self, "lm_head", None) is not None
            and self._sharded_markov_sample()
        ):
            from atom.model_ops.lm_head_markov import LmHeadMarkov

            tp = get_tp_group()
            one_by_t[num_draft] = LmHeadMarkov(
                num_draft, tp.rank_in_group, tp.world_size, tp.cpu_group, device
            )
        self._head_markov = one_by_t.get(num_draft)
        # ATOM_DSPARK_CTX_FC_SHARD: collective as above, once
        if (
            envs.ATOM_DSPARK_CTX_FC_SHARD
            and self._ctx_fc_shard is None
            and not self.fc_column_parallel
        ):
            from atom.model_ops import ctx_fc_shard

            tp = get_tp_group()
            if ctx_fc_shard.serves(self.fc.weight, tp.world_size):
                self.__dict__["_ctx_fc_shard"] = ctx_fc_shard.CtxFcShard(
                    self.fc.weight, tp.rank_in_group, tp.world_size, tp.cpu_group
                )
                if envs.ATOM_DSPARK_CTX_KV_TAIL:
                    from atom.model_ops.ctx_kv_tail import CtxKvTail

                    self.__dict__["_ctx_kv_tail"] = CtxKvTail(
                        self._ctx_fc_shard, tp.cpu_group
                    )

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
        # page-16 pages an entry: 8 at 128 tokens an entry
        sub = entry_tokens // ASM_PAGE_SIZE
        P = sub * block_tables.shape[1]
        if (
            self._bt16 is None
            or self._bt16.shape[1] != P
            or self._entry_sub_pages != sub
        ):
            self._entry_sub_pages = sub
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
            bt16[scheduled_bs:, :sub].copy_(self._sub_pages)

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
        # outside the captured block: the launches' bounded waits
        indexer_cp_qkv_score.poll_waits()
        dspark_draft_mono.poll_errors()

    def embed_block(self, input_ids, num_draft):
        """The base block embedding, each row's id chosen in the lookup kernel
        (the anchor at column 0, MASK past it); the same masked lookup and
        all-reduce as the target's ``VocabParallelEmbedding``."""
        embed = self.embed_tokens  # the target's `VocabParallelEmbedding`
        weight, start = embed.weight, embed.vocab_start_idx
        full = getattr(embed, "full_weight", None)
        if full is not None:  # ATOM_M3_EMBED_FULL: the whole table is here
            weight, start = full, 0
        assert weight.stride(1) == 1
        rows, dim = input_ids.shape[0] * num_draft, weight.shape[1]
        out = torch.empty(rows, dim, dtype=weight.dtype, device=weight.device)
        block_d = 1024
        _block_embed_kernel[(rows, -(-dim // block_d))](
            input_ids, weight, out, start,
            start + weight.shape[0], self.noise_token_id,
            weight.stride(0), dim, T=num_draft, BLOCK_D=block_d,
        )  # fmt: skip
        if embed.tp_size > 1 and full is None:
            out = get_tp_group().all_reduce(out, ca_fp8_quant=False)
        return out

    def fused_block_metadata_ok(self) -> bool:
        """Whether `build_block_metadata` serves this draft: a sliding window
        bounds the pages a block row reads."""
        return self.sliding_window > 0

    def build_block_metadata(
        self,
        attn_metadata,
        block_tables: torch.Tensor,  # [running_bs, W] page-128 ids
        anchor_positions: torch.Tensor,  # [running_bs] int64
        block_positions: torch.Tensor,  # [running_bs, T] int64 out
        slots: torch.Tensor,  # [running_bs, T] int64 out
        ctx_lens: torch.Tensor,  # [running_bs] int32 out
        allocated_pages,  # [>= scheduled_bs] host, or a device int32 tensor
        scheduled_bs: int,
        entry_tokens: int,
        pad_ctx_len: int,
        stage,  # (next_token_ids, positions, rows, ids_out): the anchors to stage
    ) -> None:
        """The block's metadata in one launch (`_block_meta_kernel`): what the
        proposer's generic path and `prepare_paged_block` build, with compact
        window tables. Buffers are allocated at ``max_num_seqs`` on the first
        call (the warmup, ahead of any capture) and only sliced after.
        ``allocated_pages`` as a device tensor (published with the step's
        inputs) skips the host-to-device copy. ``stage`` is where the anchor ids
        and positions come from: the launch writes them into ``stage[3]`` and
        ``anchor_positions`` (every caller, warmup included, stages)."""
        running_bs, T = block_positions.shape
        W = block_tables.shape[1]
        # The widths depend only on T and the fixed window, so they are worked
        # out with the buffers, off the per-step path (`triton.cdiv` /
        # `triton.next_power_of_2` cost ~2 us each on the host).
        if self._meta_key != T:
            max_bs, device = self.max_num_seqs, block_tables.device
            pw = -(-(self.sliding_window + T + ASM_PAGE_SIZE) // ASM_PAGE_SIZE) + 1
            pw = -(-pw // 8) * 8  # whole 32-byte rows of int32 entries
            self._meta_widths = (pw, _next_pow2(pw), _next_pow2(T))
            self._meta_key = T
            self._meta_cap = None
            rows_max = max_bs * T * self.kv_heads_per_rank
            self._meta_rows_bt = torch.zeros(
                rows_max, pw, dtype=torch.int32, device=device
            )
            self._meta_rows_len = torch.zeros(
                rows_max, dtype=torch.int32, device=device
            )
        if isinstance(allocated_pages, torch.Tensor):
            alloc = allocated_pages
        else:
            if self._meta_cap is None:
                self._meta_cap = AllocationCap(self.max_num_seqs, block_tables.device)
            alloc = self._meta_cap.upload(allocated_pages, scheduled_bs, running_bs)
        rows = running_bs * T * self.kv_heads_per_rank
        assert rows <= self._meta_rows_bt.shape[0], (running_bs, T)
        rows_bt = self._meta_rows_bt[:rows]
        rows_len = self._meta_rows_len[:rows]
        pw, pwp, tp = self._meta_widths
        next_ids, positions, anchor_rows, ids_out = stage
        gate = getattr(self, "context_gate", None)
        awaited = (
            {}
            if gate is None
            else {"gate_ptr": gate.expected, "gate_number": gate.issued}
        )
        _block_meta_kernel[(running_bs,)](
            anchor_positions, block_tables, block_tables.stride(0), alloc,
            next_ids, positions, anchor_rows, ids_out, int(self.vocab_size) - 1,
            block_positions, slots, ctx_lens, rows_bt, rows_len,
            scheduled_bs, W,
            T=T, TP=tp, ENTRY=entry_tokens,
            WINDOW=self.sliding_window, PW=pw, PWP=pwp,
            PAD_CTX=pad_ctx_len, SUB=entry_tokens // ASM_PAGE_SIZE, PAGE=ASM_PAGE_SIZE,
            H=self.kv_heads_per_rank, **awaited,
            num_warps=4,  # [T, PW] tiles of one request row; more warps only idle
        )  # fmt: skip
        attn_metadata.dspark_bt16_rows = rows_bt
        attn_metadata.dspark_ctx_rows = rows_len
        # outside the captured block: the launches' bounded waits
        indexer_cp_qkv_score.poll_waits()
        dspark_draft_mono.poll_errors()
        if gate is not None:
            gate.poll_given_up()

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
        block keeps the all-gathered path. ``ATOM_DSPARK_SHARDED_MARKOV=0``
        keeps it too."""
        head, markov = self.lm_head, self.markov_head
        return (
            envs.ATOM_DSPARK_SHARDED_MARKOV
            and head is not None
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
        one = getattr(self, "_head_markov", None)
        if one is not None and bs == 1:
            out_ids = anchor_ids.new_empty(1, num_draft)
            if one.launch(
                hidden, head.weight, head.vocab_start_idx,
                markov.markov_w1.weight, markov.markov_w2.weight, anchor_ids, out_ids,
            ):  # fmt: skip
                return out_ids, None
        base_logits = tgemm.mm(hidden, head.weight).view(bs, num_draft, -1)
        # Sized with the block buffers ahead of graph capture; a forward that
        # runs before them (the profile pass) sizes it on first use.
        if self._mk_packed is None:
            self._alloc_markov_block(num_draft, base_logits.device)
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
            persistent=getattr(self, "_mk_persistent", None),
        )
        return out_ids, None

    def _local_markov_block(self, bs: int, num_draft: int) -> bool:
        """Whether the greedy block over this rank's whole vocab (TP 1) takes
        `dspark_markov_block_argmax_local`: T + 1 launches for the 2T of the
        per-position op, the same ids. Not with the confidence head on (it
        reads each position's ``W1[prev]`` row)."""
        head, markov = self.lm_head, self.markov_head
        packed = getattr(self, "_mk_packed_local", None)
        # The words first: without them (ATOM_DSPARK_LOCAL_MARKOV_BLOCK=0, or a
        # draft that never allocated them) nothing below is asked of the head.
        return (
            packed is not None
            and head is not None
            and not self.emit_confidence
            and head.tp_size == 1
            and num_draft <= packed.shape[0]
            and markov_block_local_fits(bs, packed)
            and markov.fused_sample
            and markov_weights_unsupported(
                markov.markov_w1.weight, markov.markov_w2.weight
            )
            is None
        )

    def head_and_sample(self, hidden, anchor_ids, num_draft):
        if self._sharded_markov_sample():
            return self._head_and_sample_sharded(hidden, anchor_ids, num_draft)
        bs = anchor_ids.shape[0]
        base_logits = self.lm_head(hidden).view(bs, num_draft, -1)
        if self._local_markov_block(bs, num_draft):
            out_ids = anchor_ids.new_empty(bs, num_draft)
            dspark_markov_block_argmax_local(
                base_logits,
                anchor_ids,
                self.markov_head.markov_w1.weight,
                self.markov_head.markov_w2.weight,
                out_ids,
                self._mk_packed_local,
            )
            return out_ids, None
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
