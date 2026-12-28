# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The released Kimi-K3.1 DSpark draft's two passes on this package's kernels: what
`KimiK3DSparkGQASWA` runs in place of its own layer loop and context write once its ring
is bound (``ATOM_K31_TAIL``). The modules' weights and the order of the arithmetic are
the draft's; only the launches differ."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl
from aiter.tuned_gemm import tgemm

from atom.model_ops.layernorm import RMSNorm
from atom.models.dspark_draft import _pre_norm, linear_out
from atom.spec_decode.dspark_fused_prep import ring_block_request
from atom.spec_decode.dspark_proposer import stage_anchor_row
from atom.utils.forward_context import get_forward_context

from . import say_once
from .glue import Planes, block_glue, context_store, planes_of
from .markov import MarkovBlock

# A decode step's context rows at most; a prefill chunk's keep the per-layer path, whose
# GEMMs are tuned for them.
MAX_CONTEXT_ROWS = 512


@triton.jit
def _embed_block_kernel(
    out_ptr,
    weight_ptr,
    anchors_ptr,
    mask_id,
    DIM: tl.constexpr,
    T: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Row ``b * T`` the anchor's embedding, the ``T - 1`` after it the mask token's."""
    row = tl.program_id(0)
    token = tl.where(row % T == 0, tl.load(anchors_ptr + row // T), mask_id)
    c = tl.arange(0, BLOCK)
    x = tl.load(weight_ptr + token.to(tl.int64) * DIM + c, mask=c < DIM)
    tl.store(out_ptr + row.to(tl.int64) * DIM + c, x, mask=c < DIM)


@triton.jit(do_not_specialize=["scheduled_bs", "vocab_max", "dump"])
def _staged_ring_block_kernel(
    next_token_ids_ptr,
    target_positions_ptr,
    rows_ptr,
    ids_ptr,
    anchors_ptr,
    positions_ptr,
    ctx_lens_ptr,
    row_slots_ptr,
    slots_ptr,
    tag_ptr,
    tables_ptr,
    lens_ptr,
    scheduled_bs,
    vocab_max,
    dump,
    T: tl.constexpr,
    R: tl.constexpr,
    W: tl.constexpr,
    E: tl.constexpr,
    PAGES: tl.constexpr,
    NCOL: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Request ``b``: its anchor (`stage_anchor_row`), its block's positions and context
    length, then `ring_block_request` on them."""
    b = tl.program_id(0)
    anchor = stage_anchor_row(
        ids_ptr,
        anchors_ptr,
        next_token_ids_ptr,
        target_positions_ptr,
        rows_ptr,
        b,
        b < scheduled_bs,
        vocab_max,
    ).to(tl.int64)
    t = tl.arange(0, BLOCK_T)
    pos = anchor + 1 + t
    tl.store(positions_ptr + b * T + t, pos, mask=t < T)
    tl.store(ctx_lens_ptr + b, (anchor + 1 + T).to(tl.int32))
    ring_block_request(
        b,
        anchor,
        pos,
        row_slots_ptr,
        slots_ptr,
        tag_ptr,
        tables_ptr,
        lens_ptr,
        scheduled_bs,
        dump,
        T,
        R,
        W,
        E,
        PAGES,
        NCOL,
        BLOCK_T,
        BLOCK_W,
        BLOCK_C,
    )


def staged_ring_block(
    stage,
    vocab_max: int,
    row_slots,
    anchors,
    positions,
    ctx_lens,
    slots,
    scheduled_bs: int,
    tag_store,
    row_tables,
    row_lens,
    launch: dict,
) -> None:
    """`_stage_anchors_kernel`, the block positions, `_ring_block_tail`'s context lengths
    and `ring_block_meta` in one launch; every buffer as those take it."""
    next_token_ids, target_positions, rows, ids = stage
    bs, T = positions.shape
    if T != launch["T"] or row_tables.shape[0] < bs * T:
        raise ValueError(f"a block of {bs} x {T} for a launch of {launch['T']} rows")
    for x in (next_token_ids, target_positions, rows, ids, anchors, positions, slots):
        if not x.is_contiguous():
            raise ValueError("the block's staging buffers must be contiguous")
    _staged_ring_block_kernel[(bs,)](
        next_token_ids,
        target_positions,
        rows,
        ids,
        anchors,
        positions,
        ctx_lens,
        row_slots,
        slots,
        tag_store,
        row_tables,
        row_lens,
        scheduled_bs,
        vocab_max,
        tag_store.shape[0] - 1,
        **launch,
    )


def _refusal(draft) -> str | None:
    """Why the draft keeps its own passes, or None: fixed properties of its modules."""
    attns = [layer.self_attn for layer in draft.layers]
    head_dim, kv_heads = attns[0].head_dim, attns[0].num_kv_heads
    rope = attns[0].rotary_emb
    norms = [n for a in attns for n in (a.q_norm, a.k_norm)]
    if any(type(n) is not RMSNorm for n in norms) or len({n.eps for n in norms}) != 1:
        return "q / k norms that are not one RMSNorm"
    if head_dim & (head_dim - 1) or kv_heads & (kv_heads - 1):
        return f"{kv_heads} kv heads of {head_dim}"
    if not rope.is_neox_style or rope.cos_cache.shape[-1] * 2 != head_dim:
        return "a RoPE that is not NeoX over the whole head"
    if len({a.rotary_emb.cos_cache.data_ptr() for a in attns}) != 1:
        return "layers with RoPE tables of their own"
    if any(a.qkv_proj.weight.dtype != torch.bfloat16 for a in attns):
        return "a draft that is not BF16"
    if any(
        n.use_fused_quant
        for layer in draft.layers
        for n in (layer.input_layernorm, layer.post_attention_layernorm)
    ):
        return "norms that quantize"
    return None


class _Weights(NamedTuple):
    key: tuple  # the addresses they were stacked from
    kv: torch.Tensor  # every layer's k / v rows, one GEMM's weight (147 MB at TP1)
    k_norm: torch.Tensor  # [layers, head dim]


def _stacked_weights(draft, attns) -> _Weights:
    """Made on the draft's first pass, a warm-up before the KV cache is sized, so that
    the budget sees them."""
    key = tuple(a.qkv_proj.weight.data_ptr() for a in attns)
    held = draft._tail_weights
    if held is None or held.key != key:
        kv = torch.cat([a.qkv_proj.weight[a.q_size :] for a in attns])
        held = _Weights(key, kv, torch.stack([a.k_norm.weight for a in attns]))
        draft._tail_weights = held
    return held


class DraftTail:
    """The draft's passes over one bound ring. ``of`` makes it on the first use after the
    ring is bound and again when the ring or a weight moves."""

    def __init__(self, draft, planes: Planes, key):
        attns = [layer.self_attn for layer in draft.layers]
        self.key = key
        self.planes = planes
        self.layer_planes = []
        for attn in attns:
            own, why = planes_of([attn.kv], attn.num_kv_heads, attn.head_dim)
            assert own is not None, why
            self.layer_planes.append(own)
        _, self.kv_weight, self.k_weights = _stacked_weights(draft, attns)
        head = draft.markov_head
        w1, w2 = head.markov_w1.weight, head.markov_w2.weight
        attn = draft._block_attn
        why = MarkovBlock.refusal(w1, w2)
        self.markov = None
        if why is None:
            requests = attn._row_lens.shape[0] // attn.block_rows
            self.markov = MarkovBlock(w1, w2, attn.block_rows, requests)
        else:
            say_once(f"the Markov head keeps its two launches a position: {why}")
        weight = getattr(draft.embed_tokens, "weight", None)
        self.embed_weight = (
            weight
            if weight is not None
            and weight.dtype == torch.bfloat16
            and weight.is_contiguous()
            and tuple(weight.shape) == (draft.vocab_size, draft.hidden_size)
            else None
        )

    @staticmethod
    def of(draft) -> "DraftTail | None":
        attns = [layer.self_attn for layer in draft.layers]
        held = draft._tail
        if held is False:
            return None
        planes, why = None, _refusal(draft) if held is None else None
        if why is None:
            key = (_stacked_weights(draft, attns).key, attns[0].kv.k_cache.data_ptr())
            if held is not None and held.key == key:
                return held
            if not all(a.kv.bound for a in attns):
                return None
            bindings = [a.kv for a in attns]
            planes, why = planes_of(bindings, attns[0].num_kv_heads, attns[0].head_dim)
        if planes is None:
            say_once(f"the draft's K / V glue stays as it is: {why}")
            draft._tail = False
            return None
        say_once("the draft's K / V glue in one launch a layer, its context in two")
        draft._tail = DraftTail(draft, planes, key)
        return draft._tail

    def embed(self, draft, anchor_ids: torch.Tensor, num_draft: int) -> torch.Tensor:
        weight = self.embed_weight
        if weight is None or not anchor_ids.is_contiguous():
            return draft.embed_block(anchor_ids, num_draft)
        rows = anchor_ids.shape[0] * num_draft
        out = weight.new_empty((rows, weight.shape[1]))
        _embed_block_kernel[(rows,)](
            out,
            weight,
            anchor_ids,
            draft.noise_token_id,
            DIM=weight.shape[1],
            T=num_draft,
            BLOCK=triton.next_power_of_2(weight.shape[1]),
            num_warps=8,
        )
        return out

    def attend(self, attn, planes: Planes, x, positions, metadata) -> torch.Tensor:
        """`KimiK3DSparkGQAAttention.forward` past its projection's input."""
        qkv = linear_out(attn.qkv_proj(x))
        q = block_glue(
            qkv,
            positions,
            metadata.slot_mapping[: qkv.shape[0]],
            attn.q_norm.weight,
            attn.k_norm.weight,
            attn.q_norm.eps,
            attn.rotary_emb,
            planes,
            attn.num_heads,
            attn.num_kv_heads,
            attn.head_dim,
        )
        o = attn._attend_block(q, metadata, attn.kv.k_cache, attn.kv.v_cache)
        return linear_out(attn.o_proj(o))

    def block_backbone(self, draft, anchor_ids, positions, num_draft: int):
        """`DSparkDraftModel.block_backbone`; the glue clamps the RoPE positions."""
        metadata = get_forward_context().attn_metadata
        hidden, residual = self.embed(draft, anchor_ids, num_draft), None
        for layer, planes in zip(draft.layers, self.layer_planes, strict=True):
            x, _, residual = _pre_norm(layer.input_layernorm, hidden, residual)
            o = self.attend(layer.self_attn, planes, x, positions, metadata)
            x, _, residual = _pre_norm(layer.post_attention_layernorm, o, residual)
            hidden = layer.mlp(x)
        hidden, _ = draft.final_norm(hidden, residual)
        return hidden

    def sample_block(self, base_logits, anchor_ids) -> torch.Tensor | None:
        """The greedy block, or None where the head's own loop has to run."""
        markov = self.markov
        if markov is None or not markov.serves(base_logits, anchor_ids):
            return None
        return markov.sample(base_logits, anchor_ids)

    def write_context(self, draft, taps, positions, slots, tag_store) -> bool:
        """The context rows into every layer's ring, tagged; False: not served."""
        if positions.shape[0] > MAX_CONTEXT_ROWS or not (
            slots.is_contiguous() and positions.is_contiguous()
        ):
            return False
        attn = draft.layers[0].self_attn
        kv = tgemm.mm(draft.project_context(taps), self.kv_weight, None)
        context_store(
            kv,
            positions,
            slots,
            tag_store,
            self.k_weights,
            attn.k_norm.eps,
            attn.rotary_emb,
            self.planes,
            attn.num_kv_heads,
            attn.head_dim,
        )
        return True
