# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The MTP draft prefill on kept rows only (`ATOM_QWEN4_EXP_MTP_PREFILL_LAST_ROWS`)
on the real QSA kernels: `Qwen4ExpAttention.forward` with `selected_rows` must
write the same K/V and index caches as the full pass, select the same tokens
for the selected rows and give their output. The proposer's dispatch is
tests/test_mtp_prefill_last_rows.py."""

from types import SimpleNamespace

import pytest
import torch

from atom.model_ops.attentions.qwen4_exp_attn import Qwen4ExpQSAMetadata
from atom.model_ops.layernorm import DualRMSNorm, GemmaRMSNorm
from atom.model_ops.qwen4_exp import qsa_attention
from atom.model_ops.qwen4_exp.ops.qsa import qsa_compressed_slots

CACHES = ("k_cache", "v_cache", "raw_key_cache", "compressed_key_cache")
DEVICE, BLOCK, RATIO, HIDDEN = "cuda", 64, 4, 640
HEADS, HEAD_DIM, INDEX_HEADS, INDEX_HEAD_DIM = 12, 256, 4, 128


class _Projection:
    """A BF16 linear standing in for ATOM's: `forward` asks it whether it
    takes an FP8 activation (it does not)."""

    quant_type = SimpleNamespace(value=None)
    params_dtype = torch.bfloat16

    def __init__(self, weight):
        self.weight = weight

    def __call__(self, x):
        return x if self.weight is None else x @ self.weight.t()


def _rope(head_size):
    config = SimpleNamespace(
        head_dim=HEAD_DIM,
        max_position_embeddings=8192,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": True,
        },
    )
    return qsa_attention.build_qwen4_exp_rope(config, head_size).to(DEVICE)


def _attention(qkv_weight, caches):
    """A `Qwen4ExpAttention` with the draft layer's shapes at TP1, BF16 caches
    and random projections; everything from the QKV split on is the real
    layer's."""
    layer = qsa_attention.Qwen4ExpAttention.__new__(qsa_attention.Qwen4ExpAttention)
    torch.nn.Module.__init__(layer)
    indexer = qsa_attention.Qwen4ExpIndexer.__new__(qsa_attention.Qwen4ExpIndexer)
    torch.nn.Module.__init__(indexer)
    indexer.index_n_heads, indexer.index_kv_heads = INDEX_HEADS, 1
    indexer.index_head_dim, indexer.token_topk = INDEX_HEAD_DIM, 2048
    indexer.compress_ratio = RATIO
    indexer.rotary_emb = _rope(INDEX_HEAD_DIM)
    indexer.fused_norm_rope = qsa_attention.qsa_norm_rope_supported(indexer.rotary_emb)
    for name in ("q_layernorm", "k_layernorm"):
        norm = GemmaRMSNorm(INDEX_HEAD_DIM).to(device=DEVICE, dtype=torch.bfloat16)
        setattr(indexer, name, norm)
    # The hidden state is the packed index projection (`HIDDEN` = 5 x 128).
    indexer.index_qk_proj = lambda hidden, otype: hidden
    layer.indexer = indexer
    layer.num_heads, layer.num_kv_heads, layer.head_dim = HEADS, 1, HEAD_DIM
    layer.q_size, layer.kv_size = HEADS * HEAD_DIM, HEAD_DIM
    layer.scaling = HEAD_DIM**-0.5
    layer.qkv_proj = _Projection(qkv_weight)
    # Identity: the comparison covers the attention and the gate, not a GEMM
    # whose kernel choice follows the row count.
    layer.o_proj = _Projection(None)
    norms = [
        GemmaRMSNorm(HEAD_DIM).to(device=DEVICE, dtype=torch.bfloat16) for _ in range(2)
    ]
    layer.q_norm, layer.k_norm = norms
    layer.qk_norm = DualRMSNorm(*norms, HEADS, 1, HEAD_DIM, prefix="qk_norm")
    layer.rotary_emb = _rope(HEAD_DIM)
    layer._unit_scale = torch.ones(1, dtype=torch.float32, device=DEVICE)
    layer.may_take_region = False
    # Bind as the runner does: `bind_caches` also fixes the page size and
    # raw-key window the selection reads (#4726).
    layer.bind_caches(*(cache.clone() for cache in caches))
    return layer


@pytest.mark.parametrize(
    "keep_rows,pad",
    [("last", 0), ("mixed", 0), ("last", 61)],
    ids=["last", "mixed", "last-padded"],
)
@torch.inference_mode()
def test_kept_rows_match_the_full_pass(monkeypatch, keep_rows, pad):
    """A draft prefill of three requests, two behind a cached prefix and two
    past the 2048-token budget (a real sparse selection). Both passes run the
    native kernels, as on ATOM's own runner (no FlyDSL host layout). The
    caches written are bitwise the full pass's. Each row's selection reads
    only its own index query and the caches, but the index scorer kernel
    follows the row count (the full pass may take the FlyDSL prefill or MFMA
    scorer, the selected rows, one per request and decode-shaped, never the
    FlyDSL prefill scorer), so the selected rows' selection equals the full
    pass's up to the scorer's FP32 rounding; it is bitwise here because no
    group of this data ties at the top-k cut. The selected rows' selection
    gets the full pass's logits cap (the selection's default).
    With `pad`, the selected-rows pass gets the step padded to a token-graph
    bucket (`pad` rows past the scheduled ones), which it must drop before
    the cache writes."""
    gen = torch.Generator(device=DEVICE).manual_seed(4735)

    def randn(*shape, scale=1.0):
        return (torch.randn(*shape, device=DEVICE, generator=gen) * scale).bfloat16()

    prefixes, extends = (0, 3000, 37), (2300, 517, 300)
    seqs = [p + e for p, e in zip(prefixes, extends)]
    width = max(-(-s // BLOCK) for s in seqs)
    pages = len(seqs) * width
    tables = (
        torch.randperm(pages, device=DEVICE, generator=gen)
        .view(len(seqs), width)
        .to(torch.int32)
    )
    logical = torch.cat(
        [torch.arange(p, p + e, device=DEVICE) for p, e in zip(prefixes, extends)]
    )
    token_to_req = torch.cat(
        [
            torch.full((e,), r, dtype=torch.int32, device=DEVICE)
            for r, e in enumerate(extends)
        ]
    )
    slots = tables[token_to_req.long(), logical // BLOCK].long() * BLOCK + (
        logical % BLOCK
    )
    compressed_slots = torch.empty_like(slots)
    qsa_compressed_slots(slots, logical, RATIO, compressed_slots)
    num_tokens = logical.numel()
    # Draft RoPE runs one position ahead of its logical cache slot.
    positions = (logical + 1)[None].expand(3, -1)
    last = torch.tensor(extends, device=DEVICE).cumsum(0) - 1
    keep = (
        last
        if keep_rows == "last"
        else torch.tensor([0, 1500, 2299, 2300, 3116], device=DEVICE)
    )

    # The prefixes' cache rows hold random finite values, the same in both.
    caches = [
        randn(pages, BLOCK, 1, HEAD_DIM),
        randn(pages, BLOCK, 1, HEAD_DIM),
        randn(pages, BLOCK, 1, INDEX_HEAD_DIM),
        randn(pages, BLOCK // RATIO, 1, INDEX_HEAD_DIM),
    ]
    qkv_weight = randn((2 * HEADS + 2) * HEAD_DIM, HIDDEN, scale=HIDDEN**-0.5)
    hidden = randn(num_tokens, HIDDEN)

    def run(keep, pad=0):
        rows_in = hidden if not pad else torch.cat([hidden, randn(pad, HIDDEN)])
        pos_in = (
            positions
            if not pad
            else torch.cat([positions, positions[:, -1:].expand(-1, pad)], 1)
        )
        qsa = Qwen4ExpQSAMetadata(
            block_tables=tables,
            slot_mapping=slots,
            compressed_slot_mapping=compressed_slots,
            token_to_req=token_to_req,
            logical_positions=logical,
            seq_lens=torch.tensor(seqs, dtype=torch.int32, device=DEVICE),
            max_seq_len=max(seqs),
        )
        fwd = SimpleNamespace(
            context=SimpleNamespace(
                is_prefill=True, is_draft=True, scheduled_tokens=num_tokens
            ),
            attn_metadata=SimpleNamespace(qsa_metadata=qsa),
        )
        monkeypatch.setattr(qsa_attention, "get_forward_context", lambda: fwd)
        monkeypatch.setattr(
            "atom.utils.forward_context.get_forward_context", lambda: fwd
        )
        layer = _attention(qkv_weight, caches)
        paged, calls = qsa_attention.qsa_select_paged_tokens, []

        def record(*args, **kwargs):
            calls.append(kwargs)
            return paged(*args, **kwargs)

        monkeypatch.setattr(qsa_attention, "qsa_select_paged_tokens", record)
        select, selections = layer._select_tokens, []
        layer._select_tokens = lambda *args, **kwargs: (
            selections.append(select(*args, **kwargs)) or selections[-1]
        )
        out = layer(pos_in, rows_in, selected_rows=keep)
        (selected,) = selections
        monkeypatch.setattr(qsa_attention, "qsa_select_paged_tokens", paged)
        (call,) = calls
        # The logits cap the full pass's call takes: the selection's default.
        assert "logits_workspace_bytes" not in call
        assert call["allow_flydsl"] is (keep is None)
        return layer, selected, out

    full_layer, full_selected, full = run(None)
    kept_layer, kept_selected, kept = run(keep, pad)
    for name in CACHES:
        torch.testing.assert_close(
            getattr(kept_layer, name), getattr(full_layer, name), rtol=0, atol=0
        )
    torch.testing.assert_close(
        kept_selected, full_selected.index_select(0, keep), rtol=0, atol=0
    )
    assert kept.shape == (keep.numel(), HEADS * HEAD_DIM)
    # Not bitwise: the sparse attention's KV split count (Triton
    # `_kv_splits_heuristic`) follows the number of query rows, so the kept
    # rows' softmax is reduced in another order than in the full pass: BF16
    # last-bit differences (at most 2**-10 here), not another selection.
    torch.testing.assert_close(kept, full.index_select(0, keep), rtol=1.6e-2, atol=2e-3)


def test_profile_run_returns_the_kept_rows_of_the_scheduled_ones(monkeypatch):
    """The warm-up's profile run has no QSA metadata: `_core_selected_rows`
    runs the profiling attention on the scheduled rows of a padded prefill and
    returns the selected rows of its output."""
    live, pad = 10, 6
    fwd = SimpleNamespace(
        context=SimpleNamespace(is_prefill=True, is_draft=True, scheduled_tokens=live),
        attn_metadata=SimpleNamespace(qsa_metadata=None),
    )
    monkeypatch.setattr(qsa_attention, "get_forward_context", lambda: fwd)
    monkeypatch.setattr("atom.utils.forward_context.get_forward_context", lambda: fwd)
    layer = qsa_attention.Qwen4ExpAttention.__new__(qsa_attention.Qwen4ExpAttention)
    torch.nn.Module.__init__(layer)
    seen = []

    def profile(query, key, value, hidden_states, positions):
        seen.append(
            [t.shape[0] for t in (query, key, value, hidden_states)]
            + [positions.shape[-1]]
        )
        return hidden_states * 2

    layer._profile_attention = profile
    rows = live + pad
    query, key, value, hidden = (
        torch.randn(rows, width, device=DEVICE) for width in (12, 4, 4, 8)
    )
    positions = torch.arange(rows, device=DEVICE)[None].expand(3, -1)
    keep = torch.tensor([4, 9], device=DEVICE)
    out = layer._core_selected_rows(query, key, value, hidden, positions, keep)
    assert seen == [[live] * 5]
    torch.testing.assert_close(out, hidden[keep] * 2, rtol=0, atol=0)
