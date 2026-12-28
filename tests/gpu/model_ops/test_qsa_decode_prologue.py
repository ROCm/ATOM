# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The QSA prologues in one launch, each against the separate kernels it
replaces: the attention's Q/K norm + mRoPE + FP8 K/V cache write
(`qsa_gqa_prologue_fp8`), and the indexer's Q and pooled-key norm + mRoPE
(+ store) (`qsa_norm_rope`, `qsa_norm_rope_store_rows`) through
`Qwen4ExpAttention._select_tokens`.

The norms sum their squares in another order than the separate norm kernel,
so a rare element lands one BF16 step away (about 2e-6 of the elements of a
4096-token index Q); everything else is compared bit for bit."""

import copy
from types import SimpleNamespace

import pytest
import torch

from atom.model_ops.layernorm import DualRMSNorm, GemmaRMSNorm
from atom.model_ops.qwen4_exp import qsa_attention
from atom.model_ops.qwen4_exp.ops import qsa, qsa_prologue

# The fusions run on gfx950 only (`qsa_prologue_arch_supported`).
pytestmark = pytest.mark.arch("gfx950")

HEAD_DIM = 256
INDEX_DIM = 128
PAGE_SIZE = 64
COMPRESS_RATIO = 4


def _rope(head_dim):
    config = SimpleNamespace(
        head_dim=HEAD_DIM,
        max_position_embeddings=65536,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": True,
        },
    )
    return qsa_attention.build_qwen4_exp_rope(config, head_dim).to("cuda")


def _norm(dim, seed):
    norm = GemmaRMSNorm(dim, eps=1e-6).to(device="cuda", dtype=torch.bfloat16)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    with torch.no_grad():
        norm.weight.copy_(
            torch.randn(dim, generator=gen, device="cuda").mul_(0.1).to(torch.bfloat16)
        )
    return norm


def _positions(tokens, multimodal, high=60000):
    """`[3, tokens]` mRoPE rows: three equal rows (text) or three apart."""
    first = torch.randint(0, high, (tokens,), device="cuda")
    if not multimodal:
        return first[None].expand(3, -1).contiguous()
    return torch.stack(
        (first, torch.randint(0, 64, (tokens,), device="cuda"), first % 97)
    )


def _fp8_caches(pages, kv_heads):
    dim, dtype, scale_tail, scale_dtype = qsa.qsa_cache_row_layout("fp8", HEAD_DIM)
    cache = torch.zeros(pages, PAGE_SIZE, kv_heads, dim, dtype=dtype, device="cuda")
    scale = torch.zeros(
        pages, PAGE_SIZE, kv_heads, *scale_tail, dtype=scale_dtype, device="cuda"
    )
    return cache, scale


def _bits(t):
    return t.contiguous().view(torch.uint8)


# At most this share of the elements may differ, by the rounding of the sum
# of squares in the norm.
RARE = 1e-4


def _assert_norm_close(got, want):
    """Equal but for rare elements one BF16 step off, a step of the row's
    largest element as the RoPE mixes two of them."""
    got, want = got.float(), want.float()
    differ = got != want
    assert differ.float().mean().item() <= RARE
    step = want.abs().amax(dim=-1, keepdim=True) * 2.0**-6
    assert ((got - want).abs() <= step)[differ].all()


def _assert_fp8_keys_close(cache, scale, want_cache, want_scale, slots):
    """FP8 key rows of keys that may differ by `_assert_norm_close`: rare
    bytes of the written rows differ (the share taken over those rows only),
    and a dequantized element by at most one FP8 step (an eighth of its
    row's largest). The rows no slot writes are equal bit for bit."""
    written = slots[slots >= 0]
    others = torch.ones(cache.shape[0] * cache.shape[1], dtype=torch.bool)
    others[written.cpu()] = False
    others = others.to(cache.device)
    for got, want in ((cache, want_cache), (scale, want_scale)):
        got, want = got.flatten(0, 1), want.flatten(0, 1)
        assert torch.equal(_bits(got[others]), _bits(want[others]))
    cache, want_cache = cache.flatten(0, 1)[written], want_cache.flatten(0, 1)[written]
    scale, want_scale = scale.flatten(0, 1)[written], want_scale.flatten(0, 1)[written]
    assert (_bits(cache) != _bits(want_cache)).float().mean().item() <= RARE
    assert (_bits(scale) != _bits(want_scale)).float().mean().item() <= RARE
    got = cache.float() * scale[..., None]
    want = want_cache.float() * want_scale[..., None]
    step = want.abs().amax(dim=-1, keepdim=True) * 2.0**-3
    assert ((got - want).abs() <= step).all()


@pytest.mark.parametrize("heads, kv_heads", [(24, 2), (6, 1)])
@pytest.mark.parametrize("tokens", [1, 4, 37, 256, 1024])
@pytest.mark.parametrize("multimodal", [False, True])
@torch.inference_mode()
def test_gqa_prologue_matches_norm_rope_and_fp8_store(
    heads, kv_heads, tokens, multimodal
):
    torch.manual_seed(tokens * 7 + heads)
    pages = 32
    rope = _rope(HEAD_DIM)
    q_norm, k_norm = _norm(HEAD_DIM, 1), _norm(HEAD_DIM, 2)
    qk_norm = DualRMSNorm(q_norm, k_norm, heads, kv_heads, HEAD_DIM, "qk_norm")
    # The packed projection output a decode step splits, as `forward` does.
    q_size, kv_size = heads * HEAD_DIM, kv_heads * HEAD_DIM
    qkv = torch.randn(
        tokens, 2 * q_size + 2 * kv_size, device="cuda", dtype=torch.bfloat16
    )
    _, q, k, v = qkv.split([q_size, q_size, kv_size, kv_size], -1)
    value = v.view(tokens, kv_heads, HEAD_DIM)
    positions = _positions(tokens, multimodal)
    slots = torch.randperm(pages * PAGE_SIZE, device="cuda")[:tokens]
    # Padded rows, past the first, so every shape writes the cache.
    slots[1 + tokens // 2 :: 5] = -1
    k_cache, k_scale = _fp8_caches(pages, kv_heads)
    v_cache, v_scale = _fp8_caches(pages, kv_heads)
    assert qsa_prologue.qsa_gqa_prologue_supported(rope, k_scale)

    want_k, want_k_scale = k_cache.clone(), k_scale.clone()
    want_v, want_v_scale = v_cache.clone(), v_scale.clone()
    qn, kn = qk_norm(q, k)
    want_query, want_key = qsa.qsa_apply_mrope(
        rope,
        positions,
        qn.view(tokens, heads, HEAD_DIM),
        kn.view(tokens, kv_heads, HEAD_DIM),
    )
    qsa.qsa_store_quantized_rows(
        want_k, want_k_scale, slots, want_key, want_v, want_v_scale, value
    )

    query = qsa_prologue.qsa_gqa_prologue_fp8(
        q,
        k,
        value,
        q_norm.weight,
        k_norm.weight,
        q_norm.variance_epsilon,
        rope,
        positions,
        slots,
        k_cache,
        k_scale,
        v_cache,
        v_scale,
    )
    _assert_norm_close(query, want_query)
    _assert_fp8_keys_close(k_cache, k_scale, want_k, want_k_scale, slots)
    # V is stored as it comes, without a norm.
    assert torch.equal(_bits(v_cache), _bits(want_v))
    assert torch.equal(_bits(v_scale), _bits(want_v_scale))


def _indexer():
    rope = _rope(INDEX_DIM)
    indexer = qsa_attention.Qwen4ExpIndexer.__new__(qsa_attention.Qwen4ExpIndexer)
    torch.nn.Module.__init__(indexer)
    indexer.index_n_heads, indexer.index_kv_heads = 4, 1
    indexer.index_head_dim = INDEX_DIM
    indexer.token_topk, indexer.compress_ratio = 2048, COMPRESS_RATIO
    indexer.rotary_emb = rope
    indexer.q_layernorm = _norm(INDEX_DIM, 3)
    indexer.k_layernorm = _norm(INDEX_DIM, 4)
    # The packed projection output is the hidden state itself.
    indexer.index_qk_proj = lambda hidden, otype: hidden
    assert qsa_prologue.qsa_norm_rope_supported(rope)
    return indexer


@pytest.mark.parametrize("tokens", [1, 4, 37, 4096])
@pytest.mark.parametrize("multimodal", [False, True])
@torch.inference_mode()
def test_indexer_query_norm_rope_matches_the_separate_kernels(tokens, multimodal):
    torch.manual_seed(tokens)
    indexer = _indexer()
    hidden = torch.randn(tokens, 5 * INDEX_DIM, device="cuda", dtype=torch.bfloat16)
    positions = _positions(tokens, multimodal)
    indexer.is_norm_rope_fused = False
    want_q, want_k = indexer.project_qk(hidden, positions)
    indexer.is_norm_rope_fused = True
    got_q, got_k = indexer.project_qk(hidden, positions)
    _assert_norm_close(got_q, want_q)
    # The raw K goes on unchanged.
    assert torch.equal(_bits(got_k), _bits(want_k))


@pytest.mark.parametrize("multimodal", [False, True])
@pytest.mark.parametrize("is_draft", [False, True])
@torch.inference_mode()
def test_pooled_key_norm_rope_store_matches_the_separate_kernels(
    monkeypatch, multimodal, is_draft
):
    """`_select_tokens` over prefill chunks, MTP verify and draft steps: the
    selection and the compressed key cache match with the fused launch off."""
    torch.manual_seed(2026)
    pages = 96
    separate = _indexer()
    separate.is_norm_rope_fused = False
    fused = copy.copy(separate)
    fused.is_norm_rope_fused = True
    context = SimpleNamespace(is_draft=is_draft, is_prefill=True)
    monkeypatch.setattr(
        qsa_attention,
        "get_forward_context",
        lambda: SimpleNamespace(context=context),
    )

    def layer(indexer):
        return SimpleNamespace(
            indexer=indexer,
            # What `bind_caches` sets over a BF16 compressed cache.
            is_compressed_key_store_fused=indexer.is_norm_rope_fused,
            raw_key_cache=torch.zeros(
                pages, PAGE_SIZE, 1, INDEX_DIM, device="cuda", dtype=torch.bfloat16
            ),
            compressed_key_cache=torch.zeros(
                pages,
                PAGE_SIZE // COMPRESS_RATIO,
                1,
                INDEX_DIM,
                device="cuda",
                dtype=torch.bfloat16,
            ),
            cache_page_size=PAGE_SIZE,
            is_raw_key_windowed=False,
            compressed_key_scale=None,
            _flydsl_scorer=None,
            rope_position_cache=(
                torch.zeros(pages, PAGE_SIZE, 1, 3, device="cuda", dtype=torch.int64)
                if multimodal
                else None
            ),
        )

    layers = [layer(separate), layer(fused)]
    table = torch.randperm(pages, device="cuda").to(torch.int32)[None]
    # The compressed rows a closing group has written so far.
    ever_written = torch.zeros(
        pages * (PAGE_SIZE // COMPRESS_RATIO), device="cuda", dtype=torch.bool
    )
    start = 0
    for count in (70, 3, 4, 1, 2500, 4, 1):
        context.is_prefill = count > 4
        logical = torch.arange(start, start + count, device="cuda")
        slots = table[0, logical // PAGE_SIZE].long() * PAGE_SIZE + logical % PAGE_SIZE
        if multimodal:
            positions = torch.stack((logical, logical % 31, logical // 7))
        else:
            positions = logical[None].expand(3, -1)
        positions = positions + int(is_draft)
        # Two padded rows close the step.
        logical = torch.cat((logical, logical.new_full((2,), -1)))
        slots = torch.cat((slots, slots.new_full((2,), -1)))
        positions = torch.cat((positions, positions.new_zeros((3, 2))), dim=1)
        requests = torch.zeros(count + 2, device="cuda", dtype=torch.int32)
        requests[-2:] = -1
        compressed = torch.empty_like(slots)
        qsa.qsa_compressed_slots(slots, logical, COMPRESS_RATIO, compressed)
        # The rows this step writes.
        written = torch.zeros_like(ever_written)
        written[compressed[compressed >= 0]] = True
        ever_written |= written
        metadata = SimpleNamespace(
            block_tables=table,
            token_to_req=requests,
            logical_positions=logical,
            slot_mapping=slots,
            compressed_slot_mapping=compressed,
            seq_lens=torch.tensor([start + count], device="cuda", dtype=torch.int32),
            max_seq_len=start + count,
        )
        hidden = torch.randn(count + 2, 5 * INDEX_DIM, device="cuda").to(torch.bfloat16)
        selected = [
            qsa_attention.Qwen4ExpAttention._select_tokens(
                layer, hidden, positions, metadata
            )
            for layer in layers
        ]
        assert torch.equal(selected[0], selected[1]), f"{count} tokens at {start}"
        # The share of rare elements is taken over the rows this step wrote
        # (an earlier step's rows were checked at that step); the rows no
        # group wrote are equal bit for bit.
        got = layers[1].compressed_key_cache.flatten(0, 1)
        want = layers[0].compressed_key_cache.flatten(0, 1)
        assert torch.equal(_bits(got[~ever_written]), _bits(want[~ever_written]))
        if written.any():
            _assert_norm_close(got[written], want[written])
        start += count
