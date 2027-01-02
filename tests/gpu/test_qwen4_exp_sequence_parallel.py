# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Qwen3.8-Flash-Next sequence parallel on the GPU: the real QSA token
selection, row-sharded over simulated TP ranks (threads of this process, every
rank on the one GPU), against the replicated selection. The HC streams on the
CPU are tests/test_qwen4_exp_sequence_parallel.py."""

from types import SimpleNamespace

import pytest
import torch
from qwen4_exp_sequence_parallel_helpers import simulated_ranks


@pytest.fixture
def ranks(monkeypatch):
    """`ranks(world, fn)` runs `fn(rank)` on `world` simulated TP ranks; outside
    `ranks` the TP world size is 1."""
    from atom.distributed import tp_rows
    from atom.models import qwen4_exp

    return simulated_ranks(monkeypatch, qwen4_exp, tp_rows)


def _indexer_layer(qsa_attention, device, pages, block, ratio):
    """A QSA layer with the real indexer norm / RoPE / caches; the packed
    projection output is supplied directly as `hidden`."""
    from atom.model_ops.layernorm import GemmaRMSNorm

    config = SimpleNamespace(
        head_dim=256,
        max_position_embeddings=8192,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": True,
        },
    )
    indexer = qsa_attention.Qwen4ExpIndexer.__new__(qsa_attention.Qwen4ExpIndexer)
    torch.nn.Module.__init__(indexer)
    indexer.index_n_heads, indexer.index_kv_heads, indexer.index_head_dim = 4, 1, 128
    indexer.token_topk, indexer.compress_ratio = 2048, ratio
    indexer.rotary_emb = qsa_attention.build_qwen4_exp_rope(config, 128).to(device)
    indexer.is_norm_rope_fused = qsa_attention.qsa_norm_rope_supported(
        indexer.rotary_emb
    )
    indexer.q_layernorm = GemmaRMSNorm(128).to(device=device, dtype=torch.bfloat16)
    indexer.k_layernorm = GemmaRMSNorm(128).to(device=device, dtype=torch.bfloat16)
    indexer.index_qk_proj = lambda hidden, otype: hidden
    return SimpleNamespace(
        indexer=indexer,
        raw_key_cache=torch.zeros(
            pages, block, 1, 128, device=device, dtype=torch.bfloat16
        ),
        compressed_key_cache=torch.zeros(
            pages, block // ratio, 1, 128, device=device, dtype=torch.bfloat16
        ),
        cache_page_size=block,
        is_raw_key_windowed=False,
        compressed_key_scale=None,
        _flydsl_scorer=None,
        # What `bind_caches` sets over this BF16 compressed cache.
        is_compressed_key_store_fused=indexer.is_norm_rope_fused,
        rope_position_cache=None,
    )


def _clone_caches(layer):
    return SimpleNamespace(
        **{
            **vars(layer),
            "raw_key_cache": layer.raw_key_cache.clone(),
            "compressed_key_cache": layer.compressed_key_cache.clone(),
        }
    )


@pytest.mark.parametrize(
    "is_prefill",
    [
        pytest.param(False, id="triton"),
        # the FlyDSL index scorer is built for gfx942
        pytest.param(True, id="flydsl", marks=pytest.mark.arch("gfx942")),
    ],
)
@pytest.mark.parametrize("world", [2, 4, 8])
# Skipped, not xfailed: a failure here is often a segfault that takes the
# xdist worker down, which no xfail absorbs.
@pytest.mark.skip(
    reason="its rank threads trace the same FlyDSL launcher concurrently on "
    "first call, which FlyDSL 0.5.5 does not support (ROCm/FlyDSL#1623, fix "
    "in ROCm/FlyDSL#1628); re-enable once the image carries the fix"
)
@torch.inference_mode()
def test_select_tokens_row_sharded_matches_replicated(
    ranks, monkeypatch, world, is_prefill
):
    """The real `Qwen4ExpAttention._select_tokens(rows=...)`: each rank scores
    only its own query rows of a prefixed + fresh 1500-row prefill batch and
    all-gathers the groups; every rank must end with the replicated
    selection and the same index caches. `is_prefill` turns on the FlyDSL
    scorer serving prefill uses (gfx942)."""
    from atom.model_ops.qwen4_exp import qsa_attention
    from atom.model_ops.qwen4_exp.ops.qsa import qsa_compressed_slots
    from atom.models import qwen4_exp

    monkeypatch.setattr(
        qsa_attention,
        "get_forward_context",
        lambda: SimpleNamespace(
            context=SimpleNamespace(is_draft=False, is_prefill=is_prefill)
        ),
    )
    device, block, ratio = "cuda", 64, 4
    gen = torch.Generator(device=device).manual_seed(17)
    seq_lens = (4200, 300)
    pages_per_req = [-(-s // block) for s in seq_lens]
    width = max(pages_per_req)
    pool = torch.randperm(sum(pages_per_req) + width, device=device, generator=gen)
    tables = pool[: 2 * width].view(2, width).to(torch.int32)
    base = _indexer_layer(qsa_attention, device, pool.numel(), block, ratio)

    def batch(chunks):
        """chunks: (request, first position, count) -> hidden, positions, qsa."""
        logical = torch.cat(
            [torch.arange(s, s + n, device=device) for _, s, n in chunks]
        )
        requests = torch.cat(
            [
                torch.full((n,), r, dtype=torch.int32, device=device)
                for r, _, n in chunks
            ]
        )
        slots = tables[requests.long(), logical // block].long() * block + (
            logical % block
        )
        compressed = torch.empty_like(slots)
        qsa_compressed_slots(slots, logical, ratio, compressed)
        lengths = torch.zeros(2, dtype=torch.int32, device=device)
        for r, s, n in chunks:
            lengths[r] = s + n
        qsa = SimpleNamespace(
            block_tables=tables,
            token_to_req=requests,
            logical_positions=logical,
            slot_mapping=slots,
            compressed_slot_mapping=compressed,
            seq_lens=lengths,
            max_seq_len=int(lengths.max()),
        )
        hidden = torch.randn(
            logical.numel(), 640, device=device, dtype=torch.bfloat16, generator=gen
        )
        return hidden, logical[None].expand(3, -1), qsa

    select = qsa_attention.Qwen4ExpAttention._select_tokens
    # Prefix of request 0, replicated, fills the caches.
    select(base, *batch([(0, 0, 3000)]))
    # Prefixed chunk of request 0 plus a fresh request 1: 1500 rows.
    hidden, positions, qsa = batch([(0, 3000, 1200), (1, 0, 300)])
    reference = _clone_caches(base)
    expected = select(reference, hidden, positions, qsa)

    def on_rank(rank):
        layer = _clone_caches(base)
        rows = qwen4_exp._SequenceParallel(hidden.shape[0], world, rank)
        selected = select(layer, hidden, positions, qsa, rows=rows)
        torch.cuda.synchronize()
        return selected, layer

    for selected, layer in ranks(world, on_rank):
        assert torch.equal(selected, expected)
        for name in ("raw_key_cache", "compressed_key_cache"):
            assert torch.equal(getattr(layer, name), getattr(reference, name))
