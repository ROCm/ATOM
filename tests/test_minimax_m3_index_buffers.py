# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The workspace MiniMax-M3's prefill block scores of a bf16 / FP8 index cache go to:
its size, the builder's hand-off and the scorer's use of it. Kernels are stand-ins, so
it runs in the CPU suite; tests/test_minimax_m3_mxfp4_decode_batch.py covers the
attention's hand-off and tests/gpu/test_minimax_m3_index_topk.py the selection."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

from atom.model_ops.minimax_m3.index_buffers import (
    IndexScoreBuffers,
    allocate_prefill_scores,
)
from atom.model_ops.sparse_indexer_chunk import LogitsWorkspace

HEADS, CHUNK = 4, 256


@pytest.fixture(scope="module")
def load():
    with atom_without_aiter() as load:
        yield load


def _workspace(max_model_len=4096):
    config = SimpleNamespace(max_num_batched_tokens=CHUNK, max_model_len=max_model_len)
    return allocate_prefill_scores(config, "cpu", index_scorers={}, num_idx_heads=HEADS)


@pytest.mark.parametrize("max_model_len, blocks", [(4096, 32), (4097, 33)])
def test_the_workspace_holds_a_full_chunk_at_the_model_length(max_model_len, blocks):
    assert _workspace(max_model_len).capacity == HEADS * CHUNK * blocks


def test_an_fp4_record_scores_into_its_own_workspace():
    scorers = {"": IndexScoreBuffers(scores=LogitsWorkspace(1, "cpu"))}
    assert (
        allocate_prefill_scores(
            SimpleNamespace(), "cpu", index_scorers=scorers, num_idx_heads=HEADS
        )
        is None
    )


def test_a_prefill_steps_metadata_carries_the_builders_workspace(load, monkeypatch):
    mod = load("atom.model_ops.attentions.aiter_attention")
    base = mod.AiterAttentionMetadataBuilder.__mro__[1]
    monkeypatch.setattr(base, "_finish_prefill_batch", lambda self, *a: None)
    seen = []
    monkeypatch.setattr(
        mod, "make_sparse_prefill_metadata", lambda **kw: seen.append(kw)
    )
    builder = object.__new__(mod.AiterAttentionMetadataBuilder)
    builder._has_sparse_attention, builder._num_idx_heads = True, HEADS
    builder._muse_expand_pages = lambda *a: None
    builder._get_sparse_attention_block_tables = lambda table, *a: table
    builder._index_scorers = {}
    builder._prefill_score_workspace = _workspace()
    builder.model_runner = SimpleNamespace(config=SimpleNamespace(kv_cache_dtype="fp8"))
    ids = torch.zeros(3, dtype=torch.int32)
    attn = SimpleNamespace(
        block_tables=ids,
        context_lens=ids,
        cu_seqlens_q=ids,
        slot_mapping=ids,
        max_seqlen_q=1,
        max_seqlen_k=1,
    )
    builder._finish_prefill_batch(
        SimpleNamespace(scheduled_bs=2, scheduled_tokens=2), attn
    )
    assert seen[0]["score_workspace"] is builder._prefill_score_workspace


def _score_chunk(m, monkeypatch, arch, context, workspace):
    """The scores the selector gets for a `CHUNK`-token step of ``context`` tokens."""
    seen = []
    monkeypatch.setattr(m, "_launch_select", lambda score, *a, **kw: seen.append(score))
    monkeypatch.setattr(m, "_index_block_score_kernel", _Kernel(seen))
    monkeypatch.setattr(m.triton, "cdiv", lambda a, b: -(-a // b))
    monkeypatch.setattr(
        m.triton, "next_power_of_2", lambda n: 1 << (n - 1).bit_length()
    )
    monkeypatch.setattr(m, "get_gfx_runtime", lambda: arch)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(m, "_compute_units", lambda device: 256)
    ints = torch.zeros(1, dtype=torch.int32)
    m.minimax_m3_index_topk(
        torch.zeros(CHUNK, HEADS, 8),
        torch.zeros(1, 128, 8),
        torch.zeros(1, 1, dtype=torch.int32),
        torch.tensor([0, CHUNK]),
        ints,
        ints,
        CHUNK,
        context,
        topk=16,
        init_blocks=0,
        local_blocks=1,
        num_kv_heads=HEADS,
        sm_scale=1.0,
        score_workspace=workspace,
    )
    written, selected = seen
    assert written.data_ptr() == selected.data_ptr()
    assert selected.shape == (HEADS, CHUNK, -(-context // 128))
    assert selected.is_contiguous()
    return selected


class _Kernel:
    """A Triton kernel that only records the score tensor it is launched on."""

    def __init__(self, seen):
        self.seen = seen

    def __getitem__(self, grid):
        return lambda idx_q, cache, score, *a, **kw: self.seen.append(score)


@pytest.mark.parametrize("arch", ["gfx950", "gfx1250"])
def test_every_context_is_scored_into_the_workspace(load, monkeypatch, arch):
    m = load("atom.model_ops.minimax_m3.index_topk")
    workspace = _workspace()
    plane = workspace.packed_logits().data_ptr()
    for context in (256, 2049, 4096):
        score = _score_chunk(m, monkeypatch, arch, context, workspace)
        assert score.data_ptr() == plane
    with pytest.raises(ValueError):
        _score_chunk(m, monkeypatch, arch, 4097, workspace)
    # a caller without one (the vLLM / SGLang bridges) gets a buffer per call
    kept = [_score_chunk(m, monkeypatch, arch, 256, None) for _ in range(2)]
    assert len({plane, *(score.data_ptr() for score in kept)}) == 3
