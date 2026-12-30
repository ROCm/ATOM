# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The workspace MiniMax-M3's prefill block scores of a bf16 / FP8 index cache go to:
its size, the builder that allocates it and hands it to a step's metadata, and the
scorer's use of it. Kernels are stand-ins, so it runs in the CPU suite; tests/test_minimax_m3_mxfp4_decode_batch.py covers the
attention's hand-off and tests/gpu/test_minimax_m3_index_topk.py the selection."""

import importlib
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

from atom.config import DCPConfig
from atom.model_ops.minimax_m3.index_buffers import (
    IndexScoreBuffers,
    allocate_prefill_scores,
)
from atom.model_ops.sparse_indexer_chunk import LogitsWorkspace
from atom.utils import CpuGpuBuffer

HEADS, CHUNK = 4, 256


@pytest.fixture(scope="module")
def load():
    with atom_without_aiter() as load:
        yield load


def _workspace(max_model_len=4096):
    config = SimpleNamespace(
        max_num_batched_tokens=CHUNK,
        max_model_len=max_model_len,
        disagg_is_decode=False,
    )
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


def _builder(mod, monkeypatch, index_cache_dtype, sparse_layer=True, **overrides):
    """A MiniMax-M3 deployment's metadata builder, from its own constructor."""
    config = SimpleNamespace(
        hf_config=SimpleNamespace(
            model_type="minimax_m3",
            num_attention_heads=16,
            num_key_value_heads=HEADS,
            sparse_attention_config={"sparse_block_size": 128},
        ),
        max_num_batched_tokens=CHUNK,
        max_model_len=4096,
        kv_cache_dtype="fp8",
        index_cache_dtype=index_cache_dtype,
        speculative_config=None,
        decode_context_parallel_size=1,
        dcp_config=DCPConfig(),
        enable_tbo=False,
        enable_tbo_decode=False,
        disagg_is_decode=False,
    )
    vars(config).update(overrides)
    model = torch.nn.Module()
    model.layer = torch.nn.Module()
    model.layer.impl = SimpleNamespace(is_indexed_sparse_attention=sparse_layer)
    runner = SimpleNamespace(
        config=config,
        model=model,
        device="cpu",
        block_size=128,
        max_bs=4,
        max_num_batched_tokens=CHUNK,
        forward_vars={},
    )
    backends = importlib.import_module("atom.model_ops.attentions.backends")
    for module in (backends, mod):
        monkeypatch.setattr(module, "CpuGpuBuffer", _unpinned)
    atom_config = importlib.import_module("atom.config")
    monkeypatch.setattr(atom_config, "_current_atom_config", config)
    monkeypatch.setattr(backends, "attn_head_shard_size", lambda: 1)
    monkeypatch.setattr(mod, "local_num_kv_heads", lambda heads: heads)
    sizes = [(8, torch.int32)] * 6
    monkeypatch.setattr(mod.aiter, "get_pa_metadata_info_v1", lambda *a: sizes)
    return mod.AiterAttentionMetadataBuilder(model_runner=runner)


def _unpinned(*size, **kwargs):
    return CpuGpuBuffer(*size, **kwargs, pin_memory=False)


@pytest.mark.parametrize("index_cache_dtype", ["bf16", "fp8"])
def test_every_prefill_step_carries_the_workspace_the_builder_allocated(
    load, monkeypatch, index_cache_dtype
):
    """From the constructor, which the memory profile counts, to the metadata the
    sparse layers read."""
    mod = load("atom.model_ops.attentions.aiter_attention")
    builder = _builder(mod, monkeypatch, index_cache_dtype)
    base = type(builder).__mro__[1]
    monkeypatch.setattr(base, "_finish_prefill_batch", lambda self, *a: None)
    sparse_attn = load("atom.model_ops.minimax_m3.sparse_attn")
    monkeypatch.setattr(sparse_attn, "build_n_valid_column_per_row", lambda *a, **k: 0)
    arange = torch.arange  # the metadata's rows are made on "cuda"
    monkeypatch.setattr(torch, "arange", lambda *a, device=None, **kw: arange(*a, **kw))
    planes = []
    for context in (300, 3000):
        attn = SimpleNamespace(
            block_tables=torch.zeros(1, 32, dtype=torch.int32),
            context_lens=torch.tensor([context], dtype=torch.int32),
            cu_seqlens_q=torch.tensor([0, CHUNK], dtype=torch.int32),
            slot_mapping=torch.zeros(CHUNK, dtype=torch.int64),
            max_seqlen_q=CHUNK,
            max_seqlen_k=context,
        )
        batch = SimpleNamespace(scheduled_bs=1, scheduled_tokens=CHUNK)
        builder._finish_prefill_batch(batch, attn)
        workspace = attn.sparse_attention_metadata.prefill.score_workspace
        assert workspace.capacity == HEADS * CHUNK * 32
        planes.append(workspace.packed_logits().data_ptr())
    assert planes[0] == planes[1]


def test_a_rapidserve_decode_process_allocates_no_workspace(load, monkeypatch):
    """It builds the same builder on the GPU it shares with the prefill process."""
    mod = load("atom.model_ops.attentions.aiter_attention")
    builder = _builder(mod, monkeypatch, "fp8", disagg_is_decode=True)
    assert builder._prefill_score_workspace is None


def test_a_stage_without_a_sparse_layer_allocates_no_workspace(load, monkeypatch):
    mod = load("atom.model_ops.attentions.aiter_attention")
    builder = _builder(mod, monkeypatch, "fp8", sparse_layer=False)
    assert builder._prefill_score_workspace is None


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
