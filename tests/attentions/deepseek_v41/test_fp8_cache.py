# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The FP8 cache: contiguous source planes read by AITER sparse attention.

The attention over them runs in tests/gpu/attentions/deepseek_v41/test_fp8_cache.py.
"""

import logging
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from aiter_stub import atom_without_aiter

from atom.model_ops.attentions.pool_layout.entry_arena import field_extents
from atom.model_ops.attentions.pool_layout.v41_pool_geometry import V41PoolGeometry

# V4.1-Flash's owners at the served page (128 tokens), FP4 index plane
FLASH = {
    "layers": 43,
    "owners": ((2, 2), (8, 2), (14, 2), (20, 1), (24, 2), (30, 1)),
    "block_size": 128,
    "window_size": 128,
    "head_dim": 512,
    "index_dim": 128,
    "speculative_tokens": 5,
    "index_block_rows": 8,
    "index_fp4": True,
}


def test_fp8_source_rows_preserve_budget_and_use_local_addresses():
    geo = V41PoolGeometry(**FLASH, kv_dtype="fp8")
    bf16 = replace(geo, kv_dtype="bf16")
    assert (geo.row_bytes, geo.main_row_bytes, geo.window_row_bytes) == (528,) * 3
    assert geo.alignment % 528 == 0 and geo.alignment % 256 == 0
    # Keep the existing logical PAGE/STATE budget and its alignment.
    assert geo.page_bytes % 528 == 0 and geo.state_bytes % 528 == 0
    for field, start, _ in field_extents(geo.page_fields):
        assert start % 528 == 0, field.name
    pages = 1000
    for layer in (0, geo.layers - 1):
        rows = geo.window(layer, pages)
        assert rows.ring_start == 0
        assert rows.slot_rows == rows.ring_slots == geo.ring_slots
        with pytest.raises(ValueError, match="separate data/scale"):
            geo.window_bytes(layer, pages)
    # the padding to whole rows costs nothing at the served page
    assert geo.page_bytes == sum(f.bytes_per_entry for f in geo.page_fields)
    assert geo.page_bytes / bf16.page_bytes == pytest.approx(528 / 1024)
    assert geo.layout_id != bf16.layout_id


@pytest.mark.parametrize("backend", ["opus", None])
def test_native_fp8_attention_asks_aiter_once_per_device_and_shape(
    monkeypatch, caplog, backend
):
    """AITER decides from the live device, not from the build's `GPU_ARCHS`;
    a device it does not serve, gfx942 or any other, takes the BF16 query,
    and the log says which attention the cache took, once."""
    with atom_without_aiter() as load:
        fp8_attention = load("atom.model_ops.attentions.deepseek_v41.fp8_attention")
    asked = []

    def ask(device, q_shape, **dtypes):
        asked.append((device, q_shape, dtypes))
        return backend

    monkeypatch.setattr(fp8_attention, "get_mla_sparse_prefill_v41_backend", ask)
    caches = (fp8_attention.native_fp8_attention_on, fp8_attention._announced)
    for cache in caches:
        cache.cache_clear()
    try:
        with caplog.at_level(logging.INFO, logger="atom"):
            for rows in ((5, 8, 512), (1, 7, 8, 512)):
                query = torch.empty(rows, dtype=torch.bfloat16)
                native = fp8_attention.native_fp8_attention(query)
                assert native is (backend is not None)
    finally:
        for cache in caches:
            cache.cache_clear()
    ((device, q_shape, dtypes),) = asked
    assert (device, q_shape) == (torch.device("cpu"), (1, 8, 512))
    assert dtypes["layout"] == "contiguous"
    # the tensors ATOM hands AITER, whose FP8 encoding follows the device
    fp8 = fp8_attention.FP8_DTYPE
    assert dtypes["unified_kv_dtype"] == dtypes["q_dtype"] == dtypes["kv_dtype"] == fp8
    (record,) = [r for r in caplog.records if "FP8 KV attention" in r.getMessage()]
    assert ("BF16 query" in record.getMessage()) is (backend is None)
    assert dtypes["unified_kv_scale_dtype"] == torch.float8_e8m0fnu


def test_decode_tail_plan_follows_step_csr(monkeypatch):
    with atom_without_aiter() as load:
        cache_ops = load("atom.model_ops.attentions.deepseek_v41.cache")
        metadata = load("atom.model_ops.attentions.deepseek_v41.metadata")
        attention = load("atom.models.deepseek_v41.attention")

    indices = torch.zeros(1, dtype=torch.int32)
    step = metadata.BatchStep(
        (metadata.RequestSpan(0, 0, 0, 1, 0),),
        positions=indices,
        cu_seqlens_q=indices,
        slots=indices,
        batch_ids=indices,
        block_tables=indices,
    )
    cache = object.__new__(cache_ops.PagedAttentionCache)
    cache.geometry = SimpleNamespace()
    cache.indptr_buffers = {
        ratio: (indices.clone(), indices.clone(), 0) for ratio in (1, 2)
    }
    monkeypatch.setattr(
        cache_ops, "fill_step_indptrs", lambda step, geo, buffers: buffers
    )
    cache.packed = False
    cache.kv_fp8 = True
    pool = (
        torch.empty(1, 512, dtype=torch.uint8),
        torch.empty(1, 16, dtype=torch.uint8),
    )
    empty_pool = tuple(plane[:0] for plane in pool)
    cache.main_view = lambda owner: empty_pool if owner == 3 else pool
    cache.ring_view = Mock(return_value=pool)
    cache.write_window = Mock()
    cache.rope_positions = Mock(return_value=step.positions)

    def attention_indices(spec, step, **kwargs):
        pptr, eptr, _ = cache.indptrs(step)[spec.ratio]
        return indices, pptr, indices, eptr

    cache.attention_indices = attention_indices

    class Plan:
        @staticmethod
        def is_supported(query, pool, ring, prefix, extend):
            assert pool[0].dtype == ring[0].dtype == cache_ops.FP8_DTYPE
            assert pool[1].dtype == ring[1].dtype == torch.float8_e8m0fnu
            return pool[0].size(0) > 0

        def __init__(self, pptr, eptr):
            self.ptrs = (pptr, eptr)

    monkeypatch.setattr(cache_ops, "FusedAttentionTailPlan", Plan)
    fused = Mock()
    monkeypatch.setattr(attention, "fused_sparse_attn_v41_paged_2src", fused)

    def attend(layer, ratio, *, queries=None):
        spec = SimpleNamespace(layer_id=layer, kv_owner=layer, ratio=ratio)
        owner = SimpleNamespace(spec=spec, attn_sink=None, softmax_scale=1)
        attention.Attention._attend(
            owner,
            torch.empty(1, 1, 64, 512, dtype=torch.bfloat16),
            cache,
            step,
            queries,
            (False, None, pool, None),
            fused=True,
            out=torch.empty(1),
            out_scale=torch.empty(1, dtype=torch.uint8),
        )
        return fused.call_args.kwargs.get("tail_plan")

    first = attend(0, 1)
    assert isinstance(first, Plan)
    assert first.ptrs[0] is cache.indptr_buffers[1][0]
    assert first.ptrs[1] is cache.indptr_buffers[1][1]
    assert attend(1, 1) is first
    other = attend(2, 2)
    assert isinstance(other, Plan) and other is not first
    assert attend(3, 1) is None
    assert attend(1, 1) is first
    bounded = SimpleNamespace(
        positions=indices, indices=Mock(return_value=(indices,) * 4)
    )
    assert attend(0, 1, queries=bounded) is None
    step.begin_forward()
    rebuilt = attend(0, 1)
    assert isinstance(rebuilt, Plan) and rebuilt is not first
    step.is_prefill = True
    assert attend(0, 1) is None
