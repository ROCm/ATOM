# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Storage aliasing, request-sized rings, and memory accounting for AITER QSA."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from atom.plugin.sglang import qsa_indexer_pool as pools
from atom.plugin.sglang import qwen4_exp_bridge as bridge


class Rotary(torch.nn.Module):
    is_neox_style = True
    rotary_dim = 64
    mrope_section = (11, 11, 10)
    mrope_interleaved = True

    def __init__(self):
        super().__init__()
        self.register_buffer(
            "cos_cache", torch.ones((128, 1, 1, 32), dtype=torch.bfloat16)
        )
        self.register_buffer("sin_cache", torch.zeros_like(self.cos_cache))


class Layer(torch.nn.Module):
    is_qsa_attention = True

    def __init__(self, layer_id):
        super().__init__()
        self.layer_num = layer_id
        self.dummy = torch.nn.Parameter(torch.empty(0))
        self.indexer = SimpleNamespace(
            index_n_heads=4,
            index_kv_heads=1,
            index_head_dim=128,
            compress_ratio=4,
            token_topk=2048,
            rotary_emb=Rotary(),
        )

    def bind_caches(self, k, v, raw, compressed, rope):
        self.k_cache, self.v_cache = k, v
        self.raw_key_cache = raw
        self.compressed_key_cache = compressed


class Pool:
    def __init__(self, layer_ids, pages=3, requests=5):
        self.ids = layer_ids
        self.full_attention_layer_id_mapping = {
            layer: i for i, layer in enumerate(layer_ids)
        }
        self.size = (pages - 1) * 64
        self.qsa_num_request_slots = requests
        self.qsa_compress_ratio = 4
        self.full_kv_pool = SimpleNamespace(
            memory_saver_adapter=SimpleNamespace(region=lambda _: nullcontext()),
            enable_custom_mem_pool=False,
        )
        self.qsa_key_state_buffer_pool = [
            torch.zeros((requests * 4, 1, 128), dtype=torch.bfloat16) for _ in layer_ids
        ]
        self.qsa_rope_position_buffer = torch.zeros(
            (requests * 4, 3), dtype=torch.int64
        )
        self.compressed = [
            torch.zeros((pages * 16, 1, 128), dtype=torch.bfloat16) for _ in layer_ids
        ]
        self.kv = [
            (
                torch.empty((pages * 64, 1, 256), dtype=torch.bfloat16),
                torch.empty((pages * 64, 1, 256), dtype=torch.bfloat16),
            )
            for _ in layer_ids
        ]

    def get_kv_buffer(self, layer):
        return self.kv[self.full_attention_layer_id_mapping[layer]]

    def get_qsa_key_state_buffer(self, layer):
        return self.qsa_key_state_buffer_pool[
            self.full_attention_layer_id_mapping[layer]
        ]

    def get_qsa_compressed_k_buffer(self, layer):
        return self.compressed[self.full_attention_layer_id_mapping[layer]]

    def get_kv_size_bytes(self):
        return sum(x.nbytes for x in self.index_tensors()), 0

    def index_tensors(self):
        return [
            *self.qsa_key_state_buffer_pool,
            self.qsa_rope_position_buffer,
            *self.compressed,
        ]


@pytest.mark.parametrize("draft", (False, True))
def test_enabled_binding_reuses_host_storage_without_full_pool_allocation(
    monkeypatch, draft
):
    monkeypatch.setenv("ATOM_QSA_AITER_INDEXER", "1")
    logical_ids = [48] if draft else [0, 4, 8]
    pool_ids = [0] if draft else logical_ids
    pool = Pool(pool_ids)
    original_compressed = [t.data_ptr() for t in pool.compressed]
    pools.resize_pending_ring(pool)
    model = torch.nn.ModuleList(Layer(i) for i in logical_ids)
    config = SimpleNamespace(
        hf_config=SimpleNamespace(
            model_type="qwen4_exp_mtp" if draft else "qwen4_exp",
            indexer_head_dim=128,
        )
    )
    monkeypatch.setattr(bridge, "_token_to_kv_pool", lambda _: pool)
    monkeypatch.setattr(bridge, "_block_size", lambda *args: 64)
    monkeypatch.setattr(bridge, "_compress_ratio", lambda *args: 4)
    monkeypatch.setattr(bridge, "_hf_text_config", lambda cfg: cfg.hf_config)
    original_zeros = torch.zeros

    def zeros(shape, *args, **kwargs):
        if isinstance(shape, tuple) and len(shape) == 5:
            raise AssertionError(
                "The enabled path allocated a full-history indexer cache"
            )
        return original_zeros(shape, *args, **kwargs)

    monkeypatch.setattr(torch, "zeros", zeros)
    bridge.bind_qsa_caches(model, SimpleNamespace(), config)
    bridge.bind_qsa_caches(model, SimpleNamespace(), config)
    assert not hasattr(model, "_atom_qwen4_exp_qsa_raw")
    assert not hasattr(model, "_atom_qwen4_exp_qsa_compressed")
    for i, layer in enumerate(model):
        assert layer.raw_key_cache is None
        assert layer.compressed_key_cache.data_ptr() == original_compressed[i]
        assert layer.aiter_indexer_state.compressed.data_ptr() == original_compressed[i]
        assert layer.aiter_indexer_state.key.shape == (5 * 8, 1, 128)
        assert (
            layer.aiter_indexer_state.rope.data_ptr()
            == pool.qsa_rope_position_buffer.data_ptr()
        )
        assert layer.k_cache.data_ptr() == pool.kv[i][0].data_ptr()


def test_disabled_binding_keeps_native_cache_layout(monkeypatch):
    monkeypatch.setenv("ATOM_QSA_AITER_INDEXER", "0")
    pool = Pool([0])
    model = torch.nn.ModuleList([Layer(0)])
    monkeypatch.setattr(bridge, "_token_to_kv_pool", lambda _: pool)
    monkeypatch.setattr(bridge, "_block_size", lambda *args: 64)
    monkeypatch.setattr(bridge, "_compress_ratio", lambda *args: 4)
    monkeypatch.setattr(
        bridge, "_hf_text_config", lambda _: SimpleNamespace(indexer_head_dim=128)
    )
    bridge.bind_qsa_caches(model, SimpleNamespace(), SimpleNamespace())
    assert model[0].raw_key_cache.shape == (3, 64, 1, 128)
    assert model[0].compressed_key_cache.data_ptr() != pool.compressed[0].data_ptr()
    assert model[0].compressed_key_cache.shape == (3, 16, 1, 128)


@pytest.mark.parametrize("pages", (2, 9))
def test_pending_cost_matches_actual_target_and_draft_storage(pages):
    target, draft = Pool(list(range(12)), pages=pages), Pool([0], pages=pages)
    for pool in (target, draft):
        pools.resize_pending_ring(pool)
        pointers = [t.data_ptr() for t in pool.index_tensors()]
        pools.resize_pending_ring(pool)
        assert pointers == [t.data_ptr() for t in pool.index_tensors()]
    actual_pending = sum(
        t.nbytes
        for pool in (target, draft)
        for t in [*pool.qsa_key_state_buffer_pool, pool.qsa_rope_position_buffer]
    )
    assert actual_pending == pools.pending_bytes(5, 12, 1)
    actual_compressed = sum(
        t.nbytes for pool in (target, draft) for t in pool.compressed
    )
    assert actual_compressed == pages * 64 * 13 * 128 * 2 // 4


def test_fixed_budget_includes_draft_once_and_never_scales_with_tp(monkeypatch):
    import sglang.srt.layers.attention.qsa.config as qsa_config
    import sglang.srt.model_executor.pool_configurator as pc
    import sglang.srt.runtime_context as runtime

    monkeypatch.setattr(
        qsa_config,
        "parse_qsa_profile",
        lambda _: SimpleNamespace(
            kv_heads=1,
            head_dim=128,
            compress_ratio=4,
            budget=2048,
        ),
    )
    monkeypatch.setattr(
        runtime, "get_model", lambda: SimpleNamespace(qsa_indexer_dtype="bfloat16")
    )
    monkeypatch.setattr(
        runtime,
        "get_spec",
        lambda: SimpleNamespace(
            speculative_num_draft_tokens=4,
            speculative_eagle_topk=1,
        ),
    )
    monkeypatch.setattr(runtime, "get_schedule", lambda: SimpleNamespace(page_size=64))
    monkeypatch.setattr(
        runtime,
        "get_disagg",
        lambda: SimpleNamespace(
            disaggregation_mode="null",
            enable_pd_role_switch=False,
        ),
    )
    monkeypatch.setattr(
        pc,
        "DefaultPoolConfigurator",
        lambda kvc: SimpleNamespace(
            calculate_pool_sizes=lambda available, page: SimpleNamespace(
                max_total_num_tokens=10000
            ),
        ),
    )
    kvc = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=None),
        is_draft_worker=False,
        layer_info=SimpleNamespace(start_layer=0, end_layer=48),
        mambaish_config=SimpleNamespace(full_attention_layer_ids=list(range(0, 48, 4))),
        spec_algorithm=SimpleNamespace(
            is_eagle=lambda: True, is_standalone=lambda: False
        ),
        spec_aux_config=SimpleNamespace(eagle_draft_num_layers=1),
        resolve_max_num_reqs=lambda capacity: 4,
    )
    target, draft = Pool(list(range(12)), pages=1), Pool([0], pages=1)
    for pool in (target, draft):
        pools.resize_pending_ring(pool)
    expected = sum(t.nbytes for pool in (target, draft) for t in pool.index_tensors())
    for tp in (2, 4):
        kvc.attn_tp_size = tp
        assert pools._reserve_bytes(kvc, 1 << 30) == expected
        assert pools._reserve_bytes(kvc, 64 << 30) == expected


def test_prefill_padding_lengths_preserve_strict_helper():
    batch = SimpleNamespace(extend_seq_lens_cpu=(3, 6), seq_lens_cpu=(3, 10))
    assert bridge._packed_prefill_lengths(batch, 2, 16) is None
    assert bridge._packed_prefill_lengths(batch, 2, 16, allow_padding=True) == (
        (3, 6),
        (3, 10),
    )


def test_flydsl_prefill_layout_accepts_tail_padding():
    batch = SimpleNamespace(extend_seq_lens_cpu=(3, 6), seq_lens_cpu=(3, 6))
    lengths, slots = bridge._flydsl_prefill_layout(batch, 2, 16, None, 64)
    assert lengths == ((3, 6), (3, 6)) and slots is None


def test_flydsl_missing_host_lengths_reports_reason(monkeypatch):
    from atom.model_ops.qwen4_exp import qsa_attention

    reasons = []
    monkeypatch.setattr(qsa_attention, "log_flydsl_fallback", reasons.append)
    assert bridge._flydsl_prefill_layout(SimpleNamespace(), 2, 16, None, 64) == (
        None,
        None,
    )
    assert len(reasons) == 1 and "2 requests / 16 query rows" in reasons[0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
def test_real_host_pool_initializes_eight_slots_and_transfer_chunks_once(monkeypatch):
    from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
    from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool

    # Record each attribute with monkeypatch so installing the production hooks
    # here cannot leak modified classes into other plugin tests.
    for owner, name in (
        (QSATokenToKVPool, "__init__"),
        (QSATokenToKVPool, "get_qsa_pending_state_buf_infos"),
        (KVCacheConfigurator, "_profile_available_bytes"),
    ):
        monkeypatch.setattr(owner, name, getattr(owner, name))
    monkeypatch.setattr(
        QSATokenToKVPool, "_atom_complete_indexer_installed", False, raising=False
    )
    monkeypatch.setattr(pools, "_enabled", lambda: True)
    pools.install()
    constructor = QSATokenToKVPool.__init__
    pools.install()
    assert QSATokenToKVPool.__init__ is constructor
    pool = QSATokenToKVPool(
        size=128,
        dtype=torch.bfloat16,
        page_size=64,
        head_num=1,
        head_dim=256,
        full_attention_layer_ids=[0, 4],
        device="cuda",
        mamba_pool=None,
        qsa_index_kv_heads=1,
        qsa_index_head_dim=128,
        qsa_compress_ratio=4,
        qsa_token_topk=2048,
        num_request_slots=5,
    )
    assert pool.get_qsa_key_state_buffer(4).shape == (40, 1, 128)
    assert pool.qsa_rope_position_buffer.shape == (40, 3)
    assert pool.get_qsa_compressed_k_buffer(4).shape == (48, 1, 128)
    pointers, sizes, chunks = pool.get_qsa_pending_state_buf_infos()
    assert len(pointers) == len(sizes) == 3
    assert chunks == [8 * 128 * 2, 8 * 128 * 2, 8 * 3 * 8]
    assert sum(sizes) == pools.pending_bytes(5, 2)
