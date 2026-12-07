# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU: Muse Spark's paged-attention class writes a sliding layer's KV through the
SWA window pool's slot mapping when the layer is bound to the pool.

The fused RoPE + cache-write kernel is replaced by a recorder, so what is checked
is which slot mapping the layer hands it; the kernel itself skips the `-1` slots
of padding and of a metadata built without window tables.
"""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

with atom_without_aiter() as load:
    muse_attention = load("atom.models.muse_spark_attention")
Impl = muse_attention.MuseSparkPagedAttention


def _layer(monkeypatch, *, swa_pool):
    calls = []

    def fused(qkv, *args, **kwargs):
        calls.append(args[7])  # the slot mapping
        return qkv, qkv, qkv

    monkeypatch.setattr(muse_attention, "fused_qkv_split_qk_norm_rope_cache", fused)
    impl = object.__new__(Impl)
    torch.nn.Module.__init__(impl)
    impl.layer_num = 0
    impl.num_heads, impl.num_kv_heads, impl.head_dim = 64, 16, 64
    impl.muse_q_scale = impl.muse_norm_eps = 1.0
    impl.zero_gain = torch.zeros(64)
    impl.rotary_emb = SimpleNamespace(
        muse_cos_fp32=torch.zeros(1), muse_sin_fp32=torch.zeros(1)
    )
    impl.swa_pool = swa_pool
    # #4186: the fused path may reuse V; the default writes and returns it.
    impl.muse_reuse_v, impl.muse_max_model_len = False, 1
    cache = SimpleNamespace(
        k_cache=torch.zeros(4, 16, 8, 16, 8),
        v_cache=torch.zeros(4, 16, 8, 16, 8),
        k_scale=None,
        v_scale=None,
    )
    return impl, calls, cache


def _forward_context(cache, metadata):
    return SimpleNamespace(kv_cache_data={"layer_0": cache}, attn_metadata=metadata)


def _metadata(window_slots):
    return SimpleNamespace(
        slot_mapping=torch.tensor([5, 6, 7]),
        slot_mapping_swa=window_slots,
    )


@pytest.mark.parametrize("swa_pool", [False, True])
def test_the_cache_write_takes_the_slots_of_the_pool_it_is_bound_to(
    monkeypatch, swa_pool
):
    impl, calls, cache = _layer(monkeypatch, swa_pool=swa_pool)
    window = torch.tensor([1, 2, -1])
    meta = _metadata(window)
    impl.rope_cache(
        torch.zeros(3, 1),
        None,
        None,
        torch.zeros(3, 1),
        None,
        _forward_context(cache, meta),
    )
    assert calls[0] is (window if swa_pool else meta.slot_mapping)


def test_a_bound_layer_without_window_tables_writes_nowhere(monkeypatch):
    impl, calls, cache = _layer(monkeypatch, swa_pool=True)
    meta = _metadata(None)
    impl.rope_cache(
        torch.zeros(3, 1),
        None,
        None,
        torch.zeros(3, 1),
        None,
        _forward_context(cache, meta),
    )
    assert calls[0].tolist() == [-1, -1, -1]
