# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU routing contracts for the layer-major SGLang ReplaySSM ring."""

import sys
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs


class Pool:
    def __init__(self):
        # Model layer IDs and pool indices intentionally have different orders.
        self.mamba_map = {17: 2, 3: 0, 8: 1}
        self.reads = []
        self.mamba_pool = SimpleNamespace(
            mamba_cache=SimpleNamespace(temporal=torch.zeros(3, 5, 2, 3, 4))
        )

    def mamba2_layer_index(self, layer):
        self.reads.append(layer)
        return self.mamba_map[layer]


@pytest.fixture
def plugin():
    with atom_under_stubs() as load:
        yield load("atom.plugin.sglang.attention_backend.gdn_replayssm")


@pytest.fixture
def routing(monkeypatch, plugin):
    calls = []
    monkeypatch.setattr(
        plugin, "flush_threshold_ok", lambda cap, window: cap >= 2 * window
    )
    monkeypatch.setattr(plugin, "replayssm_flush_wait", lambda: "wait")
    monkeypatch.setattr(
        plugin, "replayssm_materialize", lambda *args: calls.append(args)
    )
    monkeypatch.setattr(plugin, "install_sglang_replayssm_commit", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setenv("ATOM_REPLAYSSM_CACHE_LEN", "8")
    plugin.reset_replay_runtime_for_tests()
    yield calls
    plugin.reset_replay_runtime_for_tests()


def prepare(plugin, pool, layer=17):
    return plugin.prepare_layer(
        layer,
        pool,
        num_v_heads=2,
        head_k_dim=3,
        head_v_dim=4,
        max_query_len=4,
        activation=torch.empty(1, dtype=torch.bfloat16),
    )


def test_layer_views_follow_pool_index_and_stay_stable(routing, monkeypatch, plugin):
    pool = Pool()
    first, second = prepare(plugin, pool, 17), prepare(plugin, pool, 3)
    runtime = plugin.replay_runtime()
    assert runtime.layer_major_bufs[0].shape == (3, 5, 2, 8, 3)
    assert runtime.layer_major_bufs[1].shape == (3, 5, 2, 8, 4)
    assert first[0].data_ptr() == runtime.layer_major_bufs[0][2].data_ptr()
    assert second[0].data_ptr() == runtime.layer_major_bufs[0][0].data_ptr()
    first[3][0, 0] = 1
    assert second[3][0, 0] == 0
    assert first[4] is second[4] is runtime.write_pos
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with monkeypatch.context() as capture:
        capture.setattr(
            torch, "zeros", lambda *a, **kw: pytest.fail("capture allocated")
        )
        again = prepare(plugin, pool, 17)
    assert all(a is b for a, b in zip(first[:5], again[:5]))
    assert not pool.reads  # The caller already waited on its layer cache.


@pytest.mark.parametrize("capturing", [False, True])
def test_materialize_rows_offsets_padding_and_readiness(
    routing, monkeypatch, capturing, plugin
):
    pool = Pool()
    for layer in pool.mamba_map:
        prepare(plugin, pool, layer)
    runtime = plugin.replay_runtime()
    runtime.write_pos.copy_(torch.tensor([0, 1, 2, 3, 4]))
    pool.reads.clear()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    # Strided metadata and negative pad IDs must survive the layer offsets.
    src = torch.tensor([2, 99, -1, 99, 0, 99], dtype=torch.int32)[::2]
    dst = torch.tensor([4, 99, 1, 99, -1, 99], dtype=torch.int64)[::2]
    steps = torch.tensor([1, 99, 2, 99, -1, 99], dtype=torch.int32)[::2]
    plugin._materialize_track_states(
        SimpleNamespace(req_to_token_pool=pool), src, dst, steps
    )
    assert len(routing) == 1
    assert pool.reads == [17, 3, 8]
    ckpt, bk, bu, bg, cursor, got_src, got_dst, got_steps, window = routing[0]
    assert ckpt.shape == (15, 2, 3, 4)
    assert bk.shape == (15, 2, 8, 3)
    assert bu.shape == (15, 2, 8, 4)
    assert bg.shape == (15, 2, 8)
    for flat, full in zip(
        (ckpt, bk, bu, bg),
        (pool.mamba_pool.mamba_cache.temporal, *runtime.layer_major_bufs[:3]),
    ):
        assert flat.data_ptr() == full.data_ptr()
    assert cursor.tolist() == [0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4]
    assert got_src.tolist() == [2, -1, 0, 7, -1, 5, 12, -1, 10]
    assert got_dst.tolist() == [4, 1, -1, 9, 6, -1, 14, 11, -1]
    assert got_steps.tolist() == [1, 2, -1, 1, 2, -1, 1, 2, -1]
    assert window == 4
    assert all(t.is_contiguous() for t in (cursor, got_src, got_dst, got_steps))
    # A live state replacement must be read from the pool at the next commit.
    replacement = torch.ones_like(pool.mamba_pool.mamba_cache.temporal)
    pool.mamba_pool.mamba_cache.temporal = replacement
    plugin._materialize_track_states(
        SimpleNamespace(req_to_token_pool=pool), src, dst, steps
    )
    assert routing[1][0].data_ptr() == replacement.data_ptr()


def test_empty_or_unallocated_ring_does_not_launch(routing, plugin):
    pool = Pool()
    linear = SimpleNamespace(req_to_token_pool=pool)
    ids = torch.tensor([0], dtype=torch.int32)
    plugin._materialize_track_states(linear, ids, ids, ids)
    prepare(plugin, pool)
    pool.reads.clear()
    plugin._materialize_track_states(linear, ids[:0], ids[:0], ids[:0])
    assert not routing
    assert not pool.reads


def test_changed_layout_is_rejected_after_allocation(routing, plugin):
    pool = Pool()
    prepare(plugin, pool)
    pool.mamba_pool.mamba_cache.temporal = torch.zeros(3, 6, 2, 3, 4)
    with pytest.raises(RuntimeError, match="layout changed"):
        prepare(plugin, pool)


def test_same_layout_replacement_preserves_records_and_views(routing, plugin):
    pool = Pool()
    first = prepare(plugin, pool)
    first[0].fill_(2)
    first[4].fill_(3)
    replacement = torch.ones_like(pool.mamba_pool.mamba_cache.temporal)
    pool.mamba_pool.mamba_cache.temporal = replacement
    again = prepare(plugin, pool)
    assert all(a is b for a, b in zip(first[:5], again[:5]))
    assert torch.all(again[0] == 2) and torch.all(again[4] == 3)
    assert plugin.replay_runtime().checked_temporal is replacement
    plugin.reset_replay_runtime_for_tests()
    assert plugin.replay_runtime().checked_temporal is None
    assert plugin.replay_runtime().checked_layout is None


def test_invalid_replacement_is_not_cached(routing, plugin):
    pool = Pool()
    prepare(plugin, pool)
    original = pool.mamba_pool.mamba_cache.temporal
    pool.mamba_pool.mamba_cache.temporal = torch.zeros(3, 6, 2, 3, 4)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="layout changed"):
            prepare(plugin, pool)
        assert plugin.replay_runtime().checked_temporal is original


@pytest.mark.parametrize(
    "change", ["window", "cache", "heads", "key", "value", "dtype"]
)
def test_cached_pool_still_rejects_changed_call_contract(
    routing, monkeypatch, plugin, change
):
    pool = Pool()
    prepare(plugin, pool)
    kwargs = {"num_v_heads": 2, "head_k_dim": 3, "head_v_dim": 4, "max_query_len": 4}
    dtype = torch.bfloat16
    if change == "window":
        kwargs["max_query_len"] = 5
    elif change == "cache":
        monkeypatch.setenv("ATOM_REPLAYSSM_CACHE_LEN", "16")
    elif change == "dtype":
        dtype = torch.float32
    else:
        kwargs[
            {"heads": "num_v_heads", "key": "head_k_dim", "value": "head_v_dim"}[change]
        ] += 1
    with pytest.raises(RuntimeError, match="layout"):
        plugin.prepare_layer(17, pool, activation=torch.empty(1, dtype=dtype), **kwargs)


def test_replacement_checkpoint_dtype_is_revalidated(routing, plugin):
    # The verify route is resolved once for the checkpoint dtype (an fp32
    # checkpoint can pick the matrix kernel); a same-shape BF16 replacement
    # must not keep that route.
    pool = Pool()
    prepare(plugin, pool)
    original = pool.mamba_pool.mamba_cache.temporal
    assert plugin.replay_runtime().ckpt_dtype == torch.float32
    pool.mamba_pool.mamba_cache.temporal = original.to(torch.bfloat16)
    with pytest.raises(RuntimeError, match="layout changed"):
        prepare(plugin, pool)
    assert plugin.replay_runtime().checked_temporal is original
    plugin.reset_replay_runtime_for_tests()
    assert plugin.replay_runtime().ckpt_dtype is None


@pytest.mark.parametrize(
    ("requested", "gfx", "heads", "ckpt_dtype", "cache_len", "expected"),
    [
        # No SGLang serving run on "mm" yet: "auto" does not take it.
        ("auto", "gfx950", 48, torch.float32, 16, "auto"),
        ("mm", "gfx950", 48, torch.float32, 16, "mm"),
        ("mm", "gfx950", 48, torch.bfloat16, 16, "mm"),
        ("serial", "gfx950", 48, torch.float32, 16, "serial"),
        ("auto", "gfx942", 8, torch.float32, 32, "factorized"),
        ("auto", "gfx942", 8, torch.float32, 16, "auto"),
        ("factorized", "gfx942", 8, torch.float32, 16, "factorized"),
        ("serial", "gfx942", 8, torch.float32, 32, "serial"),
        # An explicit "mm" off the measured shape fails at allocation.
        ("mm", "gfx942", 48, torch.float32, 16, ValueError),
        ("mm", "gfx950", 24, torch.float32, 16, ValueError),
        ("mm", "gfx950", 48, torch.float16, 16, ValueError),
        ("mm", "gfx950", 48, torch.float32, 32, ValueError),
    ],
)
def test_ring_allocation_resolves_the_route(
    routing, monkeypatch, plugin, requested, gfx, heads, ckpt_dtype, cache_len, expected
):
    # The ring resolves ATOM_REPLAYSSM_ROUTE once, from the real resolver,
    # the ring's head geometry and length and the checkpoint / activation dtypes.
    monkeypatch.setenv("ATOM_REPLAYSSM_ROUTE", requested)
    monkeypatch.setenv("ATOM_REPLAYSSM_CACHE_LEN", str(cache_len))
    replay = sys.modules[plugin.resolve_replayssm_route.__module__]
    monkeypatch.setattr(replay, "get_gfx_runtime", lambda: gfx)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(multi_processor_count=80),
    )
    pool = Pool()
    pool.mamba_pool.mamba_cache.temporal = torch.zeros(
        1, 2, heads, 128, 128, dtype=ckpt_dtype
    )
    pool.mamba_map = {17: 0}

    def prepare_ring():
        plugin.prepare_layer(
            17,
            pool,
            num_v_heads=heads,
            head_k_dim=128,
            head_v_dim=128,
            max_query_len=4,
            activation=torch.empty(1, dtype=torch.bfloat16),
        )

    if expected is ValueError:
        with pytest.raises(ValueError, match="route='mm' needs"):
            prepare_ring()
        assert plugin.replay_runtime().write_pos is None  # no ring left behind
    else:
        prepare_ring()
        assert plugin.replay_runtime().route == expected


@pytest.mark.parametrize(
    "physical_cu, override, expected",
    [(304, "80", "auto"), (80, "304", "factorized")],
)
def test_ring_route_uses_physical_cus_not_tuning_override(
    routing, monkeypatch, plugin, physical_cu, override, expected
):
    monkeypatch.setenv("ATOM_REPLAYSSM_ROUTE", "auto")
    monkeypatch.setenv("ATOM_REPLAYSSM_CACHE_LEN", "32")
    monkeypatch.setenv("CU_NUM", override)
    replay = sys.modules[plugin.resolve_replayssm_route.__module__]
    monkeypatch.setattr(replay, "get_gfx_runtime", lambda: "gfx942")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)

    def properties(device):
        assert device == 3
        return SimpleNamespace(multi_processor_count=physical_cu)

    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    pool = Pool()
    pool.mamba_pool.mamba_cache.temporal = torch.zeros(1, 2, 8, 128, 128)
    pool.mamba_map = {17: 0}
    plugin.prepare_layer(
        17,
        pool,
        num_v_heads=8,
        head_k_dim=128,
        head_v_dim=128,
        max_query_len=4,
        activation=torch.empty(1, dtype=torch.bfloat16),
    )
    assert plugin.replay_runtime().route == expected


def test_replacement_device_is_revalidated(routing, plugin):
    pool = Pool()
    prepare(plugin, pool)
    original = pool.mamba_pool.mamba_cache.temporal
    pool.mamba_pool.mamba_cache.temporal = torch.empty(3, 5, 2, 3, 4, device="meta")
    with pytest.raises(RuntimeError, match="layout changed"):
        prepare(plugin, pool)
    assert plugin.replay_runtime().checked_temporal is original
