# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The 12-head MLA decode: where MLAAttention pads a query to, and that the
metadata builder plans the step's one work plan at the same width.

The modules are imported against the stand-in AITER (``mla_decode_layers``),
so Pre Checkin (no AITER) runs this file."""

import logging
from types import SimpleNamespace

import pytest
import torch
from mla_decode_layers import (
    FP8,
    MLAAttention,
    _layer,
    _set,
    aiter_mla,
    attention_mla,
)


class _Stop(Exception):
    pass


class _Runner(SimpleNamespace):
    @property
    def has_mla_indexer(self):
        # Read on the line after the decode width: nothing past it is needed.
        raise _Stop


def _builder_width(cfg, monkeypatch, num_heads=12):
    """Run AiterMLAMetadataBuilder.__init__ up to its decode width. The base
    builder's __init__ pins host buffers, which a CPU runner cannot."""

    def base_init(self, runner):
        self.model_runner = runner
        self.max_bs = runner.max_bs
        self.num_attention_heads = num_heads

    monkeypatch.setattr(aiter_mla.CommonAttentionBuilder, "__init__", base_init)
    builder = object.__new__(aiter_mla.AiterMLAMetadataBuilder)
    with pytest.raises(_Stop):
        builder.__init__(_Runner(config=cfg, max_bs=4, block_size=64))
    return builder.padded_num_attention_heads


@pytest.mark.parametrize(
    "num_heads, floor, expected",
    [(12, 12, 12), (13, 12, 16), (12, 16, 16), (24, 12, 32), (96, 12, 96)],
)
def test_kernel_width_takes_a_twelve_head_floor(num_heads, floor, expected):
    assert attention_mla.mla_kernel_num_heads(num_heads, floor) == expected


@pytest.mark.parametrize(
    "change, expected",
    [
        ("none", 12),
        ("aiter folds 12", 16),
        ("aiter has no kernel", 16),
        ("aiter cannot tell", 16),
        # ATOM measured fp8 only.
        ("bf16 kv", 16),
        # ATOM's decode is not persistent there.
        ("page size 64", 16),
        ("triton mla", 16),
        ("dp2", 12),
        ("dp2, no dpa persistent", 16),
        ("indexer", 16),
        # ATOM measured 12 heads faster at qlen 8 only.
        ("qlen 1", 16),
        ("qlen 4", 16),
        ("qlen 5", 16),
        ("qlen 6", 16),
        ("qlen 7", 16),
        ("qlen 9", 16),
        ("vllm", 16),
    ],
)
def test_layer_and_builder_pad_alike(
    native, aiter_shape, monkeypatch, change, expected
):
    _set(monkeypatch, native, change, aiter_shape)
    layer = _layer(native)

    assert layer.padded_num_heads == _builder_width(native, monkeypatch) == expected


def test_model_with_an_indexer_keeps_sixteen_on_every_layer(native, monkeypatch):
    """Its dense and sparse layers share the one work_* plan, at 16."""
    _set(monkeypatch, native, "indexer")
    dense = _layer(native)
    sparse = _layer(native, sparse=True)

    assert dense.padded_num_heads == sparse.padded_num_heads == 16
    assert _builder_width(native, monkeypatch) == 16


def test_kv_shuffled_keeps_sixteen(native, monkeypatch):
    assert attention_mla.mla_dense_min_query_heads(native, 12, 1) == 12
    monkeypatch.setenv("ATOM_MLA_KV_SHUFFLED", "1")
    assert attention_mla.mla_dense_min_query_heads(native, 12, 1) == 16


@pytest.mark.parametrize(
    "change", ["none", "page size 64", "dp2", "dp2, no dpa persistent"]
)
def test_floor_is_twelve_where_the_layer_decodes_persistent(
    native, aiter_shape, monkeypatch, change
):
    """The floor asks the layer's own persistence predicate."""
    _set(monkeypatch, native, change, aiter_shape)
    layer = _layer(native)

    assert (layer.min_query_heads == 12) is layer.decode_is_persistent()


def test_floor_and_layer_share_one_persistence_predicate(native, monkeypatch):
    asked = []

    def not_persistent(**kwargs):
        asked.append(kwargs)
        return False

    monkeypatch.setattr(attention_mla, "mla_decode_is_persistent", not_persistent)
    layer = _layer(native)

    assert layer.min_query_heads == 16
    assert not layer.decode_is_persistent()
    assert [kwargs["dcp_world_size"] for kwargs in asked] == [1, 1]


def test_dcp_keeps_sixteen(native):
    assert attention_mla.mla_dense_min_query_heads(native, 12, 1) == 12
    assert attention_mla.mla_dense_min_query_heads(native, 12, 2) == 16


def test_fewer_heads_keep_sixteen(native, monkeypatch):
    layer = _layer(native, num_heads=8)

    assert layer.padded_num_heads == 16
    assert _builder_width(native, monkeypatch, num_heads=8) == 16


def test_layer_checks_its_template_geometry_on_first_use(native, monkeypatch):
    layer = _layer(native)
    assert layer._template_geometry_checked is False
    monkeypatch.setattr(attention_mla, "patch_work_kv_ranges", lambda *a: None)
    q, kv = torch.empty(4, 16, 8), torch.empty(8, 1, 1, 8)
    md = SimpleNamespace(
        sparse_dcp_decode_plan=(4, 16, q.dtype, kv.dtype, None, None),
        **{name: torch.empty(1) for name in attention_mla.PERSISTENT_WORK_BUFFERS},
    )
    layer._sparse_dcp_decode_work_buffers(md, q, kv, None, None, None, "")
    assert layer._template_geometry_checked is True


def test_explicit_floor_wins(native):
    """A DSpark draft passes its own floor and plans its own work."""
    assert _layer(native, min_query_heads=32).padded_num_heads == 32


def test_each_decode_width_logs_once(native, monkeypatch, caplog):
    """Logged unpadded too (12 -> 12), once per width."""
    monkeypatch.setattr(MLAAttention, "_decode_widths_logged", set())
    with caplog.at_level(logging.INFO, logger="atom"):
        _layer(native)
        _layer(native)
        _layer(native, num_heads=8)

    assert [
        r.getMessage()
        for r in caplog.records
        if r.getMessage().startswith("MLA decode query heads")
    ] == [
        "MLA decode query heads: 12 -> 12 (floor 12)",
        "MLA decode query heads: 8 -> 16 (floor 16)",
    ]


def test_asks_aiter_about_the_decode_atom_runs(native, aiter_shape):
    """The shape ATOM describes is the one _forward_decode hands mla_decode_fwd
    on the persistent page_size=1 path, on the current device's arch."""
    assert attention_mla.mla_dense_min_query_heads(native, 12, 1) == 12

    assert aiter_shape.calls == [
        (
            (12, 8, FP8, FP8),
            {
                "num_heads_k": 1,
                "v_head_dim": 512,
                "return_lse": False,
                "causal": True,
                "persistent": True,
                "cp_world_size": 1,
                "page_size": 1,
                "fast_mode": True,
            },
        )
    ]


def test_aiter_is_not_asked_outside_the_measured_choice(native, aiter_shape):
    native.kv_cache_dtype = "bf16"
    assert attention_mla.mla_dense_min_query_heads(native, 12, 1) == 16
    assert attention_mla.mla_dense_min_query_heads(native, 16, 1) == 16

    assert aiter_shape.calls == []
