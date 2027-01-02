# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from types import SimpleNamespace

import pytest
from transformers import PretrainedConfig

from atom.models.minimax_m3.config import validate_runtime_config
from atom.plugin.host_framework import HOST_FRAMEWORK_CONNECTOR

_HF = SimpleNamespace(architectures=["DSparkMiniMaxDraftModel"], sliding_window=4096)
DRAFT = SimpleNamespace(draft_model_hf_config=_HF, num_speculative_tokens=7)


def check(*, window_state=False, **kw):
    fields = {
        "kv_cache_dtype": "fp8",
        "index_cache_dtype": "fp8",
        "kv_transfer_config": {"kv_connector": "moriio"},
        "speculative_config": None,
        "dspark": SimpleNamespace(draft_window_state=window_state),
        "kv_cache_block_size": 128,
        "hf_config": PretrainedConfig(num_hidden_layers=4),
    }
    validate_runtime_config(SimpleNamespace(**{**fields, **kw}))


def test_the_fp8_layout_over_moriio_is_admitted():
    check()
    fabric = {"kv_connector": "moriio", "moriio_backend": "fabric"}
    check(speculative_config=DRAFT, window_state=True, kv_transfer_config=fabric)
    with pytest.raises(ValueError, match="speculative draft"):
        check(speculative_config=DRAFT, kv_transfer_config=fabric)


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"kv_cache_dtype": "bf16"}, "nvfp4 on gfx950, got --kv-cache-dtype bf16"),
        ({"index_cache_dtype": "bf16"}, "and --index-cache-dtype bf16"),
        ({"index_cache_dtype": "fp4"}, "and --index-cache-dtype fp4"),
        ({"index_cache_dtype": "nvfp4"}, "and --index-cache-dtype nvfp4"),
        ({"speculative_config": DRAFT}, "speculative draft"),
    ],
)
def test_other_layouts_over_moriio_are_refused(kw, match):
    with pytest.raises(ValueError, match=match):
        check(**kw)


def test_the_fabric_refusal_offers_fp8_alone():
    fabric = {"kv_connector": "moriio", "moriio_backend": "fabric"}
    with pytest.raises(ValueError, match="--index-cache-dtype both fp8, got"):
        check(kv_transfer_config=fabric, kv_cache_dtype="bf16")


@pytest.mark.parametrize(
    "kw",
    [
        {"kv_transfer_config": None},
        {"kv_transfer_config": {}},
        {"kv_transfer_config": {"kv_connector": "mooncake"}},
        {"kv_transfer_config": {"kv_connector": HOST_FRAMEWORK_CONNECTOR}},
    ],
)
def test_the_layout_is_only_held_to_moriio(kw):
    check(**kw, kv_cache_dtype="bf16", index_cache_dtype="bf16")
    check(**kw, speculative_config=SimpleNamespace(draft_kv_dtype="bf16"))


def test_moriio_inside_multi_still_enforces_the_layout():
    multi = {
        "kv_connector": "multi",
        "connectors": [
            {"kv_connector": "moriio"},
            {"kv_connector": "lmcache_offload"},
        ],
    }
    check(kv_transfer_config=multi)
    with pytest.raises(ValueError, match="got --kv-cache-dtype bf16 and"):
        check(kv_transfer_config=multi, kv_cache_dtype="bf16")
    with pytest.raises(ValueError, match="speculative draft"):
        check(
            kv_transfer_config=multi,
            speculative_config=DRAFT,
        )
