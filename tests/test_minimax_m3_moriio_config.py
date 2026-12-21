# SPDX-License-Identifier: MIT
"""MiniMax-M3 over MoRIIO: the layout its fp8 scale planes and indexer keys were run
on, and nothing else. The connector routes any all-MHA pool's extra PAGE regions as
regions; this file is where the model admits its own layout."""

from types import SimpleNamespace

import pytest
from transformers import PretrainedConfig

from atom.models.minimax_m3.config import validate_runtime_config


def check(**kw):
    """`validate_runtime_config` on an M3 config over MoRIIO, a field changed."""
    fields = {
        "kv_cache_dtype": "fp8",
        "index_cache_dtype": "fp8",
        "kv_transfer_config": {"kv_connector": "moriio"},
        "speculative_config": None,
        "hf_config": PretrainedConfig(num_hidden_layers=4),
    }
    validate_runtime_config(SimpleNamespace(**{**fields, **kw}))


def test_the_fp8_layout_over_moriio_is_admitted():
    check()


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"kv_cache_dtype": "bf16"}, "got --kv-cache-dtype bf16 and"),
        ({"index_cache_dtype": "bf16"}, "and --index-cache-dtype bf16"),
        ({"index_cache_dtype": "fp4"}, "and --index-cache-dtype fp4"),
        ({"index_cache_dtype": "nvfp4"}, "and --index-cache-dtype nvfp4"),
        (
            {"speculative_config": SimpleNamespace(draft_kv_dtype="bf16")},
            "speculative draft",
        ),
    ],
)
def test_other_layouts_over_moriio_are_refused(kw, match):
    with pytest.raises(ValueError, match=match):
        check(**kw)


@pytest.mark.parametrize(
    "kw",
    [
        {"kv_transfer_config": None},
        {"kv_transfer_config": {}},
        {"kv_transfer_config": {"kv_connector": "mooncake"}},
    ],
)
def test_the_layout_is_only_held_to_moriio(kw):
    # Another transport, or none, keeps its own rules: the fp8 layout is not
    # refused here, and a bf16 KV is not this path's concern.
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
            speculative_config=SimpleNamespace(draft_kv_dtype="bf16"),
        )


def test_plugin_mode_skips_moriio_check(monkeypatch):
    # vLLM/SGLang bridges carry their own connector names (e.g. NixlConnector)
    # and dtype spellings (e.g. "auto"); ATOM's MoRIIO never runs there.
    from atom import config as config_module

    monkeypatch.setattr(config_module, "is_plugin_mode", lambda: True)
    check(kv_cache_dtype="auto", index_cache_dtype="auto")
    check(
        kv_cache_dtype="auto",
        index_cache_dtype="auto",
        kv_transfer_config={"kv_connector": "NixlConnector"},
    )
