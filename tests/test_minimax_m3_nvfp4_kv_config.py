# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""What startup admits and refuses with MiniMax-M3's NVFP4 K/V pool
(``ATOM_M3_SPARSE_KV_NVFP4``)."""

import sys
import types
from types import SimpleNamespace

import pytest

import atom.config as config_module
from atom.models.minimax_m3.config import validate_runtime_config


@pytest.fixture
def check(monkeypatch):
    """`validate_runtime_config` with the pool on, on M3.1's heads (64 query, 4 KV)."""
    monkeypatch.setenv("ATOM_M3_SPARSE_KV_NVFP4", "1")

    def run(*, arch="gfx1250", plugin_mode=False, text=(), **fields):
        chip = types.ModuleType("aiter.jit.utils.chip_info")  # the CPU job has no aiter
        chip.get_gfx_runtime = lambda: arch
        monkeypatch.setitem(sys.modules, "aiter.jit.utils.chip_info", chip)
        monkeypatch.setattr(config_module, "is_plugin_mode", lambda: plugin_mode)
        hf_config = SimpleNamespace(
            num_attention_heads=64,
            num_key_value_heads=4,
            sparse_attention_config={"sparse_attention_freq": [1, 1, 1, 1]},
            **dict(text),
        )
        config = {
            "kv_cache_dtype": "fp8",
            "index_cache_dtype": "fp8",
            "kv_cache_block_size": 128,
            "kv_transfer_config": {},
            "speculative_config": None,
            "tensor_parallel_size": 1,
            "enable_dp_attention": False,
            "sequence_parallel_size": 1,
            "decode_context_parallel_size": 1,
            "prefill_context_parallel_size": 1,
            "enable_tbo": False,
            "enable_tbo_decode": False,
            "hf_config": hf_config,
        }
        validate_runtime_config(SimpleNamespace(**{**config, **fields}))

    return run


MORIIO = {"kv_connector": "moriio", "kv_role": "kv_producer"}
FABRIC = {**MORIIO, "moriio_backend": "fabric"}
UMBP = {"kv_connector": "umbp_pool"}
MULTI = {"kv_connector": "multi", "connectors": [FABRIC, UMBP]}
REUSE = {"use_index_cache": True, "index_topk_freq": 4}


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"tensor_parallel_size": 4},
        # Every rank of a DP attention group runs TP 1, whatever -tp says.
        {"tensor_parallel_size": 8, "enable_dp_attention": True},
        {"index_cache_dtype": "bf16"},
        {"kv_transfer_config": FABRIC},
        # The offset shifts top-k sharing past every layer.
        {"text": {**REUSE, "index_skip_topk_offset": 1000}},
    ],
)
def test_the_pool_is_admitted(check, fields):
    check(**fields)


@pytest.mark.parametrize(
    "fields, why",
    [
        ({"tensor_parallel_size": 8}, "got 8 and 1 .* over 8 ranks"),
        (
            {"sequence_parallel_size": 2},
            "does not run with --sequence-parallel-size > 1",
        ),
        ({"decode_context_parallel_size": 2}, "--decode-context-parallel-size > 1"),
        ({"prefill_context_parallel_size": 2}, "--prefill-context-parallel-size > 1"),
        ({"enable_tbo": True}, "does not run with --enable-tbo"),
        ({"arch": "gfx950"}, "needs gfx1250, got gfx950"),
        ({"plugin_mode": True}, "vLLM/SGLang bridges"),
        ({"kv_cache_dtype": "nvfp4"}, "needs --kv-cache-dtype fp8, got nvfp4"),
        ({"index_cache_dtype": "nvfp4"}, "got --index-cache-dtype nvfp4"),
        ({"index_cache_dtype": "fp4"}, "got --index-cache-dtype fp4"),
        ({"text": REUSE}, "top-k"),
        ({"kv_cache_block_size": 256}, "needs --block-size 128, got 256"),
        # MoRIIO over RDMA, a pool of its own, and one such connector among others
        ({"kv_transfer_config": MORIIO}, "under moriio_fabric, not under moriio$"),
        ({"kv_transfer_config": UMBP}, "under moriio_fabric, not under umbp_pool$"),
        ({"kv_transfer_config": MULTI}, "under moriio_fabric, not under umbp_pool$"),
    ],
)
def test_startup_refuses_what_the_pool_does_not_cover(check, fields, why):
    with pytest.raises(ValueError, match=f"ATOM_M3_SPARSE_KV_NVFP4: .*{why}"):
        check(**fields)


def test_the_rules_apply_to_the_pool_alone(check, monkeypatch):
    monkeypatch.delenv("ATOM_M3_SPARSE_KV_NVFP4")
    check(tensor_parallel_size=8, kv_cache_block_size=256, kv_transfer_config=UMBP)
