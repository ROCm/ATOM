# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""The compile cache key must change with every value baked into the graph."""

from types import SimpleNamespace

import pytest

from atom.config import Config
from atom.plugin.config import PluginConfig


def _hash(**overrides):
    fields = {
        "quant_config": None,
        "compilation_config": None,
        "parallel_config": None,
        "tensor_parallel_size": 4,
        "pipeline_parallel_size": 1,
        "plugin_config": None,
        "prefill_context_parallel_size": 1,
        "sequence_parallel_size": 1,
        "dcp_config": None,
        "enable_dp_attention": False,
        "enable_mixed_prefill_decode": False,
        "index_cache_dtype": None,
        "index_cache_layout": None,
        "hf_config": SimpleNamespace(num_hidden_layers=8),
        "max_model_len": 4096,
        "max_num_seqs": 256,
        "max_num_batched_tokens": 16384,
        "attn_prefill_chunk_size": 16384,
        "kv_cache_block_size": 16,
        "kv_cache_dtype": "fp8",
        "gpu_memory_utilization": 0.9,
        "speculative_config": None,
    }
    fields.update(overrides)
    return Config.compute_hash(SimpleNamespace(**fields))


def test_hash_is_stable():
    assert _hash() == _hash()


def test_hash_changes_with_max_model_len():
    # The sparse-attention indexer bakes max_model_len into the graph.
    assert _hash(max_model_len=12288) != _hash()


def test_hash_changes_with_max_num_seqs():
    assert _hash(max_num_seqs=512) != _hash()


def test_hash_changes_with_max_num_batched_tokens():
    # Buffers sized by it reach the graph as fixed-shape inputs; reusing a
    # 16384 artifact at 8192 fails assert_size_stride on the first forward.
    assert _hash(max_num_batched_tokens=8192) != _hash()
    assert _hash(max_num_batched_tokens=4096) != _hash(max_num_batched_tokens=8192)


def test_hash_changes_with_kv_cache_dtype():
    assert _hash(kv_cache_dtype="bf16") != _hash()


def test_the_m3_tp_small_moe_switch_keys_the_compile_cache(monkeypatch):
    # The dispatch changes the traced graph (the paired layers' input norm op)
    # where the switch is on; a restart with the other setting must not reuse
    # the compiled artifact.
    monkeypatch.setenv("ATOM_M3_TP_SMALL_MOE", "1")
    on = _hash(moe_backend="mega")
    monkeypatch.setenv("ATOM_M3_TP_SMALL_MOE", "0")
    assert _hash(moe_backend="mega") != on


def test_the_moe_backend_keys_the_compile_cache(monkeypatch):
    # TP MegaMoE traces another MoE op and other norms' all-reduces, with the
    # small-M dispatch off too.
    for switch in ("0", "1"):
        monkeypatch.setenv("ATOM_M3_TP_SMALL_MOE", switch)
        assert _hash(moe_backend="mega") != _hash(moe_backend="standard")
    assert _hash(moe_backend="standard") == _hash(moe_backend=None)


def test_hash_ignores_settings_that_stay_out_of_the_graph():
    # These size attention-metadata workspaces, KV pages or the KV pool, all
    # outside the traced graph; changing them must keep the cached artifact.
    base = _hash()
    assert _hash(attn_prefill_chunk_size=8192) == base
    assert _hash(kv_cache_block_size=256) == base
    assert _hash(gpu_memory_utilization=0.8) == base


def test_hash_changes_with_mixed_prefill_decode():
    assert _hash(enable_mixed_prefill_decode=True) != _hash()


def test_hash_changes_with_the_m3_mxfp8_norm_switches(monkeypatch):
    # The AR + norm's QKV input (aiter's opt-in pull MXFP8 kernels, off under
    # TBO) changes the traced graph.
    monkeypatch.delenv("AITER_FLY_AR_PULL_MXFP8", raising=False)
    base = _hash()
    monkeypatch.setenv("AITER_FLY_AR_PULL_MXFP8", "1")
    assert len({base, _hash(), _hash(enable_tbo=True)}) == 3


def test_the_cudagraph_mode_keys_the_compile_cache():
    # TR_HYBRID token graphs keep MiniMax-M3's bf16 attention -> o_proj
    # hand-off (`_attn_qout`), another traced graph.
    from atom.config import CompilationConfig, CUDAGraphMode

    def cc(mode):
        return CompilationConfig(cudagraph_mode=mode)

    full = _hash(compilation_config=cc(CUDAGraphMode.FULL_DECODE_ONLY))
    hybrid = _hash(compilation_config=cc(CUDAGraphMode.FULL_AND_TR_HYBRID))
    assert full != hybrid


def test_the_m3_tp1_prefill_switch_keys_the_compile_cache(monkeypatch):
    # The TP1 prefill path traces other ops on a P/D prefill producer where its
    # switch is on (`tp1_prefill.model_enabled`).
    producer = {"kv_connector": "mooncake", "kv_role": "kv_producer"}
    monkeypatch.setenv("ATOM_M3_TP1_PREFILL", "1")
    on = _hash(tensor_parallel_size=1, kv_transfer_config=producer)
    assert on != _hash(tensor_parallel_size=1)
    monkeypatch.setenv("ATOM_M3_TP1_PREFILL", "0")
    assert _hash(tensor_parallel_size=1, kv_transfer_config=producer) != on


# -- extensions ---------------------------------------------------------------------


@pytest.fixture
def no_extension_state(monkeypatch):
    from atom import extensions

    monkeypatch.setattr(extensions, "_loaded", {})
    monkeypatch.setattr(extensions, "_factors", {})
    monkeypatch.setattr(extensions, "_keyed", False)
    return extensions


def _hashed_factors(monkeypatch, **overrides):
    """The factors list `compute_hash` hashes (its md5 input)."""
    import hashlib

    seen = []
    real = hashlib.md5

    def spy(data, **kwargs):
        seen.append(data.decode())
        return real(data, **kwargs)

    monkeypatch.setattr(hashlib, "md5", spy)
    _hash(**overrides)
    return seen[-1]


def test_a_run_without_extensions_adds_nothing_to_the_hash(
    monkeypatch, no_extension_state
):
    assert "extensions" not in _hashed_factors(monkeypatch)


def test_hash_follows_the_loaded_extensions_and_their_factors(
    monkeypatch, no_extension_state
):
    extensions = no_extension_state
    base = _hash()
    extensions._loaded["ext"] = "1.0"
    assert "extensions" in _hashed_factors(monkeypatch)
    with_ext = _hash()
    assert with_ext != base
    extensions._loaded["ext"] = "1.1"  # another version of it
    assert _hash() not in (base, with_ext)
    extensions._loaded["ext"] = "1.0"
    extensions._factors["ext"] = "recipe-a"  # as set_compile_cache_factor
    a = _hash()
    assert a not in (base, with_ext)
    extensions._factors["ext"] = "recipe-b"
    assert _hash() not in (base, with_ext, a)


def test_a_factor_alone_changes_the_hash(no_extension_state):
    base = _hash()
    no_extension_state._factors["ext"] = "recipe-a"
    assert _hash() != base


# -- pipeline parallel --------------------------------------------------------------
# A PP stage traces only its own layers: another split must not load its graph.


def test_hash_changes_with_pp_size(monkeypatch):
    monkeypatch.delenv("VLLM_PP_LAYER_PARTITION", raising=False)
    assert _hash(pipeline_parallel_size=2) != _hash(pipeline_parallel_size=4)


def test_hash_changes_when_the_partition_moves_layers(monkeypatch):
    monkeypatch.delenv("VLLM_PP_LAYER_PARTITION", raising=False)
    even = _hash(pipeline_parallel_size=4)
    # Only the middle stages move, so a key on the first or last span misses it.
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "2,3,1,2")
    assert _hash(pipeline_parallel_size=4) != even


def test_one_split_written_two_ways_hashes_alike(monkeypatch):
    monkeypatch.delenv("VLLM_PP_LAYER_PARTITION", raising=False)
    default = _hash(pipeline_parallel_size=2)
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "4,4")
    assert _hash(pipeline_parallel_size=2) == default
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "4, 4")
    assert _hash(pipeline_parallel_size=2) == default


def test_pp1_adds_nothing_to_the_hash(monkeypatch):
    assert "'pp_layers'" not in _hashed_factors(monkeypatch)


def test_vllm_plugin_keys_the_split_on_vllms_pp_size(monkeypatch):
    # The vLLM plugin leaves Config.pipeline_parallel_size at 1 and passes vLLM's
    # ParallelConfig, whose hash has the PP size but not the partition; its
    # multimodal hf_config keeps the layer count on text_config.
    text = SimpleNamespace(num_hidden_layers=8, num_attention_heads=8)
    plugin = {
        "parallel_config": SimpleNamespace(
            pipeline_parallel_size=2, compute_hash=lambda: "vllm-parallel"
        ),
        "hf_config": SimpleNamespace(text_config=text),
        "plugin_config": PluginConfig(is_vllm=True),
    }
    monkeypatch.delenv("VLLM_PP_LAYER_PARTITION", raising=False)
    even = _hash(**plugin)
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "5,3")
    assert _hash(**plugin) != even


def test_a_vllm_standalone_draft_is_not_split(monkeypatch):
    # An EAGLE3 draft's Config: vLLM's PP, its own 1-layer hf_config, and the
    # target's partition in the environment, which does not fit that one layer.
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "30,31")
    draft = {
        "parallel_config": SimpleNamespace(
            pipeline_parallel_size=2, compute_hash=lambda: "vllm-parallel"
        ),
        "hf_config": SimpleNamespace(num_hidden_layers=1),
        "plugin_config": PluginConfig(is_vllm=True, vllm_standalone_draft=True),
    }
    assert "'pp_layers'" not in _hashed_factors(monkeypatch, **draft)
