# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The compile cache key must change with every value baked into the graph."""

from types import SimpleNamespace

import pytest

from atom.config import Config


def _hash(**overrides):
    fields = {
        "quant_config": None,
        "compilation_config": None,
        "parallel_config": None,
        "tensor_parallel_size": 4,
        "prefill_context_parallel_size": 1,
        "sequence_parallel_size": 1,
        "dcp_config": None,
        "enable_dp_attention": False,
        "enable_mixed_prefill_decode": False,
        "index_cache_dtype": None,
        "index_cache_layout": None,
        "hf_config": SimpleNamespace(),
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


def test_hash_ignores_settings_that_stay_out_of_the_graph():
    # These size attention-metadata workspaces, KV pages or the KV pool, all
    # outside the traced graph; changing them must keep the cached artifact.
    base = _hash()
    assert _hash(attn_prefill_chunk_size=8192) == base
    assert _hash(kv_cache_block_size=256) == base
    assert _hash(gpu_memory_utilization=0.8) == base


def test_hash_changes_with_mixed_prefill_decode():
    assert _hash(enable_mixed_prefill_decode=True) != _hash()


# -- extensions ---------------------------------------------------------------------


@pytest.fixture
def no_extension_state():
    from atom import config as config_module
    from atom import extensions

    extensions._loaded.clear()
    config_module._COMPILE_CACHE_FACTORS.clear()
    yield config_module
    extensions._loaded.clear()
    config_module._COMPILE_CACHE_FACTORS.clear()


def test_hash_without_extensions_is_unchanged_by_their_support(no_extension_state):
    base = _hash()
    assert _hash() == base  # nothing loaded, no factor: nothing is appended


def test_hash_follows_the_loaded_extensions_and_their_factors(no_extension_state):
    from atom import extensions

    base = _hash()
    extensions._loaded["ext"] = "1.0"
    with_ext = _hash()
    assert with_ext != base
    extensions._loaded["ext"] = "1.1"  # another version of it
    assert _hash() not in (base, with_ext)
    extensions._loaded["ext"] = "1.0"
    no_extension_state.set_compile_cache_factor("ext", "recipe-a")
    a = _hash()
    assert a not in (base, with_ext)
    no_extension_state.set_compile_cache_factor("ext", "recipe-b")
    assert _hash() not in (base, with_ext, a)
    no_extension_state.set_compile_cache_factor("ext", None)
    assert _hash() == with_ext


def test_a_factor_that_changes_after_the_cache_dir_was_derived_derives_it_again(
    monkeypatch, no_extension_state
):
    from aiter_stub import atom_without_aiter

    compilation = SimpleNamespace(cache_dir="/cache/derived-1")
    monkeypatch.setattr(
        no_extension_state,
        "_current_atom_config",
        SimpleNamespace(compilation_config=compilation),
    )
    with atom_without_aiter():
        from atom.utils import backends

        backends._DERIVED_CACHE_DIRS.update({"/cache/derived-1", "/cache/derived-2"})
        try:
            no_extension_state.set_compile_cache_factor("ext", "recipe-a")
            assert compilation.cache_dir == ""  # the next compile derives a new one
            compilation.cache_dir = "/cache/derived-2"
            no_extension_state.set_compile_cache_factor("ext", "recipe-a")  # same
            assert compilation.cache_dir == "/cache/derived-2"
            compilation.cache_dir = "/cache/fixed-by-the-user"
            with pytest.raises(ValueError, match="fixed"):
                no_extension_state.set_compile_cache_factor("ext", "recipe-b")
            assert no_extension_state._COMPILE_CACHE_FACTORS == {"ext": "recipe-a"}
        finally:
            backends._DERIVED_CACHE_DIRS.difference_update(
                {"/cache/derived-1", "/cache/derived-2"}
            )


def test_a_factor_set_before_any_config_exists_forgets_nothing(
    monkeypatch, no_extension_state
):
    monkeypatch.setattr(no_extension_state, "_current_atom_config", None)
    no_extension_state.set_compile_cache_factor("ext", "recipe-a")
    assert no_extension_state._COMPILE_CACHE_FACTORS == {"ext": "recipe-a"}
