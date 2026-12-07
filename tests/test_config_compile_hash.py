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


@pytest.mark.parametrize(
    "flag", ["ATOM_KIMI_ATTN_RES_GROUP_QUANT", "ATOM_KIMI_KDA_ONORM_FUSION"]
)
def test_hash_changes_with_kimi_decode_fusion(monkeypatch, flag):
    # ATOM_KIMI_ATTN_RES_GROUP_QUANT hands the pieces an (FP8, E8M0) pair in
    # place of a bf16 row: a run with it off that loaded the artifact of a run
    # with it on failed assert_size_stride on its first forward.
    monkeypatch.delenv(flag, raising=False)
    base = _hash()
    monkeypatch.setenv(flag, "0")
    assert _hash() == base  # off, spelled out or not, is one artifact
    monkeypatch.setenv(flag, "1")
    assert _hash() != base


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
