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


def test_the_moe_backend_keys_the_compile_cache():
    # TP MegaMoE traces another MoE op and moves the all-reduces into the next
    # norms (its paired norms whether aiter's chain runs or not).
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


M3 = SimpleNamespace(architectures=["MiniMaxM3SparseForCausalLM"])


def test_hash_changes_with_the_m3_mxfp8_hand_offs(monkeypatch):
    # The attention's o_proj input (TP4 where aiter's decode attention writes
    # it, MiniMax-M3's own factor) and TBO change the traced graph.
    from atom.models.minimax_m3 import config as m3_config

    monkeypatch.setattr(m3_config, "_attn_qout_kernel", lambda: False)
    base = _hash(hf_config=M3)
    tp8 = _hash(hf_config=M3, tensor_parallel_size=8)
    monkeypatch.setattr(m3_config, "_attn_qout_kernel", lambda: True)
    qout = _hash(hf_config=M3)
    assert _hash(hf_config=M3, tensor_parallel_size=8) == tp8  # TP8: never taken
    assert len({base, qout, _hash(hf_config=M3, enable_tbo=True)}) == 3


def test_another_architecture_has_no_m3_factor(monkeypatch):
    # The o_proj hand-off keys MiniMax-M3's cache only.
    from atom.models.minimax_m3 import config as m3_config

    monkeypatch.setattr(m3_config, "_attn_qout_kernel", lambda: False)
    base = _hash()
    monkeypatch.setattr(m3_config, "_attn_qout_kernel", lambda: True)
    assert _hash() == base


def test_m3_attn_qout_factor_is_off_under_tr_hybrid(monkeypatch):
    # TR_HYBRID token graphs keep the bf16 o_proj hand-off (_attn_qout), and the
    # compilation config's own hash does not carry the cudagraph mode: the factor
    # is the resolved decision, so FULL_DECODE_ONLY and FULL_AND_TR_HYBRID differ.
    from atom.config import CUDAGraphMode
    from atom.models.minimax_m3 import config as m3_config

    def cc(mode):
        return SimpleNamespace(cudagraph_mode=mode, compute_hash=lambda: "cc")

    monkeypatch.setattr(m3_config, "_attn_qout_kernel", lambda: True)
    full = _hash(hf_config=M3, compilation_config=cc(CUDAGraphMode.FULL_DECODE_ONLY))
    hybrid = _hash(
        hf_config=M3, compilation_config=cc(CUDAGraphMode.FULL_AND_TR_HYBRID)
    )
    assert full != hybrid
    monkeypatch.setattr(m3_config, "_attn_qout_kernel", lambda: False)
    # with the hand-off off either way, the mode alone does not split the key
    assert (
        _hash(hf_config=M3, compilation_config=cc(CUDAGraphMode.FULL_DECODE_ONLY))
        == hybrid
    )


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
