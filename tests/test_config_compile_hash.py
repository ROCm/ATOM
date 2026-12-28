# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The compile cache key must change with every value baked into the graph."""

import sys
from types import SimpleNamespace

import pytest

from atom.config import Config


@pytest.fixture(autouse=True)
def _gpu_probes_off(monkeypatch):
    """The hash asks the installed AITER and the MiniMax-M3 kernels what they
    serve; here they answer False unless a test sets them. In an image without a
    GPU, AITER's FP8 dtype does not resolve, and importing those kernels raises
    in `torch.finfo`."""
    from atom import config

    monkeypatch.setattr(config, "_aiter_has_tp_small_moe", lambda: False)
    monkeypatch.setattr(config, "_m3_attn_qout_kernel", lambda: False)
    monkeypatch.setattr(config, "_m3_pull_mxfp8", lambda: False)
    monkeypatch.setitem(
        sys.modules,
        "atom.model_ops.minimax_m3.tp1_prefill",
        SimpleNamespace(path_enabled=lambda cfg: False),
    )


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


def test_the_m3_tp_small_moe_dispatch_keys_the_compile_cache(monkeypatch):
    # The dispatch changes the traced graph (the paired layers' input norm op)
    # where it resolves: the switch on, `--moe-backend mega`, and an aiter with
    # the small-M entries. A restart with another setting, or after an aiter
    # upgrade, must not reuse the compiled artifact.
    from atom import config

    has = {"entries": True}
    monkeypatch.setattr(config, "_aiter_has_tp_small_moe", lambda: has["entries"])
    monkeypatch.setenv("ATOM_M3_TP_SMALL_MOE", "1")
    on = _hash(moe_backend="mega")
    has["entries"] = False
    old_aiter = _hash(moe_backend="mega")
    assert old_aiter != on
    has["entries"] = True
    monkeypatch.setenv("ATOM_M3_TP_SMALL_MOE", "0")
    assert _hash(moe_backend="mega") == old_aiter
    # Another backend never pairs: the switch does not move its hash.
    assert _hash(moe_backend="standard") == _hash(moe_backend=None)


def test_the_moe_backend_keys_the_compile_cache(monkeypatch):
    # TP MegaMoE traces another MoE op and other norms' all-reduces, with the
    # small-M dispatch off or unavailable too.
    from atom import config

    for has_entries, switch in ((True, "0"), (False, "1")):
        monkeypatch.setattr(config, "_aiter_has_tp_small_moe", lambda h=has_entries: h)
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


def test_hash_changes_with_the_m3_mxfp8_hand_offs(monkeypatch):
    # The attention's o_proj input (TP4 where aiter's decode attention writes
    # it) and the AR + norm's QKV input (aiter's pull MXFP8 kernels, off under
    # TBO) change the traced graph.
    from atom import config

    monkeypatch.setattr(config, "_m3_pull_mxfp8", lambda: False)
    monkeypatch.setattr(config, "_m3_attn_qout_kernel", lambda: False)
    base = _hash()
    tp8 = _hash(tensor_parallel_size=8)
    monkeypatch.setattr(config, "_m3_attn_qout_kernel", lambda: True)
    qout = _hash()
    assert _hash(tensor_parallel_size=8) == tp8  # TP8: never taken
    # the capability, not the flag: an aiter that gains (or loses) the pull
    # MXFP8 kernels under the same AITER_FLY_AR_PULL_MXFP8 changes the key
    monkeypatch.setattr(config, "_m3_pull_mxfp8", lambda: True)
    pull = _hash()
    assert len({base, qout, pull, _hash(enable_tbo=True)}) == 4


def test_m3_attn_qout_factor_is_off_under_tr_hybrid(monkeypatch):
    # TR_HYBRID token graphs keep the bf16 o_proj hand-off (_attn_qout), and the
    # compilation config's own hash does not carry the cudagraph mode: the factor
    # is the resolved decision, so FULL_DECODE_ONLY and FULL_AND_TR_HYBRID differ.
    from atom import config
    from atom.config import CUDAGraphMode

    def cc(mode):
        return SimpleNamespace(cudagraph_mode=mode, compute_hash=lambda: "cc")

    monkeypatch.setattr(config, "_m3_pull_mxfp8", lambda: False)
    monkeypatch.setattr(config, "_m3_attn_qout_kernel", lambda: True)
    full = _hash(compilation_config=cc(CUDAGraphMode.FULL_DECODE_ONLY))
    hybrid = _hash(compilation_config=cc(CUDAGraphMode.FULL_AND_TR_HYBRID))
    assert full != hybrid
    monkeypatch.setattr(config, "_m3_attn_qout_kernel", lambda: False)
    # with the hand-off off either way, the mode alone does not split the key
    assert _hash(compilation_config=cc(CUDAGraphMode.FULL_DECODE_ONLY)) == hybrid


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


def test_hash_changes_with_pp_layer_partition(monkeypatch):
    # A stage traces only its own layers: another split must not load its graph.
    monkeypatch.delenv("VLLM_PP_LAYER_PARTITION", raising=False)
    tp_only = _hash()
    default = _hash(pipeline_parallel_size=8)
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "11,12,12,12,12,12,12,10")
    moved = _hash(pipeline_parallel_size=8)
    assert len({tp_only, default, moved}) == 3
    assert _hash(pipeline_parallel_size=4) != moved
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "11,12,12,12,12,12,12,10")
    assert _hash() == tp_only  # PP1 ignores the variable
