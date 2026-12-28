# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

from types import SimpleNamespace

import pytest

from atom.config import Config


def _hash(spec=None):
    # Only the fields compute_hash reads; quant/compilation/parallel are falsy
    # so their sub-hashes are skipped.
    cfg = SimpleNamespace(
        quant_config=None,
        compilation_config=None,
        parallel_config=None,
        tensor_parallel_size=8,
        prefill_context_parallel_size=1,
        sequence_parallel_size=1,
        dcp_config=None,
        enable_dp_attention=True,
        enable_mixed_prefill_decode=False,
        index_cache_dtype="fp4",
        index_cache_layout=None,
        enable_decoder_swa_bounded_replay=True,
        hf_config=SimpleNamespace(),
        max_model_len=4096,
        max_num_seqs=256,
        max_num_batched_tokens=16384,
        kv_cache_dtype="fp8",
        speculative_config=spec,
    )
    return Config.compute_hash(cfg)


def _spec(method="dspark", k=3, **kw):
    kw.setdefault("draft_kv_dtype", "bf16")  # a field of every SpeculativeConfig
    return SimpleNamespace(method=method, num_speculative_tokens=k, **kw)


def test_draft_width_keys_the_compile_cache():
    assert _hash(_spec(k=3)) != _hash(_spec(k=6))


def test_drafter_method_keys_the_compile_cache():
    assert _hash(_spec(method="dspark")) != _hash(_spec(method="mtp"))


def test_spec_on_and_off_differ():
    assert _hash(None) != _hash(_spec())


def test_acceptance_length_does_not_key_the_compile_cache():
    assert _hash(_spec(synthetic_acceptance_length=3.01)) == _hash(
        _spec(synthetic_acceptance_length=3.77)
    )


@pytest.mark.parametrize(
    "switch, value",
    [
        ("ATOM_STREAM_GEMM", "1"),
        ("ATOM_KIMI_K3_FUSED_LAUNCHES", "1"),
        ("ATOM_KIMI_K3_SINGLE_STREAM_FRONT_MERGE", "1"),
        ("ATOM_K31_DSA_FOLD", "front"),
        ("ATOM_K31_SMALL", "q,situ"),
    ],
)
def test_a_switch_that_changes_the_traced_ops_keys_the_compile_cache(
    monkeypatch, switch, value
):
    monkeypatch.delenv(switch, raising=False)
    off = _hash()
    monkeypatch.setenv(switch, "0" if value == "1" else "")
    assert _hash() == off
    monkeypatch.setenv(switch, value)
    assert _hash() != off


def test_the_form_a_weight_is_held_in_keeps_the_compile_cache(monkeypatch):
    """The graph calls the same GEMM on the same parameter, sizes and strides alike."""
    monkeypatch.setenv("ATOM_STREAM_GEMM", "1")
    monkeypatch.delenv("ATOM_STREAM_GEMM_NF12", raising=False)
    off = _hash()
    for value in ("1", "2"):
        monkeypatch.setenv("ATOM_STREAM_GEMM_NF12", value)
        assert _hash() == off


def test_the_sums_of_the_residual_banks_key_the_compile_cache(monkeypatch):
    """The residual that closes a block takes the next sites' score weights with it."""
    monkeypatch.delenv("ATOM_KIMI_K3_RES_BANKS", raising=False)
    off = _hash()
    monkeypatch.setenv("ATOM_KIMI_K3_RES_BANKS", "1")
    assert _hash() != off
