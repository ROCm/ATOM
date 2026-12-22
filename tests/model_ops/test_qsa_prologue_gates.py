# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Which QSA layers take the fused decode prologues: the switches the real
constructors and `bind_caches` set from `ATOM_QSA_GQA_PROLOGUE`,
`ATOM_QSA_INDEXER_NORM_ROPE` and the cache formats, and the steps on which
the real `_gqa_prologue` launches `qsa_gqa_prologue_fp8`.

The layers are built by their real constructors; only the TP group and
`get_rope` (a GPU cos/sin cache) are stand-ins, so this runs on the CPU job
against the AITER stand-ins."""

import sys
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

HEADS, KV_HEADS, DIM = 4, 1, 32
INDEX_HEADS, INDEX_DIM = 2, 16
TOKENS = 3
MROPE = {
    "rope_type": "default",
    "mrope_section": [4, 2, 2],
    "mrope_interleaved": True,
    "partial_rotary_factor": 0.5,
    "rope_theta": 10000.0,
}


@pytest.fixture(scope="module")
def modules():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            qsa_attention=load("atom.model_ops.qwen4_exp.qsa_attention"),
            qsa=load("atom.model_ops.qwen4_exp.ops.qsa"),
            attn=load("atom.model_ops.attentions.qwen4_exp_attn"),
            linear=load("atom.model_ops.linear"),
        )


def _get_rope(head_size, rotary_dim, max_position, base, is_neox_style, rope_scaling):
    """The attributes of aiter's rotary embedding the switches read."""
    scaling = rope_scaling or {}
    return SimpleNamespace(
        head_size=head_size,
        is_neox_style=is_neox_style,
        mrope_section=scaling.get("mrope_section"),
        mrope_interleaved=scaling.get("mrope_interleaved", False),
    )


@pytest.fixture
def qa(modules, monkeypatch):
    qa = modules.qsa_attention
    monkeypatch.setattr(qa, "get_rope", _get_rope)
    monkeypatch.setattr(qa, "is_plugin_mode", lambda: False)
    monkeypatch.setattr(qa, "qsa_cache_formats", lambda config: ("fp8", "bf16"))
    # The arch every measurement of the fused launches is from.
    monkeypatch.setattr(modules.qsa, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(
        modules.linear,
        "get_tp_group",
        lambda: SimpleNamespace(world_size=1, rank_in_group=0),
    )
    monkeypatch.setattr(
        sys.modules["aiter.dist.parallel_state"],
        "get_tensor_model_parallel_world_size",
        lambda: 1,
        raising=False,
    )
    return qa


def _config(rope_parameters=MROPE):
    return SimpleNamespace(
        hidden_size=64,
        num_attention_heads=HEADS,
        num_key_value_heads=KV_HEADS,
        head_dim=DIM,
        indexer_head_dim=INDEX_DIM,
        indexer_n_heads=INDEX_HEADS,
        indexer_kv_heads=1,
        indexer_budget=64,
        indexer_compress_ratio=4,
        rms_norm_eps=1e-6,
        num_hidden_layers=2,
        max_position_embeddings=4096,
        rope_parameters=rope_parameters,
    )


def _atom_config():
    return SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_size=1),
        tensor_parallel_size=1,
        sequence_parallel_size=1,
        prefill_context_parallel_size=1,
        max_num_batched_tokens=64,
        kv_cache_block_size=16,
    )


def _layer(qa, rope_parameters=MROPE):
    return qa.Qwen4ExpAttention(_config(rope_parameters), _atom_config())


def _caches(modules, kv):
    """`bind_caches` arguments for a `kv` ("bf16", "fp8" or "fp8-no-scale")
    K/V cache under a BF16 index cache."""
    shape = (2, 16, KV_HEADS, DIM)
    dtype = torch.bfloat16 if kv == "bf16" else modules.qsa.FP8_DTYPE
    k_cache, v_cache = torch.empty(shape, dtype=dtype), torch.empty(shape, dtype=dtype)
    raw = torch.empty(2, 16, 1, INDEX_DIM, dtype=torch.bfloat16)
    compressed = torch.empty(2, 4, 1, INDEX_DIM, dtype=torch.bfloat16)
    scales = {}
    if kv == "fp8":
        scales = {
            "k_scale_cache": torch.ones(2, 16, KV_HEADS, dtype=torch.float32),
            "v_scale_cache": torch.ones(2, 16, KV_HEADS, dtype=torch.float32),
        }
    return (k_cache, v_cache, raw, compressed, None), scales


# ----------------------------------------------------------- the switches --


@pytest.mark.parametrize("flag", ["1", "0"])
@pytest.mark.parametrize(
    "kv, supported", [("fp8", True), ("bf16", False), ("fp8-no-scale", False)]
)
def test_bind_caches_turns_the_attention_prologue_on_for_fp8_caches(
    modules, qa, monkeypatch, flag, kv, supported
):
    """On only with the switch set and an FP8 K/V cache with its scales; the
    BF16 cache (the MTP draft layer's) and `=0` keep the separate kernels."""
    monkeypatch.setenv("ATOM_QSA_GQA_PROLOGUE", flag)
    layer = _layer(qa)
    assert layer.fused_gqa_prologue is False
    args, scales = _caches(modules, kv)
    layer.bind_caches(*args, **scales)
    assert layer.fused_gqa_prologue is (flag == "1" and supported)


def test_rebinding_follows_the_new_caches(modules, qa, monkeypatch):
    """A rebind (the profiler's dummy caches, then the real ones; the
    unbinding `bind_caches(None, ...)`) recomputes the switch."""
    monkeypatch.setenv("ATOM_QSA_GQA_PROLOGUE", "1")
    layer = _layer(qa)
    args, scales = _caches(modules, "fp8")
    layer.bind_caches(*args, **scales)
    assert layer.fused_gqa_prologue is True
    layer.bind_caches(None, None, None, None, None)
    assert layer.fused_gqa_prologue is False
    layer.bind_caches(*_caches(modules, "bf16")[0])
    assert layer.fused_gqa_prologue is False


def test_plain_rope_keeps_the_separate_kernels(modules, qa, monkeypatch):
    """Without interleaved mRoPE neither fused launch applies."""
    monkeypatch.setenv("ATOM_QSA_GQA_PROLOGUE", "1")
    monkeypatch.setenv("ATOM_QSA_INDEXER_NORM_ROPE", "1")
    layer = _layer(qa, rope_parameters={"partial_rotary_factor": 0.5})
    assert layer.indexer.fused_norm_rope is False
    args, scales = _caches(modules, "fp8")
    layer.bind_caches(*args, **scales)
    assert layer.fused_gqa_prologue is False


@pytest.mark.parametrize("arch", ["gfx1250", "gfx942"])
def test_other_archs_keep_the_separate_kernels(modules, qa, monkeypatch, arch):
    """Both switches default on, but the fused launches are tested and
    measured on gfx950 only: elsewhere an FP8 decode step and the indexer
    keep the separate kernels."""
    monkeypatch.setenv("ATOM_QSA_GQA_PROLOGUE", "1")
    monkeypatch.setenv("ATOM_QSA_INDEXER_NORM_ROPE", "1")
    monkeypatch.setattr(modules.qsa, "get_gfx_runtime", lambda: arch)
    layer = _layer(qa)
    assert layer.indexer.fused_norm_rope is False
    args, scales = _caches(modules, "fp8")
    layer.bind_caches(*args, **scales)
    assert layer.fused_gqa_prologue is False


@pytest.mark.parametrize("flag", ["1", "0"])
def test_the_indexer_constructor_reads_its_switch(qa, monkeypatch, flag):
    monkeypatch.setenv("ATOM_QSA_INDEXER_NORM_ROPE", flag)
    assert _layer(qa).indexer.fused_norm_rope is (flag == "1")
    indexer = qa.Qwen4ExpIndexer(
        _config(), rotary_emb=qa.build_qwen4_exp_rope(_config(), INDEX_DIM)
    )
    assert indexer.fused_norm_rope is (flag == "1")
    # No rotary embedding: nothing to fuse.
    assert not qa.Qwen4ExpIndexer(_config(), rotary_emb=None).fused_norm_rope


# ------------------------------------------------------------ the launch --


def _qsa(modules):
    return modules.attn.Qwen4ExpQSAMetadata(
        block_tables=torch.zeros(1, 2, dtype=torch.int32),
        slot_mapping=torch.arange(TOKENS + 1),  # one padded row
        compressed_slot_mapping=torch.full((TOKENS + 1,), -1),
        token_to_req=torch.zeros(TOKENS + 1, dtype=torch.int32),
        logical_positions=torch.arange(TOKENS + 1),
        seq_lens=torch.tensor([TOKENS + 1], dtype=torch.int32),
        max_seq_len=TOKENS + 1,
    )


STEPS = {
    "decode": (False, True),
    "prefill": (True, True),
    "no-metadata": (False, False),
    "no-attn-metadata": (False, None),
}


@pytest.fixture
def launches(qa, monkeypatch):
    calls = []

    def prologue(q, k, v, *args):
        calls.append((q, k, v, args))
        return torch.zeros(q.shape[0], HEADS, DIM)

    monkeypatch.setattr(qa, "qsa_gqa_prologue_fp8", prologue)
    return calls


def _step(modules, qa, monkeypatch, step):
    is_prefill, has_qsa = STEPS[step]
    if has_qsa is None:
        metadata = None
    else:
        metadata = SimpleNamespace(qsa_metadata=_qsa(modules) if has_qsa else None)
    forward_context = SimpleNamespace(
        attn_metadata=metadata,
        context=SimpleNamespace(is_prefill=is_prefill, is_draft=False),
    )
    monkeypatch.setattr(qa, "get_forward_context", lambda: forward_context)


def _prologue(layer):
    q = torch.zeros(TOKENS, HEADS * DIM, dtype=torch.bfloat16)
    k = torch.zeros(TOKENS, KV_HEADS * DIM, dtype=torch.bfloat16)
    v = torch.zeros(TOKENS, KV_HEADS, DIM, dtype=torch.bfloat16)
    return layer._gqa_prologue(q, k, v, torch.arange(TOKENS), TOKENS)


@pytest.mark.parametrize("step", list(STEPS))
@pytest.mark.parametrize("flag", ["1", "0"])
@pytest.mark.parametrize("kv", ["fp8", "bf16"])
def test_the_prologue_runs_only_on_fp8_decode_steps_with_qsa_metadata(
    modules, qa, monkeypatch, launches, step, flag, kv
):
    monkeypatch.setenv("ATOM_QSA_GQA_PROLOGUE", flag)
    layer = _layer(qa)
    args, scales = _caches(modules, kv)
    layer.bind_caches(*args, **scales)
    _step(modules, qa, monkeypatch, step)

    out = _prologue(layer)

    if not (flag == "1" and kv == "fp8" and step == "decode"):
        assert out is None and not launches
        return
    assert out is not None
    ((q, _, _, rest),) = launches
    assert q.shape == (TOKENS, HEADS * DIM)
    q_weight, k_weight, _, _, rope, _, slots = rest[:7]
    k_cache, k_scale, v_cache, v_scale = rest[7:]
    assert q_weight is layer.q_norm.weight and k_weight is layer.k_norm.weight
    assert rope is layer.rotary_emb
    # The metadata's slots trimmed to the step's real rows.
    assert torch.equal(slots, torch.arange(TOKENS))
    assert k_cache is layer.k_cache and k_scale is layer.k_scale_cache
    assert v_cache is layer.v_cache and v_scale is layer.v_scale_cache


# ---------------------------------------------- the compressed-key store --


@pytest.mark.parametrize("index_cache", ["bf16", "fp8"])
def test_pooled_keys_take_the_fused_store_only_into_a_bf16_cache(
    modules, qa, monkeypatch, index_cache
):
    """The real `_select_tokens` with the indexer switch on: pooled keys go
    through `qsa_norm_rope` into a BF16 compressed cache, but an FP8 one
    (`--index-cache-dtype fp8`) keeps the separate norm + quantized store,
    which also writes the per-row scales."""
    monkeypatch.setenv("ATOM_QSA_INDEXER_NORM_ROPE", "1")
    layer = _layer(qa)
    assert layer.indexer.fused_norm_rope is True
    args, scales = _caches(modules, "fp8")
    if index_cache == "fp8":
        compressed = torch.zeros(2, 4, 1, INDEX_DIM).to(modules.qsa.FP8_DTYPE)
        args = (*args[:3], compressed, None)
        scales["compressed_key_scale"] = torch.ones(2, 4, 1, dtype=torch.float32)
    layer.bind_caches(*args, **scales)
    _step(modules, qa, monkeypatch, "decode")

    calls = []
    pooled = torch.zeros(TOKENS, INDEX_DIM, dtype=torch.bfloat16)
    raw_key = torch.zeros(TOKENS, 1, INDEX_DIM, dtype=torch.bfloat16)
    index_q = torch.zeros(TOKENS, INDEX_HEADS, INDEX_DIM, dtype=torch.bfloat16)
    normalized = torch.ones(TOKENS, INDEX_DIM, dtype=torch.bfloat16)

    def record(name, result=None):
        def call(*args, **kwargs):
            calls.append((name, args, kwargs))
            return result

        return call

    monkeypatch.setattr(layer.indexer, "project_qk", lambda h, p: (index_q, raw_key))
    monkeypatch.setattr(
        qa, "qsa_compress_groups", lambda *a, **k: (pooled, torch.zeros(TOKENS, 3))
    )
    monkeypatch.setattr(qa, "qsa_store_rows", record("store_rows"))
    monkeypatch.setattr(qa, "qsa_norm_rope", record("norm_rope"))
    monkeypatch.setattr(
        layer.indexer, "normalize_compressed_keys", record("normalize", normalized)
    )
    monkeypatch.setattr(qa, "qsa_store_quantized_rows", record("store_quantized"))
    monkeypatch.setattr(qa, "qsa_select_paged_tokens", record("select", "selected"))

    hidden = torch.zeros(TOKENS, 64, dtype=torch.bfloat16)
    positions = torch.zeros(3, TOKENS, dtype=torch.long)
    assert layer._select_tokens(hidden, positions, _qsa(modules)) == "selected"

    names = [name for name, _, _ in calls]
    stores = [(n, a, k) for n, a, k in calls if n not in ("store_rows", "select")]
    if index_cache == "bf16":
        assert names.count("norm_rope") == 1 and "normalize" not in names
        ((_, _, kwargs),) = stores
        assert kwargs["cache"] is layer.compressed_key_cache
        return
    assert "norm_rope" not in names
    assert [n for n, _, _ in stores] == ["normalize", "store_quantized"]
    cache, scale, _, keys = stores[1][1]
    assert cache is layer.compressed_key_cache
    assert scale is layer.compressed_key_scale
    assert keys is normalized
