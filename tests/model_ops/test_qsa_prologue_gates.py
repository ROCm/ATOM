# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Which QSA layers take the fused prologues: the flags the real constructors
and `bind_caches` set from the GPU, the RoPE and the cache formats, the steps
on which the real `_gqa_prologue` launches `qsa_gqa_prologue_fp8` (and with
what), and where the pooled keys take `qsa_norm_rope_store_rows`.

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
# Not the norms' default, so the test sees which eps the prologue forwards.
EPS = 3e-5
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
            prologue=load("atom.model_ops.qwen4_exp.ops.qsa_prologue"),
            attn=load("atom.model_ops.attentions.qwen4_exp_attn"),
            linear=load("atom.model_ops.linear"),
        )


def _get_rope(head_size, rotary_dim, max_position, base, is_neox_style, rope_scaling):
    """The attributes of aiter's rotary embedding the flags read."""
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
    monkeypatch.setattr(modules.prologue, "get_gfx_runtime", lambda: "gfx950")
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
        rms_norm_eps=EPS,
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


def _caches(modules, kv, index="bf16"):
    """`bind_caches` arguments for a `kv` ("bf16" or "fp8") K/V cache under an
    `index` ("bf16" or "fp8") compressed key cache."""
    shape = (2, 16, KV_HEADS, DIM)
    dtype = torch.bfloat16 if kv == "bf16" else modules.qsa.FP8_DTYPE
    k_cache, v_cache = torch.empty(shape, dtype=dtype), torch.empty(shape, dtype=dtype)
    raw = torch.empty(2, 16, 1, INDEX_DIM, dtype=torch.bfloat16)
    compressed = torch.zeros(2, 4, 1, INDEX_DIM, dtype=torch.bfloat16)
    scales = {}
    if kv == "fp8":
        scales = {
            "k_scale_cache": torch.ones(2, 16, KV_HEADS, dtype=torch.float32),
            "v_scale_cache": torch.ones(2, 16, KV_HEADS, dtype=torch.float32),
        }
    if index == "fp8":
        compressed = compressed.to(modules.qsa.FP8_DTYPE)
        scales["compressed_key_scale"] = torch.ones(2, 4, 1, dtype=torch.float32)
    return (k_cache, v_cache, raw, compressed, None), scales


# -------------------------------------------------------------- the flags --


@pytest.mark.parametrize("kv, supported", [("fp8", True), ("bf16", False)])
def test_bind_caches_fuses_the_attention_prologue_for_fp8_caches(
    modules, qa, kv, supported
):
    """On only with an FP8 K/V cache (its scales bound); the BF16 cache (the
    MTP draft layer's) keeps the separate kernels."""
    layer = _layer(qa)
    assert layer.is_gqa_prologue_fused is False
    assert layer.is_compressed_key_store_fused is False
    args, scales = _caches(modules, kv)
    layer.bind_caches(*args, **scales)
    assert layer.is_gqa_prologue_fused is supported
    # The compressed cache is BF16 under either K/V cache.
    assert layer.is_compressed_key_store_fused is True


@pytest.mark.parametrize("index", ["bf16", "fp8"])
def test_bind_caches_fuses_the_pooled_key_store_for_a_bf16_index_cache(
    modules, qa, index
):
    """On only with a BF16 compressed key cache (no row scales bound)."""
    layer = _layer(qa)
    args, scales = _caches(modules, "fp8", index)
    layer.bind_caches(*args, **scales)
    assert layer.is_compressed_key_store_fused is (index == "bf16")


def test_rebinding_follows_the_new_caches(modules, qa):
    """A rebind (the profiler's dummy caches, then the real ones; the
    unbinding `bind_caches(None, ...)`; the MTP prefill's temporary rebind)
    recomputes both flags."""
    layer = _layer(qa)
    args, scales = _caches(modules, "fp8")
    layer.bind_caches(*args, **scales)
    assert layer.is_gqa_prologue_fused is True
    assert layer.is_compressed_key_store_fused is True
    args, scales = _caches(modules, "fp8", "fp8")
    layer.bind_caches(*args, **scales)
    assert layer.is_gqa_prologue_fused is True
    assert layer.is_compressed_key_store_fused is False
    layer.bind_caches(None, None, None, None, None)
    assert layer.is_gqa_prologue_fused is False
    layer.bind_caches(*_caches(modules, "bf16")[0])
    assert layer.is_gqa_prologue_fused is False
    assert layer.is_compressed_key_store_fused is True


@pytest.mark.parametrize(
    "rope_parameters",
    [
        {"partial_rotary_factor": 0.5},
        # Sections in the T / H / W blocks order, not interleaved.
        {**MROPE, "mrope_interleaved": False},
    ],
    ids=["plain-rope", "mrope-not-interleaved"],
)
def test_rope_other_than_interleaved_mrope_keeps_the_separate_kernels(
    modules, qa, rope_parameters
):
    """Both fused launches rotate interleaved mRoPE only."""
    layer = _layer(qa, rope_parameters=rope_parameters)
    assert layer.indexer.is_norm_rope_fused is False
    args, scales = _caches(modules, "fp8")
    layer.bind_caches(*args, **scales)
    assert layer.is_gqa_prologue_fused is False
    assert layer.is_compressed_key_store_fused is False


@pytest.mark.parametrize("arch", ["gfx1250", "gfx942"])
def test_other_archs_keep_the_separate_kernels(modules, qa, monkeypatch, arch):
    """The fused launches are tested and measured on gfx950 only: elsewhere
    an FP8 decode step and the indexer keep the separate kernels."""
    monkeypatch.setattr(modules.prologue, "get_gfx_runtime", lambda: arch)
    layer = _layer(qa)
    assert layer.indexer.is_norm_rope_fused is False
    args, scales = _caches(modules, "fp8")
    layer.bind_caches(*args, **scales)
    assert layer.is_gqa_prologue_fused is False
    assert layer.is_compressed_key_store_fused is False


def test_the_indexer_constructor_decides_its_fusion(qa):
    assert _layer(qa).indexer.is_norm_rope_fused is True
    indexer = qa.Qwen4ExpIndexer(
        _config(), rotary_emb=qa.build_qwen4_exp_rope(_config(), INDEX_DIM)
    )
    assert indexer.is_norm_rope_fused is True
    # No rotary embedding: nothing to fuse.
    assert not qa.Qwen4ExpIndexer(_config(), rotary_emb=None).is_norm_rope_fused


@pytest.mark.parametrize("fused", [True, False], ids=["fused", "never-fused"])
def test_project_qk_takes_the_entry_its_flag_names(qa, monkeypatch, fused):
    """The real `project_qk`: an indexer with `is_norm_rope_fused` norms and
    rotates its Q in `qsa_norm_rope` alone; one without runs the separate
    `GemmaRMSNorm` and `qsa_apply_mrope`. Both hand back the raw K."""
    q_width = INDEX_HEADS * INDEX_DIM
    qk = torch.randn(TOKENS, q_width + INDEX_DIM).to(torch.bfloat16)
    hidden = torch.zeros(TOKENS, 64, dtype=torch.bfloat16)
    positions = torch.zeros(3, TOKENS, dtype=torch.long)
    rope = object()
    query = torch.ones(TOKENS, INDEX_HEADS, INDEX_DIM, dtype=torch.bfloat16)
    calls = []

    class _Norm:
        weight = torch.ones(INDEX_DIM)
        variance_epsilon = EPS

        def __call__(self, x):
            calls.append("norm")
            assert torch.equal(x, qk[:, :q_width].reshape(-1, INDEX_DIM))
            return x

    norm = _Norm()

    def norm_rope(x, weight, eps, rope_arg, positions_arg):
        calls.append("norm_rope")
        assert torch.equal(x, qk[:, :q_width].view(TOKENS, INDEX_HEADS, INDEX_DIM))
        assert weight is norm.weight and eps == EPS
        assert rope_arg is rope and positions_arg is positions
        return query

    def mrope(rope_arg, positions_arg, q):
        calls.append("mrope")
        assert rope_arg is rope and positions_arg is positions
        assert q.shape == (TOKENS, INDEX_HEADS, INDEX_DIM)
        return query, None

    monkeypatch.setattr(qa, "qsa_norm_rope", norm_rope)
    monkeypatch.setattr(qa, "qsa_apply_mrope", mrope)
    indexer = SimpleNamespace(
        index_qk_proj=lambda h, otype: qk,
        index_n_heads=INDEX_HEADS,
        index_kv_heads=1,
        index_head_dim=INDEX_DIM,
        is_norm_rope_fused=fused,
        q_layernorm=norm,
        rotary_emb=rope,
    )

    q, raw_key = qa.Qwen4ExpIndexer.project_qk(indexer, hidden, positions)

    assert calls == (["norm_rope"] if fused else ["norm", "mrope"])
    assert q is query
    assert torch.equal(raw_key, qk[:, q_width:].reshape(-1, 1, INDEX_DIM))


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
    # step: (is_prefill, has QSA metadata); `forward` never asks on a prefill
    # (`test_qsa_kv_store_guard.py`).
    "decode": (False, True),
    # The profile run's forward.
    "no-qsa-metadata": (False, False),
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
    forward_context = SimpleNamespace(
        attn_metadata=SimpleNamespace(qsa_metadata=_qsa(modules) if has_qsa else None),
        context=SimpleNamespace(is_prefill=is_prefill, is_draft=False),
    )
    monkeypatch.setattr(qa, "get_forward_context", lambda: forward_context)


@pytest.mark.parametrize("step", list(STEPS))
def test_the_prologue_runs_only_on_steps_with_qsa_metadata(
    modules, qa, monkeypatch, launches, step
):
    layer = _layer(qa)
    args, scales = _caches(modules, "fp8")
    layer.bind_caches(*args, **scales)
    _step(modules, qa, monkeypatch, step)
    q = torch.zeros(TOKENS, HEADS * DIM, dtype=torch.bfloat16)
    k = torch.zeros(TOKENS, KV_HEADS * DIM, dtype=torch.bfloat16)
    v = torch.zeros(TOKENS, KV_HEADS, DIM, dtype=torch.bfloat16)
    positions = torch.arange(TOKENS)

    qsa = qa.get_forward_context().attn_metadata.qsa_metadata

    out = layer._gqa_prologue(q, k, v, positions, qsa)

    if step != "decode":
        assert out is None and not launches
        return
    assert out is not None
    ((q_arg, k_arg, v_arg, rest),) = launches
    assert q_arg is q and k_arg is k and v_arg is v
    q_weight, k_weight, eps, rope, positions_arg, slots = rest[:6]
    k_cache, k_scale, v_cache, v_scale = rest[6:]
    assert q_weight is layer.q_norm.weight and k_weight is layer.k_norm.weight
    # The Q / K norms' eps (the config's), which the kernel's Gemma `1 + w`
    # norm uses for both heads.
    assert eps == layer.q_norm.variance_epsilon == layer.k_norm.variance_epsilon
    assert eps == EPS
    assert rope is layer.rotary_emb and positions_arg is positions
    # The metadata's slots trimmed to the step's real rows.
    assert torch.equal(slots, torch.arange(TOKENS))
    assert k_cache is layer.k_cache and k_scale is layer.k_scale_cache
    assert v_cache is layer.v_cache and v_scale is layer.v_scale_cache


# ---------------------------------------------- the compressed-key store --


@pytest.mark.parametrize("index_cache", ["bf16", "fp8", "bf16-never-fused"])
def test_pooled_keys_take_the_fused_store_only_into_a_bf16_cache(
    modules, qa, monkeypatch, index_cache
):
    """The real `bind_caches`, `_select_tokens` and `store_compressed_keys`:
    pooled keys go through `qsa_norm_rope_store_rows` into a BF16 compressed
    cache, but an FP8 one (`--index-cache-dtype fp8`) keeps the separate norm
    + quantized store, which also writes the per-row scales, and an indexer
    that never fuses (another GPU or RoPE) keeps the separate norm + BF16
    store."""
    layer = _layer(qa)
    assert layer.indexer.is_norm_rope_fused is True
    if index_cache == "bf16-never-fused":
        layer.indexer.is_norm_rope_fused = False
    args, scales = _caches(modules, "fp8", index_cache.split("-")[0])
    layer.bind_caches(*args, **scales)
    assert layer.is_compressed_key_store_fused is (index_cache == "bf16")
    _step(modules, qa, monkeypatch, "decode")

    calls = []
    pooled = torch.zeros(TOKENS, INDEX_DIM, dtype=torch.bfloat16)
    first_positions = torch.zeros(TOKENS, 3, dtype=torch.long)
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
        qa, "qsa_compress_groups", lambda *a, **k: (pooled, first_positions)
    )
    monkeypatch.setattr(qa, "qsa_store_rows", record("store_rows"))
    monkeypatch.setattr(qa, "qsa_norm_rope_store_rows", record("norm_rope"))
    monkeypatch.setattr(
        layer.indexer, "normalize_compressed_keys", record("normalize", normalized)
    )
    monkeypatch.setattr(qa, "qsa_store_quantized_rows", record("store_quantized"))
    monkeypatch.setattr(qa, "qsa_select_paged_tokens", record("select", "selected"))

    hidden = torch.zeros(TOKENS, 64, dtype=torch.bfloat16)
    positions = torch.zeros(3, TOKENS, dtype=torch.long)
    qsa = _qsa(modules)
    assert layer._select_tokens(hidden, positions, qsa) == "selected"

    names = [name for name, _, _ in calls]
    # The compressed-key work: every call but the selection and the raw keys'
    # store.
    stores = [
        (n, a, k)
        for n, a, k in calls
        if n != "select" and not (n == "store_rows" and a[0] is layer.raw_key_cache)
    ]
    if index_cache == "bf16":
        assert names.count("norm_rope") == 1 and "normalize" not in names
        ((_, store_args, _),) = stores
        keys, weight, eps, rope, rope_positions, cache, slots = store_args
        assert keys.shape == (TOKENS, 1, INDEX_DIM)
        assert weight is layer.indexer.k_layernorm.weight
        assert eps == layer.indexer.k_layernorm.variance_epsilon == EPS
        assert rope is layer.indexer.rotary_emb
        # `(groups, 3)` first positions as the `(3, groups)` rows mRoPE reads.
        assert rope_positions.shape == (3, TOKENS)
        assert cache is layer.compressed_key_cache
        assert slots is qsa.compressed_slot_mapping
        return
    assert "norm_rope" not in names
    if index_cache == "bf16-never-fused":
        assert [n for n, _, _ in stores] == ["normalize", "store_rows"]
        cache, slots, keys = stores[1][1]
    else:
        assert [n for n, _, _ in stores] == ["normalize", "store_quantized"]
        cache, scale, slots, keys = stores[1][1]
        assert scale is layer.compressed_key_scale
    normalize_args = stores[0][1]
    assert normalize_args[0] is pooled and normalize_args[1] is first_positions
    assert cache is layer.compressed_key_cache
    assert slots is qsa.compressed_slot_mapping
    assert keys is normalized
