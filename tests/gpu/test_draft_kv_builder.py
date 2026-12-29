# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""The draft KV builder's cases that import aiter: the MiniMax-M3.1 DSpark
draft's attention and the Eagle3 proposer. Its backend refusal, which needs the
aiter stack but no GPU, is tests/compile_only/test_draft_kv_builder.py; the rest
of the builder's tests are tests/test_draft_kv_builder.py.

The aiter-backed modules are imported inside the tests: aiter probes the GPU
arch at import, so a module-level import would fail collection on a host
without a visible GPU."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from test_draft_kv_builder import _cut_into_tp4
from torch import nn

from atom.config import CompilationConfig, resolve_draft_kv_dtype


def test_the_m31_dspark_draft_is_cut_as_its_attention_views_it(monkeypatch):
    from atom.model_ops.minimax_m3.sparse_attn import to_page16_shuffle
    from atom.models.minimax_m3 import dspark

    monkeypatch.setattr(dspark, "get_tensor_model_parallel_world_size", lambda: 4)
    for name in ("QKVParallelLinear", "RowParallelLinear", "GemmaRMSNorm", "get_rope"):
        monkeypatch.setattr(dspark, name, lambda *a, **k: nn.Identity())
    config = SimpleNamespace(
        num_attention_heads=64,
        num_key_value_heads=4,
        head_dim=128,
        hidden_size=6144,
        rms_norm_eps=1e-6,
        max_position_embeddings=4096,
        rope_theta=5e6,
    )
    atom_config = SimpleNamespace(kv_transfer_config={}, kv_cache_dtype="fp8")
    attn = dspark.M3DSparkAttention(atom_config, config, None, layer_num=60)

    def views(pool, row):
        return to_page16_shuffle(*pool.kv_views(row), *pool.scale_views(row))

    received = _cut_into_tp4(attn.kv, views)
    assert received == [{1.0}, {2.0}, {3.0}, {4.0}]


@pytest.mark.parametrize(
    "target, asked, pool_dtype",
    [
        ("fp4", None, "bf16"),  # fp4 has no draft layout
        ("fp8", None, "fp8"),
        ("fp8", "bf16", "bf16"),  # --spec-decode-kv-cache-dtype, either way round
        ("bf16", "fp8", "fp8"),
    ],
)
def test_an_eagle3_draft_attention_is_built_at_the_dtype_of_its_pool(
    target, asked, pool_dtype
):
    """The draft's attention reads its dtype off the config it is built with and its
    pool is built at `draft_kv_dtype`: one value; the target's config keeps its own."""
    # eagle_proposer pulls aiter in through atom.distributed.pcp_utils
    import atom.spec_decode.eagle_proposer as mod

    spec = SimpleNamespace(method="eagle3", draft_model_hf_config=SimpleNamespace())
    spec.draft_kv_dtype = resolve_draft_kv_dtype(target, own_pool=True, requested=asked)
    assert spec.draft_kv_dtype == pool_dtype
    p = mod.EagleProposer.__new__(mod.EagleProposer)
    p.speculative_config, p.runner = spec, SimpleNamespace()
    p.config = SimpleNamespace(
        kv_cache_dtype=target,
        hf_config=SimpleNamespace(num_hidden_layers=3),
        compilation_config=CompilationConfig(),
    )
    seen = {}

    def model_class(cfg, layer_offset):
        seen["dtype"] = cfg.kv_cache_dtype
        return object()

    orig, mod.draft_kv_builder = mod.draft_kv_builder, lambda runner, hf, model: None
    try:
        p._build_draft_model(model_class)
    finally:
        mod.draft_kv_builder = orig

    assert seen == {"dtype": pool_dtype} and p.config.kv_cache_dtype == target
