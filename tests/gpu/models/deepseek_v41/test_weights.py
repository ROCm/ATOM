# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The V4.1 model's packed-module rules against the checkpoint schema, and the
draft's expert mapping; both modules build AITER-backed layers. The schema, the
checkpoint reader and the shard maps are checked in
tests/models/deepseek_v41/test_weights.py."""

import itertools
from types import SimpleNamespace

import pytest

from atom.config import get_hf_config
from atom.models.deepseek_v41.weights import checkpoint_schema
from tests.models.deepseek_v41.reference import FIXTURES


def test_packed_rules_claim_exactly_their_own_checkpoint_tensors():
    """Every fusion rule is a substring match, so state which names it takes.

    `attn.wkv` and `attn.compressor.wkv` differ only in what sits between
    `attn.` and `.wkv`, and `attn.wq_a` differs from `attn.wq_b` in one
    character. The loader takes the first rule whose key is a substring and
    stops looking, so a rule that reaches one tensor too far does not fail --
    it loads that tensor into the wrong half of a fused parameter.
    """
    from atom.models.deepseek_v41.model import DeepseekV41ForCausalLM

    schema = checkpoint_schema(get_hf_config(str(FIXTURES)))
    rules = DeepseekV41ForCausalLM.packed_modules_mapping
    claims = {key: {name for name in schema if key in name} for key in rules}
    for left, right in itertools.combinations(rules, 2):
        assert not claims[left] & claims[right], (left, right)
    for key, names in claims.items():
        assert names, key
        # The key must land on a whole module path, not inside one: every name
        # it claims has to end with the key plus one tensor suffix.
        for name in names:
            assert name.rsplit(".", 1)[0].endswith(key), (key, name)
    # `layers.{i}.attn.wq_a` and `attn.wkv` for the 40 backbone layers and the
    # 3 draft stages, weight and scale each.
    assert len(claims["attn.wq_a"]) == len(claims["attn.wkv"]) == 86
    # The two near misses, named rather than left to a set that came out empty:
    # the compressor's own BF16 `wkv` (no scale), and the query's second half.
    assert "layers.2.attn.compressor.wkv.weight" in schema
    assert "layers.2.attn.compressor.wkv.weight" not in claims["attn.wkv"]
    assert "layers.2.attn.wq_b.weight" in schema
    assert "layers.2.attn.wq_b.weight" not in claims["attn.wq_a"]


@pytest.mark.parametrize("fused", [True, False])
def test_draft_expert_mapping_covers_a_fused_shared_expert(fused):
    from atom.models.deepseek_v41.dspark import DeepseekV41DSpark

    draft = SimpleNamespace(
        config=SimpleNamespace(dspark_n_routed_experts=128, n_shared_experts=1),
        disable_fused_shared_loading=not fused,
    )
    mapping = DeepseekV41DSpark.get_expert_mapping(draft)
    expert_ids = {expert_id for _, _, expert_id, _ in mapping}
    assert expert_ids == set(range(129 if fused else 128))
