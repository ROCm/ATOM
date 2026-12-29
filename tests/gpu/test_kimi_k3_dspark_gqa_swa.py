# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Unit tests for the released Kimi-K3.1 DSpark draft
(``Inferact/Kimi-K3.1-Pro-DSpark`` @ e4e6e626) that import the aiter/triton
stack: the model hooks.

Config flattening and attention-flavor resolution are
tests/test_kimi_k3_dspark_gqa_swa.py.
"""

from atom.model_loader.weight_names import CheckpointNameRewriter
from atom.models import kimi_k3_dspark_gqa as m
from atom.spec_decode import drafter


def test_swa_draft_taps_the_running_prefix_and_loads_the_released_names():
    """No aggregate tap: the proposer falls back to the running prefix. The
    checkpoint's names load as the RadixArk draft's do."""
    cls = m.KimiK3DSparkGQASWA
    assert cls.target_aux_capture_spec is None
    assert m.KimiK3DSparkGQA.target_aux_capture_spec is not None
    assert cls.decoder_layer_cls.attention_cls is m.KimiK3DSparkGQASWAAttention
    registry = next(
        v
        for v in vars(drafter).values()
        if isinstance(v, dict) and "K3DSparkGQAModel" in v
    )
    assert registry["K3DSparkGQASWAModel"].endswith("KimiK3DSparkGQASWA")
    rewriter = CheckpointNameRewriter(
        weights_mapper=cls.weights_mapper,
        skip_weight_prefixes=cls.skip_weight_prefixes,
        spec_decode=True,
        num_hidden_layers=5,
    )
    assert rewriter.rewrite("norm.weight") == "final_norm.weight"
    for name in ("fc.weight", "hidden_norm.weight", "markov_head.markov_w2.weight"):
        assert rewriter.rewrite(name) == name
    assert rewriter.rewrite("confidence_head.proj.bias") is None
