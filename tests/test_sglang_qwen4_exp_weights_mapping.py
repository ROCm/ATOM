# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The SGLang Qwen4Exp wrapper must hand the loader Native's name rewrites.

`atom/model_loader/loading_core.py` builds its `CheckpointNameRewriter` from
`getattr(model, "weights_mapping", {})` on the model class SGLang instantiated
-- the wrapper, not the wrapped `atom_lm`. A wrapper that only exposes
`packed_modules_mapping` therefore loses the stacked-expert rewrites
(`experts.gate_up_proj` -> `experts.w13_weight`, `experts.down_proj` ->
`experts.w2_weight`), and every routed expert of a BF16 checkpoint is dropped
silently: the server still comes up healthy and emits garbage.

The FP8 checkpoints are unaffected -- they name each expert individually and go
through `get_expert_mapping()` -- which is why this only ever showed up on BF16.

No GPU needed: this is the attribute contract, not a forward pass.
"""

import pytest

# The wrapper module imports sglang *and* aiter at module scope
# (`from aiter.dist.parallel_state import ...`), so guarding only sglang
# would still break collection on a CPU runner that has SGLang but no AITER.
pytest.importorskip("sglang")
pytest.importorskip("aiter")

from atom.plugin.sglang.models.qwen4_exp import (
    Qwen4ExpForConditionalGeneration as Wrapper,
)

STACKED_EXPERT_REWRITES = {
    ".mlp.experts.gate_up_proj": ".mlp.experts.w13_weight",
    ".mlp.experts.down_proj": ".mlp.experts.w2_weight",
}


def test_wrapper_exposes_native_weights_mapping():
    assert hasattr(Wrapper, "weights_mapping"), (
        "the plugin wrapper must mirror Native's weights_mapping; without it "
        "stacked BF16 expert tensors are silently dropped"
    )


def test_stacked_expert_rewrites_reach_the_loader():
    mapping = getattr(Wrapper, "weights_mapping", {})
    for source, target in STACKED_EXPERT_REWRITES.items():
        assert (
            mapping.get(source) == target
        ), f"{source} must rewrite onto {target}, got {mapping.get(source)!r}"


def test_rewriter_renames_bf16_expert_tensors():
    """The real loader path: a BF16 checkpoint name becomes a parameter name."""
    from atom.model_loader.weight_names import CheckpointNameRewriter

    rewriter = CheckpointNameRewriter(
        weights_mapping=getattr(Wrapper, "weights_mapping", {}),
        num_hidden_layers=40,
    )

    cases = {
        "model.language_model.layers.0.mlp.experts.gate_up_proj": "model.layers.0.mlp.experts.w13_weight",
        "model.language_model.layers.7.mlp.experts.down_proj": "model.layers.7.mlp.experts.w2_weight",
    }
    for checkpoint_name, expected in cases.items():
        assert rewriter.rewrite(checkpoint_name) == expected


def test_rewriter_keeps_per_expert_fp8_names():
    """FP8 names have no `experts.`-stacked form and must pass through."""
    from atom.model_loader.weight_names import CheckpointNameRewriter

    rewriter = CheckpointNameRewriter(
        weights_mapping=getattr(Wrapper, "weights_mapping", {}),
        num_hidden_layers=40,
    )
    name = "model.language_model.layers.0.mlp.experts.3.gate_proj.weight"
    rewritten = rewriter.rewrite(name)
    assert rewritten is not None
    assert ".w13_weight" not in rewritten
    assert ".w2_weight" not in rewritten
