# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Unit tests for the released Kimi-K3.1 DSpark draft
(``Inferact/Kimi-K3.1-Pro-DSpark`` @ e4e6e626, a speculators checkpoint).

Config flattening runs on CPU; the model hooks need the aiter/triton stack.
The window ring and its read are tested in `test_dspark_window_ring.py`.
"""

import copy
import json

import pytest
from conftest import gpu_stack_import

# The checkpoint's config.json at e4e6e626, less `auto_map` and
# `speculators_config`, which nothing reads.
RELEASED = {
    "architectures": ["DSparkDraftModel"],
    "aux_hidden_state_layer_ids": [76, 80, 84, 88, 92],
    "block_size": 7,
    "confidence_head_with_markov": True,
    "draft_vocab_size": 163840,
    "dtype": "bfloat16",
    "enable_confidence_head": True,
    "full_attention_causal": True,
    "markov_head_type": "vanilla",
    "markov_rank": 512,
    "mask_token_id": 163839,
    "sample_from_anchor": True,
    "sliding_window_non_causal": False,
    "speculators_model_type": "dspark",
    "speculators_version": "0.9.0a331",
    "target_hidden_size": None,
    "tie_word_embeddings": False,
    "transformer_layer_config": {
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 163584,
        "eos_token_id": 163586,
        "head_dim": 64,
        "hidden_act": "silu",
        "hidden_size": 7168,
        "initializer_range": 0.02,
        "intermediate_size": 14336,
        "layer_types": ["sliding_attention"] * 5,
        "max_position_embeddings": 1048576,
        "max_window_layers": 28,
        "model_type": "qwen3",
        "num_attention_heads": 96,
        "num_hidden_layers": 5,
        "num_key_value_heads": 16,
        "pad_token_id": 163839,
        "rms_norm_eps": 1e-05,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "sliding_window": 2048,
        "tie_word_embeddings": False,
        "use_cache": True,
        "use_sliding_window": True,
        "vocab_size": 163840,
    },
}


def _released(**overrides):
    cfg = copy.deepcopy(RELEASED)
    layer = overrides.pop("layer", {})
    cfg.update(overrides)
    cfg["transformer_layer_config"].update(layer)
    return cfg


def _flat(**overrides):
    from atom.config import flatten_speculators_dspark_config

    return flatten_speculators_dspark_config(_released(**overrides))


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------


def test_released_config_flattens_to_the_swa_draft():
    """The nested layer geometry comes up to the top, the DSpark fields stay,
    and the aux ids, which count the embedding as hidden state 0, become the
    target layers 75..91 -- the same taps as the preview's."""
    hf = _flat()
    assert hf.architectures == ["K3DSparkGQASWAModel"]
    assert hf.target_layer_ids == [75, 79, 83, 87, 91]
    assert (hf.num_attention_heads, hf.num_key_value_heads, hf.head_dim) == (96, 16, 64)
    assert (hf.hidden_size, hf.intermediate_size, hf.num_hidden_layers) == (
        7168,
        14336,
        5,
    )
    assert hf.sliding_window == 2048
    assert hf.rope_parameters == {"rope_theta": 10000.0, "rope_type": "default"}
    assert hf.max_position_embeddings == 1048576
    assert (hf.mask_token_id, hf.markov_rank, hf.markov_head_type) == (
        163839,
        512,
        "vanilla",
    )
    assert hf.sample_from_anchor is True
    assert getattr(hf, "kv_lora_rank", None) is None


def test_flattened_config_normalizes_like_the_other_standalone_drafts():
    from atom.config import SpeculativeConfig

    hf = _flat()
    SpeculativeConfig.hf_config_override(hf, model_path=None)
    assert hf.architectures == ["K3DSparkGQASWAModel"]
    assert hf.dspark_target_layer_ids == [75, 79, 83, 87, 91]
    assert hf.dspark_noise_token_id == 163839
    assert hf.dspark_markov_rank == 512
    assert hf.dspark_with_draft is True
    # As for the other standalone drafts, --num-speculative-tokens sizes the block.
    assert getattr(hf, "dspark_block_size", None) is None
    SpeculativeConfig.hf_config_override(hf, model_path=None)
    assert hf.architectures == ["K3DSparkGQASWAModel"]


def test_get_hf_config_flattens_a_speculators_checkpoint_dir(tmp_path):
    """Read off disk without AutoConfig, whose `auto_map` class would import
    the `speculators` package."""
    from atom.config import get_hf_config

    cfg = _released(auto_map={"": "config.DSparkSpeculatorConfig"})
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    hf = get_hf_config(str(tmp_path), trust_remote_code=True)
    assert hf.architectures == ["K3DSparkGQASWAModel"]
    assert hf.target_layer_ids == [75, 79, 83, 87, 91]


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"sliding_window_non_causal": True}, "non-causal"),
        ({"layer": {"is_causal": False}}, "non-causal"),
        (
            {"layer": {"layer_types": ["sliding_attention"] * 4 + ["full_attention"]}},
            "every layer sliding",
        ),
        ({"layer": {"sliding_window": None}}, "sliding_window"),
        ({"sample_from_anchor": False}, "bonus-token anchor"),
        ({"markov_head_type": "gated"}, "markov_head_type"),
    ],
)
def test_a_speculators_draft_atom_does_not_run_is_refused(overrides, match):
    with pytest.raises(ValueError, match=match):
        _flat(**overrides)


def test_explicit_causality_overrides_the_sliding_default():
    """`transformer_layer_config.is_causal` wins over
    `sliding_window_non_causal`, as in speculators."""
    hf = _flat(sliding_window_non_causal=True, layer={"is_causal": True})
    assert hf.architectures == ["K3DSparkGQASWAModel"]


def test_the_swa_draft_resolves_to_mha():
    """No latent rank: an MHA draft with a pool of its own, as the RadixArk
    draft, though its model_type is the `qwen3` a target could carry."""
    selector = gpu_stack_import("atom.utils.selector")
    assert selector.attn_family(_flat()) is selector.Family.MHA


# --------------------------------------------------------------------------
# Model hooks (GPU stack)
# --------------------------------------------------------------------------


def test_swa_draft_taps_the_running_prefix_and_loads_the_released_names():
    """No aggregate tap: the proposer falls back to the running prefix. The
    checkpoint's names load as the RadixArk draft's do."""
    from atom.model_loader.weight_names import CheckpointNameRewriter

    m = gpu_stack_import("atom.models.kimi_k3_dspark_gqa")
    cls = m.KimiK3DSparkGQASWA
    assert cls.target_aux_capture_spec is None
    assert m.KimiK3DSparkGQA.target_aux_capture_spec is not None
    assert cls.decoder_layer_cls.attention_cls is m.KimiK3DSparkGQASWAAttention
    drafter = gpu_stack_import("atom.spec_decode.drafter")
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


def test_the_swa_draft_sizes_its_ring_from_the_engine_config(monkeypatch):
    """Built by the proposer (`_build_draft_model`) from its copy of the engine
    config, whose `hf_config` is the draft's own, the draft still gets the
    target's ring: sized from the engine config, whose target is Kimi."""
    import types

    import torch
    from aiter_stub import atom_without_aiter

    import atom.config
    from atom.config import CompilationConfig

    # aiter's fp8 dtype, without aiter.
    monkeypatch.setattr(
        atom.config, "kv_cache_torch_dtype", lambda d: torch.float8_e4m3fn
    )
    draft_hf = _flat()
    spec = types.SimpleNamespace(
        method="dspark",
        draft_model_hf_config=draft_hf,
        num_speculative_tokens=5,
        draft_kv_dtype="fp8",
        use_dspark_with_draft=lambda: True,
    )
    engine = types.SimpleNamespace(
        speculative_config=spec,
        tensor_parallel_size=8,
        hf_config=types.SimpleNamespace(model_type="kimi_linear", num_hidden_layers=3),
        kv_cache_block_size=64,
        kv_cache_dtype="fp8",
        compilation_config=CompilationConfig(),
        dspark=types.SimpleNamespace(draft_window_state=False),
        max_num_seqs=4,
    )
    monkeypatch.setattr(atom.config, "_current_atom_config", engine)
    draft = types.SimpleNamespace(
        layers=[None] * 5, config=types.SimpleNamespace(sliding_window=2048)
    )
    attn = types.SimpleNamespace(num_kv_heads=2, head_dim=64)
    built = {}
    with atom_without_aiter() as load:
        m = load("atom.models.kimi_k3_dspark_gqa")
        proposer = load("atom.spec_decode.dspark_proposer")
        from atom.spec_decode import draft_kv

        monkeypatch.setattr(m, "DSparkGQAWindowBlockAttention", lambda *a, **kw: kw)
        monkeypatch.setattr(draft_kv, "draft_kv_builder", lambda *a: None)

        def build(config, layer_offset):
            built["hf"] = config.hf_config
            built["kw"] = m.KimiK3DSparkGQASWA._build_block_attn(draft, config, attn)
            return draft

        p = proposer.DSparkProposer.__new__(proposer.DSparkProposer)
        p.speculative_config, p.config, p.runner = spec, engine, types.SimpleNamespace()
        assert p._build_draft_model(build) is draft
    assert built["hf"] is draft_hf
    kw = built["kw"]
    assert draft.window_ring.ring_tokens == 2176
    assert (kw["window"], kw["page_tokens"], kw["block_rows"]) == (2048, 64, 5)
