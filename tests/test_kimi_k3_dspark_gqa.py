# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors
"""Unit tests for the Kimi-K3 DSpark GQA draft (RadixArk/Kimi-K3-DSpark, a
SpecForge DFlash checkpoint), the part that runs without the GPU stack.

Covers the things that decide whether the draft is even reachable, and that no
amount of GPU bring-up would localize:

- config normalization: the arch rename and the nested ``dflash_config`` lift
- attention-flavor resolution: the draft must resolve to MHA and own a KV pool
- KV-pool geometry: the DCP head-sharding invariant that makes a DCP8 step
  additive rather than a rewrite

The draft's rope, pool binding, aggregate capture, the builder's draft slots
and the block read import the aiter/triton stack: they are
tests/gpu/test_kimi_k3_dspark_gqa.py.

The checkpoint these mirror is ``RadixArk/Kimi-K3-DSpark``: a 5-layer Qwen3-style
GQA draft (64 q / 16 kv heads, head_dim 64) for the Kimi-K3 MLA+KDA target.
"""

import types

import pytest
import torch

from atom.config import SpeculativeConfig
from atom.model_ops.attentions.mha_kv_pool import MhaKvPool
from atom.utils import selector


def radixark_cfg(**overrides):
    """The RadixArk checkpoint's config.json, as transformers hands it over."""
    cfg = types.SimpleNamespace(
        architectures=["DSparkDraftModel"],
        model_type="qwen3",
        block_size=7,
        dflash_config={
            "mask_token_id": 163824,
            "target_layer_ids": [7, 23, 51, 67, 83],
        },
        head_dim=64,
        hidden_size=7168,
        intermediate_size=14336,
        num_attention_heads=64,
        num_hidden_layers=5,
        num_key_value_heads=16,
        num_target_layers=93,
        markov_rank=256,
        markov_head_type="vanilla",
        enable_confidence_head=True,
        vocab_size=163840,
        max_position_embeddings=1048576,
        rms_norm_eps=1e-05,
        rope_parameters={
            "rope_type": "yarn",
            "factor": 16.0,
            "original_max_position_embeddings": 65536,
            "rope_theta": 10000.0,
        },
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    cfg.update = lambda d: [setattr(cfg, k, v) for k, v in d.items()]
    return cfg


# --------------------------------------------------------------------------
# Config normalization
# --------------------------------------------------------------------------


def test_gqa_draft_config_normalize():
    """DSparkDraftModel -> K3DSparkGQAModel, normalized like the other standalone
    DSpark drafts."""
    hf = radixark_cfg()
    SpeculativeConfig.hf_config_override(hf, model_path=None)

    # Renamed away from the generic SpecForge string, which every SpecForge
    # DFlash checkpoint carries.
    assert hf.architectures == ["K3DSparkGQAModel"]

    # Lifted out of the nested dflash_config onto the canonical names.
    assert hf.dspark_target_layer_ids == [7, 23, 51, 67, 83]
    assert hf.dspark_noise_token_id == 163824
    assert hf.dspark_markov_rank == 256
    assert hf.dspark_with_draft is True

    # No block width: as for the K3 MLA draft, --num-speculative-tokens sets it.
    assert getattr(hf, "dspark_block_size", None) is None

    # num_target_layers is the TARGET's depth, not the aux-tap count. The fusion
    # width is len(target_layer_ids); sizing off 93 would be a 93/5 overshoot.
    assert hf.num_target_layers == 93
    assert len(hf.dspark_target_layer_ids) == 5


def test_qwen3_dspark_official_config_normalize():
    """The official DeepSeek Qwen3 draft lifts its top-level DSpark fields."""
    from atom.config import SpeculativeConfig

    hf = types.SimpleNamespace(
        architectures=["Qwen3DSparkModel"],
        model_type="qwen3",
        block_size=7,
        target_layer_ids=[1, 9, 17, 25, 33],
        mask_token_id=151669,
        markov_rank=256,
        hidden_size=4096,
        vocab_size=151936,
        num_hidden_layers=5,
        num_attention_heads=32,
        num_key_value_heads=8,
    )
    hf.update = lambda d: [setattr(hf, k, v) for k, v in d.items()]

    SpeculativeConfig.hf_config_override(hf, model_path=None)

    assert hf.dspark_block_size == 7
    assert hf.dspark_target_layer_ids == [1, 9, 17, 25, 33]
    assert hf.dspark_noise_token_id == 151669
    assert hf.dspark_markov_rank == 256
    assert hf.dspark_with_draft is True


@pytest.mark.parametrize(
    "block_size",
    [
        pytest.param(None, id="missing"),
        pytest.param(7.5, id="non-integral"),
        pytest.param(0, id="non-positive"),
        pytest.param(-1, id="negative"),
    ],
)
def test_qwen3_dspark_rejects_invalid_block_size(block_size):
    """The official checkpoint must declare a positive integral block width."""
    from atom.config import SpeculativeConfig

    fields = {
        "architectures": ["Qwen3DSparkModel"],
        "model_type": "qwen3",
        "target_layer_ids": [1, 9, 17, 25, 33],
        "mask_token_id": 151669,
        "markov_rank": 256,
    }
    if block_size is not None:
        fields["block_size"] = block_size
    hf = types.SimpleNamespace(**fields)
    hf.update = lambda d: [setattr(hf, k, v) for k, v in d.items()]

    with pytest.raises(
        ValueError, match=r"Qwen3 DSpark.*block_size.*positive integer"
    ):
        SpeculativeConfig.hf_config_override(hf, model_path=None)


@pytest.mark.parametrize(
    ("target_overrides", "message"),
    [
        ({"hidden_size": 2048}, "hidden_size"),
        ({"vocab_size": 151935}, "vocab_size"),
        ({"num_hidden_layers": 33}, "target_layer_ids"),
    ],
)
def test_qwen3_dspark_rejects_incompatible_target(target_overrides, message):
    """Clear target/draft geometry mismatches fail during config construction."""
    from atom.config import _validate_dspark_draft_compatibility

    target = types.SimpleNamespace(
        **{
            "hidden_size": 4096,
            "vocab_size": 151936,
            "num_hidden_layers": 36,
            **target_overrides,
        }
    )
    draft = types.SimpleNamespace(
        architectures=["Qwen3DSparkModel"],
        dspark_block_size=7,
        dspark_target_layer_ids=[1, 9, 17, 25, 33],
        hidden_size=4096,
        vocab_size=151936,
    )
    spec = types.SimpleNamespace(
        draft_model_hf_config=draft,
        num_speculative_tokens=7,
    )

    with pytest.raises(ValueError, match=message):
        _validate_dspark_draft_compatibility(target, spec)


def test_qwen3_dspark_accepts_runtime_length_below_training_block_size():
    """Runtime DSpark length need not equal the checkpoint's training width."""
    from atom.config import _validate_dspark_draft_compatibility

    target = types.SimpleNamespace(
        hidden_size=4096,
        vocab_size=151936,
        num_hidden_layers=36,
    )
    draft = types.SimpleNamespace(
        architectures=["Qwen3DSparkModel"],
        dspark_block_size=7,
        dspark_target_layer_ids=[1, 9, 17, 25, 33],
        hidden_size=4096,
        vocab_size=151936,
    )
    spec = types.SimpleNamespace(
        draft_model_hf_config=draft,
        num_speculative_tokens=6,
    )

    _validate_dspark_draft_compatibility(target, spec)


def test_config_construction_runs_qwen3_dspark_compatibility_hook(monkeypatch):
    """Real Config construction rejects an incompatible target before loading."""
    from atom import config as config_module
    from atom.config import Config

    target = types.SimpleNamespace(
        architectures=["Qwen3ForCausalLM"],
        model_type="qwen3",
        hidden_size=2048,
        vocab_size=151936,
        num_hidden_layers=36,
    )
    monkeypatch.setattr(config_module, "get_hf_config", lambda *a, **kw: target)
    draft = types.SimpleNamespace(
        architectures=["Qwen3DSparkModel"],
        dspark_block_size=7,
        dspark_target_layer_ids=[1, 9, 17, 25, 33],
        hidden_size=4096,
        vocab_size=151936,
    )
    spec = types.SimpleNamespace(
        synthetic_acceptance_rates=None,
        draft_model_hf_config=draft,
        num_speculative_tokens=6,
    )

    with pytest.raises(ValueError, match="Qwen3 DSpark draft hidden_size"):
        Config(model="unused-local-config", speculative_config=spec)


def test_gqa_draft_config_normalize_is_idempotent():
    """A second override keeps the DSpark GQA draft and its normalized fields."""
    hf = radixark_cfg()
    SpeculativeConfig.hf_config_override(hf, model_path=None)
    model_type = hf.model_type
    SpeculativeConfig.hf_config_override(hf, model_path=None)

    assert hf.architectures == ["K3DSparkGQAModel"]
    assert hf.dspark_target_layer_ids == [7, 23, 51, 67, 83]
    assert hf.model_type == model_type


def test_gqa_draft_does_not_capture_the_k3_dspark_checkpoint():
    """The MLA K3-DSpark draft keeps its own route and gains no block size."""
    hf = types.SimpleNamespace(
        architectures=["K3DSparkModel"],
        model_type="k3_dspark",
        target_layer_ids=[2, 23, 47, 71, 89],
        mask_token_id=163837,
        markov_rank=256,
        kv_lora_rank=512,
    )
    hf.update = lambda d: [setattr(hf, k, v) for k, v in d.items()]
    SpeculativeConfig.hf_config_override(hf, model_path=None)

    assert hf.architectures == ["K3DSparkModel"]
    assert hf.dspark_target_layer_ids == [2, 23, 47, 71, 89]
    assert hf.dspark_noise_token_id == 163837
    assert hf.dspark_with_draft is True
    # This checkpoint records no width; the block is --num-speculative-tokens.
    assert getattr(hf, "dspark_block_size", None) is None


def test_gqa_draft_without_dflash_config_is_refused():
    """A `DSparkDraftModel` without the `dflash_config` fields fails
    normalization, as any standalone DSpark draft missing `target_layer_ids`
    does."""
    hf = radixark_cfg(dflash_config=None)
    with pytest.raises(ValueError, match="target_layer_ids"):
        SpeculativeConfig.hf_config_override(hf, model_path=None)


def test_gqa_draft_plain_qwen3_target_is_untouched():
    """model_type qwen3 is a legitimate TARGET type and must not be routed."""
    hf = types.SimpleNamespace(
        architectures=["Qwen3ForCausalLM"],
        model_type="qwen3",
        num_hidden_layers=64,
    )
    hf.update = lambda d: [setattr(hf, k, v) for k, v in d.items()]
    SpeculativeConfig.hf_config_override(hf, model_path=None)

    assert hf.architectures == ["Qwen3ForCausalLM"]
    assert getattr(hf, "dspark_with_draft", False) is False


# --------------------------------------------------------------------------
# Attention flavor
# --------------------------------------------------------------------------


def test_gqa_draft_resolves_to_mha_not_mla():
    """No kv_lora_rank -> MHA family.

    This is the fork that hands the draft a sibling KV pool instead of binding
    it into the target's latent rows, and it is decided by SHAPE (the absence of
    a latent rank), not by a model-type list -- so it must hold for a draft
    whose model_type is the same `qwen3` a target could carry.

    Kept off `get_attn_backend`, which reads the GPU arch through rocminfo.
    """
    assert selector.attn_family(radixark_cfg()) is selector.Family.MHA
    # The MLA draft it sits beside must still resolve the other way.
    assert (
        selector.attn_family(
            types.SimpleNamespace(model_type="k3_dspark", kv_lora_rank=512)
        )
        is not selector.Family.MHA
    )


# --------------------------------------------------------------------------
# KV pool geometry
# --------------------------------------------------------------------------


def _pool(block_size, world_size, kv_dtype=None, blocks_per_entry=1):
    hf = radixark_cfg()
    return MhaKvPool.from_hf_config(
        hf,
        world_size=world_size,
        kv_dtype=kv_dtype or torch.float8_e4m3fn,
        layers=5,
        block_size=block_size,
        blocks_per_entry=blocks_per_entry,
        flash_layout=True,
    )


@pytest.mark.parametrize("tp,dcp", [(8, 1), (8, 2), (8, 8)])
def test_gqa_draft_pool_footprint_is_dcp_invariant(tp, dcp):
    """A wider entry over fewer blocks is the same per-rank footprint.

    The draft is NOT in the dcp group: its KV heads are sharded by the full TP
    world size whatever `-dcp` says, and every rank holds the whole token axis.
    What moves with dcp is the ENTRY: one target block id addresses
    `block_size * dcp` global positions, so the pool is built with
    `blocks_per_entry = dcp` -- `entry_bytes` grows by dcp while the number of
    entries a request needs falls by dcp.

    This pins the arithmetic; `test_gqa_draft_pool_entry_is_dcp_blocks`
    (tests/gpu/test_kimi_k3_dspark_gqa.py) pins that `draft_kv_builder` builds
    this geometry.
    """
    pool = _pool(block_size=128, world_size=tp, blocks_per_entry=dcp)

    # Full TP, every dcp: 16 KV heads over 8 ranks is 2 each.
    assert pool.num_kv_heads == 16 // tp
    assert pool.entry_tokens == 128 * dcp

    # A sequence of SEQ global tokens needs SEQ/(128*dcp) entries, each
    # `dcp` times as wide. 163840 B is the one-block cost at 2 KV heads
    # (5 layers x {k,v} x 2 heads x 64 head_dim x 128 tokens x 1 B, and not a
    # byte of field alignment); the product below is what must not move.
    # (163840 / 128 = 1280 B per token per rank.)
    seq = 128 * 8 * 4
    entries = seq // (128 * dcp)
    assert pool.entry_bytes * entries == 163840 * (seq // 128), (
        f"per-rank draft KV moved with dcp: {pool.entry_bytes} B/entry x "
        f"{entries} entries at dcp={dcp}"
    )
