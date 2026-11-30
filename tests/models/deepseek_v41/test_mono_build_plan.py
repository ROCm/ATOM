# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""V4.1 mono's build plan (``mono.build_plan``) from the HF config equals the
one from the model that config builds: a harness keys its builds as the runner
deploys them. The model is DeepSeek-V4.1-Flash's real topology on the meta
device, its attention modules (indexers, compressors) real."""

import os
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("aiter")
pytest.importorskip("flydsl")

from atom.config import DSparkConfig, get_hf_config
from atom.model_ops.deepseek_v41.index_plane import FP4_MFMA
from atom.models.deepseek_v41 import attention, dspark, model
from atom.models.deepseek_v41.mono import build_plan as bp
from atom.models.deepseek_v41.mono import contract

FLASH = "/mnt/DeepSeek-V4.1-Flash"

TARGET_DEPLOYS = [
    bp.Deploy(tp=4, max_model_len=1 << 20, aux_ids=(1, 21, 41)),
    bp.Deploy(
        tp=8, kv_fp8=True, index_fp4=True, index_layout=FP4_MFMA,
        max_model_len=1 << 20, aux_ids=(1, 21, 41),
    ),
    bp.Deploy(tp=2, check=True, timeline=True, max_model_len=65536),
    bp.Deploy(tp=4, custom_gather=False, debug=True, max_model_len=65536),
    bp.Deploy(
        tp=1, dp=8, ep_on=True, mega=True, kv_fp8=True, index_fp4=True,
        index_layout=FP4_MFMA, max_model_len=1 << 20,
    ),
    bp.Deploy(tp=1, dp=2, kv_fp8=True, max_model_len=65536),
]  # fmt: skip
DRAFT_DEPLOYS = [
    bp.Deploy(tp=4, kv_fp8=True, embed_peer=True),
    bp.Deploy(tp=1, dp=8, ep_on=True, mega=True, kv_fp8=True),
    bp.Deploy(tp=2, debug=True),
]


@pytest.fixture
def flash_config():
    if not os.path.exists(os.path.join(FLASH, "config.json")):
        pytest.skip(f"{FLASH}/config.json not readable")
    return get_hf_config(FLASH)


@pytest.fixture
def real_attention(single_rank, unallocated_moe, monkeypatch):
    """The model's constructors as ``unallocated_moe`` leaves them, but every
    layer's attention the real one (its indexer and compressor modules) and
    no engine config to read."""
    monkeypatch.setattr(model.Block, "attention_cls", attention.Attention)
    monkeypatch.setattr(dspark.DraftBlock, "attention_cls", dspark.DraftAttention)
    monkeypatch.setattr(
        model,
        "get_current_atom_config",
        lambda: SimpleNamespace(index_cache_layout=None),
    )
    return model, dspark


def test_target_plan_from_config_is_the_models(flash_config, real_attention):
    model, _ = real_attention
    with torch.device("meta"):
        target = model.DeepseekV41ForCausalLM(flash_config, max_length=32)
    for deploy in TARGET_DEPLOYS:
        from_config = bp.of_target_config(flash_config, deploy)
        assert from_config == bp.of_target(target, deploy), deploy
    # a FULL layer's compressor is served (the config entry's assumption)
    plan = bp.of_target_config(flash_config, TARGET_DEPLOYS[0])
    assert any(shape.compress_ratio for shape in plan.layers)
    assert plan.compress_eps


def test_draft_plan_from_config_is_the_models(flash_config, real_attention):
    _, dspark = real_attention
    engine = SimpleNamespace(
        hf_config=flash_config,
        max_model_len=32,
        online_quant_config=None,
        max_num_seqs=4,
        dspark=DSparkConfig(),
    )
    with torch.device("meta"):
        draft = dspark.DeepseekV41DSpark(engine)
    for deploy in DRAFT_DEPLOYS:
        assert bp.of_draft_config(flash_config, deploy) == bp.of_draft(
            draft, deploy
        ), deploy


@pytest.mark.parametrize("deploy", TARGET_DEPLOYS[:2])
def test_placed_plan_keys_every_width(flash_config, deploy):
    plan = bp.of_target_config(flash_config, deploy).with_scratch_placed()
    assert plan.with_scratch_placed() == plan
    assert plan.scratch_bytes > 0
    for s in (1, 6, 24, plan.max_rows):
        keys = plan.layer_keys(s)
        assert len(keys) == len(plan.layers)
        post = plan.post_key(s)
        assert post.tokens == s and post.diag_off == plan.diag_off
        for (key, ratio), build in plan.fused_builds(s).items():
            assert build.pre == key and build.compress_ratio == ratio


def test_the_contract_checks_every_deployed_width(flash_config):
    """``contract.deployed_jobs``: every deployment's target and draft builds at
    each width it runs (the draft's whole blocks), and a refusal where a plan
    runs none of the widths asked."""
    sizes = [6, 12, 24, 48]
    jobs = contract.deployed_jobs(flash_config, sizes)
    tokens = {
        key.tokens if hasattr(key, "tokens") else key.pre.tokens for _, key in jobs
    }
    assert tokens <= set(sizes) | {5, 10, 20, 40}
    assert {5, 6, 48} <= tokens
    with pytest.raises(RuntimeError, match="runs no width"):
        contract.deployed_jobs(flash_config, [64])
