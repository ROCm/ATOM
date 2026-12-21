# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from types import SimpleNamespace

import pytest
from aiter_stub import atom_under_stubs
from dflash2_profile_fixtures import dflash2_profile_configs
from transformers import PretrainedConfig

from atom.config import (
    SpeculativeConfig,
    spec_uses_block_drafter,
    tp_verdict_sync_needed,
)
from atom.spec_decode.block_drafter import (
    DFLASH2_BLOCK_DRAFTER,
    DSPARK_BLOCK_DRAFTER,
)


def _real_spec(method):
    """The `SpeculativeConfig` the CLI builds for ``method``'s shipped draft."""
    if method == "dflash":
        draft, _target = dflash2_profile_configs("qwen38")
    elif method == "dspark":
        draft = PretrainedConfig(
            architectures=["DSparkMiniMaxDraftModel"],
            model_type="minimax_m3",
            dspark_target_layer_ids=[1, 2],
            dspark_noise_token_id=0,
        )
    elif method == "eagle3":
        draft = PretrainedConfig(architectures=["LlamaForCausalLM"], model_type="llama")
    else:
        draft = PretrainedConfig(
            architectures=["DeepseekV3ForCausalLM"],
            model_type="deepseek_v3",
            num_nextn_predict_layers=1,
        )
    return SpeculativeConfig(
        method=method,
        model="draft",
        num_speculative_tokens=7 if method == "dflash" else 3,
        draft_model_hf_config=draft,
    )


def test_registered_speculative_capability_is_authoritative():
    spec = SimpleNamespace(block_drafter_profile=DFLASH2_BLOCK_DRAFTER)

    assert spec_uses_block_drafter(spec)


def test_non_block_and_absent_profiles_are_not_block_drafters():
    dspark = SimpleNamespace(block_drafter_profile=DSPARK_BLOCK_DRAFTER)
    dflash = SimpleNamespace(block_drafter_profile=DFLASH2_BLOCK_DRAFTER)
    mtp = SimpleNamespace(block_drafter_profile=None)

    assert spec_uses_block_drafter(dspark)
    assert spec_uses_block_drafter(dflash)
    assert not spec_uses_block_drafter(mtp)
    assert not spec_uses_block_drafter(None)


def test_only_dflash2_requests_tp_verdict_sync():
    assert DFLASH2_BLOCK_DRAFTER.needs_tp_verdict_sync
    assert not DSPARK_BLOCK_DRAFTER.needs_tp_verdict_sync


@pytest.mark.parametrize(
    "method, profile, proposer_class",
    [
        ("dflash", DFLASH2_BLOCK_DRAFTER, "DFlash2Proposer"),
        ("dspark", DSPARK_BLOCK_DRAFTER, "DSparkProposer"),
    ],
)
def test_real_config_registers_profile_and_proposer(method, profile, proposer_class):
    spec = _real_spec(method)

    with atom_under_stubs() as load:
        factory = load("atom.spec_decode.factory")
        proposer = load("atom.spec_decode.dspark_proposer")

        assert spec.block_drafter_profile is profile
        assert factory.drafter_class(
            SimpleNamespace(speculative_config=spec)
        ) is getattr(proposer, proposer_class)


@pytest.mark.parametrize("dcp", [False, True])
@pytest.mark.parametrize("method", ["dflash", "dspark", "mtp", "eagle3"])
def test_only_dcp_dflash2_syncs_the_tp_verdict(method, dcp):
    expected = dcp and method == "dflash"
    assert tp_verdict_sync_needed(_real_spec(method), dcp) is expected
