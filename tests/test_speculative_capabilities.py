# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from types import SimpleNamespace

from aiter_stub import atom_under_stubs
from dflash2_profile_fixtures import dflash2_profile_configs

from atom.config import SpeculativeConfig, spec_uses_block_drafter
from atom.spec_decode.block_drafter import (
    DFLASH2_BLOCK_DRAFTER,
    DSPARK_BLOCK_DRAFTER,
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


def test_real_dflash2_config_registers_profile_and_proposer():
    draft, _target = dflash2_profile_configs("qwen38")
    spec = SpeculativeConfig(
        method="dflash",
        model="draft",
        num_speculative_tokens=7,
        draft_model_hf_config=draft,
    )

    with atom_under_stubs() as load:
        factory = load("atom.spec_decode.factory")
        proposer = load("atom.spec_decode.dspark_proposer")

        assert spec.block_drafter_profile is DFLASH2_BLOCK_DRAFTER
        assert (
            factory.drafter_class(SimpleNamespace(speculative_config=spec))
            is proposer.DFlash2Proposer
        )
