# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM's own engine loads a V4.1 DSpark draft with the draft's routed
experts, as the SGLang wrapper does, on the GPU-less CI (through
`tests/aiter_stub.py`).

The draft's config is the checkpoint's and names the target's 384 routed
experts; the loader puts a fused shared expert in the slot after the routed
experts it is told about, so with 384 the draft's slot 128 never loaded."""

from types import SimpleNamespace

import pytest
from aiter_stub import atom_under_stubs


@pytest.fixture(scope="module")
def modules():
    with atom_under_stubs() as load:
        yield load("atom.spec_decode.drafter"), load("atom.spec_decode.dspark_proposer")


def _load(modules, monkeypatch, hf_config):
    drafter_module, proposer_module = modules
    drafter = object.__new__(proposer_module.DSparkProposer)
    drafter.model = object()
    drafter.config = SimpleNamespace(model="target-checkpoint", load_dummy=False)
    drafter.speculative_config = SimpleNamespace(
        method="dspark",
        model="draft-checkpoint",
        draft_model_hf_config=hf_config,
        use_dspark_with_draft=lambda: False,
    )
    seen = []

    def load_model(model, checkpoint, config, dummy, is_mtp):
        seen.append(config)
        return set()

    monkeypatch.setattr(drafter_module, "load_model", load_model)
    drafter.load_weights()
    return seen[0]


def test_v41_dspark_draft_loads_with_its_own_routed_experts(modules, monkeypatch):
    draft = SimpleNamespace(n_routed_experts=384, dspark_n_routed_experts=128)
    loaded = _load(modules, monkeypatch, draft)
    assert loaded.n_routed_experts == 128
    # The shared draft config keeps the target's count for its other readers.
    assert draft.n_routed_experts == 384


def test_other_drafts_load_with_their_config_as_is(modules, monkeypatch):
    draft = SimpleNamespace(n_routed_experts=256)
    assert _load(modules, monkeypatch, draft) is draft
