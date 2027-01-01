# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""The shared DSpark draft base, `atom/models/dspark_draft.py`, against the
drafts that import aiter at load: Kimi-K3 DSpark (MLA and GQA) and MiniMax-M3.1
DSpark. The base's own tests are tests/test_dspark_draft.py.

The drafts are imported inside the tests: aiter probes the GPU arch at import,
so a module-level import would fail collection on a host without a visible
GPU."""

import importlib

import pytest
from test_dspark_draft import (
    _old_gqa_block_backbone,
    check_the_default_block_backbone,
    check_the_layer_writes_at_the_slots_it_is_handed,
)

from atom.models.dspark_draft import DSparkDraftModel


@pytest.mark.parametrize(
    "module, layer",
    [("atom.models.kimi_k3_dspark", "K3DSparkDecoderLayer")],
)
def test_the_draft_layer_writes_at_the_slots_it_is_handed(module, layer):
    check_the_layer_writes_at_the_slots_it_is_handed(
        getattr(importlib.import_module(module), layer)
    )


def _gqa_rope_positions():
    from atom.models.kimi_k3_dspark_gqa import KimiK3DSparkGQA

    return KimiK3DSparkGQA.rope_positions


@pytest.mark.parametrize(
    "hook, old_body",
    [pytest.param(_gqa_rope_positions, _old_gqa_block_backbone, id="k3_gqa")],
)
def test_the_default_block_backbone_is_each_drafts_old_body(hook, old_body):
    """Kimi-K3 DSpark GQA's own rope hook against its old body."""
    check_the_default_block_backbone(hook(), old_body)


@pytest.mark.parametrize(
    "module, cls",
    [
        ("atom.models.kimi_k3_dspark", "KimiK3DSpark"),
        ("atom.models.kimi_k3_dspark_gqa", "KimiK3DSparkGQA"),
        ("atom.models.minimax_m3.dspark", "MiniMaxM3DSpark"),
    ],
)
def test_the_standalone_drafts_run_the_default_block_backbone(module, cls):
    draft_cls = getattr(importlib.import_module(module), cls)
    assert draft_cls.block_backbone is DSparkDraftModel.block_backbone
