# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
# EPLB finds its MoE layers by `FusedMoE.layer_id` (collect_ep_moe_layers); the
# Kimi-K3 MoE block must pass its checkpoint layer. Read from the source so the
# check needs no AITER build.

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "atom/models/kimi_k3/model.py"


def _tree():
    return ast.parse(SRC.read_text())


def test_k3_moe_block_passes_layer_id():
    block = next(
        n
        for n in ast.walk(_tree())
        if isinstance(n, ast.ClassDef) and n.name == "KimiSparseMoeBlock"
    )
    calls = [
        n
        for n in ast.walk(block)
        if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "FusedMoE"
    ]
    assert len(calls) == 1
    kw = {k.arg: k.value for k in calls[0].keywords}
    assert "layer_id" in kw
    assert ast.unparse(kw["layer_id"]) == "_extract_layer_idx(prefix)"

