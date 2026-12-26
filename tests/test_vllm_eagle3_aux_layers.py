# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Which aux layers the vLLM plugin arms on an EAGLE3-style target.

Parsed rather than imported: ``atom.plugin.vllm.model_wrapper`` needs vLLM,
which the CPU lane does not have, and ``tests/plugin`` runs in no lane.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

MODEL_WRAPPER = (
    Path(__file__).resolve().parents[1]
    / "atom"
    / "plugin"
    / "vllm"
    / "model_wrapper.py"
)


def _resolve():
    tree = ast.parse(MODEL_WRAPPER.read_text(encoding="utf-8"))
    cls = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef) and node.name == "ATOMModelBase"
    )
    method = next(
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_resolve_eagle3_aux_hidden_state_layers"
    )
    namespace: dict = {}
    exec(  # noqa: S102 - execute only AST nodes from this repository's source.
        compile(ast.Module([method], []), str(MODEL_WRAPPER), "exec"), namespace
    )
    return namespace[method.name]


def _wrapper(configured):
    def model_default():
        raise AssertionError("the model default must not be read")

    return SimpleNamespace(
        atom_config=SimpleNamespace(
            speculative_config=SimpleNamespace(eagle3_aux_layer_ids=configured)
        ),
        model=SimpleNamespace(get_eagle3_aux_hidden_state_layers=model_default),
    )


@pytest.mark.parametrize(
    "configured, default, expected",
    [
        ([2, 9], (5, 19, 33), (2, 9)),
        ([], (5, 19, 33), (5, 19, 33)),
    ],
    ids=["configured-ids-win", "profile-default"],
)
def test_configured_ids_then_the_profile_default(configured, default, expected):
    assert _resolve()(_wrapper(configured), default) == expected


def test_the_model_default_without_configured_ids_or_profile():
    wrapper = _wrapper([])
    wrapper.model.get_eagle3_aux_hidden_state_layers = lambda: [2, 30, 57]
    assert _resolve()(wrapper) == (2, 30, 57)
