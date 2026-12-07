# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import importlib
import sys

import pytest
from atomrl.weight_sync import hooks

PATCH = """
calls = []


def patch():
    calls.append(1)
"""


@pytest.fixture
def patch_module(tmp_path, monkeypatch):
    def write(name, source=PATCH):
        (tmp_path / f"{name}.py").write_text(source)
        sys.modules.pop(name, None)
        return name

    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(hooks, "_applied", set())
    return write


def test_apply_calls_each_hook_once_per_process(patch_module):
    name = patch_module("weight_sync_hook_once")
    hooks.apply([f"{name}:patch"])
    hooks.apply([f"{name}:patch"])
    assert importlib.import_module(name).calls == [1]


def test_identity_changes_with_the_hook_source(patch_module):
    name = patch_module("weight_sync_hook_src")
    before = hooks.identity([f"{name}:patch"])
    patch_module(name, PATCH + "\n__version__ = '2'\n")
    after = hooks.identity([f"{name}:patch"])
    assert before[0]["hook"] == after[0]["hook"] == f"{name}:patch"
    assert before[0]["source"] != after[0]["source"]
    assert (before[0]["version"], after[0]["version"]) == (None, "2")


@pytest.mark.parametrize("bad", ["no_function", ":patch", "module:"])
def test_hooks_must_name_a_module_and_function(bad):
    with pytest.raises(ValueError, match="module:function"):
        hooks.apply([bad])
