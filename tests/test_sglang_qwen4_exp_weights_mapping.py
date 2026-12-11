# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The SGLang Qwen4Exp wrapper must hand the loader Native's name rewrites.

`atom/model_loader/loading_core.py` builds its `CheckpointNameRewriter` from
`getattr(model, "weights_mapping", {})` on the model class SGLang instantiated
-- the wrapper, not the wrapped `atom_lm`. A wrapper that only exposes
`packed_modules_mapping` therefore loses the stacked-expert rewrites
(`experts.gate_up_proj` -> `experts.w13_weight`, `experts.down_proj` ->
`experts.w2_weight`), and every routed expert of a BF16 checkpoint is dropped
silently: the server still comes up healthy and emits garbage.

The FP8 checkpoints are unaffected -- they name each expert individually and go
through `get_expert_mapping()` -- which is why this only ever showed up on BF16.

The wrapper module imports SGLang and AITER at module scope, and the CPU job
has neither, so importing it there would skip the file -- and a file of skips
cannot fail when the wrapper fix is removed. The attribute contract is a class
lookup, though, so the import runs here against stand-ins (`aiter_stub` for
AITER's enums, `_sglang_stand_in` for SGLang's names) and the checks run on
every host. A GPU host keeps the real modules: the stand-ins are installed
only where the import fails.
"""

import importlib
import importlib.abc
import importlib.util
import sys
from contextlib import contextmanager
from types import ModuleType
from unittest.mock import MagicMock

import pytest
from aiter_stub import atom_without_aiter


class _SglangStandInLoader(importlib.abc.Loader):
    """A module that answers any name with a `MagicMock`, so the wrapper's
    `from sglang... import X` resolves without the real SGLang."""

    def create_module(self, spec):
        return None

    def exec_module(self, module: ModuleType) -> None:
        module.__file__ = f"<test stand-in for {module.__name__}>"
        module.__path__ = []

        def resolve(attribute: str):
            value = MagicMock(name=f"{module.__name__}.{attribute}")
            setattr(module, attribute, value)
            return value

        module.__getattr__ = resolve


class _SglangStandInFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "sglang" or fullname.startswith("sglang."):
            return importlib.util.spec_from_loader(
                fullname, _SglangStandInLoader(), is_package=True
            )
        return None


@contextmanager
def _sglang_stand_in():
    """SGLang's names, from the stand-in when SGLang is not installed.

    Installed only around the import: `sys.modules` and the stand-in's
    attributes go back afterwards, so a later test file that imports the
    wrapper against a real SGLang is not handed this one's mocks.
    """
    try:
        importlib.import_module("sglang")
    except ImportError:
        pass
    else:
        yield
        return

    saved = {
        name: module
        for name, module in sys.modules.items()
        if name == "sglang" or name.startswith("sglang.")
    }
    finder = _SglangStandInFinder()
    sys.meta_path.insert(0, finder)
    try:
        yield
    finally:
        sys.meta_path.remove(finder)
        for name in list(sys.modules):
            if name == "sglang" or name.startswith("sglang."):
                sys.modules.pop(name, None)
        sys.modules.update(saved)


@pytest.fixture(scope="module")
def wrapper_module():
    with _sglang_stand_in(), atom_without_aiter() as load:
        yield load("atom.plugin.sglang.models.qwen4_exp")


@pytest.fixture(scope="module")
def wrapper(wrapper_module):
    """The wrapper class, imported against the stand-ins where the stack is
    absent -- on a GPU host, the real modules.

    A host whose AITER predates a name Native imports leaves `_NativeQwen4Exp`
    None, and the wrapper then mirrors `getattr(None, "weights_mapping", {})`:
    an empty map that reads here as the bug this file is about. Say which
    happened instead of blaming the wrapper.
    """
    native = wrapper_module._NativeQwen4Exp
    assert native is not None, (
        "Native Qwen4Exp did not import, so the wrapper had nothing to mirror: "
        f"{wrapper_module._NATIVE_IMPORT_ERROR!r}. Fix the AITER/ATOM pair on "
        "this host; the wrapper's attribute contract is not what failed."
    )
    return wrapper_module.Qwen4ExpForConditionalGeneration


STACKED_EXPERT_REWRITES = {
    ".mlp.experts.gate_up_proj": ".mlp.experts.w13_weight",
    ".mlp.experts.down_proj": ".mlp.experts.w2_weight",
}


def test_wrapper_exposes_native_weights_mapping(wrapper):
    assert hasattr(wrapper, "weights_mapping"), (
        "the plugin wrapper must mirror Native's weights_mapping; without it "
        "stacked BF16 expert tensors are silently dropped"
    )


def test_stacked_expert_rewrites_reach_the_loader(wrapper):
    mapping = getattr(wrapper, "weights_mapping", {})
    for source, target in STACKED_EXPERT_REWRITES.items():
        assert (
            mapping.get(source) == target
        ), f"{source} must rewrite onto {target}, got {mapping.get(source)!r}"


@pytest.fixture
def rewriter(wrapper):
    """The loader's own rewriter, built the way `loading_core` builds it: from
    the attribute on the class SGLang instantiated."""
    from atom.model_loader.weight_names import CheckpointNameRewriter

    return CheckpointNameRewriter(
        weights_mapping=getattr(wrapper, "weights_mapping", {}),
        num_hidden_layers=40,
    )


def test_rewriter_renames_bf16_expert_tensors(rewriter):
    """The real loader path: a BF16 checkpoint name becomes a parameter name."""
    cases = {
        "model.language_model.layers.0.mlp.experts.gate_up_proj": "model.layers.0.mlp.experts.w13_weight",
        "model.language_model.layers.7.mlp.experts.down_proj": "model.layers.7.mlp.experts.w2_weight",
    }
    for checkpoint_name, expected in cases.items():
        assert rewriter.rewrite(checkpoint_name) == expected


def test_rewriter_keeps_per_expert_fp8_names(rewriter):
    """FP8 names have no `experts.`-stacked form and must pass through."""
    name = "model.language_model.layers.0.mlp.experts.3.gate_proj.weight"
    rewritten = rewriter.rewrite(name)
    assert rewritten is not None
    assert ".w13_weight" not in rewritten
    assert ".w2_weight" not in rewritten
