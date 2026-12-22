# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""MegatronNativeEngine's choice of TransformerEngine attention backend."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from atomrl.engine.training import megatron_native_engine as eng


def test_a_model_that_builds_its_own_config_refuses_the_te_backend():
    """DeepSeek-V3's and V4's builders make their own TransformerConfig; the
    option used to be dropped there without a word."""
    spec = SimpleNamespace(name="deepseek_v3", build_config=lambda *a, **kw: None)
    with pytest.raises(ValueError, match="deepseek_v3"):
        eng._te_attention_kwargs({"te_attention_backend": "fused"}, spec)
    assert eng._te_attention_kwargs({"te_attention_backend": "auto"}, spec) == {}


@pytest.mark.parametrize("key", ["apply_rope_fusion", "bias_activation_fusion"])
def test_a_model_that_builds_its_own_config_refuses_the_fusions(key):
    """DeepSeek-V3's and V4's builders do not read the fusion options either;
    they used to be dropped there with only a warning."""
    spec = SimpleNamespace(name="deepseek_v3", build_config=lambda *a, **kw: None)
    with pytest.raises(ValueError, match=f"{key}: deepseek_v3"):
        eng._fusion_kwargs({key: True}, spec)
    assert eng._fusion_kwargs({key: False}, spec) == {}
    generic = SimpleNamespace(name="qwen3", build_config=None)
    assert eng._fusion_kwargs({key: True}, generic) == {key: True}


def test_unset_or_auto_is_tes_own_choice():
    assert eng._te_attention_backend({}) is None
    assert eng._te_attention_backend({"te_attention_backend": None}) is None
    assert eng._te_attention_backend({"te_attention_backend": "auto"}) is None


def test_an_explicit_backend_is_passed_on():
    assert eng._te_attention_backend({"te_attention_backend": "fused"}) == "fused"
    assert eng._te_attention_backend({"te_attention_backend": "flash"}) == "flash"
