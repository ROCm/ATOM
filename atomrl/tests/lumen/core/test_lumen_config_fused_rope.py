# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

###############################################################################
#
# See LICENSE for license information.
###############################################################################

"""``LumenConfig.enable`` and the HuggingFace RoPE patch.

``fused_rope`` patches HF LLaMA's ``apply_rotary_pos_emb``. A Megatron model
rotates through the fused-RoPE import patch instead, and importing
transformers into a Megatron training process slows the MoE all-to-all
overlap (about 5% of the Qwen3-30B-A3B step), so ``enable`` skips the HF
patch for Megatron models and keeps it for everything else.
"""

import pytest
import torch
from atomrl.lumen.config import LumenConfig, _is_megatron_model
from torch import nn


def _module_in(package: str, name: str = "Fake") -> nn.Module:
    """An ``nn.Module`` whose class claims to live in *package*."""
    return type(name, (nn.Module,), {"__module__": package})()


class _Wrapper(nn.Module):
    """Stands in for ``DistributedDataParallel``: holds the model as ``.module``."""

    def __init__(self, inner: nn.Module):
        super().__init__()
        self.module = inner


class TestIsMegatronModel:
    def test_megatron_module(self):
        assert _is_megatron_model(_module_in("megatron.core.models.gpt.gpt_model"))

    def test_wrapped_megatron_module(self):
        inner = _module_in("megatron.core.models.gpt.gpt_model")
        assert _is_megatron_model(_Wrapper(inner))

    def test_plain_module_is_not_megatron(self):
        assert not _is_megatron_model(nn.Linear(2, 2))

    def test_hf_module_is_not_megatron(self):
        assert not _is_megatron_model(
            _module_in("transformers.models.llama.modeling_llama")
        )

    def test_wrapper_around_non_megatron_module(self):
        assert not _is_megatron_model(_Wrapper(nn.Linear(2, 2)))

    def test_module_name_must_start_with_megatron(self):
        # "not_megatron" or "atomrl.megatron" must not match.
        assert not _is_megatron_model(_module_in("atomrl.lumen.megatron.fake"))
        assert not _is_megatron_model(_module_in("not_megatron.core"))


@pytest.fixture
def hf_rope_calls(monkeypatch):
    """Record calls to ``_patch_hf_rope`` without importing transformers."""
    calls = []
    monkeypatch.setattr(
        LumenConfig, "_patch_hf_rope", staticmethod(lambda: calls.append(1))
    )
    return calls


class TestEnableFusedRope:
    def test_megatron_model_skips_the_hf_patch(self, hf_rope_calls):
        model = _module_in("megatron.core.models.gpt.gpt_model")
        LumenConfig(fused_rope=True).enable(model)
        assert hf_rope_calls == []

    def test_wrapped_megatron_model_skips_the_hf_patch(self, hf_rope_calls):
        model = _Wrapper(_module_in("megatron.core.models.gpt.gpt_model"))
        LumenConfig(fused_rope=True).enable(model)
        assert hf_rope_calls == []

    def test_other_models_still_get_the_hf_patch(self, hf_rope_calls):
        LumenConfig(fused_rope=True).enable(nn.Linear(2, 2))
        assert hf_rope_calls == [1]

    def test_no_patch_when_fused_rope_is_off(self, hf_rope_calls):
        LumenConfig(fused_rope=False).enable(nn.Linear(2, 2))
        assert hf_rope_calls == []

    def test_megatron_check_does_not_import_transformers(self):
        import sys

        had = "transformers" in sys.modules
        _is_megatron_model(_module_in("megatron.core.models.gpt.gpt_model"))
        if not had:
            assert "transformers" not in sys.modules
        assert torch is not None
