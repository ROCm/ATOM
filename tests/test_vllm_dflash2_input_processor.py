# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The DFlash2 admission guard reaches only input processors serving DFlash2."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest

from atom.plugin.vllm.dflash2_input_processor import (
    apply_vllm_dflash2_input_processor_patch,
)

_MULTIMODAL_PROMPT = {"type": "multimodal", "mm_kwargs": {"image": object()}}


class _VLLMValidationError(ValueError):
    pass


@pytest.fixture
def input_processor_cls(monkeypatch):
    """A stand-in for vLLM's InputProcessor: it keeps the speculative config,
    binds ``self.process_inputs`` into its async path in ``__init__`` as vLLM
    does (``make_async``), and returns the request it was given."""

    class InputProcessor:
        def __init__(self, vllm_config, renderer=None):
            self.speculative_config = vllm_config.speculative_config
            self.process_inputs_async = self.process_inputs

        def process_inputs(self, request_id, prompt, *args, **kwargs):
            return request_id, prompt

    exceptions = types.ModuleType("vllm.exceptions")
    exceptions.VLLMValidationError = _VLLMValidationError
    input_processor = types.ModuleType("vllm.v1.engine.input_processor")
    input_processor.InputProcessor = InputProcessor
    for name in ("vllm", "vllm.v1", "vllm.v1.engine"):
        package = types.ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    monkeypatch.setitem(sys.modules, exceptions.__name__, exceptions)
    monkeypatch.setitem(sys.modules, input_processor.__name__, input_processor)
    return InputProcessor


def _vllm_config(method, draft_architecture):
    return SimpleNamespace(
        speculative_config=SimpleNamespace(
            method=method,
            draft_model_config=SimpleNamespace(
                hf_config=SimpleNamespace(architectures=[draft_architecture])
            ),
        )
    )


def test_a_dflash2_input_processor_refuses_multimodal_requests(input_processor_cls):
    assert apply_vllm_dflash2_input_processor_patch()
    assert not apply_vllm_dflash2_input_processor_patch()
    processor = input_processor_cls(_vllm_config("dflash", "DFlash2DraftModel"))

    with pytest.raises(_VLLMValidationError, match="text-only"):
        processor.process_inputs("req-0", _MULTIMODAL_PROMPT)
    with pytest.raises(_VLLMValidationError, match="text-only"):
        processor.process_inputs_async("req-0", _MULTIMODAL_PROMPT)
    text_prompt = {"type": "token", "prompt_token_ids": [1]}
    assert processor.process_inputs("req-1", text_prompt) == ("req-1", text_prompt)

    # A caller may pass the config by keyword too.
    processor = input_processor_cls(
        vllm_config=_vllm_config("dflash", "DFlash2DraftModel")
    )
    with pytest.raises(_VLLMValidationError, match="text-only"):
        processor.process_inputs_async("req-2", _MULTIMODAL_PROMPT)


@pytest.mark.parametrize(
    "vllm_config",
    [
        SimpleNamespace(speculative_config=None),
        _vllm_config("dflash", "DFlashDraftModel"),
        _vllm_config("eagle3", "Eagle3LlamaModel"),
        SimpleNamespace(
            speculative_config=SimpleNamespace(method="suffix", draft_model_config=None)
        ),
    ],
    ids=["no-speculation", "vllm-dflash", "eagle3", "suffix"],
)
def test_other_input_processors_keep_vllms_process_inputs(
    input_processor_cls, vllm_config
):
    apply_vllm_dflash2_input_processor_patch()
    processor = input_processor_cls(vllm_config)

    assert "process_inputs" not in vars(processor)
    assert processor.process_inputs("req-0", _MULTIMODAL_PROMPT) == (
        "req-0",
        _MULTIMODAL_PROMPT,
    )
    assert processor.process_inputs_async("req-0", _MULTIMODAL_PROMPT) == (
        "req-0",
        _MULTIMODAL_PROMPT,
    )
