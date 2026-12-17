# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Request-admission guard for vLLM DFlash2 deployments."""

from __future__ import annotations

from collections.abc import Mapping

from atom.plugin.vllm.dflash2_target import is_dflash2_speculative_config

_PATCH_MARKER = "_atom_dflash2_request_admission"


_MULTIMODAL_FIELDS = (
    "multi_modal_data",
    "multimodal_data",
    "mm_kwargs",
    "mm_placeholders",
)
_PROMPT_PART_FIELDS = ("encoder_prompt", "decoder_prompt", "prompt")


def _prompt_part_is_multimodal(value) -> bool:
    return isinstance(value, Mapping) and (
        value.get("type") == "multimodal"
        or any(value.get(field) for field in _MULTIMODAL_FIELDS)
    )


def _has_multimodal_input(prompt) -> bool:
    """Inspect only vLLM's fixed prompt envelope, never token contents."""
    if not isinstance(prompt, Mapping):
        return False
    return _prompt_part_is_multimodal(prompt) or any(
        _prompt_part_is_multimodal(prompt.get(field)) for field in _PROMPT_PART_FIELDS
    )


def validate_dflash2_prompt(speculative_config, prompt) -> None:
    """Reject DFlash2 multimodal input before an EngineCore request is made."""
    if is_dflash2_speculative_config(speculative_config) and _has_multimodal_input(
        prompt
    ):
        raise ValueError(
            "DFlash2 is text-only; use the non-speculative target for multimodal input"
        )


def apply_vllm_dflash2_input_processor_patch() -> bool:
    """Install the admission guard on vLLM's frontend input processor."""
    from vllm.exceptions import VLLMValidationError
    from vllm.v1.engine.input_processor import InputProcessor

    original = InputProcessor.process_inputs
    if getattr(original, _PATCH_MARKER, False):
        return False

    def process_inputs(self, request_id, prompt, *args, **kwargs):
        try:
            validate_dflash2_prompt(self.speculative_config, prompt)
        except ValueError as exc:
            raise VLLMValidationError(str(exc)) from None
        return original(self, request_id, prompt, *args, **kwargs)

    setattr(process_inputs, _PATCH_MARKER, True)
    InputProcessor.process_inputs = process_inputs
    return True
