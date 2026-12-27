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
    """Arm the admission guard on each vLLM input processor serving DFlash2.

    The plugin registers before vLLM has a config, so the speculative config
    is read where vLLM builds its input processor: one serving a DFlash2 draft
    gets the guard in front of its ``process_inputs``, any other keeps vLLM's
    own method, untouched on every request. The guard is set before vLLM's
    ``__init__`` runs, because that binds ``self.process_inputs`` into the
    async path (``process_inputs_async``) AsyncLLM takes for raw prompts.
    """
    from vllm.exceptions import VLLMValidationError
    from vllm.v1.engine.input_processor import InputProcessor

    original_init = InputProcessor.__init__
    if getattr(original_init, _PATCH_MARKER, False):
        return False

    def __init__(self, vllm_config, *args, **kwargs):
        speculative_config = vllm_config.speculative_config
        if is_dflash2_speculative_config(speculative_config):
            process_inputs = self.process_inputs

            def guarded_process_inputs(request_id, prompt, *args, **kwargs):
                try:
                    validate_dflash2_prompt(speculative_config, prompt)
                except ValueError as exc:
                    raise VLLMValidationError(str(exc)) from None
                return process_inputs(request_id, prompt, *args, **kwargs)

            self.process_inputs = guarded_process_inputs
        original_init(self, vllm_config, *args, **kwargs)

    setattr(__init__, _PATCH_MARKER, True)
    InputProcessor.__init__ = __init__
    return True
