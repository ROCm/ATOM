# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import pytest

from atom.plugin.vllm.dflash2_input_processor import validate_dflash2_prompt


@pytest.mark.parametrize(
    "prompt",
    [
        {"type": "multimodal", "mm_kwargs": {"image": object()}},
        {"decoder_prompt": {"type": "multimodal", "mm_placeholders": {"image": [1]}}},
        {"multi_modal_data": {"image": object()}},
    ],
)
def test_vllm_dflash2_refuses_multimodal_prompt_before_engine(prompt):
    with pytest.raises(ValueError, match="text-only"):
        validate_dflash2_prompt(prompt)


def test_vllm_dflash2_admits_text():
    validate_dflash2_prompt({"type": "token", "prompt_token_ids": [1]})


def test_vllm_dflash2_long_text_admission_does_not_scan_tokens():
    class Tokens(list):
        def __len__(self):
            return 1_000_000

        def __iter__(self):
            raise AssertionError("text token rows must not be recursively scanned")

    validate_dflash2_prompt({"type": "token", "prompt_token_ids": Tokens()})
