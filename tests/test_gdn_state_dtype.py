# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Qwen3.5/3.8 GDN temporal-state dtype follows the checkpoint's mamba_ssm_dtype."""

from types import SimpleNamespace

import pytest
import torch

gdn_attn = pytest.importorskip("atom.model_ops.attentions.gdn_attn")
GDNStateMixin = gdn_attn.GDNStateMixin


def _qwen35_gdn_builder(checkpoint_dtype):
    builder = object.__new__(GDNStateMixin)
    builder.model_runner = SimpleNamespace(
        config=SimpleNamespace(
            torch_dtype=torch.bfloat16,
            hf_config=SimpleNamespace(
                model_type="qwen3_5_text",
                mamba_ssm_dtype=checkpoint_dtype,
            ),
        )
    )
    return builder


@pytest.mark.parametrize(
    ("checkpoint_dtype", "expected"),
    [("float32", torch.float32), ("bfloat16", torch.bfloat16)],
)
def test_qwen35_gdn_state_dtype_follows_checkpoint(checkpoint_dtype, expected):
    assert _qwen35_gdn_builder(checkpoint_dtype)._state_dtypes() == (
        torch.bfloat16,
        expected,
    )


def test_qwen35_gdn_state_dtype_defaults_to_model_dtype_when_undeclared():
    assert _qwen35_gdn_builder(None)._state_dtypes() == (
        torch.bfloat16,
        torch.bfloat16,
    )


def test_qwen35_gdn_state_dtype_rejects_unknown_name():
    with pytest.raises(ValueError, match="mamba_ssm_dtype"):
        _qwen35_gdn_builder("float16")._state_dtypes()
