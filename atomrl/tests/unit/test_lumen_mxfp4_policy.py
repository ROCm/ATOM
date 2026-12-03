# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The device-independent MXFP4 decisions: which weights, which GEMM, which warning."""

from __future__ import annotations

import logging

import pytest
import torch
from atomrl.lumen.mxfp4_policy import (
    MXFP4QuantWeightSelectionConfig,
    check_mxfp4_selection_hits,
    classify_mxfp4_weight,
    coerce_mxfp4_quant_weight_selection,
    invalidate_mxfp4_weight_caches,
    mxfp4_asm_eligible,
    mxfp4_wgrad_target_rows,
    validate_mxfp4_options,
    warn_mxfp4_bf16_fallback,
)

POLICY = "atomrl.lumen.mxfp4_policy"

# --------------------------------------------------------------- selection


def test_default_selection_is_all_linear():
    selection = MXFP4QuantWeightSelectionConfig()

    assert selection.is_default
    assert selection.mode == "all_linear"


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"mode": "explicit"}, ValueError, "non-empty when mode='explicit'"),
        (
            {"include_quant_weight": ["*.q_proj.weight"]},
            ValueError,
            "only valid when mode='explicit'",
        ),
        (
            {"mode": "explicit", "include_quant_weight": "*.q_proj.weight"},
            TypeError,
            "not a single string",
        ),
        ({"exclude_quant_weight": [""]}, ValueError, "non-empty strings"),
        ({"mode": "some"}, ValueError, "'all_linear' or 'explicit'"),
    ],
)
def test_selection_rejects_what_it_cannot_mean(kwargs, error, message):
    with pytest.raises(error, match=message):
        MXFP4QuantWeightSelectionConfig(**kwargs)


def test_coerce_accepts_a_mapping_or_an_instance():
    from_mapping = coerce_mxfp4_quant_weight_selection(
        {"mode": "explicit", "include_quant_weight": ["*.o_proj.weight"]}
    )
    assert from_mapping.include_quant_weight == ("*.o_proj.weight",)
    assert coerce_mxfp4_quant_weight_selection(from_mapping) is from_mapping
    with pytest.raises(TypeError):
        coerce_mxfp4_quant_weight_selection(["*.o_proj.weight"])


def test_exclude_wins_over_include():
    selection = MXFP4QuantWeightSelectionConfig(
        mode="explicit",
        include_quant_weight=("layers.*.weight",),
        exclude_quant_weight=("layers.0.*",),
    )

    assert classify_mxfp4_weight("layers.0.o_proj.weight", selection) == (
        "excluded",
        ("layers.0.*",),
    )
    assert classify_mxfp4_weight("layers.1.o_proj.weight", selection) == (
        "selected",
        ("layers.*.weight",),
    )


def test_explicit_mode_leaves_unmatched_weights_unselected():
    selection = MXFP4QuantWeightSelectionConfig(
        mode="explicit", include_quant_weight=("*.o_proj.weight",)
    )

    assert classify_mxfp4_weight("layers.0.q_b_proj.weight", selection) == (
        "unselected",
        (),
    )


def test_all_linear_selects_everything_not_excluded():
    selection = MXFP4QuantWeightSelectionConfig(exclude_quant_weight=("lm_head.*",))

    assert classify_mxfp4_weight("layers.3.gate_proj.weight", selection) == (
        "selected",
        (),
    )
    assert classify_mxfp4_weight("lm_head.weight", selection)[0] == "excluded"


def test_unmatched_include_pattern_raises():
    selection = MXFP4QuantWeightSelectionConfig(
        mode="explicit",
        include_quant_weight=("*.o_proj.weight", "*.typo_proj.weight"),
    )

    with pytest.raises(ValueError, match=r"\*\.typo_proj\.weight"):
        check_mxfp4_selection_hits(
            selection,
            include_hits={"*.o_proj.weight": 2, "*.typo_proj.weight": 0},
            exclude_hits={},
        )


def test_unmatched_exclude_pattern_only_warns(caplog):
    selection = MXFP4QuantWeightSelectionConfig(exclude_quant_weight=("*.nothing",))

    with caplog.at_level(logging.WARNING, logger=POLICY):
        check_mxfp4_selection_hits(
            selection, include_hits={}, exclude_hits={"*.nothing": 0}
        )

    assert "*.nothing" in caplog.text


# ------------------------------------------------------------------ options


def test_options_accept_only_the_known_values():
    validate_mxfp4_options(wgrad_padding="block", gemm_backend="triton")
    validate_mxfp4_options(wgrad_padding="power2", gemm_backend="static")
    with pytest.raises(ValueError, match="wgrad_padding"):
        validate_mxfp4_options(wgrad_padding="tile", gemm_backend="triton")
    with pytest.raises(ValueError, match="gemm_backend"):
        validate_mxfp4_options(wgrad_padding="block", gemm_backend="asm")


@pytest.mark.parametrize(
    ("rows", "padding", "target"),
    [
        (1, "block", 32),
        (33, "block", 64),
        (1, "power2", 256),
        (257, "power2", 512),
        (4096, "power2", 4096),
        (4097, "power2", 8192),
    ],
)
def test_wgrad_target_rows(rows, padding, target):
    assert mxfp4_wgrad_target_rows(rows, padding) == target


# ---------------------------------------------------------------------- ASM

_O_PROJ = {
    "arch": "gfx950",
    "n": 7168,
    "k": 8192,
    "b_bytes": 7168 * 8192 // 2,
    "tuned_kernel": "_ZN5aiter42f4gemm_bf16_per1x32Fp4_BpreShuffle_256x256E",
}


def test_asm_takes_a_large_tuned_gemm_on_gfx950():
    assert mxfp4_asm_eligible(**_O_PROJ)


@pytest.mark.parametrize(
    "change",
    [
        {"arch": "gfx942"},
        {"n": 7176},
        {"k": 8200},
        {"tuned_kernel": None},
        {"tuned_kernel": "triton_x"},
        {"tuned_kernel": "flydsl_x"},
        {"b_bytes": 12288 * 1536 // 2},
    ],
)
def test_asm_needs_every_condition(change):
    assert not mxfp4_asm_eligible(**{**_O_PROJ, **change})


# ----------------------------------------------------------- BF16 fallback


def test_fallback_warning_is_once_per_layer_shape(monkeypatch, caplog):
    monkeypatch.setattr(f"{POLICY}._FALLBACK_WARNED", set())

    with caplog.at_level(logging.WARNING, logger=POLICY):
        assert warn_mxfp4_bf16_fallback(
            "wgrad", m=100, n=7168, k=8192, reason="K not a multiple of 32"
        )
        assert not warn_mxfp4_bf16_fallback(
            "wgrad", m=300, n=7168, k=8192, reason="K not a multiple of 32"
        )
        assert warn_mxfp4_bf16_fallback(
            "dgrad", m=100, n=7168, k=8192, reason="K not a multiple of 32"
        )
        assert warn_mxfp4_bf16_fallback(
            "wgrad", m=100, n=1536, k=8192, reason="K not a multiple of 32"
        )

    lines = [r.getMessage() for r in caplog.records]
    assert len(lines) == 3
    assert lines[0] == (
        "MXFP4 BF16 fallback: wgrad GEMM (M=100, N=7168, K=8192) runs in BF16: "
        "K not a multiple of 32"
    )


# ------------------------------------------------------------- weight cache


def test_invalidate_clears_module_and_parameter_caches():
    linear = torch.nn.Linear(4, 4)
    linear._mxfp4_w_cache = ("data", "scale")
    linear._mxfp4_w_cache_version = 3
    linear.weight._mxfp4_w_cache = ("data", "scale")
    linear.weight._mxfp4_w_cache_version = 3

    assert invalidate_mxfp4_weight_caches(linear) == 2
    for owner in (linear, linear.weight):
        assert not hasattr(owner, "_mxfp4_w_cache")
        assert not hasattr(owner, "_mxfp4_w_cache_version")
    assert invalidate_mxfp4_weight_caches([linear]) == 0
