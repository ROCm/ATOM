# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "recipes" / "Kimi-K3.1-DFlash2.md"


def _text() -> str:
    return RECIPE.read_text(encoding="utf-8")


def test_recipe_names_exact_public_target_and_draft():
    text = _text()
    assert 'TARGET_MODEL="moonshotai/Kimi-K3.1-Pro"' in text
    assert 'DFLASH_MODEL="RadixArk/Kimi-K3.1-Dflash2-Preview"' in text


def test_recipe_serves_the_kimi_target_settings_at_tp8_dcp8():
    text = _text()
    for arg in (
        "-tp 8",
        "--decode-context-parallel-size 8",
        "--kv_cache_dtype bf16",
        "--index-cache-dtype fp8",
        "--block-size 128",
    ):
        assert arg in text
    assert "ATOM_ENABLE_REPLAYSSM=1" in text


def test_recipe_launches_dflash2_losslessly_at_both_published_widths():
    text = _text()
    assert "### Target-only" in text
    assert "--method dflash" in text
    assert '--draft-model "${DFLASH_MODEL}"' in text
    assert "--num-speculative-tokens 7" in text
    assert "`--num-speculative-tokens 4`" in text
    assert "--spec-decode-kv-cache-dtype bf16" in text
    assert "ATOM_SPEC_LOSSLESS_SAMPLING=1" in text


def test_recipe_reports_all_five_tasks():
    text = _text()
    for task in ("GSM8K", "MATH-500", "HumanEval", "MBPP", "MT-Bench"):
        assert f"| {task} |" in text
