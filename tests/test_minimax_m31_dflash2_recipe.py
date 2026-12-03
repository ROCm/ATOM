# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "recipes" / "MiniMax-M3.1-DFlash2.md"


def _text() -> str:
    return RECIPE.read_text(encoding="utf-8")


def test_recipe_names_exact_public_target_and_drafts():
    text = _text()
    assert 'TARGET_MODEL="MiniMaxAI/MiniMax-M3.1-Flash"' in text
    assert 'DFLASH_MODEL="incoai/MiniMax-M3.1-Flash-DFlash2"' in text
    assert 'DSPARK_MODEL="${TARGET_DIR}/dspark"' in text


def test_recipe_has_target_only_dspark7_and_dflash7_launches():
    text = _text()
    assert "### Target-only" in text
    assert "### DSpark7 baseline" in text
    assert "### DFlash2-7" in text
    assert "--tensor-parallel-size 4" in text
    assert "--method dspark" in text
    assert '--draft-model "${DSPARK_MODEL}"' in text
    assert "--method dflash" in text
    assert '--draft-model "${DFLASH_MODEL}"' in text
    assert text.count("--num-speculative-tokens 7") >= 2
    assert "--spec-decode-kv-cache-dtype fp8" in text


def test_recipe_defines_unmeasured_five_task_acceptance_comparison():
    text = _text()
    for task in ("GSM8K", "MATH-500", "HumanEval", "MBPP", "MT-Bench"):
        assert task in text
    assert "/debug/mtp_stats" in text
    assert "average_tokens_per_forward" in text
    assert "acceptance_rate" in text
    assert "target-only" in text
    assert "same prompts" in text
    assert "No ATOM result has been measured yet" in text
    assert "5.18" not in text
    assert "4.62" not in text


def test_recipe_records_tp4_topk32_candidate_payload_not_full_vocab():
    text = _text()
    assert "[56, 32, 2]" in text
    assert "57,344" in text
    assert "[56, 200064]" in text
    assert "22,407,168" in text


def test_recipe_pins_complete_real_tp4_lifecycle_matrix():
    text = _text()
    assert "ATOM_RUN_MINIMAX_M31_DFLASH2_TP4_INTEGRATION=1" in text
    assert 'ATOM_MINIMAX_M31_TARGET_MODEL="${TARGET_MODEL}"' in text
    assert 'ATOM_MINIMAX_M31_DFLASH2_MODEL="${DFLASH_MODEL}"' in text
    assert "for draft_kv in bf16 fp8" in text
    assert "for width in 1 3 7" in text
    assert 'for accepted in $(seq 0 "${width}") real' in text
    assert 'ATOM_MINIMAX_M31_DFLASH2_WIDTH="${width}"' in text
    assert 'ATOM_MINIMAX_M31_DFLASH2_DRAFT_KV_DTYPE="${draft_kv}"' in text
    assert 'ATOM_MINIMAX_M31_DFLASH2_ACCEPTED_DRAFTS="${accepted}"' in text
    assert "test_vllm_minimax_m31_dflash2_tp4_integration.py" in text
    assert "deployment gate, not a measured result" in text
    assert "vLLM owns the TP4 workers" in text
