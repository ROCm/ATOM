# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "recipes" / "GLM-5.3-DFlash2.md"


def _text() -> str:
    return RECIPE.read_text(encoding="utf-8")


def test_recipe_uses_exact_public_pair_and_actual_tp4_fp8_target_recipe():
    text = _text()
    assert 'TARGET_MODEL="zai-org/GLM-5.3"' in text
    assert 'DFLASH_MODEL="incoai/GLM-5.3-DFlash2"' in text
    assert "--tensor-parallel-size 4" in text
    assert "--kv_cache_dtype fp8" in text
    assert "AITER_QUICK_REDUCE_QUANTIZATION=INT4" in text
    assert "AITER_USE_FLYDSL_MOE_SORTING=1" in text
    assert '"global_quant_config":"ptpc_fp8"' in text
    assert '"model.layers.*.mlp.experts":"per_block_fp8"' in text


def test_recipe_has_target_mtp3_mtp7_and_dflash7_arms():
    text = _text()
    for heading in (
        "### Target-only",
        "### Production MTP3",
        "### Width-matched MTP7",
        "### DFlash2-7",
    ):
        assert heading in text
    assert text.count("--method mtp") == 2
    assert "--method dflash" in text
    assert "--spec-decode-kv-cache-dtype bf16" in text
    assert "FP8 draft-KV variant" in text
    assert "No ATOM DFlash2 result has been measured yet" in text


def test_recipe_defines_five_task_metrics_and_state_validation():
    text = _text()
    for task in ("GSM8K", "MATH-500", "HumanEval", "MBPP", "MT-Bench"):
        assert task in text
    for metric in (
        "acceptance_rate",
        "average_tokens_per_forward",
        "per-position",
        "output tokens/s",
        "TPOT",
        "TTFT",
    ):
        assert metric in text
    assert "for width in 1 3 7" in text
    assert 'for accepted in $(seq 0 "${width}") real' in text
    assert "DSA index" in text
    assert "MLA" in text
    assert "prefix" in text
    assert "relocation" in text


def test_recipe_states_initial_refusals_and_exact_tp4_test():
    text = _text()
    for limit in (
        "PP1",
        "PCP1",
        "DCP1",
        "expert parallelism off",
        "TBO off",
        "mixed prefill/decode off",
        "KV transfer/offload off",
        "Mono off",
        "text-only",
    ):
        assert limit in text
    assert "test_vllm_glm53_dsa_dflash2_tp4_integration.py" in text
    assert "srun --gres=gpu:gfx950-mi355x:4" in text


def test_recipe_runs_full_bf16_fp8_forced_and_natural_state_matrix():
    text = _text()
    assert "for draft_kv in bf16 fp8" in text
    assert "for width in 1 3 7" in text
    assert 'for accepted in $(seq 0 "${width}") real' in text
    assert 'ATOM_GLM53_DSA_DFLASH2_WIDTH="${width}"' in text
    assert 'ATOM_GLM53_DSA_DFLASH2_DRAFT_KV_DTYPE="${draft_kv}"' in text
    assert "--spec-decode-kv-cache-dtype" in text
    assert "target-only reference" in text
    assert "committed token prefix" in text
    assert "DFlash2 private KV bound" in text
