# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "recipes" / "GLM-5.3-Flash-DFlash2.md"


def _text() -> str:
    return RECIPE.read_text(encoding="utf-8")


def test_recipe_names_exact_public_pair_and_tp4_target_settings():
    text = _text()
    assert 'TARGET_MODEL="zai-org/GLM-5.3-Flash"' in text
    assert 'DFLASH_MODEL="incoai/GLM-5.3-Flash-DFlash2"' in text
    assert "--tensor-parallel-size 4" in text
    assert "--kv_cache_dtype fp8" in text
    assert "--max-model-len 16384" in text
    assert "--max-num-batched-tokens 8192" in text
    assert "--max-num-seqs 64" in text
    assert "--enable_prefix_caching" in text


def test_recipe_has_all_four_required_arms():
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
    assert '--draft-model "${DFLASH_MODEL}"' in text
    assert "--num-speculative-tokens 3" in text
    assert text.count("--num-speculative-tokens 7") >= 2
    assert "--spec-decode-kv-cache-dtype bf16" in text
    assert "FP8 draft-KV variant" in text


def test_recipe_defines_unmeasured_five_task_acceptance_procedure():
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
    assert "/debug/mtp_stats" in text
    assert "/metrics" in text
    assert "No ATOM DFlash2 result has been measured yet" in text
    assert "same prompts" in text
    assert "target-only" in text


def test_recipe_pins_limits_and_width_smokes_without_claiming_results():
    text = _text()
    assert "S=1" in text and "S=3" in text and "S=7" in text
    assert "PP1" in text and "PCP1" in text and "DCP1" in text
    assert "TP8" in text and "unvalidated" in text
    assert "expert parallelism" in text
    assert "mixed prefill/decode" in text
    assert "Mono" in text
    assert "KV transfer/offload" in text
    assert "multimodal" in text


def test_recipe_runs_opt_in_tp4_lifecycle_through_gpu_launcher():
    text = _text()
    assert "test_vllm_glm53_dflash2_tp4_integration.py" in text
    assert "ATOM_RUN_GLM53_DFLASH2_TP4_INTEGRATION=1" in text
    assert 'ATOM_GLM53_TARGET_MODEL="${TARGET_MODEL}"' in text
    assert 'ATOM_GLM53_DFLASH2_MODEL="${DFLASH_MODEL}"' in text
    assert "for draft_kv in bf16 fp8" in text
    assert "for width in 1 3 7" in text
    assert 'for accepted in $(seq 0 "${width}") real' in text
    assert 'ATOM_GLM53_DFLASH2_WIDTH="${width}"' in text
    assert 'ATOM_GLM53_DFLASH2_DRAFT_KV_DTYPE="${draft_kv}"' in text
    assert 'ATOM_GLM53_DFLASH2_ACCEPTED_DRAFTS="${accepted}"' in text
    assert "srun --gres=gpu:gfx950-mi355x:4" in text
    assert "deployment gate, not a measured result" in text
    assert "vLLM owns the TP4 workers" in text
    assert "target-only" in text
    assert "greedy token and logprob" in text
    assert "five taps" in text
