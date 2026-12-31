# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Opt-in real TP4 MiniMax-M3.1 DFlash2 lifecycle validation.

Each matrix cell starts fresh target-only and DFlash servers:

    ATOM_RUN_MINIMAX_M31_DFLASH2_TP4_INTEGRATION=1
    ATOM_MINIMAX_M31_TARGET_MODEL=/models/MiniMax-M3.1-Flash
    ATOM_MINIMAX_M31_DFLASH2_MODEL=/models/MiniMax-M3.1-Flash-DFlash2
    ATOM_MINIMAX_M31_DFLASH2_WIDTH=1|3|7
    ATOM_MINIMAX_M31_DFLASH2_DRAFT_KV_DTYPE=bf16|fp8
    ATOM_MINIMAX_M31_DFLASH2_ACCEPTED_DRAFTS=0..S|real

Forced cells replace accepted draft IDs with target greedy IDs before rejection
sampling. They therefore exercise rejection, block relocation, commit and
prefix restoration while retaining target-only output as a state oracle.
"""

from __future__ import annotations

import json
import os
import sys
from functools import partial
from pathlib import Path

import pytest

from tests.plugin.dflash2_tp4_helpers import (
    accepted_values,
    assert_semantic_state,
    assert_spec_decode_metrics,
    completion,
    free_port,
    gfx950_tp4_available,
    server,
    speculative_config,
)

_OPT_IN = os.getenv("ATOM_RUN_MINIMAX_M31_DFLASH2_TP4_INTEGRATION") == "1"
_TARGET = os.getenv("ATOM_MINIMAX_M31_TARGET_MODEL", "")
_DRAFT = os.getenv("ATOM_MINIMAX_M31_DFLASH2_MODEL", "")
_WIDTH = int(os.getenv("ATOM_MINIMAX_M31_DFLASH2_WIDTH", "0") or 0)
_ACCEPTED = os.getenv("ATOM_MINIMAX_M31_DFLASH2_ACCEPTED_DRAFTS", "")
_DRAFT_KV_DTYPE = os.getenv("ATOM_MINIMAX_M31_DFLASH2_DRAFT_KV_DTYPE", "")
_completion = partial(completion, model=_TARGET)
_VLLM_DRAFT_KV_DTYPE = {
    "bf16": "bfloat16",
    "fp8": "fp8",
}.get(_DRAFT_KV_DTYPE)
_TIMEOUT = int(os.getenv("ATOM_MINIMAX_M31_DFLASH2_TIMEOUT", "2400"))
_SERVER_ENV: dict[str, str] = {
    "AITER_QUICK_REDUCE_QUANTIZATION": "INT4",
    "ATOM_FORCE_ATTN_TRITON": "1",
    "ATOM_FUSE_MXFP8_SHARED_INTO_MXFP4": "1",
    "ATOM_MONO_ENABLE": "0",
}


_ENABLED = (
    _OPT_IN
    and bool(_TARGET)
    and bool(_DRAFT)
    and _WIDTH in {1, 3, 7}
    and _ACCEPTED in accepted_values(_WIDTH)
    and _DRAFT_KV_DTYPE in {"bf16", "fp8"}
    and gfx950_tp4_available()
)
pytestmark = pytest.mark.skipif(
    not _ENABLED,
    reason=(
        "set MiniMax-M3.1 TP4 integration target/draft paths, width 1|3|7, "
        "accepted drafts 0..S|real and draft KV bf16|fp8, and expose four "
        "gfx950 GPUs"
    ),
)


def _common_command(port: int) -> list[str]:
    launcher = (
        [os.getenv("ATOM_MINIMAX_M31_VLLM_LAUNCHER", "vllm")]
        if _ACCEPTED == "real"
        else [
            sys.executable,
            "-m",
            "tests.plugin.dflash2_target_preserving_launcher",
        ]
    )
    return [
        *launcher,
        "serve",
        _TARGET,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--tensor-parallel-size",
        "4",
        "--dtype",
        "auto",
        "--load-format",
        "auto",
        "--gpu-memory-utilization",
        "0.85",
        "--max-model-len",
        "4096",
        "--max-num-batched-tokens",
        "4096",
        "--max-num-seqs",
        "4",
        "--block-size",
        "128",
        "--no-async-scheduling",
        "--kv-cache-dtype",
        "fp8",
        "--language-model-only",
        "--no-trust-remote-code",
        "--enable-prefix-caching",
        "--additional-config",
        json.dumps(
            {
                "online_quant_config": {
                    "global_quant_config": "ptpc_fp8",
                    "exclude_layer": [
                        "lm_head",
                        "model.embed_tokens",
                        "vision_tower",
                        "multi_modal_projector",
                        "patch_merge_mlp",
                    ],
                    "layer_quant_config": {
                        "*block_sparse_moe.experts": "mxfp4",
                    },
                }
            },
            separators=(",", ":"),
        ),
    ]


def test_real_tp4_minimax_capture_verify_commit_relocate_and_restore(tmp_path):
    from transformers import AutoConfig, AutoTokenizer

    from atom.spec_decode.dflash2_contract import validate_dflash2_admission

    target_config = AutoConfig.from_pretrained(_TARGET, trust_remote_code=True)
    draft_config = AutoConfig.from_pretrained(_DRAFT, trust_remote_code=True)
    admitted = validate_dflash2_admission(
        draft_config,
        target_config,
        _WIDTH,
        tensor_parallel_size=4,
        enable_expert_parallel=False,
        decode_context_parallel_size=1,
    )
    assert admitted.profile_id == "minimax_m31_flash"
    assert admitted.target_layer_ids == (5, 16, 26, 37, 47, 58)
    assert admitted.tap_width == 6 * 6144
    assert admitted.selector_top_k == 32
    text_config = target_config.get_text_config()
    sparse = text_config.sparse_attention_config
    assert sparse["sparse_block_size"] == 128
    assert sparse["sparse_topk_blocks"] == 16
    assert sparse["sparse_attention_freq"] == [1] * 60

    speculative = speculative_config(_WIDTH, _DRAFT_KV_DTYPE, _ACCEPTED, _DRAFT)
    reference_port = free_port()
    dflash_port = free_port()
    reference_log = Path(
        os.getenv(
            "ATOM_MINIMAX_M31_REFERENCE_LOG",
            str(tmp_path / "minimax-m31-target-only.log"),
        )
    )
    dflash_log = Path(
        os.getenv(
            "ATOM_MINIMAX_M31_DFLASH2_INTEGRATION_LOG",
            str(
                tmp_path / f"minimax-m31-dflash2-s{_WIDTH}-"
                f"{_DRAFT_KV_DTYPE}-{_ACCEPTED}.log"
            ),
        )
    )
    prefix = "Analyze integer arithmetic carefully. " * 450
    first_prompt = prefix + "\nCompute 37 * 19."
    second_prompt = prefix + "\nCompute 41 * 23."
    tokenizer = AutoTokenizer.from_pretrained(_TARGET, trust_remote_code=True)

    with server(
        _common_command(reference_port), reference_log, _SERVER_ENV, timeout=_TIMEOUT
    ) as reference_url:
        reference_first = _completion(reference_url, first_prompt)
        reference_second = _completion(reference_url, second_prompt)
        completion_ids = tokenizer.encode(
            reference_first["choices"][0]["text"], add_special_tokens=False
        )
        committed_count = (
            min(_WIDTH + 1, len(completion_ids))
            if _ACCEPTED == "real"
            else min(int(_ACCEPTED) + 1, len(completion_ids))
        )
        committed_text = tokenizer.decode(
            completion_ids[:committed_count], skip_special_tokens=False
        )
        committed_prompt = first_prompt + committed_text
        reference_next = _completion(reference_url, committed_prompt, max_tokens=8)

    command = [
        *_common_command(dflash_port),
        "--speculative-config",
        json.dumps(speculative, separators=(",", ":")),
    ]
    with server(command, dflash_log, _SERVER_ENV, timeout=_TIMEOUT) as base_url:
        first = _completion(base_url, first_prompt)
        second = _completion(base_url, second_prompt)
        next_step = _completion(base_url, committed_prompt, max_tokens=8)
        assert first["usage"]["prompt_tokens"] > 2048
        assert second["usage"]["prompt_tokens"] > 2048
        assert_semantic_state(first, reference_first)
        assert_semantic_state(second, reference_second)
        assert_semantic_state(next_step, reference_next)

        if _ACCEPTED == "real":
            sampled = _completion(
                base_url,
                "Complete exactly: 2 + 2 = ",
                max_tokens=16,
                temperature=1.0,
                top_p=0.95,
            )
            assert "4" in sampled["choices"][0]["text"]

        assert_spec_decode_metrics(
            base_url,
            width=_WIDTH,
            draft_kv_dtype=_DRAFT_KV_DTYPE,
            accepted=_ACCEPTED,
        )

    log = dflash_log.read_text(encoding="utf-8", errors="replace")
    assert (
        "DFlash2 private KV bound: profile=minimax_m31_flash layers=5 "
        f"requested={_VLLM_DRAFT_KV_DTYPE}"
    ) in log
