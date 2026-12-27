# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Opt-in real TP4 GLM-5.3 DSA DFlash2 lifecycle validation.

Run one forced accepted-draft count per fresh server, then one natural run:

    ATOM_RUN_GLM53_DSA_DFLASH2_TP4_INTEGRATION=1
    ATOM_GLM53_DSA_TARGET_MODEL=/models/GLM-5.3
    ATOM_GLM53_DSA_DFLASH2_MODEL=/models/GLM-5.3-DFlash2
    ATOM_GLM53_DSA_DFLASH2_WIDTH=1|3|7
    ATOM_GLM53_DSA_DFLASH2_DRAFT_KV_DTYPE=bf16|fp8
    ATOM_GLM53_DSA_DFLASH2_ACCEPTED_DRAFTS=0..S|real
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

_OPT_IN = os.getenv("ATOM_RUN_GLM53_DSA_DFLASH2_TP4_INTEGRATION") == "1"
_TARGET = os.getenv("ATOM_GLM53_DSA_TARGET_MODEL", "")
_DRAFT = os.getenv("ATOM_GLM53_DSA_DFLASH2_MODEL", "")
_WIDTH = int(os.getenv("ATOM_GLM53_DSA_DFLASH2_WIDTH", "0") or 0)
_ACCEPTED = os.getenv("ATOM_GLM53_DSA_DFLASH2_ACCEPTED_DRAFTS", "")
_DRAFT_KV_DTYPE = os.getenv("ATOM_GLM53_DSA_DFLASH2_DRAFT_KV_DTYPE", "")
_completion = partial(completion, model=_TARGET, timeout=600)
_VLLM_DRAFT_KV_DTYPE = {
    "bf16": "bfloat16",
    "fp8": "fp8",
}.get(_DRAFT_KV_DTYPE)
_TIMEOUT = int(os.getenv("ATOM_GLM53_DSA_DFLASH2_TIMEOUT", "1800"))
_SERVER_ENV: dict[str, str] = {
    "AITER_QUICK_REDUCE_QUANTIZATION": "INT4",
    "AITER_USE_FLYDSL_MOE_SORTING": "1",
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
        "set GLM-5.3 DSA TP4 integration variables, choose width 1|3|7, "
        "accepted drafts 0..S|real and draft KV bf16|fp8, and expose four "
        "gfx950 GPUs"
    ),
)


def _common_command(port: int) -> list[str]:
    launcher = (
        [os.getenv("ATOM_GLM53_DSA_VLLM_LAUNCHER", "vllm")]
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
        "--trust-remote-code",
        "--kv-cache-dtype",
        "fp8",
        "--block-size",
        "64",
        "--max-model-len",
        "4096",
        "--max-num-batched-tokens",
        "4096",
        "--max-num-seqs",
        "4",
        "--gpu-memory-utilization",
        "0.90",
        "--enable-prefix-caching",
        "--additional-config",
        json.dumps(
            {
                "online_quant_config": {
                    "global_quant_config": "ptpc_fp8",
                    "layer_quant_config": {
                        "model.layers.*.mlp.experts": "per_block_fp8"
                    },
                    "exclude_layer": [
                        "lm_head",
                        "model.embed_tokens",
                        "*.mlp.gate",
                    ],
                }
            },
            separators=(",", ":"),
        ),
    ]


def test_real_tp4_dsa_capture_verify_commit_relocate_and_restore(tmp_path):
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
    assert admitted.profile_id == "glm53"
    assert admitted.target_layer_ids == (5, 19, 33, 47, 61, 75)
    assert admitted.tap_width == 6 * 6144
    assert admitted.num_hidden_layers == 6
    assert target_config.kv_lora_rank + target_config.qk_rope_head_dim == 576
    assert target_config.index_head_dim == 128
    assert target_config.index_topk == 2048
    assert target_config.indexer_types.count("full") == 21
    assert target_config.indexer_types.count("shared") == 57

    speculative = speculative_config(_WIDTH, _VLLM_DRAFT_KV_DTYPE, _ACCEPTED, _DRAFT)

    reference_port = free_port()
    dflash_port = free_port()
    reference_log = Path(
        os.getenv(
            "ATOM_GLM53_DSA_REFERENCE_LOG",
            str(tmp_path / "glm53-dsa-target-only.log"),
        )
    )
    dflash_log = Path(
        os.getenv(
            "ATOM_GLM53_DSA_DFLASH2_INTEGRATION_LOG",
            str(
                tmp_path
                / f"glm53-dsa-dflash2-s{_WIDTH}-{_DRAFT_KV_DTYPE}-{_ACCEPTED}.log"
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

        assert_spec_decode_metrics(
            base_url,
            width=_WIDTH,
            draft_kv_dtype=_DRAFT_KV_DTYPE,
            accepted=_ACCEPTED,
        )

    log = dflash_log.read_text(encoding="utf-8", errors="replace")
    assert (
        "DFlash2 private KV bound: profile=glm53 layers=6 "
        f"requested={_VLLM_DRAFT_KV_DTYPE}"
    ) in log
