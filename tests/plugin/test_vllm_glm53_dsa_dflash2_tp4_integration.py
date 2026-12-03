# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Opt-in real TP4 GLM-5.3 DSA DFlash2 lifecycle validation.

Run one forced accepted-draft count per fresh server, then one natural run:

    ATOM_RUN_GLM53_DSA_DFLASH2_TP4_INTEGRATION=1
    ATOM_GLM53_DSA_TARGET_MODEL=/models/GLM-5.3
    ATOM_GLM53_DSA_DFLASH2_MODEL=/models/GLM-5.3-DFlash2
    ATOM_GLM53_DSA_DFLASH2_ACCEPTED_DRAFTS=0..7|real
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
from pathlib import Path

import pytest
import requests
import torch

from tests.plugin import test_vllm_glm53_dflash2_tp4_integration as _helpers

_OPT_IN = os.getenv("ATOM_RUN_GLM53_DSA_DFLASH2_TP4_INTEGRATION") == "1"
_TARGET = os.getenv("ATOM_GLM53_DSA_TARGET_MODEL", "")
_DRAFT = os.getenv("ATOM_GLM53_DSA_DFLASH2_MODEL", "")
_ACCEPTED = os.getenv("ATOM_GLM53_DSA_DFLASH2_ACCEPTED_DRAFTS", "")
_TIMEOUT = int(os.getenv("ATOM_GLM53_DSA_DFLASH2_TIMEOUT", "1800"))


def _gfx950_tp4_available() -> bool:
    if not torch.cuda.is_available() or torch.cuda.device_count() < 4:
        return False
    return all(
        "gfx950" in torch.cuda.get_device_properties(index).gcnArchName
        for index in range(4)
    )


_ENABLED = (
    _OPT_IN
    and bool(_TARGET)
    and bool(_DRAFT)
    and _ACCEPTED in {*map(str, range(8)), "real"}
    and _gfx950_tp4_available()
)
pytestmark = pytest.mark.skipif(
    not _ENABLED,
    reason=(
        "set GLM-5.3 DSA TP4 integration variables, choose accepted drafts "
        "0..7|real, and expose four gfx950 GPUs"
    ),
)


def _completion(base_url: str, prompt: str) -> dict:
    response = requests.post(
        f"{base_url}/v1/completions",
        json={
            "model": _TARGET,
            "prompt": prompt,
            "max_tokens": 32,
            "temperature": 0,
        },
        timeout=600,
    )
    response.raise_for_status()
    payload = response.json()
    assert payload["choices"][0]["finish_reason"] in ("length", "stop")
    assert payload["usage"]["completion_tokens"] > 8
    return payload


def test_real_tp4_dsa_capture_verify_commit_relocate_and_restore(tmp_path):
    from transformers import AutoConfig

    from atom.models.qwen38.dflash2_contract import validate_dflash2_admission

    target_config = AutoConfig.from_pretrained(_TARGET, trust_remote_code=True)
    draft_config = AutoConfig.from_pretrained(_DRAFT, trust_remote_code=True)
    geometry = validate_dflash2_admission(
        draft_config,
        target_config,
        7,
        tensor_parallel_size=4,
        enable_expert_parallel=False,
        decode_context_parallel_size=1,
    )
    assert geometry.profile.profile_id == "glm53"
    assert geometry.target_layer_ids == (5, 19, 33, 47, 61, 75)
    assert geometry.tap_width == 6 * 6144
    assert geometry.num_hidden_layers == 6

    speculative = {
        "method": "dflash",
        "model": _DRAFT,
        "num_speculative_tokens": 7,
    }
    if _ACCEPTED != "real":
        speculative.update(
            rejection_sample_method="synthetic",
            synthetic_acceptance_length=int(_ACCEPTED) + 1,
        )

    port = _helpers._free_port()
    base_url = f"http://127.0.0.1:{port}"
    log_path = Path(
        os.getenv(
            "ATOM_GLM53_DSA_DFLASH2_INTEGRATION_LOG",
            str(tmp_path / f"glm53-dsa-dflash2-{_ACCEPTED}.log"),
        )
    )
    command = [
        os.getenv("ATOM_GLM53_DSA_VLLM_LAUNCHER", "vllm"),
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
        "--speculative-config",
        json.dumps(speculative, separators=(",", ":")),
    ]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    server_env = {
        **os.environ,
        "AITER_LOG_LEVEL": "WARNING",
        "AITER_QUICK_REDUCE_QUANTIZATION": "INT4",
        "AITER_USE_FLYDSL_MOE_SORTING": "1",
        "VLLM_USE_V2_MODEL_RUNNER": "1",
    }
    server_env.pop("ATOM_DISABLE_VLLM_PLUGIN", None)
    with log_path.open("wb") as log:
        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=server_env,
            start_new_session=True,
        )
    try:
        _helpers._TIMEOUT = _TIMEOUT
        _helpers._wait_ready(process, base_url, log_path)
        prefix = "Analyze integer arithmetic carefully. " * 450
        first = _completion(base_url, prefix + "\nCompute 37 * 19.")
        second = _completion(base_url, prefix + "\nCompute 41 * 23.")
        assert first["usage"]["prompt_tokens"] > 2048
        assert second["usage"]["prompt_tokens"] > 2048

        metrics_response = requests.get(f"{base_url}/metrics", timeout=30)
        metrics_response.raise_for_status()
        metrics = metrics_response.text
        num_drafts = _helpers._metric_sum(metrics, "vllm:spec_decode_num_drafts")
        draft_tokens = _helpers._metric_sum(
            metrics, "vllm:spec_decode_num_draft_tokens"
        )
        accepted_tokens = _helpers._metric_sum(
            metrics, "vllm:spec_decode_num_accepted_tokens"
        )
        prefix_hits = _helpers._metric_sum(metrics, "vllm:prefix_cache_hits")
        assert num_drafts is not None and num_drafts > 1
        assert draft_tokens is not None and draft_tokens >= num_drafts * 7
        assert accepted_tokens is not None
        assert prefix_hits is not None and prefix_hits > 0

        if _ACCEPTED == "real":
            assert 0 < accepted_tokens <= draft_tokens
        else:
            expected = int(_ACCEPTED)
            assert accepted_tokens == pytest.approx(num_drafts * expected)
            per_position = _helpers._per_position(metrics)
            assert set(range(7)) <= set(per_position)
            for position in range(7):
                expected_count = num_drafts if position < expected else 0
                assert per_position[position] == pytest.approx(expected_count)
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=30)
