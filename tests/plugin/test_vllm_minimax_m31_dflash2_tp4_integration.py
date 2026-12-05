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
import signal
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest
import requests
import torch

from tests.plugin import test_vllm_glm53_dflash2_tp4_integration as _helpers

_OPT_IN = os.getenv("ATOM_RUN_MINIMAX_M31_DFLASH2_TP4_INTEGRATION") == "1"
_TARGET = os.getenv("ATOM_MINIMAX_M31_TARGET_MODEL", "")
_DRAFT = os.getenv("ATOM_MINIMAX_M31_DFLASH2_MODEL", "")
_WIDTH = int(os.getenv("ATOM_MINIMAX_M31_DFLASH2_WIDTH", "0") or 0)
_ACCEPTED = os.getenv("ATOM_MINIMAX_M31_DFLASH2_ACCEPTED_DRAFTS", "")
_DRAFT_KV_DTYPE = os.getenv("ATOM_MINIMAX_M31_DFLASH2_DRAFT_KV_DTYPE", "")
_VLLM_DRAFT_KV_DTYPE = {
    "bf16": "bfloat16",
    "fp8": "fp8",
}.get(_DRAFT_KV_DTYPE)
_TIMEOUT = int(os.getenv("ATOM_MINIMAX_M31_DFLASH2_TIMEOUT", "2400"))


def accepted_values(width: int) -> tuple[str, ...]:
    if width not in {1, 3, 7}:
        raise ValueError(f"MiniMax DFlash2 lifecycle width must be 1, 3, or 7: {width}")
    return (*map(str, range(width + 1)), "real")


def speculative_config(
    width: int, draft_kv_dtype: str, accepted: str, draft_model: str
) -> dict:
    if accepted not in accepted_values(width):
        raise ValueError(f"accepted={accepted!r} is invalid for DFlash2 width {width}")
    if draft_kv_dtype not in {"bf16", "fp8"}:
        raise ValueError(f"draft KV dtype must be bf16 or fp8: {draft_kv_dtype}")
    config = {
        "method": "dflash",
        "model": draft_model,
        "num_speculative_tokens": width,
        "kv_cache_dtype": ("bfloat16" if draft_kv_dtype == "bf16" else draft_kv_dtype),
    }
    if accepted != "real":
        config.update(
            rejection_sample_method="synthetic",
            synthetic_acceptance_length=int(accepted) + 1,
        )
    return config


def validate_deployment(*, tp: int, ep: bool, dcp: int, mono: bool) -> None:
    if tp != 4:
        raise ValueError(f"MiniMax-M3.1 DFlash2 lifecycle requires TP4, got TP{tp}")
    if ep:
        raise ValueError("MiniMax-M3.1 DFlash2 lifecycle forbids expert parallelism")
    if dcp != 1:
        raise ValueError(
            "MiniMax-M3.1 DFlash2 lifecycle forbids decode context parallelism"
        )
    if mono:
        raise ValueError("MiniMax-M3.1 DFlash2 lifecycle requires Mono off")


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
    and _WIDTH in {1, 3, 7}
    and _ACCEPTED in accepted_values(_WIDTH)
    and _DRAFT_KV_DTYPE in {"bf16", "fp8"}
    and _gfx950_tp4_available()
)
pytestmark = pytest.mark.skipif(
    not _ENABLED,
    reason=(
        "set MiniMax-M3.1 TP4 integration target/draft paths, width 1|3|7, "
        "accepted drafts 0..S|real and draft KV bf16|fp8, and expose four "
        "gfx950 GPUs"
    ),
)


def _completion(
    base_url: str,
    prompt: str,
    *,
    max_tokens: int = 32,
    temperature: float = 0,
    top_p: float = 1,
) -> dict:
    request = {
        "model": _TARGET,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
    }
    if temperature == 0:
        request["logprobs"] = 5
    response = requests.post(
        f"{base_url}/v1/completions",
        json=request,
        timeout=900,
    )
    response.raise_for_status()
    payload = response.json()
    assert payload["choices"][0]["finish_reason"] in ("length", "stop")
    assert 0 < payload["usage"]["completion_tokens"] <= max_tokens
    return payload


def _assert_semantic_state(actual: dict, reference: dict) -> None:
    actual_choice, reference_choice = actual["choices"][0], reference["choices"][0]
    assert actual_choice["text"] == reference_choice["text"]
    actual_logprobs = actual_choice.get("logprobs") or {}
    reference_logprobs = reference_choice.get("logprobs") or {}
    assert actual_logprobs.get("tokens") == reference_logprobs.get("tokens")
    assert actual_logprobs.get("token_logprobs") == pytest.approx(
        reference_logprobs.get("token_logprobs"), abs=5e-2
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


@contextmanager
def _server(command: list[str], log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    server_env = {
        **os.environ,
        "AITER_LOG_LEVEL": "WARNING",
        "AITER_QUICK_REDUCE_QUANTIZATION": "INT4",
        "ATOM_FORCE_ATTN_TRITON": "1",
        "ATOM_FUSE_MXFP8_SHARED_INTO_MXFP4": "1",
        "ATOM_MONO_ENABLE": "0",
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
        port = int(command[command.index("--port") + 1])
        _helpers._TIMEOUT = _TIMEOUT
        _helpers._wait_ready(process, f"http://127.0.0.1:{port}", log_path)
        yield f"http://127.0.0.1:{port}"
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=30)


def test_real_tp4_minimax_capture_verify_commit_relocate_and_restore(tmp_path):
    from transformers import AutoConfig, AutoTokenizer

    from atom.models.qwen38.dflash2_contract import validate_dflash2_admission

    validate_deployment(tp=4, ep=False, dcp=1, mono=False)
    target_config = AutoConfig.from_pretrained(_TARGET, trust_remote_code=True)
    draft_config = AutoConfig.from_pretrained(_DRAFT, trust_remote_code=True)
    geometry = validate_dflash2_admission(
        draft_config,
        target_config,
        _WIDTH,
        tensor_parallel_size=4,
        enable_expert_parallel=False,
        decode_context_parallel_size=1,
        mono_enabled=False,
    )
    assert geometry.profile.profile_id == "minimax_m31_flash"
    assert geometry.target_layer_ids == (5, 16, 26, 37, 47, 58)
    assert geometry.tap_width == 6 * 6144
    assert geometry.selector_top_k == 32
    text_config = target_config.get_text_config()
    sparse = text_config.sparse_attention_config
    assert sparse["sparse_block_size"] == 128
    assert sparse["sparse_topk_blocks"] == 16
    assert sparse["sparse_attention_freq"] == [1] * 60

    speculative = speculative_config(_WIDTH, _DRAFT_KV_DTYPE, _ACCEPTED, _DRAFT)
    reference_port = _helpers._free_port()
    dflash_port = _helpers._free_port()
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

    with _server(_common_command(reference_port), reference_log) as reference_url:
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
    with _server(command, dflash_log) as base_url:
        first = _completion(base_url, first_prompt)
        second = _completion(base_url, second_prompt)
        next_step = _completion(base_url, committed_prompt, max_tokens=8)
        assert first["usage"]["prompt_tokens"] > 2048
        assert second["usage"]["prompt_tokens"] > 2048
        _assert_semantic_state(first, reference_first)
        _assert_semantic_state(second, reference_second)
        _assert_semantic_state(next_step, reference_next)

        if _ACCEPTED == "real":
            sampled = _completion(
                base_url,
                "Complete exactly: 2 + 2 = ",
                max_tokens=16,
                temperature=1.0,
                top_p=0.95,
            )
            assert "4" in sampled["choices"][0]["text"]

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
        assert draft_tokens is not None and draft_tokens >= num_drafts * _WIDTH
        assert accepted_tokens is not None
        assert prefix_hits is not None and prefix_hits > 0

        if _ACCEPTED == "real":
            assert 0 < accepted_tokens <= draft_tokens
            print(
                json.dumps(
                    {
                        "width": _WIDTH,
                        "draft_kv_dtype": _DRAFT_KV_DTYPE,
                        "num_drafts": num_drafts,
                        "draft_tokens": draft_tokens,
                        "accepted_tokens": accepted_tokens,
                        "acceptance_rate": accepted_tokens / draft_tokens,
                    },
                    sort_keys=True,
                )
            )
        else:
            expected = int(_ACCEPTED)
            assert accepted_tokens == pytest.approx(num_drafts * expected)
            per_position = _helpers._per_position(metrics)
            assert set(range(_WIDTH)) <= set(per_position)
            for position in range(_WIDTH):
                expected_count = num_drafts if position < expected else 0
                assert per_position[position] == pytest.approx(expected_count)

    log = dflash_log.read_text(encoding="utf-8", errors="replace")
    assert (
        "DFlash2 private KV bound: profile=minimax_m31_flash layers=5 "
        f"requested={_VLLM_DRAFT_KV_DTYPE}"
    ) in log
