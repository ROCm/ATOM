# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Shared helpers for the real gfx950 TP4 DFlash2 vLLM plugin gates."""

import re
import socket
import subprocess
import time
from pathlib import Path

import pytest
import requests
import torch


def gfx950_tp4_available() -> bool:
    if not torch.cuda.is_available() or torch.cuda.device_count() < 4:
        return False
    return all(
        "gfx950" in torch.cuda.get_device_properties(index).gcnArchName
        for index in range(4)
    )


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_ready(
    process: subprocess.Popen, base_url: str, log_path: Path, *, timeout: int
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            log = log_path.read_text(encoding="utf-8", errors="replace")
            raise RuntimeError(
                f"vLLM exited with {process.returncode} before readiness:\n"
                f"{log[-8000:]}"
            )
        try:
            response = requests.get(f"{base_url}/health", timeout=2)
            if response.status_code == 200:
                return
        except (requests.ConnectionError, requests.Timeout):
            pass
        time.sleep(2)
    raise TimeoutError(f"vLLM was not ready after {timeout}s; log={log_path}")


def metric_sum(metrics: str, name: str) -> float | None:
    pattern = (
        rf"^{re.escape(name)}(?:_total)?(?:\{{[^}}]*\}})?" r"\s+([0-9eE+.\-]+)\s*$"
    )
    values = [
        float(match.group(1)) for match in re.finditer(pattern, metrics, re.MULTILINE)
    ]
    return sum(values) if values else None


def accepted_per_position(metrics: str) -> dict[int, float]:
    result: dict[int, float] = {}
    pattern = (
        r"vllm:spec_decode_num_accepted_tokens_per_pos(?:_total)?"
        r"\{([^}]*)\}\s+([0-9eE+.\-]+)"
    )
    for match in re.finditer(pattern, metrics):
        position = re.search(r'position="(\d+)"', match.group(1))
        if position:
            index = int(position.group(1))
            result[index] = result.get(index, 0.0) + float(match.group(2))
    return result


def assert_semantic_state(actual: dict, reference: dict) -> None:
    """Output and next-token logprobs are the committed target-state oracle."""
    actual_choice, reference_choice = actual["choices"][0], reference["choices"][0]
    assert actual_choice["text"] == reference_choice["text"]
    actual_logprobs = actual_choice.get("logprobs") or {}
    reference_logprobs = reference_choice.get("logprobs") or {}
    assert actual_logprobs.get("tokens") == reference_logprobs.get("tokens")
    assert actual_logprobs.get("token_logprobs") == pytest.approx(
        reference_logprobs.get("token_logprobs"), abs=5e-2
    )


def accepted_values(width: int) -> tuple[str, ...]:
    if width not in {1, 3, 7}:
        raise ValueError(f"DFlash2 lifecycle width must be 1, 3, or 7: {width}")
    return (*map(str, range(width + 1)), "real")


def speculative_config(
    width: int, draft_kv_dtype: str, accepted: str, draft_model: str
) -> dict:
    if accepted not in accepted_values(width):
        raise ValueError(f"accepted={accepted!r} is invalid for DFlash2 width {width}")
    if draft_kv_dtype not in {"bf16", "bfloat16", "fp8"}:
        raise ValueError(
            f"draft KV dtype must be bf16, bfloat16, or fp8: {draft_kv_dtype}"
        )
    config = {
        "method": "dflash",
        "model": draft_model,
        "num_speculative_tokens": width,
        "kv_cache_dtype": (
            "bfloat16" if draft_kv_dtype in {"bf16", "bfloat16"} else "fp8"
        ),
    }
    if accepted != "real":
        config.update(
            rejection_sample_method="synthetic",
            synthetic_acceptance_length=int(accepted) + 1,
        )
    return config


def completion(
    base_url: str,
    prompt: str,
    *,
    model: str,
    max_tokens: int = 32,
    temperature: float = 0,
    top_p: float = 1,
    timeout: int = 900,
) -> dict:
    request = {
        "model": model,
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
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()
    assert payload["choices"][0]["finish_reason"] in ("length", "stop")
    assert 0 < payload["usage"]["completion_tokens"] <= max_tokens
    return payload
