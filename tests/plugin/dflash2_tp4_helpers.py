# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Shared helpers for the real gfx950 TP4 DFlash2 vLLM plugin gates."""

import json
import os
import re
import signal
import socket
import subprocess
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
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


@contextmanager
def server(
    command: list[str],
    log_path: Path,
    extra_env: Mapping[str, str],
    *,
    timeout: int,
) -> Iterator[str]:
    """Run ``vllm serve`` with the ATOM plugin on and yield its base URL once
    healthy; the whole process group is stopped on exit."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    server_env = {
        **os.environ,
        "AITER_LOG_LEVEL": "WARNING",
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        **extra_env,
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
        wait_ready(process, f"http://127.0.0.1:{port}", log_path, timeout=timeout)
        yield f"http://127.0.0.1:{port}"
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=30)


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


def assert_spec_decode_metrics(
    base_url: str, *, width: int, draft_kv_dtype: str, accepted: str
) -> None:
    """The server drafted, hit the prefix cache and accepted what it should:
    with real acceptance some of its draft tokens, with synthetic acceptance
    exactly ``accepted`` a draft, at the first ``accepted`` positions."""
    response = requests.get(f"{base_url}/metrics", timeout=30)
    response.raise_for_status()
    metrics = response.text
    num_drafts = metric_sum(metrics, "vllm:spec_decode_num_drafts")
    draft_tokens = metric_sum(metrics, "vllm:spec_decode_num_draft_tokens")
    accepted_tokens = metric_sum(metrics, "vllm:spec_decode_num_accepted_tokens")
    prefix_hits = metric_sum(metrics, "vllm:prefix_cache_hits")
    assert num_drafts is not None and num_drafts > 1
    assert draft_tokens is not None and draft_tokens >= num_drafts * width
    assert accepted_tokens is not None
    assert prefix_hits is not None and prefix_hits > 0

    if accepted == "real":
        assert 0 < accepted_tokens <= draft_tokens
        print(
            json.dumps(
                {
                    "width": width,
                    "draft_kv_dtype": draft_kv_dtype,
                    "num_drafts": num_drafts,
                    "draft_tokens": draft_tokens,
                    "accepted_tokens": accepted_tokens,
                    "acceptance_rate": accepted_tokens / draft_tokens,
                },
                sort_keys=True,
            )
        )
        return
    expected = int(accepted)
    assert accepted_tokens == pytest.approx(num_drafts * expected)
    per_position = accepted_per_position(metrics)
    assert set(range(width)) <= set(per_position)
    for position in range(width):
        expected_count = num_drafts if position < expected else 0
        assert per_position[position] == pytest.approx(expected_count)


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
