# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Shared configuration helpers for real gfx950 TP4 DFlash2 gates."""

import requests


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
