# SPDX-License-Identifier: MIT
"""Collect a bounded synthetic trace on the selected server after scoring."""

import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection


def call(path, payload=None):
    # A full eager request includes the time spent flushing trace segments.
    timeout = (
        2700
        if os.getenv("V41_B1_SPLIT") == "true" and path == "/v1/completions"
        else 350
    )
    conn = HTTPConnection(
        "127.0.0.1", int(os.getenv("ATOM_SERVER_PORT", "8000")), timeout=timeout
    )
    try:
        body = None if payload is None else json.dumps(payload)
        conn.request(
            "GET" if body is None else "POST",
            path,
            body,
            {"Content-Type": "application/json"},
        )
        result = conn.getresponse()
        data = result.read()
        if result.status != 200:
            raise RuntimeError(f"{path} returned {result.status}")
        return json.loads(data)
    finally:
        conn.close()


def sample_8k1k(model):
    # Use identical token IDs across jobs so tokenizer and chat-template
    # differences cannot affect the shape comparison. Avoid special tokens.
    prompt = random.Random(0).choices(range(1000, 30000), k=8192)
    result = call(
        "/v1/completions",
        {
            "model": model,
            "prompt": prompt,
            "max_tokens": 1024,
            "temperature": 0,
            "ignore_eos": True,
        },
    )
    usage = result.get("usage") or {}
    lengths = usage.get("prompt_tokens"), usage.get("completion_tokens")
    print("B1 8k1k probe, prompt and completion tokens:", *lengths, flush=True)
    if not result.get("choices") or lengths != (8192, 1024):
        raise RuntimeError(f"Expected B1 8k1k completion, got token counts {lengths}")


def probe():
    model = call("/v1/models")["data"][0]["id"]

    def sample(index):
        result = call(
            "/v1/completions",
            {
                "model": model,
                "prompt": f"Shape test {index}. " + "hello " * (64, 128, 256)[index],
                "max_tokens": 16,
                "temperature": 0,
                "ignore_eos": True,
            },
        )
        if not result.get("choices"):
            raise RuntimeError("Empty completion")
        usage = result.get("usage", {})
        print(
            "Probe",
            index,
            "tokens",
            usage.get("prompt_tokens"),
            usage.get("completion_tokens"),
        )

    call("/start_profile", {})
    try:
        if (
            os.getenv("ATOM_8K1K_PROBE") == "true"
            or os.getenv("ATOM_R1_8K1K_PROBE") == "true"
        ):
            sample_8k1k(model)
            return
        sample(0)
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(sample, [1, 2]))
    finally:
        call("/stop_profile", {})


if __name__ == "__main__":
    probe()
