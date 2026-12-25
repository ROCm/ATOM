# SPDX-License-Identifier: MIT
"""Send three synthetic requests to the accuracy server after scoring is complete."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection


def call(path, payload=None):
    conn = HTTPConnection(
        "127.0.0.1", int(os.getenv("ATOM_SERVER_PORT", "8000")), timeout=350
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
        sample(0)
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(sample, [1, 2]))
    finally:
        call("/stop_profile", {})


if __name__ == "__main__":
    probe()
