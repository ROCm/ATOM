# SPDX-License-Identifier: MIT
"""Collect a bounded synthetic trace on the selected server after scoring."""

import json
import os
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from pathlib import Path

# Concurrency waves, e.g. "8,64,256", in place of the B1 probe: each sends that
# many 8k1k requests at once inside its own profiler window. The server keeps
# its normal launch (CUDA graphs, default level); decode replays carry no CPU
# shapes, the capture traces hold those, so a wave adds the chunked prefill
# and mixed prefill+decode steps that only appear under load.
CONC_WAVES = [int(n) for n in os.getenv("ATOM_CONC_WAVES", "").split(",") if n]
TRACE_DIR = Path(os.getenv("ATOM_TORCH_PROFILER_DIR") or "/app/trace")


def call(path, payload=None):
    # A full eager request includes the time spent flushing trace segments.
    # A wave's requests and its trace export take far longer than one probe.
    if CONC_WAVES:
        timeout = 3600
    elif os.getenv("V41_B1_SPLIT") == "true" and path == "/v1/completions":
        timeout = 2700
    else:
        timeout = 350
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


def request_8k1k(model, seed):
    # Use identical token IDs across jobs so tokenizer and chat-template
    # differences cannot affect the shape comparison. Avoid special tokens.
    # A distinct seed per request keeps the prefix cache from merging them.
    prompt = random.Random(seed).choices(range(1000, 30000), k=8192)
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
    if not result.get("choices") or lengths != (8192, 1024):
        raise RuntimeError(f"Expected 8k1k completion, got token counts {lengths}")
    return lengths


def sample_8k1k(model):
    lengths = request_8k1k(model, 0)
    print("B1 8k1k probe, prompt and completion tokens:", *lengths, flush=True)


def trace_files():
    return set(TRACE_DIR.rglob("*.json.gz"))


def probe_wave(model, num_requests):
    """Profile num_requests concurrent 8k1k requests released together.

    The new trace files get a conc_<num_requests>_ prefix so the extractor
    reports them apart from the B1 trace and from each other.
    """
    barrier = threading.Barrier(num_requests)

    def send(index):
        barrier.wait()
        # Seeds past 0 stay distinct from the B1 prompt and across waves.
        return request_8k1k(model, num_requests * 1000 + index + 1)

    before = trace_files()
    call("/start_profile", {})
    try:
        with ThreadPoolExecutor(max_workers=num_requests) as pool:
            results = list(pool.map(send, range(num_requests)))
    finally:
        call("/stop_profile", {})
    print(f"conc={num_requests} 8k1k wave: {len(results)} requests", flush=True)
    new = sorted(trace_files() - before)
    if not new:
        raise RuntimeError(f"conc={num_requests} wave wrote no trace")
    for path in new:
        path.rename(path.with_name(f"conc_{num_requests}_{path.name}"))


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

    # A concurrency run profiles its waves alone: the B1 trace is the
    # job's default profile, collected by a run without the waves.
    if CONC_WAVES:
        for num_requests in CONC_WAVES:
            probe_wave(model, num_requests)
        return
    call("/start_profile", {})
    try:
        if (
            os.getenv("ATOM_8K1K_PROBE") == "true"
            or os.getenv("ATOM_R1_8K1K_PROBE") == "true"
        ):
            sample_8k1k(model)
        else:
            sample(0)
            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(sample, [1, 2]))
    finally:
        call("/stop_profile", {})


if __name__ == "__main__":
    probe()
