# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Allocations the decision record costs the router per request, on the mocker.

Runs `atomesh` as a P/D router between the mocker's virtual workers and its
`benchmark-request` client, and counts the router's allocations per request
with the capture off, on (`--decision-record-dir`) and on with
`--decision-record-tokenize`. The table of `docs/decision_record.md` ("What it
costs") comes from it.

    cargo build --release --manifest-path atom/mesh/Cargo.toml
    cargo build --release --manifest-path atom/mesh/mocker/Cargo.toml
    python3 atom/mesh/scripts/decision_record_overhead.py \\
        --atomesh atom/mesh/target/release/atomesh \\
        --mocker atom/mesh/mocker/target/release/atomesh-mocker

The allocations are counted by glibc's `libmemusage.so`, preloaded into the
router, as the difference of a short and a long run: what the router allocates
as it starts and stops is in both. The count does not depend on the load of the
host, so two builds compare by it: `--captures off` counts a router that has no
decision record.

The request is a completion with a prompt of `--prompt-words` words. With
`--decision-record-tokenize` the router needs the tokenizer of the fixture's
model, `--model`: a HuggingFace ID, which the router fetches, or a local
directory that holds the tokenizer. Without a tokenizer the `tokenize` rows
carry no chain, and the report says so.

`--router-arg` hands the router another argument in every run, such as
`--router-arg=--decision-record-max-candidates=0`.

Python 3.10, standard library only. Linux with glibc only.
"""

import argparse
import json
import os
import random
import re
import resource
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

MODEL = "hf-internal-testing/llama-tokenizer"
CAPTURES = ["off", "on", "tokenize"]


def memusage():
    """glibc's libmemusage.so, where the distributions put it."""
    found = sorted(Path("/usr").glob("lib*/**/libmemusage.so"))
    return str(found[0]) if found else "libmemusage.so"


def free_ports(count):
    """The first of `count` free consecutive local ports, above 20000 and below
    the ports the kernel gives outgoing connections, of which a run makes thousands."""
    for _ in range(200):
        base = random.randrange(20000, 32000 - count)
        try:
            for port in range(base, base + count):
                with socket.socket() as probe:
                    probe.bind(("127.0.0.1", port))
        except OSError:
            continue
        return base
    raise SystemExit(f"no {count} free consecutive ports")


def wait_http(url, what, process, seconds=120, log=None):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if process.poll() is not None:
            said = Path(log).read_text(errors="replace") if log else ""
            # Without libmemusage's summary.
            said = said.split("Memory usage summary")[0][-2000:]
            raise SystemExit(f"{what} exited with status {process.returncode}\n{said}")
        try:
            with urllib.request.urlopen(url, timeout=2):
                return
        except OSError:
            time.sleep(0.1)
    raise SystemExit(f"{what} did not answer at {url}")


def stop(process):
    if process is None or process.poll() is not None:
        return
    process.send_signal(signal.SIGINT)
    try:
        process.wait(timeout=60)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def fixture(path, words, model):
    prompt = " ".join(f"word{i % 97}" for i in range(words))
    answer = {
        "id": "cmpl-overhead",
        "object": "text_completion",
        "model": model,
        "choices": [{"index": 0, "text": "ok", "finish_reason": "stop"}],
    }
    case = {
        "name": "decision_record_overhead",
        "model": model,
        "endpoint": "/v1/completions",
        "route": {"worker_kind": "prefill_decode", "connection_mode": "http"},
        "request": {"prompt": prompt, "max_tokens": 16, "stream": False},
        "expected_response": {"status": 200, "body": answer},
        "simulation": {"ttft_ms": 0, "chunk_interval_ms": 0},
    }
    path.write_text(json.dumps(case))


def send_requests(args, port, case, seconds, log):
    """Sends one request at a time for `seconds`: the requests the mocker's
    aggregate line counts, and the ones that failed."""
    command = [args.mocker, "benchmark-request"]
    command += ["--base-url", f"http://127.0.0.1:{port}", "--duration", f"{seconds}s"]
    command += ["--producer-threads", "1", "--consumer-threads", "1", str(case)]
    with open(log, "w") as out:
        # The mocker ends its run by itself; its status says nothing of the requests.
        subprocess.run(
            command,
            check=False,
            stdout=out,
            stderr=subprocess.STDOUT,
            timeout=seconds + 60,
        )
    lines = [
        line
        for line in Path(log).read_text(errors="replace").splitlines()
        if re.match(r"^all\s+\d+\s+\d+\s+\d+\s+", line)
    ]
    if not lines:
        raise SystemExit(f"no aggregate line in {log}")
    fields = lines[-1].split()
    return int(fields[2]), int(fields[3])


def record_of(directory):
    """What the capture left: its rows, the rows with a chain, and its bytes."""
    left = {"rows": 0, "chained": 0, "bytes": 0}
    for path in sorted(Path(directory).glob("decisions-*.ndjson")):
        left["bytes"] += path.stat().st_size
        with open(path) as rows:
            for line in rows:
                if line.startswith('{"v":1,"row":"stats"'):
                    left["rows"] += json.loads(line)["written"]
                elif '"blocks":{' in line:
                    left["chained"] += 1
    return left


def allocations(log):
    """Calls of malloc, calloc and realloc in libmemusage's summary, which the
    router's log ends with."""
    calls = 0
    for line in Path(log).read_text(errors="replace").splitlines():
        # The summary is coloured.
        line = re.sub(r"\x1b\[[0-9;]*m", "", line)
        counted = re.match(r"^\s*(malloc|calloc|realloc)\|\s+(\d+)\s+(\d+)", line)
        if counted:
            calls += int(counted.group(2))
    return calls


def run(args, units, capture, workers_port, case, out, seconds):
    """One router under libmemusage and `seconds` of requests to it."""
    port = free_ports(2)
    record = out / "record"
    shutil.rmtree(record, ignore_errors=True)
    command = [args.atomesh, "launch", "--host", "127.0.0.1", "--port", str(port)]
    command += ["--prometheus-host", "127.0.0.1", "--prometheus-port", str(port + 1)]
    command += ["--pd-disaggregation", "--policy", args.policy]
    command += ["--prefill-policy", args.policy, "--decode-policy", args.policy]
    for worker in range(units):
        command += ["--prefill", f"http://127.0.0.1:{workers_port + worker}"]
    for worker in range(units, 2 * units):
        command += ["--decode", f"http://127.0.0.1:{workers_port + worker}"]
    # 512 workers a pool take the router minutes to find healthy on a busy host.
    command += ["--worker-startup-timeout-secs", "280"]
    command += ["--worker-startup-check-interval", "1", "--request-timeout-secs", "30"]
    command += ["--disable-retries", "--disable-circuit-breaker"]
    command += ["--health-check-interval-secs", "300", "--log-level", "warn"]
    command += args.router_arg
    if capture in ("on", "tokenize"):
        # No limit ends the capture within a run.
        command += ["--decision-record-dir", str(record)]
        command += ["--decision-record-max-bytes", str(1 << 40)]
    if capture == "tokenize":
        command += ["--decision-record-tokenize"]
    name = f"{units}-{capture}-{seconds}s"
    router = None
    try:
        with open(out / f"router-{name}.log", "w") as log:
            environment = dict(os.environ, LD_PRELOAD=args.memusage)
            router = subprocess.Popen(
                command, stdout=log, stderr=subprocess.STDOUT, env=environment
            )
        health = f"http://127.0.0.1:{port}/health"
        wait_http(health, "the router", router, 300, out / f"router-{name}.log")
        log = out / f"requests-{name}.log"
        requests, failed = send_requests(args, port, case, seconds, log)
    finally:
        stop(router)
    result = {"requests": requests, "failed": failed}
    result["calls"] = allocations(out / f"router-{name}.log")
    if capture in ("on", "tokenize"):
        result["record"] = record_of(record)
        shutil.rmtree(record, ignore_errors=True)
    return result


def count(args, units, capture, workers_port, case, out):
    """The router's allocations per request, between a short and a long run."""
    cell = (args, units, capture, workers_port, case, out)
    short = run(*cell, args.seconds)
    long = run(*cell, 3 * args.seconds)
    served = max(long["requests"] - short["requests"], 1)
    long["allocations"] = (long["calls"] - short["calls"]) / served
    long["failed"] += short["failed"]
    return long


def report(units, counted):
    for capture, result in counted.items():
        record = result.get("record")
        # A P/D request writes three rows: a decision for each leg, and its end.
        requests = max(record["rows"] / 3, 1) if record else 1
        written = f"{record['bytes'] / requests:.0f}" if record else ""
        print(f"| {units} | {capture} | {result['allocations']:.1f} | {written} |")
        if capture == "tokenize" and not record["chained"]:
            print("  tokenize: no row has a chain, the router has no tokenizer")
        if result["failed"]:
            print(f"  {capture}: {result['failed']} requests failed")
    sys.stdout.flush()


def main():
    mesh = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--atomesh", default=str(mesh / "target/release/atomesh"))
    mocker = mesh / "mocker/target/release/atomesh-mocker"
    parser.add_argument("--mocker", default=str(mocker))
    parser.add_argument("--units", default="8,16,64,512", help="workers a pool")
    parser.add_argument("--captures", default=",".join(CAPTURES))
    parser.add_argument(
        "--seconds",
        type=int,
        default=4,
        help="of requests in the short run; the long run has three times as many",
    )
    parser.add_argument("--memusage", default=memusage(), help="glibc's libmemusage.so")
    parser.add_argument("--policy", default="round_robin")
    parser.add_argument("--model", default=MODEL, help="or a local tokenizer directory")
    parser.add_argument("--router-arg", action="append", default=[])
    parser.add_argument("--prompt-words", type=int, default=512)
    parser.add_argument("--out", help="directory for logs and records")
    args = parser.parse_args()
    for binary in (args.atomesh, args.mocker, args.memusage):
        if not os.path.exists(binary):
            raise SystemExit(f"{binary} is missing; see --help")
    # 512 workers a pool are 1,024 listening sockets in the mocker, and as many
    # connections in the router.
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    wanted = 65536 if hard == resource.RLIM_INFINITY else min(hard, 65536)
    resource.setrlimit(resource.RLIMIT_NOFILE, (max(soft, wanted), hard))
    out = Path(args.out or tempfile.mkdtemp(prefix="decision-record-overhead-"))
    out.mkdir(parents=True, exist_ok=True)
    case = out / "fixture.json"
    fixture(case, args.prompt_words, args.model)
    print("| workers a pool | capture | allocations a request | file bytes a request |")
    print("| ---: | --- | ---: | ---: |")
    for units in (int(units) for units in args.units.split(",")):
        workers_port = free_ports(2 * units)
        command = [args.mocker, "virtual-workers", "--ip", "127.0.0.1"]
        command += ["--base-port", str(workers_port)]
        command += ["--workers", str(2 * units), str(case)]
        workers = None
        try:
            with open(out / f"workers-{units}.log", "w") as log:
                workers = subprocess.Popen(
                    command, stdout=log, stderr=subprocess.STDOUT
                )
            for worker in range(2 * units):
                url = f"http://127.0.0.1:{workers_port + worker}/health"
                wait_http(url, f"virtual worker {worker}", workers)
            cell = (workers_port, case, out)
            captures = args.captures.split(",")
            report(units, {c: count(args, units, c, *cell) for c in captures})
        finally:
            stop(workers)
    print(f"\nLogs: {out}")


if __name__ == "__main__":
    main()
