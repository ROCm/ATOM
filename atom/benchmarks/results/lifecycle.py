# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""One benchmark cell's bundle lifecycle, owned by one process.

`run_bundle` captures the configuration, starts the collector, runs the
benchmark phase (client, drain supervision, result post-processing) as a
child in its own session, stops whatever of that session is left, stops the
collector and packages the bundle. Only this process packages: a child it
forks execs before any Python code runs in it, so no fork inherits the
packaging, as a forked shell inherits its parent's EXIT trap until it execs.
"""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from .bundle import build_bundle
from .io import read_json, write_json
from .metadata import capture_config

_POLL_S = 0.1


def _group_alive(pgid: int) -> bool:
    """Whether a process of group `pgid` other than a zombie exists: a zombie
    cannot clean up and may wait to be reaped by an init that never does."""
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            # comm, the second field, is parenthesized and may hold spaces.
            fields = stat.read_text().rsplit(")", 1)[1].split()
        except OSError:
            continue
        if int(fields[2]) == pgid and fields[0] != "Z":
            return True
    return False


def stop_group(pgid: int, grace_s: float) -> None:
    """SIGTERM process group `pgid`, give it `grace_s` seconds to exit, then
    SIGKILL what is left."""
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + grace_s
    while _group_alive(pgid) and time.monotonic() < deadline:
        time.sleep(_POLL_S)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def build_and_report(
    config,
    records,
    output,
    *,
    record_format="atom",
    raw_dir=None,
    telemetry_dir=None,
    logs=None,
    exit_code=0,
    require_full=False,
    client_launch=None,
    harness_summary=None,
) -> int:
    """Package a bundle and print its status; 1 when it failed, 2 when
    `require_full` and it is incomplete, else 0."""
    result = build_bundle(
        config,
        records,
        output,
        record_format=record_format,
        raw_dir=raw_dir,
        telemetry_dir=telemetry_dir,
        logs=logs or {},
        exit_code=exit_code,
        require_full=require_full,
        client_launch=client_launch,
        harness_summary=harness_summary,
    )
    validation = read_json(Path(output) / "validation.json")
    print(
        json.dumps(
            {
                "output": str(output),
                "status": result["status"],
                "point_id": result["point_id"],
                "missing": validation["missing"],
            }
        )
    )
    for reason in validation["missing"]:
        print(f"Bundle incomplete: {reason}", file=sys.stderr)
    if result["status"] == "failed":
        return 1
    if require_full and result["status"] != "complete":
        return 2
    return 0


def _status(returncode: int) -> int:
    """A child's exit status as a shell reports it: 128 + N when signal N
    ended it."""
    return 128 - returncode if returncode < 0 else returncode


def run_bundle(
    command,
    *,
    kind,
    model,
    concurrency,
    work,
    output,
    server_url,
    launch=None,
    records,
    record_format="atom",
    raw_dir=None,
    client_log=None,
    server_log=None,
    harness_summary=None,
    require_full=False,
    stop_grace_s=5.0,
) -> int:
    """Run `command` (the benchmark phase) under one cell's bundle; return
    its exit status, or the packaging's when the phase succeeded.

    The phase gets `ATOM_BUNDLE_COLLECTOR_PID` (to stop the scrapes once its
    client is done, before it waits for a quiet server) and
    `ATOM_BENCHMARK_REQUESTS` (`records`, where the random client writes).
    SIGTERM / SIGINT stop the phase's session; the bundle then records
    128 + the signal, as the shell's exit status would."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    received = []

    def on_signal(signum, _frame):
        received.append(signum)

    previous = {s: signal.signal(s, on_signal) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        config_path = work / "config.json"
        launch_info = read_json(launch) if launch and Path(launch).is_file() else None
        write_json(
            config_path, capture_config(model, [], kind, concurrency, launch_info)
        )
        collector_log = work / "collector.log"
        with open(collector_log, "wb") as log:
            collector = subprocess.Popen(
                [sys.executable, "-m", "atom.benchmarks.results", "collect"]
                + ["--config", str(config_path), "--output", str(work / "telemetry")]
                + ["--server-url", server_url],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        env = os.environ.copy()
        env["ATOM_BUNDLE_COLLECTOR_PID"] = str(collector.pid)
        env["ATOM_BENCHMARK_REQUESTS"] = str(records)
        phase = None
        if not received:
            phase = subprocess.Popen(command, env=env, start_new_session=True)
            while phase.poll() is None and not received:
                time.sleep(_POLL_S)
            # All of the session on a signal; otherwise what the phase left
            # running (a client its failed drain gave up on).
            stop_group(phase.pid, stop_grace_s)
            phase.wait()
        if received:
            benchmark_rc = 128 + received[0]
        else:
            benchmark_rc = _status(phase.returncode)
        # One final sample past the last request, flushed before packaging.
        collector.send_signal(signal.SIGTERM)
        collector.wait()
        try:
            bundle_rc = build_and_report(
                read_json(config_path),
                records,
                output,
                record_format=record_format,
                raw_dir=raw_dir,
                telemetry_dir=work / "telemetry",
                logs={
                    k: v
                    for k, v in {
                        "client": client_log,
                        "server": server_log,
                        "collector": str(collector_log),
                    }.items()
                    if v
                },
                exit_code=benchmark_rc,
                require_full=require_full,
                client_launch=str(work / "client-launch.json"),
                harness_summary=harness_summary,
            )
        except (ValueError, OSError, KeyError) as exc:
            print(f"bundle packaging failed: {exc}", file=sys.stderr)
            bundle_rc = 1
    finally:
        for s, handler in previous.items():
            signal.signal(s, handler)
    # The benchmark's own failure stays its failure, packaged or not.
    return benchmark_rc or bundle_rc
